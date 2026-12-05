"""
Unit tests for PhysicsController overlapping key sequences, jump regimes,
false-positive-proof rope verification, and Windows PostMessage lParam builder.
"""

from __future__ import annotations
from typing import List, Set, Tuple
import pytest

from src.combat.physics import PhysicsController
from src.core.config import config
from src.input.base import BaseInput
from src.input.windows import BackgroundWindowInput, SCAN_CODES


class RecordingInput(BaseInput):
    """Records exact key_down/key_up sequence and concurrent held-key states."""

    def __init__(self) -> None:
        self.events: List[Tuple[str, str, Set[str]]] = []
        self.held: Set[str] = set()

    def key_down(self, key: str) -> None:
        self.held.add(key)
        self.events.append(("down", key, set(self.held)))

    def key_up(self, key: str) -> None:
        self.held.discard(key)
        self.events.append(("up", key, set(self.held)))

    def press(self, key: str, down_time=None) -> None:
        self.key_down(key)
        self.key_up(key)

    def click(self, target, button="left") -> None:
        pass

    def release_all(self) -> None:
        for k in list(self.held):
            self.key_up(k)


def test_directional_jump_overlaps_direction_and_jump():
    config.switch_profile("mscw_classic", persist=False)
    rec = RecordingInput()
    phys = PhysicsController(rec)

    phys.directional_jump("right", pre_run_ms=10.0, air_hold_ms=10.0)

    assert len(rec.events) == 4
    assert rec.events[0][:2] == ("down", "right")
    assert rec.events[1][:2] == ("down", "alt")
    assert "right" in rec.events[1][2] and "alt" in rec.events[1][2]
    assert rec.events[2][:2] == ("up", "alt")
    assert "right" in rec.events[2][2]
    assert rec.events[3][:2] == ("up", "right")
    assert len(rec.held) == 0


def test_air_nudge_jump_triggers_jump_before_air_dir():
    config.switch_profile("mscw_modern", persist=False)
    rec = RecordingInput()
    phys = PhysicsController(rec)

    phys.air_nudge_jump("right", air_delay_ms=10.0, air_hold_ms=10.0)

    assert len(rec.events) == 4
    assert rec.events[0][:2] == ("down", "space")
    assert rec.events[1][:2] == ("up", "space")
    assert rec.events[2][:2] == ("down", "d")
    assert rec.events[3][:2] == ("up", "d")
    assert len(rec.held) == 0


def test_short_hop_simultaneous_press_and_release():
    config.switch_profile("mscw_modern", persist=False)
    rec = RecordingInput()
    phys = PhysicsController(rec)

    phys.short_hop("right", overlap_ms=10.0)

    assert rec.events[0][:2] == ("down", "d")
    assert rec.events[1][:2] == ("down", "space")
    assert "d" in rec.events[1][2] and "space" in rec.events[1][2]
    assert len(rec.held) == 0


def test_smart_jump_regime_selection():
    config.switch_profile("mscw_classic", persist=False)
    rec = RecordingInput()
    phys = PhysicsController(rec)

    assert phys.smart_jump("right", 0.2) == "vertical"
    assert phys.smart_jump("right", 1.5) == "air_nudge"
    assert phys.smart_jump("right", 5.5) == "air_brake"
    assert phys.smart_jump("right", 7.0) == "coast"
    assert phys.smart_jump("right", 8.0) == "run_coast"
    assert phys.smart_jump("right", 9.5) == "run_boost"


def test_jump_combo_brake_sequence_presses_opposite_in_air():
    config.switch_profile("mscw_classic", persist=False)
    rec = RecordingInput()
    phys = PhysicsController(rec)

    phys.jump_combo(
        direction="right",
        pre_run_ms=10.0,
        air_mode="brake",
        air_delay_ms=10.0,
        air_hold_ms=10.0,
    )

    seq = [(ev[0], ev[1]) for ev in rec.events]
    assert seq == [
        ("down", "right"),
        ("down", "alt"),
        ("up", "alt"),
        ("up", "right"),
        ("down", "left"),
        ("up", "left"),
    ]
    assert len(rec.held) == 0
    assert phys.facing == "left"


def test_solve_jump_params_dynamic_timing_and_turnaround():
    config.switch_profile("mscw_modern", persist=False)
    rec = RecordingInput()
    phys = PhysicsController(rec)

    same = phys.solve_jump_params(5.6, is_same_facing=True)
    opp = phys.solve_jump_params(5.6, is_same_facing=False)
    assert same.air_mode == "brake"
    assert opp.air_mode == "brake"
    assert opp.pre_run_ms == pytest.approx(same.pre_run_ms + 30.0)
    assert same.air_hold_ms > 100.0

    # Larger distance dynamically adds excess approach run when allowed
    far = phys.solve_jump_params(14.0, is_same_facing=True, allow_approach_run=True)
    assert far.air_mode == "forward"
    assert far.pre_run_ms > 400.0
    assert far.predicted_dx == pytest.approx(14.0)


def test_down_jump_holds_crouch_through_jump():
    config.switch_profile("mscw_modern", persist=False)
    rec = RecordingInput()
    phys = PhysicsController(rec)

    phys.down_jump(pre_crouch_ms=10.0)

    seq = [(ev[0], ev[1]) for ev in rec.events if ev[1] in ("s", "space")]
    assert seq == [("down", "s"), ("down", "space"), ("up", "space"), ("up", "s")]
    assert len(rec.held) == 0


def test_jump_grab_rope_rejects_normal_jump_parabola():
    config.switch_profile("mscw_classic", persist=False)
    rec = RecordingInput()
    phys = PhysicsController(rec)

    # Normal parabola rises by 7px around apex then falls back to start_y=100.0
    # Must NOT falsely report True just because player rose during jump!
    samples = iter([100.0] + [93.0] * 12 + [96.0, 98.5, 100.0, 100.0, 100.0, 100.0, 100.0])
    grabbed = phys.jump_grab_rope(
        direction=None,
        air_drift_ms=0.0,
        up_hold_ms=550.0,
        y_sampler=lambda: next(samples, 100.0),
    )

    assert grabbed is False
    assert len(rec.held) == 0


def test_jump_grab_rope_confirms_real_climb():
    config.switch_profile("mscw_classic", persist=False)
    rec = RecordingInput()
    phys = PhysicsController(rec)

    # Rises to apex, then continues climbing upward past 450ms
    samples = iter([100.0] + [95.0] * 12 + [94.0, 93.0, 92.0, 91.0, 90.0])
    grabbed = phys.jump_grab_rope(
        direction="right",
        air_drift_ms=15.0,
        up_hold_ms=800.0,
        y_sampler=lambda: next(samples, 89.0),
    )

    assert grabbed is True
    assert len(rec.held) == 0
    assert any(ev[0] == "down" and ev[1] == "up" for ev in rec.events)


def test_background_input_lparam_encoding():
    sc_right, ext_right = SCAN_CODES["right"]
    lp_down = BackgroundWindowInput._build_lparam(sc_right, ext_right, is_up=False)
    lp_up = BackgroundWindowInput._build_lparam(sc_right, ext_right, is_up=True)

    assert ext_right is True
    assert (lp_down & (1 << 24)) != 0
    assert (lp_down & (1 << 31)) == 0
    assert (lp_up & (1 << 30)) != 0
    assert (lp_up & (1 << 31)) != 0
