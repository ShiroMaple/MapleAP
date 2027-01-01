"""Cross-module regression tests for bounded Assassin same-floor move evidence priority."""
from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import yaml

from src.decision.bounded_patrol import (
    BoundedPatrol,
    classify_minimap_sample,
    validate_minimap_recovery_cfg,
)
from src.decision.loadout import resolve
from src.decision.patrol_bounds import Bounds
from src.decision.v09 import ROOT, command
from tools import patrol_setup, trial_v14

TIMING = dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003)


def _assassin_profile():
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    return resolve(base, "assassin", "assassin_main", attack_key="jump+a", execute=True)


def _magician_profile():
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    profile = dict(base)
    job = yaml.safe_load((ROOT / "config/profiles/mscw_classic/jobs/magician.yaml").read_text())
    char = yaml.safe_load((ROOT / "config/profiles/mscw_classic/characters/shiftgolf.yaml").read_text())
    profile["loadout"] = {"job": job, "character": char}
    return profile


def _sample(x=60.0, y=145.5, map_id="excavation_3"):
    return SimpleNamespace(crop=np.zeros((177, 156, 3), np.uint8), xy=(x, y), signature=map_id)


class _FakeReader:
    def __init__(self, sample=None):
        self.sample = _sample() if sample is None else sample
        self.calls = 0

    def set(self, sample):
        self.sample = sample

    def read(self, frame):
        self.calls += 1
        return self.sample

    def same_map(self, ref, other):
        return ref is not None and other is not None and ref.signature == other.signature


def _make_pair(*, profile=None, floor_strategy="same", clock_fn=None, guard=None, hp_min=25.0, buffs=False, bind_bounds=True, bounds=None, start_xy=(60.0, 145.5), mr_overrides=None):
    if profile is None:
        profile = _assassin_profile()
    if mr_overrides is not None:
        profile = dict(profile)
        loadout = dict(profile["loadout"])
        job = dict(loadout["job"])
        pb = dict(job["patrol_bounds"])
        mr = dict(pb["minimap_recovery"], **mr_overrides)
        pb["minimap_recovery"] = mr
        job["patrol_bounds"] = pb
        loadout["job"] = job
        profile["loadout"] = loadout
    if not buffs:
        profile["keybindings"] = dict(profile["keybindings"])
        profile["keybindings"].pop("timed_buffs", None)
    pipe_cls, ex_cls, _ = trial_v14.variant()
    pipe = pipe_cls(
        profile,
        (600, 616),
        Mock(waiting=False),
        executing=True,
        floor_strategy=floor_strategy,
    )
    pipe.discovery.active_poses = pipe.probe.poses
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 300.0)
    pipe.route.phase, pipe.route.home = "combat", 606
    keys = Mock()
    clock = clock_fn if clock_fn is not None else Mock(return_value=0.0)
    ex = ex_cls(
        keys,
        profile["keybindings"],
        TIMING,
        pipe.policy.cfg,
        guard if guard is not None else (lambda: None),
        500.0,
        hp_min,
        clock=clock,
        cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"],
        supply_guard=Mock(),
        supply_pulse=0.001,
    )
    ex.cancel.wait = Mock()

    reader = None
    setup = None
    if bind_bounds and floor_strategy == "same":
        pb_opts = patrol_setup.settings(profile, floor_strategy)
        assert pb_opts is not None
        reader = _FakeReader(_sample(*start_xy))
        # This recording uses the original five-pixel floor band.
        b = bounds or Bounds(24.0, 131.5, 145.5, 2.0, height_tolerance=5.0)
        setup = patrol_setup.PatrolSetup.__new__(patrol_setup.PatrolSetup)
        setup.profile = profile["profile_name"]
        setup.character = profile["loadout"]["character"]["character"]
        setup.options = pb_opts
        setup.reader = reader
        setup.sample = _sample(*start_xy)
        setup.bounds = b
        setup.marks = None
        setup._patrol = None
        setup.bind(pipe, np.zeros((796, 1366, 3), np.uint8))
    return pipe, ex, keys, reader, setup


def _move_row(frame, at, x=600, *, left=300, right=1100, feet=606, side="right", reason="explore", facing="right", view="stable", valid_until=None, **extra):
    row = dict(
        frame=frame,
        time=at,
        phase="combat",
        position=(x, feet + 10),
        facing=facing,
        platform=dict(left=left, right=right, x=x, feet=feet),
        camera=dict(view=view),
        travel=False,
        supply=None,
        **command(side, reason, side),
    )
    if valid_until is not None:
        row["valid_until"] = valid_until
    row.update(extra)
    return row


def _lost_row(at, *, view="stable", phase="combat", travel=False, supply=None, lost_s=0.0, **extra):
    row = dict(
        frame=int(at * 100) + 1,
        time=at,
        phase=phase,
        position=None,
        facing=None,
        platform=None,
        camera=dict(view=view),
        travel=travel,
        supply=supply,
        position_lost_s=round(lost_s, 3),
        **command("pause", "position_recovery"),
    )
    row["eligible"] = False
    row.update(extra)
    return row


def _run_bounds(pipe, row, frame, at, between=None):
    pipe.patrol_bounds.prepare(pipe, row, frame, at)
    if between is not None:
        between(pipe, row)
    pipe.patrol_bounds.enforce(pipe, row, at)
    return row


# ---------------------------------------------------------------------------
# 1. Config scoping & validation
# ---------------------------------------------------------------------------


def test_profile_config_scoping_and_validation():
    assassin = _assassin_profile()
    opts = patrol_setup.settings(assassin, "same")
    assert opts is not None
    assert opts["minimap_recovery"]["enabled"] is True
    assert opts["minimap_recovery"]["pulse_sec"] == pytest.approx(0.12)
    assert patrol_setup.settings(assassin, "auto") is None

    mag = _magician_profile()
    assert patrol_setup.settings(mag, "same") is None
    pipe_mag, ex_mag, _, _, _ = _make_pair(profile=mag, bind_bounds=False)
    assert pipe_mag.cfg.get("minimap_recovery") is None
    assert ex_mag.minimap_recovery_options is None

    pipe_auto, ex_auto, _, _, _ = _make_pair(floor_strategy="auto", bind_bounds=False)
    assert pipe_auto.cfg.get("minimap_recovery") is None
    assert ex_auto.minimap_recovery_options is None

    base_mr = opts["minimap_recovery"]
    assert validate_minimap_recovery_cfg(None) is None
    assert validate_minimap_recovery_cfg({"enabled": False}) is None
    for bad in (
        "bad",
        dict(base_mr, enabled=1),
        dict(base_mr, pulse_sec=0.0),
        dict(base_mr, pulse_sec=-0.1),
        dict(base_mr, pulse_sec=float("nan")),
        dict(base_mr, stuck_timeout_sec=0.0),
        dict(base_mr, stuck_min_move_px=0.0),
        dict(base_mr, move_memory_sec=-0.1),
        dict(base_mr, edge_margin_px=-0.1),
        dict(base_mr, max_pulses=True),
        dict(base_mr, max_pulses=-1),
    ):
        with pytest.raises(ValueError):
            validate_minimap_recovery_cfg(bad)

    with pytest.raises(ValueError, match="pulse"):
        _make_pair(mr_overrides={"pulse_sec": 0.24})


# ---------------------------------------------------------------------------
# 2. Requirement 1: lost_plate deferral with safe minimap & hard vetoes intact
# ---------------------------------------------------------------------------


def test_lost_plate_in_safe_minimap_defers_without_release_or_veto_and_relays(monkeypatch, caplog):
    clock = Mock(return_value=0.0)
    pipe, ex, keys, reader, setup = _make_pair(clock_fn=clock, start_xy=(109.5, 145.5))
    channel = Mock()
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    pipe.scene.plate = Mock(head_only=False)
    pipe.pose.read = Mock(return_value="left")
    pipe.scene.support.span = Mock(return_value=(300, 1200))

    # PatrolSetup.allow_lease delegates to unified BoundedPatrol classification.
    assert setup.allow_lease(frame, "left") is True
    assert setup.allow_lease(frame, "right") is True

    # Frame 980 starts moving left.
    r980 = _move_row(980, 1.000, 997, left=300, right=1200, side="left", reason="approach", facing="left")
    clock.return_value = 1.180
    ex.publish(r980, channel)
    assert ex.apply(r980, 1.000, 90.0) == "left"
    old_until = ex.until
    assert old_until == pytest.approx(1.240)

    # Full nameplate missing on frames 981, 983, 985, 987 while minimap stays safe inside bounds.
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly", lambda f, p, a, m: (None, 0.2))
    caplog.set_level(logging.DEBUG, logger="MSAP.Decision.WalkSmoothing")
    prev_until = old_until
    for idx, fno in enumerate((981, 983, 985, 987)):
        cap = 1.040 + idx * 0.040
        now = cap + 0.145
        clock.return_value = now
        before_reads = reader.calls
        res = pipe.move_lease.verify_and_renew(pipe, frame, cap, clock=clock)
        assert res == "lost_plate_hold"
        assert reader.calls - before_reads == 1  # Single minimap read per verify_and_renew.
        assert ex.held == "left"
        assert ex.until == pytest.approx(prev_until)  # Never extended by missing evidence.
        assert pipe.move_lease._evidence is None
        trace = pipe.move_lease.consume_trace()
        assert trace["status"] == "hold_only"
        assert trace["reason"] == "lost_plate"
        assert trace["evidence"] == "missing"
        assert trace["source"] == "minimap_safe"
        assert trace["hard_veto"] is False
        assert trace["minimap"]["status"] == "inside"

        # Full decision recovers position (e.g., partial plate) and relays smoothly — zero track_vetoed.
        row = _move_row(fno, cap, 997, left=300, right=1200, side="left", reason="approach", facing="left")
        clock.return_value = cap + 0.160
        ex.publish(row, channel)
        clock.return_value = cap + 0.165
        assert ex.apply(row, cap, 90.0) == "hold_left"
        prev_until = ex.until

    assert keys.key_down.call_args_list == [call("left")]
    assert keys.key_up.call_count == 0
    assert "evidence=missing" in caplog.text and "source=minimap_safe" in caplog.text

    # Re-test natural expiry: missing evidence MUST NOT extend past old_until when no new decision arrives.
    cap_next = prev_until - 0.050
    clock.return_value = prev_until - 0.010
    assert pipe.move_lease.verify_and_renew(pipe, frame, cap_next, clock=clock) == "lost_plate_hold"
    assert ex.held == "left" and ex.until == pytest.approx(prev_until)
    clock.return_value = prev_until + 0.001
    assert ex.check() is True
    assert ex.held is None
    assert ex.press_row["release_reason"] == "expired"


def test_lost_plate_hold_does_not_mask_pending_older_frame_veto_race(monkeypatch):
    """Simulate run_20261223_071607 frame 981: newer frame 982 misses full plate while 981 awaits tap()."""
    clock = Mock(return_value=0.0)
    pipe, ex, keys, _, _ = _make_pair(clock_fn=clock, start_xy=(109.5, 145.5))
    channel = Mock()
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    pipe.scene.plate = Mock(head_only=False)
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly", lambda f, p, a, m: (None, 0.1))

    r981 = _move_row(981, 1.000, 997, left=300, right=1200, side="left", reason="approach", facing="left")
    clock.return_value = 1.150
    ex.publish(r981, channel)
    # Newer frame 982 enters verify_and_renew BEFORE frame 981 hits ex.apply().
    clock.return_value = 1.160
    assert pipe.move_lease.verify_and_renew(pipe, frame, 1.040, clock=clock) == "lost_plate_hold"
    # Fresh global frame 981 is NOT vetoed with track_vetoed.
    clock.return_value = 1.165
    assert ex.apply(r981, 1.000, 90.0) == "left"
    assert ex.until == pytest.approx(1.240)


def test_lost_plate_clears_stale_prior_evidence_so_tap_cannot_extend(monkeypatch):
    clock = Mock(return_value=0.0)
    pipe, ex, keys, _, _ = _make_pair(clock_fn=clock, start_xy=(60.0, 145.5))
    channel = Mock()
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    pipe.scene.plate = Mock(head_only=False)
    pipe.pose.read = Mock(return_value="right")
    pipe.scene.support.span = Mock(return_value=(300, 1200))

    r1 = _move_row(1, 1.000, 600, right=1200)
    clock.return_value = 1.100
    ex.publish(r1, channel)
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly", lambda f, p, a, m: ((606, 616), 0.99))
    clock.return_value = 1.120
    assert pipe.move_lease.verify_and_renew(pipe, frame, 1.060, clock=clock) == "renewed"
    assert pipe.move_lease._evidence is not None

    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly", lambda f, p, a, m: (None, 0.1))
    clock.return_value = 1.140
    assert pipe.move_lease.verify_and_renew(pipe, frame, 1.090, clock=clock) == "lost_plate_hold"
    assert pipe.move_lease._evidence is None
    clock.return_value = 1.150
    assert ex.apply(r1, 1.000, 90.0) == "right"
    assert ex.until == pytest.approx(1.240)  # Strictly capped to r1's original grace, not stale ev.


@pytest.mark.parametrize("xy,map_id,side,expected_ret,expected_reason,expected_source,expected_detail", [
    ((25.0, 145.5), "excavation_3", "left", "patrol_limit", "patrol_limit", "minimap", "near_left"),
    ((60.0, 152.0), "excavation_3", "right", "patrol_limit", "patrol_limit", "minimap", "off_layer"),
    ((60.0, 145.5), "other_map", "right", "patrol_limit", "patrol_limit", "minimap", "map_mismatch"),
    (None, "excavation_3", "right", "patrol_limit", "patrol_limit", "minimap", "minimap_lost"),
    ((23.0, 145.5), "excavation_3", "right", "lost_plate", "lost_plate", "minimap_not_safe", "outside_left"),
])
def test_lost_plate_without_safe_minimap_still_hard_vetoes(
    monkeypatch, xy, map_id, side, expected_ret, expected_reason, expected_source, expected_detail,
):
    clock = Mock(return_value=0.0)
    pipe, ex, keys, reader, _ = _make_pair(clock_fn=clock, start_xy=(60.0, 145.5))
    channel = Mock()
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    pipe.scene.plate = Mock(head_only=False)
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly", lambda f, p, a, m: (None, 0.1))

    row = _move_row(1, 1.000, 600, right=1200, side=side, facing=side)
    clock.return_value = 1.100
    ex.publish(row, channel)
    assert ex.apply(row, 1.000, 90.0) == side

    reader.set(None if xy is None else _sample(xy[0], xy[1], map_id=map_id))
    clock.return_value = 1.150
    res = pipe.move_lease.verify_and_renew(pipe, frame, 1.060, clock=clock)
    assert res == expected_ret
    assert ex.held is None
    trace = pipe.move_lease.consume_trace()
    assert trace["status"] == "veto"
    assert trace["hard_veto"] is True
    assert trace["reason"] == expected_reason
    assert trace["source"] == expected_source
    assert trace["detail"] == expected_detail


def test_near_left_moving_inward_allows_lost_plate_hold(monkeypatch):
    clock = Mock(return_value=0.0)
    pipe, ex, keys, reader, _ = _make_pair(clock_fn=clock, start_xy=(25.0, 145.5))
    channel = Mock()
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    pipe.scene.plate = Mock(head_only=False)
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly", lambda f, p, a, m: (None, 0.1))

    row = _move_row(1, 1.000, 600, right=1200, side="right", facing="right")
    clock.return_value = 1.100
    ex.publish(row, channel)
    assert ex.apply(row, 1.000, 90.0) == "right"
    clock.return_value = 1.150
    assert pipe.move_lease.verify_and_renew(pipe, frame, 1.060, clock=clock) == "lost_plate_hold"
    assert ex.held == "right"


@pytest.mark.parametrize("case,expected", [
    ("jump_dx", "jump_dx"),
    ("jump_dy", "jump_dy"),
    ("facing_back", "facing_back"),
    ("facing_reversal", "facing_reversal"),
    ("lost_support", "lost_support"),
    ("track_edge", "track_edge"),
    ("stale_frame", "stale_frame"),
    ("gap", "gap"),
    ("head_only", "safety_state"),
])
def test_real_dangers_still_hard_veto_when_minimap_safe(monkeypatch, case, expected):
    clock = Mock(return_value=0.0)
    pipe, ex, keys, reader, _ = _make_pair(clock_fn=clock, start_xy=(60.0, 145.5))
    channel = Mock()
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    pipe.scene.plate = Mock(head_only=(case == "head_only"))
    pipe.pose.read = Mock(return_value="right")
    pipe.scene.support.span = Mock(return_value=(300, 1200))
    match_pos = (608, 616)
    cap_next, now_next = 1.080, 1.150
    if case == "jump_dx":
        match_pos = (720, 616)
    elif case == "jump_dy":
        match_pos = (608, 590)
    elif case == "facing_back":
        pipe.pose.read = Mock(return_value="back")
    elif case == "facing_reversal":
        pipe.pose.read = Mock(return_value="left")
    elif case == "lost_support":
        pipe.scene.support.span = Mock(return_value=None)
    elif case == "track_edge":
        pipe.scene.support.span = Mock(return_value=(300, 650))
    elif case == "stale_frame":
        now_next = 1.350
    elif case == "gap":
        cap_next, now_next = 1.700, 1.750

    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly", lambda f, p, a, m: (match_pos, 0.99))
    r1 = _move_row(1, 1.000, 600, right=1200)
    clock.return_value = 1.100
    ex.publish(r1, channel)
    assert ex.apply(r1, 1.000, 90.0) == "right"

    clock.return_value = now_next
    res = pipe.move_lease.verify_and_renew(pipe, frame, cap_next, clock=clock)
    assert res == expected
    assert ex.held is None
    trace = pipe.move_lease.consume_trace()
    assert trace["status"] == "veto" and trace["hard_veto"] is True


def test_lost_plate_without_bounds_still_hard_vetoes(monkeypatch):
    clock = Mock(return_value=0.0)
    pipe, ex, keys, _, _ = _make_pair(clock_fn=clock, floor_strategy="auto", bind_bounds=False)
    channel = Mock()
    pipe.scene.plate = Mock(head_only=False)
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly", lambda f, p, a, m: (None, 0.1))

    r1 = _move_row(1, 1.000, 600, right=1200)
    clock.return_value = 1.100
    ex.publish(r1, channel)
    assert ex.apply(r1, 1.000, 90.0) == "right"
    clock.return_value = 1.150
    assert pipe.move_lease.verify_and_renew(pipe, np.zeros((796, 1366, 3), np.uint8), 1.060, clock=clock) == "lost_plate"
    assert ex.held is None
    trace = pipe.move_lease.consume_trace()
    assert trace["source"] == "nameplate_required" and trace["hard_veto"] is True


# ---------------------------------------------------------------------------
# 3. Requirement 2: direct minimap yellow-dot recovery & simulated execution
# ---------------------------------------------------------------------------


def test_minimap_recovery_immediate_last_dir_larger_space_and_edge_inward():
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)

    # Case A: Last reasonable move direction (left), even though right has more space.
    pipe, _, _, reader, _ = _make_pair(start_xy=(40.0, 145.5))
    pipe.occlusion.reset()
    grounded = _move_row(1, 1.000, 600, side="left", reason="explore", facing="left")
    _run_bounds(pipe, grounded, frame, 1.000)

    # Immediately on next frame (0ms delay, no occlusion_probe anchor, shift camera view).
    lost = _lost_row(1.040, view="shift")
    _run_bounds(pipe, lost, frame, 1.040)
    assert lost["action"] == "left"
    assert lost["reason"] == "minimap_recovery"
    assert lost["side"] == "left"
    assert lost["travel"] is True
    assert lost["position"] is None and lost["platform"] is None
    assert lost["eligible"] is False and lost["stationary"] is False and lost["close_throw"] is False
    assert lost["patrol_bounds"]["minimap_recovery"]["source"] == "last_move_dir"
    assert lost["patrol_bounds"]["minimap_recovery"]["evidence"] == "direct"
    assert reader.calls == 3  # One startup check and two decision frames.

    # Case B: No prior move direction -> larger space side (x=110 in [24, 131.5] -> left has more space).
    pipe2, _, _, _, _ = _make_pair(start_xy=(110.0, 145.5))
    lost2 = _lost_row(2.000, view="stable")
    _run_bounds(pipe2, lost2, frame, 2.000)
    assert lost2["action"] == "left"
    assert lost2["reason"] == "minimap_recovery"
    assert lost2["patrol_bounds"]["minimap_recovery"]["source"] == "larger_space"

    # Case C: Prior direction was blocked by turn margin -> remembers final permitted inward direction.
    pipe3, _, _, reader3, _ = _make_pair(start_xy=(130.5, 145.5))
    outward = _move_row(1, 1.000, 600, side="right", reason="explore", facing="right")
    _run_bounds(pipe3, outward, frame, 1.000)
    assert outward["action"] == "left"  # Turned inward by patrol_bounds.
    lost3 = _lost_row(1.040)
    _run_bounds(pipe3, lost3, frame, 1.040)
    assert lost3["action"] == "left"
    assert lost3["patrol_bounds"]["minimap_recovery"]["source"] == "inward_edge"

    # A missing plate cannot authorize travel outside the drawn interval.
    pipe4, _, _, reader4, _ = _make_pair(start_xy=(25.0, 145.5))
    reader4.set(_sample(23.0, 145.5))
    lost4 = _run_bounds(pipe4, _lost_row(1.000), frame, 1.000)
    assert lost4["action"] == "pause"
    assert lost4["reason"] == "bounds_return_wait"

    # Case E: Fresh edge_guard on right prevents walking right even when right had larger space.
    pipe5, _, _, reader5, _ = _make_pair(start_xy=(35.0, 145.5))
    edge_row = _move_row(1, 1.000, 650, left=300, right=690, side="right", reason="edge_guard", facing="right")
    edge_row["action"] = "pause"
    _run_bounds(pipe5, edge_row, frame, 1.000)
    lost5 = _lost_row(1.050)
    _run_bounds(pipe5, lost5, frame, 1.050)
    assert lost5["action"] == "left"
    assert lost5["patrol_bounds"]["minimap_recovery"]["source"] == "inward_edge"


def test_minimap_recovery_continues_until_recovered_and_prevents_oscillation():
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    pipe, ex, keys, reader, _ = _make_pair(start_xy=(120.0, 145.5))
    pipe.lost_at = 1.000
    channel = Mock()
    clock = ex.clock

    # Start right (last move direction = right).
    g0 = _move_row(1, 0.960, 600, side="right", reason="explore", facing="right")
    _run_bounds(pipe, g0, frame, 0.960)

    # Move right across multiple pulses well beyond 400ms and 2-probe limit.
    # Also simulate reaching near_right (130.5) -> turn inward ONCE to left,
    # then reaching near_left (25.0) -> STOP (reversal_limit), never ping-pong!
    xs = [120.0, 122.0, 124.0, 126.0, 128.0, 130.5, 128.0, 120.0, 100.0, 60.0, 30.0, 25.0]
    actions = []
    for i, x in enumerate(xs):
        at = 1.000 + i * 0.160
        reader.set(_sample(x, 145.5))
        r = _lost_row(at, lost_s=at - 1.000)
        _run_bounds(pipe, r, frame, at)
        actions.append((x, r["action"], r["reason"]))
        if r["action"] in ("left", "right"):
            # Execute simulated pulse on PriorityExecutor.
            clock.return_value = at + 0.010
            ex.publish(r, channel)
            assert ex.apply(r, at, 90.0) == r["action"]
            ex.cancel.wait.assert_called_with(pytest.approx(0.12))
            assert ex.held is None  # Always released cleanly after short pulse.

    assert actions[0][1] == "right"
    assert actions[4][1] == "right"
    assert actions[5] == (130.5, "left", "minimap_recovery")
    assert actions[6][1] == "left"
    assert actions[9][1] == "left"  # Does NOT flip back right even after passing midpoint.
    assert actions[11] == (25.0, "pause", "minimap_recovery_stopped")
    assert r["patrol_bounds"]["minimap_recovery"]["reason"] == "reversal_limit"
    assert r["patrol_bounds"]["minimap_recovery"]["reversals"] == 1

    # Staying lost at 25.0 keeps stopped without repeated probing.
    r_after = _lost_row(3.000, lost_s=2.000)
    _run_bounds(pipe, r_after, frame, 3.000)
    assert r_after["action"] == "pause" and r_after["reason"] == "minimap_recovery_stopped"

    # Once nameplate recovers, state resets cleanly.
    reader.set(_sample(60.0, 145.5))
    rec = _move_row(99, 3.080, 600, side="right", reason="explore", facing="right")
    _run_bounds(pipe, rec, frame, 3.080)
    assert pipe.patrol_bounds.recovery._active is False
    assert pipe.patrol_bounds.recovery._halted_reason is None


def test_minimap_recovery_stuck_minimap_lost_off_layer_and_map_mismatch():
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)

    # 1. Stuck stops further recovery moves and latches halt.
    pipe, _, _, reader, _ = _make_pair(start_xy=(60.0, 145.5))
    r0 = _lost_row(1.000)
    _run_bounds(pipe, r0, frame, 1.000)
    assert r0["action"] == "right" and r0["reason"] == "minimap_recovery"
    r1 = _lost_row(1.400)
    _run_bounds(pipe, r1, frame, 1.400)
    assert r1["action"] == "right"
    r2 = _lost_row(1.650)
    _run_bounds(pipe, r2, frame, 1.650)
    assert r2["action"] == "pause" and r2["reason"] == "minimap_recovery_stuck"
    # Even if yellow dot later shifts, stays halted until nameplate recovers.
    reader.set(_sample(65.0, 145.5))
    r3 = _lost_row(1.750)
    _run_bounds(pipe, r3, frame, 1.750)
    assert r3["action"] == "pause" and r3["reason"] == "minimap_recovery_stuck"

    # 2. Minimap lost mid-recovery immediately pauses and latches halt (no flicker retry).
    pipe_l, _, _, reader_l, _ = _make_pair(start_xy=(60.0, 145.5))
    _run_bounds(pipe_l, _lost_row(1.000), frame, 1.000)
    reader_l.set(None)
    rl = _lost_row(1.100)
    _run_bounds(pipe_l, rl, frame, 1.100)
    assert rl["action"] == "pause" and rl["reason"] == "bounds_occluded"
    reader_l.set(_sample(60.0, 145.5))
    rl2 = _lost_row(1.200)
    _run_bounds(pipe_l, rl2, frame, 1.200)
    assert rl2["action"] == "pause" and rl2["reason"] == "minimap_recovery_stopped"
    assert rl2["patrol_bounds"]["minimap_recovery"]["reason"] == "minimap_lost"

    # 3. Off-layer immediately pauses and latches halt.
    pipe_o, _, _, reader_o, _ = _make_pair(start_xy=(60.0, 145.5))
    _run_bounds(pipe_o, _lost_row(1.000), frame, 1.000)
    reader_o.set(_sample(60.0, 152.5))
    ro = _lost_row(1.100)
    _run_bounds(pipe_o, ro, frame, 1.100)
    assert ro["action"] == "pause" and ro["reason"] == "bounds_off_layer"
    reader_o.set(_sample(60.0, 145.5))
    ro2 = _lost_row(1.200)
    _run_bounds(pipe_o, ro2, frame, 1.200)
    assert ro2["action"] == "pause" and ro2["reason"] == "minimap_recovery_stopped"
    assert ro2["patrol_bounds"]["minimap_recovery"]["reason"] == "off_layer"

    # 4. Map mismatch immediately blocks input and stops after title review.
    pipe_m, _, _, reader_m, _ = _make_pair(start_xy=(60.0, 145.5))
    _run_bounds(pipe_m, _lost_row(1.000), frame, 1.000)
    reader_m.set(_sample(60.0, 145.5, map_id="other_map"))
    rm = _lost_row(1.100)
    _run_bounds(pipe_m, rm, frame, 1.100)
    assert pipe_m.stop_reason is None
    assert rm["action"] == "pause" and rm["reason"] == "map_review"
    assert rm["patrol_bounds"]["allowed"] == []
    end = 1.101 + pipe_m.patrol_bounds.review.cfg["same_title_grace_sec"]
    rm = _run_bounds(pipe_m, _lost_row(end), frame, end)
    assert pipe_m.stop_reason == "patrol_bounds_map_mismatch"
    assert rm["action"] == "pause" and rm["reason"] == "patrol_bounds_map_mismatch"


def test_minimap_recovery_preserves_supply_timeout_guards_and_skips_occlusion_probe(monkeypatch):
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    clock = Mock(return_value=1.000)
    pipe, ex, keys, reader, _ = _make_pair(clock_fn=clock, start_xy=(60.0, 145.5))
    pipe.occlusion.remember(dict(left=300, right=1100, feet=606, x=600), (0, 0), 0.0)

    # recover_position must NOT schedule legacy occlusion_probe when minimap_recovery is active.
    lost = _lost_row(1.000)
    pipe.recover_position(frame, lost, 1.000)
    assert lost["reason"] == "position_recovery" and lost["action"] == "pause"

    # Supply preempts minimap_recovery and pauses the stuck timer.
    _run_bounds(pipe, _lost_row(1.000), frame, 1.000)
    sup = _lost_row(1.500, supply="potion_hp")
    _run_bounds(pipe, sup, frame, 1.500)
    assert sup["supply"] == "potion_hp" and sup["reason"] == "position_recovery"
    assert pipe.patrol_bounds.recovery._progress_at is None
    after_sup = _lost_row(1.700)
    _run_bounds(pipe, after_sup, frame, 1.700)
    assert after_sup["action"] == "right" and after_sup["reason"] == "minimap_recovery"

    # Non-combat/travel/head_only/uncertain camera/pending_since block movement.
    for kw in (
        dict(phase="ledge", travel=True),
        dict(travel=True),
        dict(head_only=True),
        dict(view="uncertain"),
        dict(facing="back"),
    ):
        row = _lost_row(1.750, **kw)
        _run_bounds(pipe, row, frame, 1.750)
        assert row["action"] == "pause"

    # PassagePlatform timeout (position_lost) still stops and caps valid_until.
    def fake_super_step(self, f, captured, clk):
        return _lost_row(captured)

    monkeypatch.setattr(trial_v14.PassagePlatform, "step", lambda self, f, c, clk=clock: (
        setattr(self, "lost_at", 1.0) if self.lost_at is None else None,
        self.stop("position_lost") if c - self.lost_at >= self.recovery.timeout_s else _lost_row(c, lost_s=c - self.lost_at),
    )[1])
    pipe.lost_at = 1.0
    near_end = pipe.step(frame, 3.950, clock=clock)
    assert near_end["reason"] == "minimap_recovery"
    assert near_end["valid_until"] == pytest.approx(1.0 + pipe.recovery.timeout_s)
    end_row = pipe.step(frame, 1.0 + pipe.recovery.timeout_s, clock=clock)
    assert pipe.stop_reason == "position_lost"
    assert end_row["reason"] == "position_lost"


def test_executor_cancels_active_minimap_recovery_and_enforces_safety():
    clock = Mock(return_value=1.000)
    pipe, ex, keys, reader, _ = _make_pair(clock_fn=clock, start_xy=(60.0, 145.5))
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    channel = Mock()

    # Hand off from held walk lease to minimap_recovery releases held key first.
    walk = _move_row(1, 0.900, 600)
    clock.return_value = 0.950
    ex.publish(walk, channel)
    assert ex.apply(walk, 0.900, 90.0) == "right"
    assert ex.held == "right"

    rec = _lost_row(1.000)
    _run_bounds(pipe, rec, frame, 1.000)
    clock.return_value = 1.010
    ex.publish(rec, channel)
    assert ex.held is None
    assert keys.key_up.call_args_list == [call("right")]

    def check_interrupts(_duration):
        assert _duration == pytest.approx(0.12)
        # Same-direction minimap_recovery frame does NOT cancel active pulse.
        same = _lost_row(1.040)
        _run_bounds(pipe, same, frame, 1.040)
        ex.publish(same, channel)
        assert not ex.cancel.is_set()
        # Recovering nameplate immediately cancels active recovery pulse.
        recovered = _move_row(9, 1.060, 610, side="right", reason="explore", facing="right")
        _run_bounds(pipe, recovered, frame, 1.060)
        ex.publish(recovered, channel)
        assert ex.cancel.is_set()
        return True

    ex.cancel.wait.side_effect = check_interrupts
    assert ex.apply(rec, 1.000, 90.0) == "right"

    # Pre-release frame is skipped cleanly (no stacked press).
    ex.cancel.wait.side_effect = None
    early = _lost_row(0.999)
    early.update(command("right", "minimap_recovery", "right"), travel=True, valid_until=1.200)
    ex.publish(early, channel)
    assert ex.apply(early, 0.999, 90.0) == "idle"

    # Low HP halts immediately and releases all keys.
    low = _lost_row(1.200)
    low.update(command("right", "minimap_recovery", "right"), travel=True, valid_until=1.400)
    clock.return_value = 1.210
    ex.publish(low, channel)
    assert ex.apply(low, 1.200, 10.0) == "health"
    keys.release_all.assert_called_once()


def test_unified_classify_minimap_sample_consistency():
    reader = _FakeReader(_sample(60.0, 145.5))
    ref = _sample(60.0, 145.5)
    bt = (24.0, 131.5, 145.5, 2.0)
    for x, y, mid, exp_status, exp_safe_r, exp_safe_l in (
        (60.0, 145.5, "excavation_3", "inside", True, True),
        (25.0, 145.5, "excavation_3", "near_left", True, False),
        (130.5, 145.5, "excavation_3", "near_right", False, True),
        (23.0, 145.5, "excavation_3", "outside_left", False, False),
        (60.0, 152.0, "excavation_3", "off_layer", False, False),
        (60.0, 145.5, "other", "map_mismatch", False, False),
    ):
        reader.set(_sample(x, y, map_id=mid))
        ev = classify_minimap_sample(reader, ref, None, bt, 1.5, 5.0)
        assert ev.status == exp_status
        assert ev.in_safe_zone("right") is exp_safe_r
        assert ev.in_safe_zone("left") is exp_safe_l


def test_refused_first_step_does_not_block_next_occlusion():
    """A short span before one gap cannot suppress future recoveries."""
    clock = Mock(return_value=1.22)
    pipe, ex, keys, reader, _ = _make_pair(clock_fn=clock, start_xy=(108, 145.5))
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    narrow = _move_row(1, 1.0, 600, left=599, right=601)
    _run_bounds(pipe, narrow, frame, 1.0)
    first = _run_bounds(pipe, _lost_row(1.05), frame, 1.05)
    assert first["action"] == "pause"
    assert first["patrol_bounds"]["minimap_recovery"]["reason"] == "no_safe_side"
    _run_bounds(pipe, _move_row(3, 1.1, 600), frame, 1.1)
    second = _run_bounds(pipe, _lost_row(1.2, view="shift"), frame, 1.2)
    ex.publish(second, Mock())
    assert ex.apply(second, 1.2, 90) == "right"
    keys.key_down.assert_called_once_with("right")
    keys.key_up.assert_called_once_with("right")
