"""Offline tests for frame-verified movement smoothing and ledge execution gating."""
from __future__ import annotations

import json
from queue import SimpleQueue
from unittest.mock import Mock, call

import cv2
import numpy as np
import pytest
import yaml

from src.decision.ledge_move import LedgeMover
from src.decision.loadout import resolve
from src.decision.v09 import ROOT, command
from src.decision.walk_smoothing import (
    LedgeFeedback,
    MoveLease,
    validate_walk_smoothing_runtime,
    walk_smoothing_settings,
)
from src.scene.motion import Nameplate
from tools import trial_v14

TIMING = dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003)
RECORD_36 = ROOT / "tests/fixtures/recordings_assassin/record_20261222_223639"


def _assassin_profile():
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    return resolve(base, "assassin", "assassin_main", attack_key="jump+a", execute=True)


def _make_pair(*, job_name="assassin", floor_strategy="same", clock_fn=None, guard=None, hp_min=25.0, buffs=False):
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    if job_name == "assassin":
        profile = resolve(base, "assassin", "assassin_main", attack_key="jump+a", execute=True)
    else:
        profile = dict(base)
        job = yaml.safe_load((ROOT / f"config/profiles/mscw_classic/jobs/{job_name}.yaml").read_text())
        char = yaml.safe_load((ROOT / "config/profiles/mscw_classic/characters/shiftgolf.yaml").read_text())
        profile["loadout"] = {"job": job, "character": char}
    if not buffs:
        profile["keybindings"].pop("timed_buffs", None)
    pipe_cls, ex_cls, _ = trial_v14.variant()
    pipe = pipe_cls(
        profile, (500, 610), Mock(waiting=False),
        executing=True, floor_strategy=floor_strategy,
    )
    pipe.discovery.active_poses = pipe.probe.poses
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 300.0)
    pipe.route.phase, pipe.route.home = "combat", 606
    keys = Mock()
    clock = clock_fn if clock_fn is not None else Mock(return_value=0.0)
    ex = ex_cls(
        keys, profile["keybindings"], TIMING, pipe.policy.cfg,
        guard if guard is not None else (lambda: None), 500.0, hp_min,
        clock=clock, cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"], supply_guard=Mock(), supply_pulse=0.001,
    )
    ex.cancel.wait = Mock()
    return pipe, ex, keys


def _move_row(
    frame, at, x, *, left=300, right=1100, feet=606, side="right",
    reason="explore", facing="right", view="stable", valid_until=None, **extra,
):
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


def test_walk_smoothing_config_validation_and_job_isolation():
    job = yaml.safe_load((ROOT / "config/profiles/mscw_classic/jobs/assassin.yaml").read_text())
    cfg = walk_smoothing_settings(job)
    assert cfg is not None and cfg["enabled"] is True

    magician = yaml.safe_load((ROOT / "config/profiles/mscw_classic/jobs/magician.yaml").read_text())
    assert walk_smoothing_settings(magician) is None
    assert walk_smoothing_settings({"walk_smoothing": {"enabled": False}}) is None

    with pytest.raises(ValueError):
        walk_smoothing_settings({"walk_smoothing": "bad"})
    with pytest.raises(ValueError):
        walk_smoothing_settings({"walk_smoothing": dict(cfg, max_extend_sec=0.0)})
    with pytest.raises(ValueError):
        walk_smoothing_settings({"walk_smoothing": dict(cfg, brake_pad_px=-1)})
    with pytest.raises(ValueError):
        validate_walk_smoothing_runtime(dict(cfg, max_extend_sec=0.24), 0.24, job["ledge_move"])
    with pytest.raises(ValueError):
        validate_walk_smoothing_runtime(dict(cfg, min_hop_margin_sec=0.15), 0.24, job["ledge_move"])
    with pytest.raises(ValueError):
        validate_walk_smoothing_runtime(dict(cfg, min_approach_margin_sec=0.09), 0.24, job["ledge_move"])

    pipe_ass, ex_ass, _ = _make_pair(job_name="assassin", floor_strategy="same")
    assert pipe_ass.cfg["walk_smoothing"]["search_buffer"] == pytest.approx(pipe_ass.search.buffer)
    assert ex_ass.walk_smoothing is not None
    pipe_mag, ex_mag, _ = _make_pair(job_name="magician", floor_strategy="same")
    assert pipe_mag.cfg.get("walk_smoothing") is None
    assert ex_mag.walk_smoothing is None

    # Direct construction without variant() keeps legacy behavior cleanly.
    pipe_legacy = trial_v14.PriorityPlatform(
        _assassin_profile(), (500, 610), Mock(waiting=False),
        executing=True, strikes=SimpleQueue(), floor_strategy="same",
    )
    assert pipe_legacy.move_lease is None and pipe_legacy.ledge_events is None


@pytest.mark.skipif(
    not (RECORD_36 / "trial.json").is_file()
    or not all((RECORD_36 / f"{n}.jpg").is_file() for n in (2584, 2586, 2590, 2598, 2665, 2668)),
    reason="record_20261222_223639 unavailable",
)
def test_real_frames_renew_safely_without_mutation_and_stop_near_edge():
    data = json.loads((RECORD_36 / "trial.json").read_text())
    t0 = data["start"]
    by_f = {r["frame"]: r for r in data["rows"]}
    clock = Mock(return_value=0.0)
    pipe, ex, keys = _make_pair(clock_fn=clock)
    channel = Mock()

    # Seed immutable nameplate template from frame 2584.
    f0 = cv2.imread(str(RECORD_36 / "2584.jpg"))
    gray0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    plate = Nameplate(gray0, by_f[2584]["position"], pipe.motion,
                      pipe.camera_profile["vision"]["player_tracker"]["glyph_min_gray"])
    orig_center = plate.center
    pipe.scene.plate = plate

    def make_recorded_row(fno):
        r = by_f[fno]
        return _move_row(
            fno, r["time"] - t0, r["platform"]["x"],
            left=r["platform"]["left"], right=r["platform"]["right"],
            feet=r["platform"]["feet"], side=r["action"], reason=r["reason"],
            facing=r["facing"], view=r["camera"]["view"],
            position=tuple(r["position"]),
        )

    # Frame 2584 starts holding right at +200ms (only 40ms remaining before grace).
    r2584 = make_recorded_row(2584)
    clock.return_value = r2584["time"] + 0.200
    ex.publish(r2584, channel)
    assert ex.apply(r2584, r2584["time"], 90.0) == "right"
    assert ex.until == pytest.approx(r2584["time"] + 0.240)

    # Consecutive frames 2586..2598 renew smoothly via read-only tracking before expiry.
    prev_until = ex.until
    for fno in (2586, 2588, 2590, 2592, 2594, 2596, 2598):
        rec = by_f[fno]
        img = cv2.imread(str(RECORD_36 / f"{fno}.jpg"))
        cap = rec["time"] - t0
        # Enter detect() before previous lease expired.
        clock.return_value = prev_until - 0.015
        res = pipe.move_lease.verify_and_renew(pipe, img, cap, clock=clock)
        assert res == "renewed", f"frame {fno} expected renewed, got {res}"
        assert plate.center == orig_center  # Strictly read-only.
        assert ex.until <= cap + 0.240 + 1e-9
        assert ex.until > prev_until
        assert ex.check() is True and ex.held == "right"
        prev_until = ex.until

        # Full decision for same frame keeps holding smoothly (no key-up or re-press).
        row = make_recorded_row(fno)
        clock.return_value = min(cap + 0.220, ex.until - 0.005)
        ex.publish(row, channel)
        assert ex.apply(row, cap, 90.0) == "hold_right"

    assert keys.key_down.call_args_list == [call("right")]
    assert keys.key_up.call_count == 0
    ev = pipe.explore_events.get_nowait()
    assert ev[0] == "start" and ev[2] == "right"
    assert pipe.explore_events.empty()

    # Frame 2665 -> 2668 (right before edge_guard): conservative room drops below renew_room -> NO renewal.
    ex.release_move("reset")
    f2665 = cv2.imread(str(RECORD_36 / "2665.jpg"))
    pipe.scene.plate = Nameplate(cv2.cvtColor(f2665, cv2.COLOR_BGR2GRAY), by_f[2665]["position"],
                                 pipe.motion, pipe.camera_profile["vision"]["player_tracker"]["glyph_min_gray"])
    r2665 = make_recorded_row(2665)
    clock.return_value = r2665["time"] + 0.190
    ex.publish(r2665, channel)
    assert ex.apply(r2665, r2665["time"], 90.0) == "left"
    old_until = ex.until
    img2668 = cv2.imread(str(RECORD_36 / "2668.jpg"))
    cap2668 = by_f[2668]["time"] - t0
    clock.return_value = r2665["time"] + 0.220
    res = pipe.move_lease.verify_and_renew(pipe, img2668, cap2668, clock=clock)
    assert res == "track_margin"
    assert ex.until == pytest.approx(old_until)


def test_simulated_131_150s_timing_smooth_and_immediate_interrupts(monkeypatch):
    clock = Mock(return_value=0.0)
    pipe, ex, keys = _make_pair(clock_fn=clock)
    channel = Mock()

    # Patch read-only helpers to deterministic positions.
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly",
                        lambda f, p, a, m: ((a[0] + 8, a[1]), 0.99))
    pipe.pose.read = Mock(return_value="right")
    pipe.scene.support.span = Mock(return_value=(300, 1100))
    pipe.scene.plate = Mock(head_only=False)
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)

    # Frame 1: cap=10.000, decided at 10.190 (exp=10.240), pressed at 10.210 (only 30ms left).
    r1 = _move_row(1, 10.000, 600)
    clock.return_value = 10.190
    ex.publish(r1, channel)
    clock.return_value = 10.210
    assert ex.apply(r1, 10.000, 90.0) == "right"
    assert ex.until == pytest.approx(10.240)

    # Frame 2: cap=10.110, enters detect() at 10.220 (20ms before r1 expires!) -> renews to 10.350.
    clock.return_value = 10.220
    assert pipe.move_lease.verify_and_renew(pipe, frame, 10.110, clock=clock) == "renewed"
    assert ex.until == pytest.approx(10.350)
    assert ex.check() is True and ex.held == "right"

    # Frame 2's full decision finishes late at 10.355 (past 10.350? Wait: cap=10.110+0.240=10.350).
    # Simulate frame 3 renewing at 10.330 -> until=10.460, THEN frame 2 hits tap() at 10.355 (> r2.at + grace).
    r2 = _move_row(2, 10.110, 608)
    clock.return_value = 10.310
    ex.publish(r2, channel)
    clock.return_value = 10.330
    assert pipe.move_lease.verify_and_renew(pipe, frame, 10.220, clock=clock) == "renewed"
    assert ex.until == pytest.approx(10.460)
    clock.return_value = 10.355
    assert ex.apply(r2, 10.110, 90.0) == "hold_right"
    assert ex.held == "right" and ex.expired == 0

    # Frame 3 decides local_attack -> releases immediately!
    r3_atk = dict(frame=3, time=10.220, phase="combat", position=(616, 616), facing="right",
                  platform=dict(left=300, right=1100, x=616, feet=606),
                  camera=dict(view="stable"), travel=False, supply=None,
                  **command("attack", "local_attack", "right"))
    clock.return_value = 10.400
    ex.publish(r3_atk, channel)
    assert ex.held is None
    assert keys.key_up.call_count == 1

    # Without any renewal, a stale initial press (> grace) is STILL discarded (global protection intact).
    r4_stale = _move_row(4, 11.000, 600)
    clock.return_value = 11.260
    ex.publish(r4_stale, channel)
    assert ex.apply(r4_stale, 11.000, 90.0) == "discarded"
    assert ex.expired == 1


def test_pre_press_renewal_and_veto_blocks_older_frame(monkeypatch):
    clock = Mock(return_value=0.0)
    pipe, ex, keys = _make_pair(clock_fn=clock)
    channel = Mock()
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly",
                        lambda f, p, a, m: ((a[0] + 6, a[1]), 0.99))
    pipe.pose.read = Mock(return_value="right")
    pipe.scene.support.span = Mock(return_value=(300, 1100))
    pipe.scene.plate = Mock(head_only=False)
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)

    # Frame 2 verifies BEFORE frame 1 calls tap() -> frame 1 starts directly with extended until.
    r1 = _move_row(1, 1.000, 600)
    clock.return_value = 1.190
    ex.publish(r1, channel)
    clock.return_value = 1.205
    assert pipe.move_lease.verify_and_renew(pipe, frame, 1.100, clock=clock) == "renewed"
    clock.return_value = 1.215
    assert ex.apply(r1, 1.000, 90.0) == "right"
    assert ex.until == pytest.approx(1.340)

    # Newer frame 3 hits veto ("track_edge") -> releases and blocks older frame 2 from re-pressing.
    pipe.scene.support.span = Mock(return_value=(300, 650))  # only 44px room <= 64px margin
    r2 = _move_row(2, 1.100, 606)
    clock.return_value = 1.290
    ex.publish(r2, channel)
    clock.return_value = 1.300
    assert pipe.move_lease.verify_and_renew(pipe, frame, 1.200, clock=clock) == "track_edge"
    assert ex.held is None
    assert ex.apply(r2, 1.100, 90.0) == "track_vetoed"

    # Frame 3's own decision is NOT blocked by its own veto.
    pipe.scene.support.span = Mock(return_value=(300, 1100))
    r3 = _move_row(3, 1.200, 600)
    clock.return_value = 1.350
    ex.publish(r3, channel)
    assert ex.apply(r3, 1.200, 90.0) == "right"


@pytest.mark.parametrize("case,expected", [
    ("lost_plate", "lost_plate"),
    ("jump_dx", "jump_dx"),
    ("jump_dy", "jump_dy"),
    ("facing_back", "facing_back"),
    ("facing_reversal", "facing_reversal"),
    ("lost_support", "lost_support"),
    ("track_edge", "track_edge"),
    ("track_margin", "track_margin"),
    ("stale_frame", "stale_frame"),
    ("gap", "gap"),
    ("head_only", "safety_state"),
    ("pending_since", "safety_state"),
    ("warning", "safety_state"),
    ("turnaround_ok", "renewed"),
    ("approach_ok", "renewed"),
    ("rock_span_margin", "track_margin"),
])
def test_safety_vetoes_and_room_thresholds(monkeypatch, case, expected):
    clock = Mock(return_value=0.0)
    pipe, ex, keys = _make_pair(clock_fn=clock)
    channel = Mock()
    pipe.scene.plate = Mock(head_only=(case == "head_only"))
    pipe.scene.support.span = Mock(return_value=(300, 1100))
    pipe.pose.read = Mock(return_value="right")
    match_pos = (608, 616)
    reason = "explore"
    auth_facing = "right"
    rock_span = None
    cap_next = 1.100
    now_next = 1.200
    x = 600
    right = 1100

    if case == "lost_plate":
        match_pos = None
    elif case == "jump_dx":
        match_pos = (700, 616)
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
    elif case == "track_margin":
        right = 820  # room=220 -> cons_room=220-8-16=196 <= 209 (189+20)
    elif case == "stale_frame":
        now_next = 1.360
    elif case == "gap":
        cap_next = 1.700
        now_next = 1.750
    elif case == "pending_since":
        pipe.scene.pending_since = 1.1
    elif case == "warning":
        pipe.warning.waiting = True
    elif case == "turnaround_ok":
        auth_facing = "left"
        pipe.pose.read = Mock(return_value="left")
    elif case == "approach_ok":
        reason = "approach"
        right = 800  # room=200 -> cons_room=176 > 160 (64+96), would fail explore's 209!
    elif case == "rock_span_margin":
        rock_span = (300, 820)  # intersects wide span down to 820 -> cons_room=196 <= 209

    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly",
                        lambda f, p, a, m: (match_pos, 0.99 if match_pos else 0.0))
    row = _move_row(1, 1.000, x, right=right, reason=reason, facing=auth_facing,
                    **({"rock_span": rock_span} if rock_span else {}))
    clock.return_value = 1.180
    ex.publish(row, channel)
    assert ex.apply(row, 1.000, 90.0) == "right"
    old_until = ex.until
    clock.return_value = now_next
    res = pipe.move_lease.verify_and_renew(pipe, np.zeros((796, 1366, 3), dtype=np.uint8), cap_next, clock=clock)
    assert res == expected
    if expected == "renewed":
        assert ex.until == pytest.approx(cap_next + 0.240)
    elif expected == "track_margin":
        assert ex.until == pytest.approx(old_until)
        assert ex.held == "right"
    else:
        assert ex.held is None


def test_max_extend_and_deadline_cap_and_guard_halt(monkeypatch):
    clock = Mock(return_value=0.0)
    pipe, ex, keys = _make_pair(clock_fn=clock)
    pipe.route.deadline = 1.320
    channel = Mock()
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly",
                        lambda f, p, a, m: ((a[0] + 4, a[1]), 0.99))
    pipe.pose.read = Mock(return_value="right")
    pipe.scene.support.span = Mock(return_value=(300, 1100))
    pipe.scene.plate = Mock(head_only=False)
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)

    r1 = _move_row(1, 1.000, 600)
    clock.return_value = 1.180
    ex.publish(r1, channel)
    assert ex.apply(r1, 1.000, 90.0) == "right"
    # cap=1.200 -> cap+0.240=1.440, capped by max_until=1.390 and route.deadline=1.320.
    clock.return_value = 1.220
    assert pipe.move_lease.verify_and_renew(pipe, frame, 1.200, clock=clock) == "renewed"
    assert ex.until == pytest.approx(1.320)

    # Focus loss during renew halts and releases immediately.
    ex.guard = lambda: "focus"
    assert not ex.renew_move_lease(Mock(side="right", valid_until=1.380))
    assert ex.reason == "focus"
    keys.release_all.assert_called_once()


def test_ledge_99s_discarded_and_17s_short_margin_and_cast_lock_never_await():
    clock = Mock(return_value=0.0)
    pipe, ex, keys = _make_pair(clock_fn=clock)
    pipe.route.ledge_feedback = LedgeFeedback(pipe.ledge_events)
    channel = Mock()

    def make_hop(token_idx, at):
        pipe.route.phase = "ledge"
        pipe.route.ledge.stage = "wait"
        pipe.route.ledge.attempts += 1
        pipe.route.ledge.hop_sent_at = at
        pipe.route.ledge.hop_until = at + pipe.route.ledge.cfg["hop_timeout_sec"]
        pipe.route.ledge.kind = "up"
        pipe.route.ledge.side = "right"
        pipe.route.ledge.origin_feet = 606
        pipe.route.ledge.dest_feet = 547
        pipe.route.ledge.landing_world = (870, 1279)
        hop = _move_row(
            token_idx, at, 714, left=606, right=751, side="right",
            reason="ledge_hop_up", travel=True, phase="ledge",
            valid_until=at + 0.240, ledge_kind="up", ledge_dest=547,
        )
        pipe.route.ledge_feedback.register_hop(hop, at, pipe.route.deadline, pipe.policy.cfg.grace)
        return hop

    # Case 1 (99.38s): discarded before execution -> rollback to combat, no await_ledge, no abort/blocked.
    hop1 = make_hop(1807, 99.385)
    clock.return_value = 99.630  # > grace (99.625)
    ex.publish(hop1, channel)
    assert ex.apply(hop1, 99.385, 90.0) == "discarded"
    assert not keys.key_down.called
    probe_row = _move_row(1809, 99.650, 714, side="right", reason="narrow_support")
    assert not pipe.route.ledge_feedback.drain(pipe.route, probe_row, 99.650)
    assert pipe.route.phase == "combat"
    assert pipe.route.ledge.attempts == 0 and pipe.route.ledge.aborts == 0
    assert pipe.route.ledge.blocked == {}
    assert probe_row["ledge_unexecuted"] == "discarded"

    # Case 2 (17.57s margin): 26.9ms remaining < min_hop_margin_sec (100ms) -> refuse, no expired increment, rollback.
    ex.expired = 0
    hop2 = make_hop(319, 17.574)
    clock.return_value = 17.787  # rem = 27ms
    ex.publish(hop2, channel)
    assert ex.apply(hop2, 17.574, 90.0) == "ledge_margin"
    assert ex.expired == 0 and not keys.key_down.called
    r_after = _move_row(321, 17.800, 711, side="right", reason="narrow_support")
    assert not pipe.route.ledge_feedback.drain(pipe.route, r_after, 17.800)
    assert pipe.route.phase == "combat" and r_after["ledge_unexecuted"] == "insufficient_margin"

    # Case 3 (17.57s cast recovery): fresh margin but only 308ms after last_cast -> refuse and rollback.
    ex.last_cast = 17.479
    hop3 = make_hop(320, 17.700)
    clock.return_value = 17.787  # rem = 153ms >= 100ms, but cast gap = 308ms < 650ms
    ex.publish(hop3, channel)
    assert ex.apply(hop3, 17.700, 90.0) == "ledge_cast_wait"
    assert not keys.key_down.called
    r_after3 = _move_row(322, 17.800, 711, side="right", reason="narrow_support")
    assert not pipe.route.ledge_feedback.drain(pipe.route, r_after3, 17.800)
    assert pipe.route.phase == "combat" and r_after3["ledge_unexecuted"] == "cast_recovery"

    # Case 4 (ledge_approach f=705): 4.7ms remaining < min_approach_margin_sec (50ms) -> refuse stub pulse.
    app = _move_row(705, 38.733, 711, side="right", reason="ledge_approach",
                    travel=True, valid_until=38.733 + 0.240)
    clock.return_value = 38.968
    ex.publish(app, channel)
    assert ex.apply(app, 38.733, 90.0) == "ledge_margin"
    assert not keys.key_down.called


def test_ledge_in_flight_shield_happy_path_interrupt_and_timeout():
    clock = Mock(return_value=10.050)
    pipe, ex, keys = _make_pair(clock_fn=clock)
    pipe.route.ledge_feedback = LedgeFeedback(pipe.ledge_events)
    channel = Mock()

    pipe.route.phase = "ledge"
    pipe.route.ledge.stage = "wait"
    pipe.route.ledge.attempts = 1
    pipe.route.ledge.hop_sent_at = 10.000
    pipe.route.ledge.hop_until = 11.600
    pipe.route.ledge.kind = "up"
    pipe.route.ledge.side = "right"
    pipe.route.ledge.origin_feet = 606
    pipe.route.ledge.dest_feet = 547
    pipe.route.ledge.landing_world = (870, 1279)
    hop = _move_row(1, 10.000, 714, side="right", reason="ledge_hop_up",
                    travel=True, phase="ledge", valid_until=10.240,
                    ledge_kind="up", ledge_dest=547)
    pipe.route.ledge_feedback.register_hop(hop, 10.000, pipe.route.deadline, 0.240)
    ex.publish(hop, channel)

    # Next frame before executor runs emits await_ledge_confirm; publish() shields hop from overwrite.
    wait_row = dict(frame=2, time=10.040, phase="combat")
    assert pipe.route.ledge_feedback.drain(pipe.route, wait_row, 10.040) is True
    assert wait_row["reason"] == "await_ledge_confirm"
    ex.publish(wait_row, channel)
    assert ex.latest is hop

    # Supply always preempts immediately.
    urgent = dict(wait_row, supply="potion_hp")
    ex.publish(urgent, channel)
    assert ex.latest is urgent
    # Restore hop as latest and execute with fresh margin.
    ex.publish(hop, channel)
    clock.return_value = 10.080

    def fake_wait(dur):
        clock.return_value += dur

    ex.cancel.wait = fake_wait
    assert ex.apply(hop, 10.000, 90.0) == "right"
    assert keys.mock_calls == [
        call.key_down("right"), call.key_down("alt"), call.key_up("alt"), call.key_up("right"),
    ]
    assert hop["ledge_hold_ms"] == pytest.approx(160.0, abs=0.5)

    # Draining feedback confirms execution and updates hop_sent_at to real press_time (10.080).
    next_row = _move_row(3, 10.250, 760, feet=547)
    assert pipe.route.ledge_feedback.drain(pipe.route, next_row, 10.250) is False
    assert pipe.route.ledge_feedback.pending.confirmed is True
    assert pipe.route.ledge.hop_sent_at == pytest.approx(10.080)
    assert pipe.route.ledge.hop_until == pytest.approx(10.080 + pipe.route.ledge.cfg["hop_timeout_sec"])

    # Mid-hop cancellation (e.g. supply) emits aborted and rolls back cleanly.
    ex.keys.reset_mock()
    pipe.route.phase = "ledge"
    pipe.route.ledge.stage = "wait"
    pipe.route.ledge.attempts = 2
    hop2 = _move_row(4, 20.000, 714, side="right", reason="ledge_hop_up",
                     travel=True, phase="ledge", valid_until=20.240,
                     ledge_kind="up", ledge_dest=547)
    pipe.route.ledge_feedback.register_hop(hop2, 20.000, pipe.route.deadline, 0.240)
    clock.return_value = 20.050
    ex.publish(hop2, channel)

    def cancel_early(dur):
        ex.cancel.set()
        clock.return_value += 0.020

    ex.cancel.wait = cancel_early
    ex.apply(hop2, 20.000, 90.0)
    r_cancel = _move_row(5, 20.080, 714)
    assert pipe.route.ledge_feedback.drain(pipe.route, r_cancel, 20.080) is False
    assert pipe.route.phase == "combat" and r_cancel["ledge_unexecuted"] == "ledge_interrupted"

    # Feedback timeout rolls back safely if executor never replies.
    pipe.route.phase = "ledge"
    pipe.route.ledge.stage = "wait"
    pipe.route.ledge.attempts = 2
    hop3 = _move_row(6, 30.000, 714, side="right", reason="ledge_hop_up",
                     travel=True, phase="ledge", valid_until=30.240,
                     ledge_kind="up", ledge_dest=547)
    pipe.route.ledge_feedback.register_hop(hop3, 30.000, pipe.route.deadline, 0.240)
    r_to = _move_row(7, 30.500, 714)
    assert pipe.route.ledge_feedback.drain(pipe.route, r_to, 30.500) is False
    assert pipe.route.phase == "combat" and r_to["ledge_unexecuted"] == "feedback_timeout"

    # Once a token is handled, publish() no longer shields it.
    hop4 = _move_row(8, 40.000, 714, side="right", reason="ledge_hop_up",
                     travel=True, phase="ledge", valid_until=40.240,
                     ledge_kind="up", ledge_dest=547, ledge_token=99)
    clock.return_value = 40.050
    ex.publish(hop4, channel)
    ex._emit_ledge_feedback(99, "aborted", "insufficient_margin", 40.050)
    confirm4 = dict(frame=9, time=40.060, phase="ledge", action="pause",
                    reason="await_ledge_confirm", ledge_token=99)
    ex.publish(confirm4, channel)
    assert ex.latest is confirm4


def test_end_to_end_step_wiring_recovering_plate_and_urgent_preemption(monkeypatch):
    from types import SimpleNamespace

    clock = Mock(return_value=1.000)
    pipe, ex, keys = _make_pair(clock_fn=clock, buffs=True)
    channel = Mock()
    pipe.local_battle = None

    # Buffs preempt a held/renewed walk immediately.
    ex.timers._next_due["haste"] = 999.0
    ex.timers._next_due["booster"] = 999.0
    r1 = _move_row(1, 1.000, 600)
    clock.return_value = 1.180
    ex.publish(r1, channel)
    assert ex.apply(r1, 1.000, 90.0) == "right"

    # RecoveringPlate wrapping a Nameplate unwraps cleanly during verify_and_renew.
    fake_base = SimpleNamespace(template=np.ones((13, 44), dtype=np.uint8), size=(44, 13), glyph_min=220)
    pipe.scene.plate = SimpleNamespace(plate=fake_base, head_only=False)
    pipe.scene.support.span = Mock(return_value=(300, 1100))
    pipe.pose.read = Mock(return_value="right")
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly",
                        lambda f, p, a, m: ((a[0] + 6, a[1]), 0.99) if p.plate is fake_base else (None, 0.0))

    # Run PriorityPlatform.step() so _detect_at and _step_clock flow into detect() -> track_renew.
    def fake_super_step(self, f, captured, clk):
        self.detect(f)
        return _move_row(2, captured, 606)

    monkeypatch.setattr(trial_v14.PassagePlatform, "step", fake_super_step)
    clock.return_value = 1.200
    row2 = pipe.step(np.zeros((796, 1366, 3), dtype=np.uint8), 1.100, clock=clock)
    assert row2["track_renew"]["status"] == "renewed"
    assert ex.until == pytest.approx(1.340)

    # Due buff immediately releases the renewed walk key.
    ex.timers._next_due["haste"] = 0.0
    clock.return_value = 1.250
    ex.publish(row2, channel)
    assert ex.apply(row2, 1.100, 90.0) == "buff_haste"
    assert ex.held is None

    # Low HP and late_scan release immediately and never renew.
    ex.timers._next_due["haste"] = 999.0
    r3 = _move_row(3, 2.100, 600)
    clock.return_value = 2.250
    ex.publish(r3, channel)
    assert ex.apply(r3, 2.100, 90.0) == "right"
    assert ex.apply(r3, 2.100, 20.0) == "health"
    assert ex.held is None
    assert pipe.move_lease._auth is None

    # Late scan publish clears auth and releases held move.
    ex.reason = None
    ex.stopped.clear()
    ex.guard = lambda: None
    r4 = _move_row(4, 3.000, 600)
    clock.return_value = 3.100
    ex.publish(r4, channel)
    assert ex.apply(r4, 3.000, 90.0) == "right"
    late = _move_row(5, 3.050, 606, side=None, reason="late_scan")
    late["action"] = "pause"
    ex.publish(late, channel)
    assert ex.held is None
    assert pipe.move_lease._auth is None

    # PriorityTrip.step rolls back unexecuted hop via ledge_feedback and clears pending on stop_reason.
    pipe.route.ledge_feedback = LedgeFeedback(pipe.ledge_events)
    pipe.route.phase = "ledge"
    pipe.route.ledge.stage = "wait"
    pipe.route.ledge.attempts = 1
    hop = _move_row(6, 4.000, 714, side="right", reason="ledge_hop_up",
                    travel=True, phase="ledge", valid_until=4.240,
                    ledge_kind="up", ledge_dest=547)
    pipe.route.ledge_feedback.register_hop(hop, 4.000, pipe.route.deadline, 0.240)
    confirm = _move_row(7, 4.050, 714)
    pipe.route.step(pipe, confirm, None, 4.050)
    assert confirm["reason"] == "await_ledge_confirm"
    pipe.ledge_events.put(("aborted", hop["ledge_token"], "discarded", 4.100))
    after = _move_row(8, 4.120, 714, reason="narrow_support")
    after["action"] = "pause"
    pipe.route.step(pipe, after, None, 4.120)
    assert pipe.route.phase == "combat"
    assert after["ledge_unexecuted"] == "discarded"
    assert pipe.route.ledge.attempts == 0


def test_patrol_limit_cancels_lease_and_rejects_late_direction():
    clock = Mock(return_value=10.05)
    pipe, ex, keys = _make_pair(clock_fn=clock)
    ch = Mock()
    r = _move_row(1, 10., 620, patrol_bounds=dict(allowed=["right", "left"]))
    ex.publish(r, ch)
    assert ex.apply(r, 10., 90.) == "right"
    assert ex.held == "right"
    pipe.patrol_lease_allowed = lambda frame, side: False
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    assert pipe.move_lease.verify_and_renew(pipe, frame, 10.04, clock=clock) == "patrol_limit"
    assert ex.held is None
    r2 = _move_row(2, 10.05, 635, patrol_bounds=dict(allowed=["left"]))
    keys.reset_mock()
    ex.publish(r2, ch)
    ex.processing = r2
    assert ex.tap("right", .1, 10.05) == "patrol_limit"
    keys.key_down.assert_not_called()
