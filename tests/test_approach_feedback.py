"""Offline regressions for ledge_approach unique-token feedback, timing logs, and safety."""
import json
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
import pytest
import yaml

from src.decision.ledge_move import LedgeCandidate, LedgeMover, ledge_settings
from src.decision.loadout import resolve
from src.decision.v09 import ROOT, command
from src.decision.walk_smoothing import LedgeFeedback
from tools import trial_v14

SKY = (35, 30, 28)
BODY = (65, 110, 150)
LIP = (145, 200, 240)
WALL_CRACK = (38, 66, 95)
RECORD_232229 = ROOT / "tests/fixtures/recordings_assassin/record_20261222_232229"


def _load_assassin_cfg():
    job = yaml.safe_load((ROOT / "config/profiles/mscw_classic/jobs/assassin.yaml").read_text())
    return ledge_settings(job)


def _load_real_masks_and_rock():
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    v09 = yaml.safe_load((ROOT / "config/profiles/mscw_classic/v09.yaml").read_text())
    masks = (*base["vision"]["detection"]["motion"]["ignore_rects"], *v09["ramp_support"]["occlusions"])
    return masks, v09["rock_path"]


def _canvas():
    return np.full((796, 1366, 3), SKY, dtype=np.uint8)


def _draw_floor_block(img, x0, x1, y_top, y_bot=740):
    x0, x1 = max(0, x0), min(img.shape[1], x1)
    y_top, y_bot = max(0, y_top), min(img.shape[0], y_bot)
    img[y_top:y_bot, x0:x1] = BODY
    for x in range(x0, x1, 14):
        img[y_top + 4:y_bot, x:min(x1, x + 2)] = WALL_CRACK
    img[y_top:min(y_bot, y_top + 4), x0:x1] = LIP


def _make_pair(clock_fn=None, with_feedback=True):
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    profile = resolve(base, "assassin", "assassin_main", attack_key="jump+a", execute=True)
    pipe_cls, ex_cls, _ = trial_v14.variant()
    clock = clock_fn or Mock(return_value=0.0)
    pipe = pipe_cls(profile, (500, 610), Mock(waiting=False), executing=False, floor_strategy="same")
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 300.0)
    pipe.route.phase = "combat"
    pipe.route.until = 300.0
    pipe.route.home = 600
    pipe.route.deadline = 300.0
    if with_feedback:
        pipe.route.ledge_feedback = LedgeFeedback(pipe.ledge_events)
    keys = Mock()
    ex = ex_cls(
        keys, profile["keybindings"],
        dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003),
        pipe.policy.cfg, lambda: None, 500.0, 25.0,
        clock=clock, cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"], supply_guard=Mock(), supply_pulse=0.001,
    )
    ex.cancel.wait = Mock()
    return pipe, ex, keys


def _base_row(x=630, left=400, right=760, feet=602, facing="right", action="pause", reason="edge_guard", **extra):
    row = dict(
        frame=extra.pop("frame", 1),
        time=extra.pop("time", 0.0),
        phase="combat",
        position=(x, feet + 10),
        facing=facing,
        platform=dict(left=left, right=right, x=x, feet=feet),
        camera=dict(view="stable"),
        **command(action, reason, facing if action in ("left", "right") else None),
    )
    row.update(extra)
    return row


def _confirm_approach(pipe, mover, img, t0=1.00, t1=1.05, x=630, facing="right", **extra):
    r1 = _base_row(x=x, facing=facing, time=t0, frame=1, **extra)
    assert not mover.step_idle(pipe, pipe.route, r1, img, t0, (), None)
    r2 = _base_row(x=x, facing=facing, time=t1, frame=2, **extra)
    assert mover.step_idle(pipe, pipe.route, r2, img, t1, (), None)
    assert r2["reason"] == "ledge_approach"
    pipe.route.ledge_feedback.register(r2, t1, pipe.route.deadline, pipe.policy.cfg.grace)
    return r2


def test_unique_monotonic_tokens_across_approach_hop_and_reset():
    pipe, ex, keys = _make_pair()
    fb = pipe.route.ledge_feedback
    img = _canvas()
    _draw_floor_block(img, 200, 760, 600)
    _draw_floor_block(img, 760, 1120, 540)
    mover = pipe.route.ledge

    r_app1 = _confirm_approach(pipe, mover, img, t0=1.00, t1=1.05, x=630)
    assert r_app1["ledge_token"] == 1
    r_app2 = _base_row(x=635, time=1.10, frame=3)
    assert mover.step_idle(pipe, pipe.route, r_app2, img, 1.10, (), None)
    fb.register(r_app2, 1.10, pipe.route.deadline, pipe.policy.cfg.grace)
    assert r_app2["ledge_token"] == 2

    # Hop gets next unique token and clears pending approaches.
    r_hop = _base_row(x=700, time=1.15, frame=4)
    assert mover.step_idle(pipe, pipe.route, r_hop, img, 1.15, (), None)
    assert r_hop["reason"] == "ledge_hop_up"
    fb.register(r_hop, 1.15, pipe.route.deadline, pipe.policy.cfg.grace)
    assert r_hop["ledge_token"] == 3
    assert fb.pending_approaches == {}

    # Reset never resets _seq so stale pre-reset tokens cannot collide.
    fb.reset()
    mover.reset()
    pipe.route.phase = "combat"
    r_app3 = _confirm_approach(pipe, mover, img, t0=2.00, t1=2.05, x=630)
    assert r_app3["ledge_token"] == 4


def test_approach_timing_logs_actual_hold_and_clears_stale_last_press():
    clock = Mock(return_value=1.000)
    pipe, ex, keys = _make_pair(clock_fn=clock)
    fb = pipe.route.ledge_feedback
    channel = Mock()

    # Successful approach pulse logs check_at, rem_ms, need_ms, press_at, release_at, hold_ms.
    app1 = _base_row(
        x=630, action="right", reason="ledge_approach", side="right",
        travel=True, time=1.000, valid_until=1.240,
        ledge_kind="up", ledge_dest=542, ledge_sig=["up", "right", 760, -60],
        ledge_distance=130, ledge_need_turn=False,
    )
    fb.register(app1, 1.000, pipe.route.deadline, 0.240)
    clock.return_value = 1.120  # rem = 120ms >= 50ms
    ex.publish(app1, channel)

    def hold_wait(dur):
        clock.return_value += dur

    ex.cancel.wait = hold_wait
    assert ex.apply(app1, 1.000, 90.0) == "right"
    assert app1["ledge_check_at"] == pytest.approx(1.120)
    assert app1["ledge_rem_ms"] == pytest.approx(120.0)
    assert app1["ledge_need_ms"] == pytest.approx(50.0)
    assert app1["ledge_press_at"] == pytest.approx(1.120)
    assert app1["ledge_release_at"] == pytest.approx(1.200)
    assert app1["ledge_hold_ms"] == pytest.approx(80.0)
    assert "ledge_reject_reason" not in app1

    # Next rejected approach clears ex.last_press and reports reject timing + reason.
    app2 = dict(app1, frame=2, time=1.300, valid_until=1.540)
    fb.register(app2, 1.300, pipe.route.deadline, 0.240)
    clock.return_value = 1.505  # rem = 35ms < 50ms
    ex.publish(app2, channel)
    ex.expired = 0
    assert ex.apply(app2, 1.300, 90.0) == "ledge_margin"
    assert ex.last_press is None
    assert ex.expired == 0
    assert app2["ledge_check_at"] == pytest.approx(1.505)
    assert app2["ledge_rem_ms"] == pytest.approx(35.0)
    assert app2["ledge_need_ms"] == pytest.approx(50.0)
    assert app2["ledge_reject_reason"] == "insufficient_margin"

    # Drain captures both receipts cleanly with exact timings.
    pipe.route.ledge.approach_sig = ("up", "right", 760, -60)
    pipe.route.ledge.approach_started_at = 1.000
    probe = _base_row(x=630, time=1.520)
    assert fb.drain(pipe.route, probe, 1.520) is False
    recs = probe["ledge_approach_feedback"]
    assert len(recs) == 2
    assert recs[0]["token"] == app1["ledge_token"] and recs[0]["status"] == "sent"
    assert recs[0]["hold_ms"] == pytest.approx(80.0) and recs[0]["applied"] is True
    assert recs[1]["token"] == app2["ledge_token"] and recs[1]["status"] == "aborted"
    assert recs[1]["reason"] == "insufficient_margin" and recs[1]["rem_ms"] == pytest.approx(35.0)
    assert pipe.route.ledge.approach_exec_count == 1
    assert pipe.route.ledge.approach_reject_count == 1


def test_rejections_do_not_trigger_no_progress_but_total_wait_remains_bounded():
    clock = Mock(return_value=0.0)
    pipe, ex, keys = _make_pair(clock_fn=clock)
    fb = pipe.route.ledge_feedback
    mover = pipe.route.ledge
    img = _canvas()
    _draw_floor_block(img, 200, 760, 600)
    _draw_floor_block(img, 760, 1120, 540)
    channel = Mock()

    # Confirm approach at t=1.05.
    pipe.search.direction = "right"
    r0 = _confirm_approach(pipe, mover, img, t0=1.00, t1=1.05, x=630)
    clock.return_value = 1.260  # rem = 30ms -> ledge_margin
    ex.publish(r0, channel)
    assert ex.apply(r0, 1.05, 90.0) == "ledge_margin"

    # Keep getting rejected past fail_detect_sec (0.85s) up to 1.45s (< hop_timeout_sec=1.60s).
    for k in range(1, 10):
        t = round(1.05 + k * 0.15, 3)  # up to t=2.40 (elapsed 1.35s > 0.85s, < 1.60s)
        row = _base_row(x=630, time=t, frame=10 + k, edge_reached="right")
        fb.drain(pipe.route, row, t)
        assert mover.step_idle(pipe, pipe.route, row, img, t, (), None) is True
        assert row["reason"] == "ledge_approach"
        assert "edge_reached" not in row
        assert pipe.search.direction == "right"
        fb.register(row, t, pipe.route.deadline, 0.240)
        clock.return_value = t + 0.210  # rem = 30ms -> rejected
        ex.publish(row, channel)
        assert ex.apply(row, t, 90.0) == "ledge_margin"
        assert not keys.key_down.called

    assert mover.approach_exec_count == 0
    assert mover.approach_reject_count >= 9

    # Independent bounded total wait expires at hop_timeout_sec (1.05 + 1.60 = 2.65) and backs off.
    t_end = 1.05 + mover.cfg["hop_timeout_sec"] + 0.02
    r_end = _base_row(x=630, time=t_end, frame=50)
    fb.drain(pipe.route, r_end, t_end)
    assert mover.step_idle(pipe, pipe.route, r_end, img, t_end, (), None) is False
    assert r_end["ledge_approach_abort"] == "approach_wait_timeout"
    assert r_end["ledge_approach_stats"]["exec_count"] == 0
    assert fb.pending_approaches == {}
    assert ("up", "right", mover._bucket(600)) in mover.blocked


def test_real_executed_no_progress_stalls_and_subsequent_stuck_pulses_do_not_reset():
    clock = Mock(return_value=0.0)
    pipe, ex, keys = _make_pair(clock_fn=clock)
    fb = pipe.route.ledge_feedback
    mover = pipe.route.ledge
    img = _canvas()
    _draw_floor_block(img, 200, 760, 600)
    _draw_floor_block(img, 760, 1120, 540)
    channel = Mock()

    def hold_wait(dur):
        clock.return_value += dur

    ex.cancel.wait = hold_wait

    # First pulse executes at press_at=1.10 at x=630 (dist=130).
    r0 = _confirm_approach(pipe, mover, img, t0=1.00, t1=1.05, x=630)
    clock.return_value = 1.10
    ex.publish(r0, channel)
    assert ex.apply(r0, 1.05, 90.0) == "right"

    # Second pulse executes at press_at=1.40 still at x=630 -> must NOT reset exec_progress_at (1.10).
    r1 = _base_row(x=630, time=1.35, frame=3)
    fb.drain(pipe.route, r1, 1.35)
    assert mover.approach_exec_count == 1
    assert mover.approach_exec_progress_at == pytest.approx(1.10)
    assert mover.step_idle(pipe, pipe.route, r1, img, 1.35, (), None) is True
    fb.register(r1, 1.35, pipe.route.deadline, 0.240)
    clock.return_value = 1.40
    ex.publish(r1, channel)
    assert ex.apply(r1, 1.35, 90.0) == "right"

    r2 = _base_row(x=630, time=1.55, frame=4)
    fb.drain(pipe.route, r2, 1.55)
    assert mover.approach_exec_count == 2
    assert mover.approach_exec_progress_at == pytest.approx(1.10)

    # Just before 1.10 + 0.85 = 1.95: still active.
    r3 = _base_row(x=630, time=1.94, frame=5)
    assert mover.step_idle(pipe, pipe.route, r3, img, 1.94, (), None) is True
    # At 1.10 + 0.85 + 0.01 = 1.96: real no-progress backoff triggers.
    r4 = _base_row(x=630, time=1.96, frame=6)
    assert mover.step_idle(pipe, pipe.route, r4, img, 1.96, (), None) is False
    assert r4["ledge_approach_abort"] == "approach_no_progress"
    assert ("up", "right", mover._bucket(600)) in mover.blocked


def test_cumulative_distance_and_turn_completion_refresh_progress():
    pipe, ex, _ = _make_pair()
    fb = pipe.route.ledge_feedback
    mover = pipe.route.ledge
    img = _canvas()
    _draw_floor_block(img, 200, 760, 600)
    _draw_floor_block(img, 760, 1120, 540)

    # Turn-only progress: facing left -> executes turn pulse -> facing right refreshes progress.
    r0 = _confirm_approach(pipe, mover, img, t0=1.00, t1=1.05, x=630, facing="left")
    assert r0["ledge_need_turn"] is True
    pipe.ledge_events.put(("sent", r0["ledge_token"], 1.10, 0.08, 1.18, "ledge_approach", {}))
    r1 = _base_row(x=630, facing="right", time=1.20, frame=3)
    fb.drain(pipe.route, r1, 1.20)
    assert mover.step_idle(pipe, pipe.route, r1, img, 1.20, (), None) is True
    assert mover.approach_exec_progress_at == pytest.approx(1.20)

    # Cumulative small moves: 130 -> 122 (8px, not enough) -> 114 (16px >= min_progress_px=12) refreshes!
    r2 = _base_row(x=638, facing="right", time=1.50, frame=4)
    assert mover.step_idle(pipe, pipe.route, r2, img, 1.50, (), None) is True
    assert mover.approach_exec_progress_at == pytest.approx(1.20)
    r3 = _base_row(x=646, facing="right", time=1.80, frame=5)
    assert mover.step_idle(pipe, pipe.route, r3, img, 1.80, (), None) is True
    assert mover.approach_exec_progress_at == pytest.approx(1.80)


def test_stale_receipts_and_interrupted_short_pulse_never_contaminate():
    clock = Mock(return_value=1.000)
    pipe, ex, keys = _make_pair(clock_fn=clock)
    fb = pipe.route.ledge_feedback
    mover = pipe.route.ledge
    img = _canvas()
    _draw_floor_block(img, 200, 760, 600)
    _draw_floor_block(img, 760, 1120, 540)
    channel = Mock()

    # Short interrupted pulse (< min_approach_margin_sec=50ms) reports aborted + actual hold_ms.
    r0 = _confirm_approach(pipe, mover, img, t0=1.00, t1=1.05, x=630)
    clock.return_value = 1.10

    def cancel_short(dur):
        ex.cancel.set()
        clock.return_value += 0.015

    ex.cancel.wait = cancel_short
    ex.publish(r0, channel)
    ex.apply(r0, 1.05, 90.0)
    assert r0["ledge_hold_ms"] == pytest.approx(15.0)
    assert r0["ledge_reject_reason"] == "ledge_interrupted"
    probe = _base_row(x=630, time=1.15, frame=3)
    fb.drain(pipe.route, probe, 1.15)
    assert mover.approach_exec_count == 0
    assert mover.approach_reject_count == 1
    assert probe["ledge_approach_feedback"][0]["hold_ms"] == pytest.approx(15.0)

    # Duplicate receipt, wrong action_kind, and mismatched sig are ignored.
    tok = r0["ledge_token"]
    pipe.ledge_events.put(("sent", tok, 1.10, 0.08, 1.18, "ledge_approach", {}))
    r1 = _base_row(x=630, time=1.20, frame=4)
    assert mover.step_idle(pipe, pipe.route, r1, img, 1.20, (), None) is True
    fb.register(r1, 1.20, pipe.route.deadline, 0.240)
    tok1 = r1["ledge_token"]
    pipe.ledge_events.put(("sent", tok1, 1.22, 0.08, 1.30, "ledge_hop", {}))
    probe2 = _base_row(x=630, time=1.32, frame=5)
    fb.drain(pipe.route, probe2, 1.32)
    assert mover.approach_exec_count == 0

    # Combat/supply/vanish clears pending_approaches; late receipt for old token ignored on next approach.
    r2 = _base_row(x=630, time=1.35, frame=6, supply="potion_hp")
    assert mover.step_idle(pipe, pipe.route, r2, img, 1.35, (), None) is False
    fb.clear_approaches()
    pipe.ledge_events.put(("sent", tok1, 1.36, 0.08, 1.44, "ledge_approach", {}))
    r3 = _confirm_approach(pipe, mover, img, t0=1.40, t1=1.45, x=630)
    fb.drain(pipe.route, r3, 1.46)
    assert mover.approach_exec_count == 0

    # Feedback timeout does not count as executed.
    r_to = _base_row(x=630, time=2.50, frame=9)
    fb.drain(pipe.route, r_to, 2.50)
    assert mover.approach_exec_count == 0
    assert r_to["ledge_approach_feedback"][0]["reason"] == "feedback_timeout"


def test_opposite_approach_cancels_active_and_approach_does_not_unshield_hop():
    clock = Mock(return_value=1.00)
    pipe, ex, keys = _make_pair(clock_fn=clock)
    channel = Mock()

    app_r = _base_row(
        x=630, action="right", reason="ledge_approach", side="right",
        travel=True, time=1.00, valid_until=1.24, ledge_token=10,
    )
    app_l = _base_row(
        x=630, action="left", reason="ledge_approach", side="left",
        travel=True, time=1.05, valid_until=1.29, ledge_token=11,
    )
    ex.active = "right"
    ex.processing = app_r
    ex.cancel.clear()
    ex.publish(app_r, channel)
    assert not ex.cancel.is_set()
    ex.publish(app_l, channel)
    assert ex.cancel.is_set()

    # An approach event must not overwrite _handled_ledge_token or unshield an unstarted hop.
    ex.active = None
    hop = _base_row(
        x=700, action="right", reason="ledge_hop_up", side="right",
        travel=True, phase="ledge", time=2.00, valid_until=2.24,
        ledge_token=20, ledge_kind="up", ledge_dest=542,
    )
    clock.return_value = 2.02
    ex.publish(hop, channel)
    ex._emit_ledge_feedback(21, "aborted", "insufficient_margin", 2.03, "ledge_approach", {})
    assert ex._handled_ledge_token is None
    confirm = dict(frame=3, time=2.04, phase="ledge", action="pause",
                   reason="await_ledge_confirm", ledge_token=20)
    ex.publish(confirm, channel)
    assert ex.latest is hop


@pytest.mark.parametrize("override", [
    dict(action="attack", reason="direct", eligible=True),
    dict(supply="potion_hp"),
    dict(hungry=True),
    dict(action="pause", reason="late_scan"),
    dict(camera=dict(view="uncertain")),
])
def test_safety_and_priority_bypass_never_blocked_by_approach_feedback(override):
    pipe, ex, _ = _make_pair()
    fb = pipe.route.ledge_feedback
    mover = pipe.route.ledge
    img = _canvas()
    _draw_floor_block(img, 200, 760, 600)
    _draw_floor_block(img, 760, 1120, 540)

    _confirm_approach(pipe, mover, img, t0=1.00, t1=1.05, x=630)
    interrupt = _base_row(x=630, time=1.10, frame=3, **override)
    assert mover.step_idle(pipe, pipe.route, interrupt, img, 1.10, (), None) is False
    assert mover.approach_sig is None
    fb.clear_approaches()
    assert fb.pending_approaches == {}

    # Focus loss and expiry on executor side remain binding.
    app = _base_row(
        x=630, action="right", reason="ledge_approach", side="right",
        travel=True, time=2.00, valid_until=2.24, ledge_token=50,
    )
    ex.latest = app
    ex.clock.return_value = 2.30  # > grace
    assert ex.apply(app, 2.00, 90.0) == "discarded"
    ex.guard = lambda: "focus"
    ex.clock.return_value = 2.05
    assert ex.apply(app, 2.00, 90.0) == "focus"


def test_no_feedback_caller_compatibility():
    pipe, ex, keys = _make_pair(with_feedback=False)
    img = _canvas()
    _draw_floor_block(img, 200, 760, 600)
    _draw_floor_block(img, 760, 1120, 540)
    mover = pipe.route.ledge

    # Without ledge_feedback, original fail_detect_sec timer applies.
    for t in (1.00, 1.05):
        r = _base_row(x=630, time=t)
        mover.step_idle(pipe, pipe.route, r, img, t, (), None)
    assert r["reason"] == "ledge_approach" and "ledge_token" not in r
    r_stall = _base_row(x=630, time=1.05 + mover.cfg["fail_detect_sec"] + 0.02)
    assert mover.step_idle(pipe, pipe.route, r_stall, img, r_stall["time"], (), None) is False

    # Executor without token executes normally and emits no feedback.
    ex.ledge_events = None
    app = _base_row(
        x=630, action="right", reason="ledge_approach", side="right",
        travel=True, time=2.00, valid_until=2.24,
    )
    ex.latest = app
    ex.clock.return_value = 2.02
    assert ex.apply(app, 2.00, 90.0) == "right"
    assert keys.mock_calls == [call.key_down("right"), call.key_up("right")]


def _candidate_from_log(src):
    """Rebuild LedgeCandidate from logged trial.json fields (log replay, not image re-detection)."""
    logged = src["ledge_candidate"]
    span = (int(logged["landing"][0]), int(logged["landing"][1]))
    landing_feet = int(src["platform"]["feet"]) + int(logged["dy"])
    takeoff_max = logged.get("takeoff_max")
    return LedgeCandidate(
        side=logged["side"],
        kind=logged["kind"],
        step_x=int(logged["step_x"]),
        landing_y=landing_feet,  # lip_offset is not recorded in trial.json
        landing_feet=landing_feet,
        dy=int(logged["dy"]),
        landing_span=span,
        landing_width=span[1] - span[0],
        distance=int(logged["distance"]),
        riser_ratio=float(logged["riser"]),
        lip_coverage=0,  # not recorded in trial.json
        floor_connected=True,
        takeoff_max_px=int(takeoff_max) if takeoff_max is not None else None,
    )


@pytest.mark.skipif(
    not (RECORD_232229 / "trial.json").exists() or not (RECORD_232229 / "3483.jpg").exists(),
    reason="record_20261222_232229 unavailable",
)
def test_record_232229_3481_3506_and_682_703_do_not_falsely_turn_or_pollute():
    data = json.loads((RECORD_232229 / "trial.json").read_text())
    cfg = _load_assassin_cfg()
    masks, rock_cfg = _load_real_masks_and_rock()

    # Segment #3481-3506: 7 rejected ledge_approach + 1 executed (#3495) must not abort at #3502.
    # For the 6 pruned frames without JPGs, replay src['ledge_candidate'] from trial.json
    # inside that single step_idle call only (log replay, not re-detection from missing pixels);
    # the 4 retained frames still run the real detect_ledges detector.
    pruned_frames = {3486, 3488, 3490, 3492, 3497, 3499}
    seg = [r for r in data["rows"] if 3481 <= r["frame"] <= 3502]
    assert seg
    pipe, ex, _ = _make_pair()
    fb = pipe.route.ledge_feedback
    mover = LedgeMover(cfg)
    pipe.route.ledge = mover
    pipe.route.home = 606
    pipe.search.level = 606
    pipe.search.direction = "right"
    dx = 0.0
    t0 = float(seg[0]["time"])
    sent_count = 0
    reject_count = 0
    real_detected = []
    replayed_from_log = []
    for idx, src in enumerate(seg):
        if idx == 0:
            dx = float(src["camera"]["delta"][0])
        else:
            dx += float(src["camera"]["delta"][0])
        pipe.scene.offset = (dx, 0.0)
        at = float(src["time"]) - t0
        fno = src["frame"]
        img_path = RECORD_232229 / f"{fno}.jpg"
        row = _base_row(
            frame=fno,
            time=at,
            x=src["platform"]["x"],
            left=src["platform"]["left"],
            right=src["platform"]["right"],
            feet=src["platform"]["feet"],
            facing=src["facing"],
            action="pause",
            reason="edge_guard",
            camera=dict(view=src["camera"]["view"]),
        )
        fb.drain(pipe.route, row, at)
        if fno in pruned_frames and not img_path.exists():
            cand = _candidate_from_log(src)
            replayed_from_log.append(fno)

            def _replay_detect(_frame, _ref, _ignore, _rock_cfg, _cfg, sides=("right", "left"),
                               bounded_rock_step=False, _cand=cand):
                return [_cand] if _cand.side in sides else []

            with patch("src.decision.ledge_move.detect_ledges", side_effect=_replay_detect) as fake_detect:
                moved = mover.step_idle(pipe, pipe.route, row, None, at, masks, rock_cfg)
            fake_detect.assert_called_once()
        else:
            im = cv2.imread(str(img_path))
            assert im is not None, f"Missing required recording frame {img_path}"
            real_detected.append(fno)
            moved = mover.step_idle(pipe, pipe.route, row, im, at, masks, rock_cfg)
        if fno == 3481:
            assert moved is False
            continue
        assert moved is True and row["reason"] == "ledge_approach"
        assert "edge_reached" not in row and pipe.search.direction == "right"
        fb.register(row, at, pipe.route.deadline, pipe.policy.cfg.grace)
        if fno == 3495:
            pipe.ledge_events.put(("sent", row["ledge_token"], at + 0.19, 0.05, at + 0.24, "ledge_approach", {}))
            sent_count += 1
        else:
            pipe.ledge_events.put(("aborted", row["ledge_token"], "insufficient_margin", at + 0.20, "ledge_approach", {
                "check_at": at + 0.20, "rem_ms": 40.0, "need_ms": 50.0,
            }))
            reject_count += 1
    assert {3481, 3483, 3495, 3502} <= set(real_detected)
    assert set(replayed_from_log) <= pruned_frames
    assert sent_count == 1 and reject_count == 8  # 3483..3499 (8) + 3502 (now stays ledge_approach!)

    # Segment #682-703: 6 rejected hops with timing logs + 1 executed hop (#703) with unique tokens.
    hops = [r for r in data["rows"] if 682 <= r["frame"] <= 703 and r.get("reason") == "ledge_hop_up"]
    assert len(hops) == 7
    pipe2, ex2, keys2 = _make_pair()
    clock2 = ex2.clock
    fb2 = pipe2.route.ledge_feedback
    tokens = []
    for idx, src in enumerate(hops):
        at = float(src["time"]) - float(hops[0]["time"])
        hop_row = _base_row(
            frame=src["frame"],
            time=at,
            x=src["platform"]["x"],
            left=src["platform"]["left"],
            right=src["platform"]["right"],
            feet=src["platform"]["feet"],
            facing=src["facing"],
            action="right",
            reason="ledge_hop_up",
            side="right",
            travel=True,
            phase="ledge",
            valid_until=at + 0.240,
            ledge_kind="up",
            ledge_dest=547,
        )
        pipe2.route.phase = "ledge"
        pipe2.route.ledge.stage = "wait"
        pipe2.route.ledge.attempts = 1
        fb2.register_hop(hop_row, at, pipe2.route.deadline, 0.240)
        tokens.append(hop_row["ledge_token"])
        ex2.publish(hop_row, Mock())
        if idx < 6:
            clock2.return_value = at + 0.213  # rem=27ms < 100ms
            assert ex2.apply(hop_row, at, 90.0) == "ledge_margin"
            assert ex2.last_press is None
            assert hop_row["ledge_reject_reason"] == "insufficient_margin"
            assert hop_row["ledge_rem_ms"] == pytest.approx(27.0)
            after = _base_row(frame=src["frame"] + 1, time=at + 0.22)
            assert fb2.drain(pipe2.route, after, at + 0.22) is False
            assert after["ledge_unexecuted"] == "insufficient_margin"
            assert after["ledge_reject_rem_ms"] == pytest.approx(27.0)
        else:
            clock2.return_value = at + 0.095  # rem=145ms >= 100ms
            ex2.cancel.wait = lambda d: setattr(clock2, "return_value", clock2.return_value + 0.105)
            assert ex2.apply(hop_row, at, 90.0) == "right"
            assert hop_row["ledge_hold_ms"] == pytest.approx(105.0)
            after = _base_row(frame=src["frame"] + 1, time=at + 0.22)
            assert fb2.drain(pipe2.route, after, at + 0.22) is False
            assert after["ledge_confirmed_hold_ms"] == pytest.approx(105.0)
    assert tokens == list(range(1, 8))
    assert keys2.key_down.call_count == 2  # right + alt only on #703


def test_budget_lost_during_arbitration_never_presses():
    clock = Mock(return_value=1.10)
    pipe, ex, keys = _make_pair(clock)
    row = _base_row(action='right', reason='ledge_approach', time=1., travel=True, valid_until=1.24,
                    ledge_kind="up", ledge_dest=542, ledge_sig=["up", "right", 760, -60])
    pipe.route.ledge_feedback.register(row, 1., pipe.route.deadline, .24)
    ex.publish(row, Mock())
    admit = ex._check_ledge_margin

    def slow(*args):
        result = admit(*args)
        clock.return_value = 1.21
        return result

    ex._check_ledge_margin = slow
    assert ex.apply(row, 1., 90.) == 'ledge_margin'
    assert row['ledge_final_rem_ms'] == 30
    assert row['ledge_reject_reason'] == 'insufficient_margin'
    keys.key_down.assert_not_called()
