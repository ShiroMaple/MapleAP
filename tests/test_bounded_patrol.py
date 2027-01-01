"""Offline tests for minimap-bounded patrol policy (src/decision/bounded_patrol.py)."""
from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.decision.bounded_patrol import BoundedPatrol
from src.decision.v09 import command

SETTINGS = {
    "enabled": True,
    "start_y_tolerance_px": 1.5,
    "default_tolerance_px": 2,
    "min_width_px": 6,
    "max_tolerance_px": 8,
    "editor_timeout_sec": 600,
    "recover_timeout_sec": 4.0,
    "lost_timeout_sec": 1.0,
    "turn_margin_px": 1.5,
    "same_layer_y_px": 5,
    "pixels_per_minimap_px": 16.0,
}


def _sample(x=50.0, y=86.5, map_id="shallow_passage"):
    return SimpleNamespace(crop=None, xy=(x, y), signature=map_id)


def _bounds(left=40.0, right=60.0, y=86.5, tolerance=2.0):
    return SimpleNamespace(left=left, right=right, y=y, tolerance=tolerance)


class _FakeReader:
    def __init__(self, samples=None, *, same_map=True):
        self.samples = list(samples) if samples is not None else [_sample()]
        self.default_same_map = same_map
        self.calls = 0

    def set_next(self, sample):
        self.samples = [sample]

    def read(self, frame):
        self.calls += 1
        if len(self.samples) > 1:
            return self.samples.pop(0)
        return self.samples[0]

    def same_map(self, ref, other):
        if not self.default_same_map:
            return False
        return ref.signature == other.signature


def _make_pipe(*, margin=16.0, deadline=100.0, warning_waiting=False, stop_reason=None):
    search = SimpleNamespace(
        direction="right",
        edge_frames=0,
        leg=1.0,
        visited=set(),
        goal=120.0,
        pickup=Mock(),
        reset=Mock(),
        _reset_leg=Mock(),
    )
    ledge = SimpleNamespace(
        active=False,
        attempts=0,
        stage=None,
        reset_active=Mock(),
        _clear_pending=Mock(),
    )
    fb = SimpleNamespace(pending=None, clear_approaches=Mock())
    route = SimpleNamespace(
        phase="combat",
        deadline=deadline,
        home_return=None,
        ledge=ledge,
        ledge_feedback=fb,
    )
    pipe = SimpleNamespace(
        stop_reason=stop_reason,
        warning=SimpleNamespace(waiting=warning_waiting),
        policy=SimpleNamespace(cfg=SimpleNamespace(margin=margin)),
        scene=SimpleNamespace(offset=(0.0, 0.0), pending_since=None),
        search=search,
        route=route,
        rebuilding=False,
        occlusion=Mock(),
        probing_until=10.0,
    )

    def stop(reason):
        pipe.stop_reason = pipe.stop_reason or reason
        return dict(action="pause", reason=pipe.stop_reason, side=None, eligible=False)

    pipe.stop = Mock(side_effect=stop)
    return pipe


def _row(
    action="wait",
    reason="empty",
    side=None,
    *,
    facing="right",
    eligible=False,
    x=500,
    left=100,
    right=900,
    feet=363,
    view="stable",
    phase="combat",
    travel=False,
    **extra,
):
    # Intentionally omit frame/time/hp/sent to match PriorityPlatform.step contract.
    row = dict(
        phase=phase,
        travel=travel,
        position=(x, feet + 10) if x is not None else None,
        facing=facing,
        platform=dict(left=left, right=right, x=x, feet=feet) if left is not None else None,
        camera=dict(view=view),
        **command(action, reason, side),
    )
    row["eligible"] = eligible
    row.update(extra)
    return row


def _run_frame(policy, pipe, row, frame, captured, between=None):
    policy.prepare(pipe, row, frame, captured)
    if between is not None:
        between(pipe, row)
    policy.enforce(pipe, row, captured)
    return row


def _assert_telemetry(row):
    info = row["patrol_bounds"]
    for key in ("xy", "left", "right", "y", "tolerance", "state", "allowed", "reason"):
        assert key in info
    assert isinstance(info["allowed"], list)
    json.dumps(info, allow_nan=False)
    return info


# ---------------------------------------------------------------------------
# 1. Decoupling, validation, and static permits()
# ---------------------------------------------------------------------------


def test_no_top_level_patrol_bounds_import():
    subprocess.run([sys.executable, "-c", "import sys, src.decision.bounded_patrol; "
                    "assert 'src.decision.patrol_bounds' not in sys.modules"], check=True)


def test_validation_errors():
    reader = _FakeReader()
    sample = _sample()
    bounds = _bounds()
    for bad_settings in (
        None,
        dict(SETTINGS, enabled=False),
        dict(SETTINGS, enabled=1),
        dict(SETTINGS, recover_timeout_sec=0),
        dict(SETTINGS, lost_timeout_sec=-1),
        dict(SETTINGS, turn_margin_px=-0.1),
        dict(SETTINGS, same_layer_y_px=False),
        dict(SETTINGS, pixels_per_minimap_px=float("nan")),
        dict(SETTINGS, min_width_px=0),
        dict(SETTINGS, start_y_tolerance_px=-1),
    ):
        with pytest.raises(ValueError):
            BoundedPatrol(reader, sample, bounds, bad_settings)
    for bad_bounds in (
        SimpleNamespace(left=60.0, right=40.0, y=86.5, tolerance=2.0),
        SimpleNamespace(left=40.0, right=60.0, y=86.5, tolerance=-0.1),
        SimpleNamespace(left=40.0, right=60.0, y=86.5),
    ):
        with pytest.raises(ValueError):
            BoundedPatrol(reader, sample, bad_bounds, SETTINGS)
    with pytest.raises(ValueError):
        BoundedPatrol(reader, SimpleNamespace(xy=(50.0,)), bounds, SETTINGS)


def test_permits_static_gating():
    assert BoundedPatrol.permits({}, "left") is True
    assert BoundedPatrol.permits({"patrol_bounds": None}, "right") is True
    assert BoundedPatrol.permits({"patrol_bounds": {"allowed": []}}, "attack") is True
    assert BoundedPatrol.permits({"patrol_bounds": {"allowed": []}}, "up") is True
    assert BoundedPatrol.permits({"patrol_bounds": {"allowed": []}}, "down") is True
    assert BoundedPatrol.permits({"patrol_bounds": {"allowed": []}}, None) is True
    row = {"patrol_bounds": {"allowed": ["right"]}}
    assert BoundedPatrol.permits(row, "right") is True
    assert BoundedPatrol.permits(row, "left") is False
    assert BoundedPatrol.permits({"patrol_bounds": "bad"}, "left") is False
    assert BoundedPatrol.permits({"patrol_bounds": {"allowed": "left"}}, "left") is False


# ---------------------------------------------------------------------------
# 2. Central combat untouched and single read per frame
# ---------------------------------------------------------------------------


def test_central_combat_continuous_jump_throw_untouched_and_single_read():
    reader = _FakeReader([_sample(50.0, 86.5)])
    policy = BoundedPatrol(reader, _sample(50.0, 86.5), _bounds(), SETTINGS)
    pipe = _make_pipe()
    row = _row(
        "attack",
        "direct",
        "left",
        facing="left",
        eligible=True,
        close_throw=True,
        stationary=False,
        throw_mode="normal",
        combat_lock=True,
    )
    _run_frame(policy, pipe, row, object(), 1.0)
    assert reader.calls == 1
    assert row["action"] == "attack"
    assert row["reason"] == "direct"
    assert row["side"] == "left"
    assert row["eligible"] is True
    assert row["close_throw"] is True
    assert row["stationary"] is False
    assert row["throw_mode"] == "normal"
    assert row["combat_lock"] is True
    info = _assert_telemetry(row)
    assert info["xy"] == [50.0, 86.5]
    assert info["state"] == "inside"
    assert info["allowed"] == ["left", "right"]
    assert info["reason"] == "ok"


# ---------------------------------------------------------------------------
# 3. Turn margin, early turnaround, pickup/probe/distant/step_side/turn block
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "x,bad_side,inward,state",
    [(41.5, "left", "right", "near_left"), (58.5, "right", "left", "near_right")],
)
@pytest.mark.parametrize("reason", ["explore", "local_patrol_bias", "sweep", "distant"])
def test_turn_margin_flips_patrol_and_distant_inward(x, bad_side, inward, state, reason):
    reader = _FakeReader([_sample(x, 86.5)])
    policy = BoundedPatrol(reader, _sample(50.0, 86.5), _bounds(), SETTINGS)
    pipe = _make_pipe()
    pipe.search.direction = bad_side
    row = _row(bad_side, reason, bad_side, facing=bad_side)
    _run_frame(policy, pipe, row, object(), 1.0)
    assert row["action"] == inward
    assert row["side"] == inward
    assert row["reason"] == "explore"
    assert pipe.search.direction == inward
    assert bad_side in pipe.search.visited
    if reason == "distant":
        assert pipe.search.goal is None
    info = _assert_telemetry(row)
    assert info["state"] == state
    assert info["allowed"] == [inward]
    assert info["reason"] == f"turn_around_{bad_side}"


def test_turn_margin_blocks_drop_probe_approach_and_outward_step_side():
    reader = _FakeReader([_sample(59.0, 86.5)])
    policy = BoundedPatrol(reader, _sample(50.0, 86.5), _bounds(), SETTINGS)
    pipe = _make_pipe()

    drop_row = _row("right", "approach_drop", "right", drop_x=880)
    _run_frame(policy, pipe, drop_row, object(), 1.0)
    assert drop_row["action"] == "pause"
    assert drop_row["reason"] == "bounds_drop_blocked"
    assert "drop_x" not in drop_row
    pipe.search.pickup.reset.assert_called_once()

    probe_row = _row("right", "occlusion_probe", "right", travel=True)
    _run_frame(policy, pipe, probe_row, object(), 1.1)
    assert probe_row["action"] == "pause"
    assert probe_row["reason"] == "bounds_probe_blocked"
    assert probe_row["travel"] is False
    pipe.occlusion.reset.assert_called_once()
    assert pipe.probing_until == float("-inf")

    approach_row = _row("right", "approach", "right")
    _run_frame(policy, pipe, approach_row, object(), 1.2)
    assert approach_row["action"] == "pause"
    assert approach_row["reason"] == "bounds_approach_blocked"

    step_out = _row("pause", "narrow_support", step_side="right", probe_room=60, edge_turn="right")
    _run_frame(policy, pipe, step_out, object(), 1.3)
    assert "step_side" not in step_out
    assert "probe_room" not in step_out
    assert "edge_turn" not in step_out

    step_in = _row("pause", "narrow_support", step_side="left", probe_room=60)
    _run_frame(policy, pipe, step_in, object(), 1.4)
    assert step_in["step_side"] == "left"


def test_standing_outward_attack_allowed_but_outward_turn_blocked():
    reader = _FakeReader([_sample(41.0, 86.5)])
    policy = BoundedPatrol(reader, _sample(50.0, 86.5), _bounds(), SETTINGS)
    pipe = _make_pipe()

    facing_out = _row(
        "attack", "stationary", "left", facing="left", eligible=True,
        close_throw=True, stationary=False, throw_mode="normal",
    )
    _run_frame(policy, pipe, facing_out, object(), 1.0)
    assert facing_out["action"] == "attack"
    assert facing_out["eligible"] is True
    assert facing_out["side"] == "left"
    assert facing_out["stationary"] is True
    assert facing_out["close_throw"] is False
    assert facing_out["reason"] == "bounds_stationary"
    assert facing_out["combat_lock"] is True
    assert _assert_telemetry(facing_out)["reason"] == "standing_outward_attack"

    need_turn = _row("attack", "direct", "left", facing="right", eligible=True)
    _run_frame(policy, pipe, need_turn, object(), 1.1)
    assert need_turn["action"] == "pause"
    assert need_turn["reason"] == "bounds_turn_blocked"
    assert need_turn["eligible"] is False
    assert _assert_telemetry(need_turn)["reason"] == "turn_blocked_left"

    unknown_face = _row("attack", "direct", "left", facing=None, eligible=True)
    _run_frame(policy, pipe, unknown_face, object(), 1.2)
    assert unknown_face["action"] == "pause"
    assert unknown_face["eligible"] is False


def test_narrow_bounds_forbids_horizontal_moves_keeps_facing_attack():
    reader = _FakeReader([_sample(41.0, 86.5)])
    policy = BoundedPatrol(reader, _sample(41.0, 86.5), _bounds(40.0, 42.0), SETTINGS)
    pipe = _make_pipe()

    move_row = _row("right", "explore", "right")
    _run_frame(policy, pipe, move_row, object(), 1.0)
    assert move_row["action"] == "pause"
    assert _assert_telemetry(move_row)["state"] == "narrow"
    assert move_row["patrol_bounds"]["allowed"] == []

    atk_row = _row("attack", "direct", "right", facing="right", eligible=True, close_throw=True)
    _run_frame(policy, pipe, atk_row, object(), 1.1)
    assert atk_row["action"] == "attack"
    assert atk_row["stationary"] is True
    assert atk_row["close_throw"] is False


# ---------------------------------------------------------------------------
# 4. Out-of-bounds return, tolerance timer, off-layer, and stops
# ---------------------------------------------------------------------------


def test_outside_bounds_returns_inward_even_with_mobs_and_waits_if_ungrounded():
    reader = _FakeReader([_sample(39.0, 86.5)])  # outside_left, within tolerance=2.0
    policy = BoundedPatrol(reader, _sample(50.0, 86.5), _bounds(), SETTINGS)
    pipe = _make_pipe()

    atk = _row("attack", "direct", "left", facing="left", eligible=True, close_throw=True, combat_lock=True)
    _run_frame(policy, pipe, atk, object(), 1.0)
    assert atk["action"] == "right"
    assert atk["reason"] == "bounds_return"
    assert atk["side"] == "right"
    assert atk["eligible"] is False
    assert atk["combat_lock"] is False
    assert policy.recover_since is None
    assert pipe.search.reset.call_count == 1  # Not reset redundantly in enforce().
    info = _assert_telemetry(atk)
    assert info["state"] == "outside_left"
    assert info["allowed"] == ["right"]

    # Within tolerance does not time out even after > recover_timeout_sec.
    atk2 = _row("attack", "direct", "left", facing="left", eligible=True)
    _run_frame(policy, pipe, atk2, object(), 10.0)
    assert pipe.stop_reason is None
    assert atk2["action"] == "right"

    # Unreliable footing waits instead of walking blindly.
    for bad_kw in (
        dict(view="uncertain"),
        dict(left=None),
        dict(head_only=True),
        dict(camera_rebuilding=True),
        dict(facing=None),
        dict(x=890, left=100, right=900),  # room <= margin (16)
    ):
        row = _row("wait", "empty", **bad_kw)
        _run_frame(policy, pipe, row, object(), 11.0)
        assert row["action"] == "pause"
        assert row["reason"] == "bounds_return_wait"
        assert row["patrol_bounds"]["allowed"] == ["right"]


def test_exceeded_tolerance_timer_resets_only_inside_and_stops_on_timeout():
    reader = _FakeReader([_sample(62.5, 86.5)])  # exceeded_right (> 60 + 2)
    policy = BoundedPatrol(reader, _sample(50.0, 86.5), _bounds(), SETTINGS)
    pipe = _make_pipe()

    r1 = _row("wait", "empty")
    _run_frame(policy, pipe, r1, object(), 1.0)
    assert r1["action"] == "left"
    assert r1["patrol_bounds"]["state"] == "exceeded_right"
    assert r1["patrol_bounds"]["recover_sec"] == 0.0

    # Oscillating to outside_right (61.0, within tolerance) keeps the recovery timer running.
    reader.set_next(_sample(61.0, 86.5))
    r2 = _row("wait", "empty")
    _run_frame(policy, pipe, r2, object(), 3.0)
    assert r2["action"] == "left"
    assert policy.recover_since == 1.0
    assert r2["patrol_bounds"]["recover_sec"] == pytest.approx(2.0)

    # Returning inside [left, right] clears recover_since.
    reader.set_next(_sample(59.5, 86.5))
    r3 = _row("wait", "empty")
    _run_frame(policy, pipe, r3, object(), 3.5)
    assert policy.recover_since is None
    assert pipe.stop_reason is None

    # Exceeding again and failing to recover stops at recover_timeout_sec.
    reader.set_next(_sample(37.5, 86.5))
    _run_frame(policy, pipe, _row("wait", "empty"), object(), 10.0)
    assert pipe.stop_reason is None
    r_stop = _row("wait", "empty")
    _run_frame(policy, pipe, r_stop, object(), 14.0)
    assert pipe.stop_reason == "patrol_bounds_timeout"
    assert r_stop["action"] == "pause"
    assert r_stop["reason"] == "patrol_bounds_timeout"
    assert r_stop["patrol_bounds"]["allowed"] == []
    assert r_stop["patrol_bounds"]["state"] == "exceeded_left"


def test_real_sample_step_height_same_layer_vs_off_layer_stop():
    reader = _FakeReader([_sample(55.0, 90.5)])  # dy=4.0 <= same_layer_y_px=5
    policy = BoundedPatrol(reader, _sample(50.0, 86.5), _bounds(40.0, 60.0, 86.5, 2.0), SETTINGS)
    pipe = _make_pipe()

    slope_row = _row("right", "explore", "right", ramp=True)
    _run_frame(policy, pipe, slope_row, object(), 1.0)
    assert slope_row["action"] == "right"
    assert slope_row["patrol_bounds"]["state"] == "inside"
    assert policy.recover_since is None

    # True lower platform (dy=6.0 > 5.0) pauses and stops after recover_timeout_sec.
    reader.set_next(_sample(50.0, 92.5))
    off_row = _row("attack", "direct", "right", facing="right", eligible=True)
    _run_frame(policy, pipe, off_row, object(), 2.0)
    assert off_row["action"] == "pause"
    assert off_row["reason"] == "bounds_off_layer"
    assert off_row["patrol_bounds"]["state"] == "off_layer"
    assert off_row["patrol_bounds"]["allowed"] == []

    off_stop = _row("wait", "empty")
    _run_frame(policy, pipe, off_stop, object(), 6.0)
    assert pipe.stop_reason == "patrol_bounds_off_layer"
    assert off_stop["reason"] == "patrol_bounds_off_layer"


# ---------------------------------------------------------------------------
# 5. Minimap occlusion, lost timeout, and map mismatch
# ---------------------------------------------------------------------------


def test_short_occlusion_allows_standing_attack_inside_only_and_stops_on_timeout():
    reader = _FakeReader([None])
    policy = BoundedPatrol(reader, _sample(50.0, 86.5), _bounds(), SETTINGS)
    pipe = _make_pipe()

    atk = _row("attack", "direct", "left", facing="left", eligible=True, close_throw=True)
    _run_frame(policy, pipe, atk, object(), 1.0)
    assert atk["action"] == "attack"
    assert atk["stationary"] is True
    assert atk["close_throw"] is False
    info = _assert_telemetry(atk)
    assert info["state"] == "occluded"
    assert info["allowed"] == []
    assert info["reason"] == "occluded_hold_attack"

    turn = _row("attack", "direct", "left", facing="right", eligible=True)
    _run_frame(policy, pipe, turn, object(), 1.3)
    assert turn["action"] == "pause"
    assert turn["reason"] == "bounds_occluded"
    assert turn["patrol_bounds"]["reason"] == "occluded_turn_blocked"

    move = _row("right", "explore", "right")
    _run_frame(policy, pipe, move, object(), 1.5)
    assert move["action"] == "pause"
    assert move["reason"] == "bounds_occluded"

    # Reacquiring resets lost_since.
    reader.set_next(_sample(50.0, 86.5))
    _run_frame(policy, pipe, _row("wait", "empty"), object(), 1.8)
    assert policy.lost_since is None

    # Continuous loss >= lost_timeout_sec stops.
    reader.set_next(None)
    _run_frame(policy, pipe, _row("wait", "empty"), object(), 2.0)
    stop_row = _row("wait", "empty")
    _run_frame(policy, pipe, stop_row, object(), 3.0)
    assert pipe.stop_reason == "patrol_bounds_lost"
    assert stop_row["action"] == "pause"
    assert stop_row["patrol_bounds"]["state"] == "lost"


def test_occlusion_after_outside_blocks_standing_attack():
    reader = _FakeReader([_sample(39.0, 86.5)])
    policy = BoundedPatrol(reader, _sample(50.0, 86.5), _bounds(), SETTINGS)
    pipe = _make_pipe()
    _run_frame(policy, pipe, _row("wait", "empty"), object(), 1.0)

    reader.set_next(None)
    atk = _row("attack", "direct", "left", facing="left", eligible=True)
    _run_frame(policy, pipe, atk, object(), 1.2)
    assert atk["action"] == "pause"
    assert atk["reason"] == "bounds_occluded"


def test_map_mismatch_stops_immediately():
    reader = _FakeReader([_sample(50.0, 86.5, map_id="other_map")])
    policy = BoundedPatrol(reader, _sample(50.0, 86.5, map_id="shallow_passage"), _bounds(), SETTINGS)
    pipe = _make_pipe()
    row = _row("right", "explore", "right")
    _run_frame(policy, pipe, row, object(), 1.0)
    assert pipe.stop_reason == "patrol_bounds_map_mismatch"
    assert row["action"] == "pause"
    assert row["reason"] == "patrol_bounds_map_mismatch"
    assert row["travel"] is False
    info = _assert_telemetry(row)
    assert info["state"] == "map_mismatch"
    assert info["allowed"] == []


# ---------------------------------------------------------------------------
# 6. Safety guards, supply, hang, deadline, check_stall preservation
# ---------------------------------------------------------------------------


def test_preserves_warning_stop_deadline_late_scan_supply_hang_and_check_stall():
    reader = _FakeReader([None])
    policy = BoundedPatrol(reader, _sample(50.0, 86.5), _bounds(), SETTINGS)

    # Warning startup.
    p_warn = _make_pipe(warning_waiting=True)
    r_warn = _row("pause", "warning_startup")
    _run_frame(policy, p_warn, r_warn, object(), 1.0)
    assert p_warn.stop_reason is None
    assert policy.lost_since is None
    assert r_warn["reason"] == "warning_startup"

    # Existing stop_reason.
    p_stop = _make_pipe(stop_reason="human_required")
    r_stop = _row("pause", "human_required")
    _run_frame(policy, p_stop, r_stop, object(), 2.0)
    assert p_stop.stop_reason == "human_required"
    assert r_stop["patrol_bounds"]["reason"] == "human_required"

    # Expired deadline.
    p_dead = _make_pipe(deadline=5.0)
    r_dead = _row("pause", "deadline")
    _run_frame(policy, p_dead, r_dead, object(), 5.0)
    assert p_dead.stop_reason is None
    assert policy.lost_since is None

    # Supply preserved during short occlusion and outside bounds.
    p_sup = _make_pipe()
    r_sup = _row("wait", "potion_hp", supply="potion_hp")
    _run_frame(policy, p_sup, r_sup, object(), 1.0)
    assert r_sup["supply"] == "potion_hp"
    assert r_sup["reason"] == "potion_hp"
    assert r_sup["patrol_bounds"]["reason"] == "supply_preserved"

    # Late scan preserved.
    reader.set_next(_sample(39.0, 86.5))
    p_late = _make_pipe()
    r_late = _row("pause", "late_scan")
    _run_frame(policy, p_late, r_late, object(), 1.1)
    assert r_late["action"] == "pause"
    assert r_late["reason"] == "late_scan"

    # Rope hang climb preserved.
    reader.set_next(_sample(50.0, 86.5))
    p_hang = _make_pipe()
    r_hang = _row("up", "hang_climb", facing="back", travel=True)
    _run_frame(policy, p_hang, r_hang, object(), 1.2)
    assert r_hang["action"] == "up"
    assert r_hang["reason"] == "hang_climb"

    # check_stall stop between prepare and enforce preserved.
    p_stall = _make_pipe()
    r_stall = _row("right", "explore", "right")
    _run_frame(
        policy, p_stall, r_stall, object(), 1.3,
        between=lambda p, r: p.stop("exploration_stalled"),
    )
    assert p_stall.stop_reason == "exploration_stalled"
    assert r_stall["patrol_bounds"]["allowed"] == []
    assert r_stall["patrol_bounds"]["reason"] == "exploration_stalled"


# ---------------------------------------------------------------------------
# 7. home_return compatibility (record_20261223_020549 drop geometry)
# ---------------------------------------------------------------------------


def test_home_return_inward_preserved_and_outward_blocked():
    reader = _FakeReader([_sample(63.5, 90.5)])  # main y=86.5, step y=90.5, past right+tol
    policy = BoundedPatrol(reader, _sample(50.0, 86.5), _bounds(40.0, 60.0, 86.5, 2.0), SETTINGS)
    pipe = _make_pipe()
    pipe.route.home_return = SimpleNamespace(active=True, side="left")
    pipe.route.phase = "home_return"

    approach = _row(
        "left", "ledge_approach", "left", travel=True, phase="home_return",
        feet=423, x=772, left=687, right=803, home_return={"stage": "approach"},
    )
    _run_frame(policy, pipe, approach, object(), 1.0)
    assert approach["action"] == "left"
    assert approach["reason"] == "ledge_approach"
    assert approach["travel"] is True
    assert approach["patrol_bounds"]["allowed"] == ["left"]
    assert approach["patrol_bounds"]["reason"] == "home_return_inward"

    hop = _row(
        "left", "ledge_hop_up", "left", travel=True, phase="ledge",
        feet=423, x=730, left=687, right=803, home_return={"stage": "hop_wait"},
    )
    _run_frame(policy, pipe, hop, object(), 1.1)
    assert hop["action"] == "left"
    assert hop["reason"] == "ledge_hop_up"

    wait_row = _row(
        "pause", "await_ledge", travel=True, phase="ledge",
        feet=423, x=730, left=687, right=803, home_return={"stage": "hop_wait"},
    )
    _run_frame(policy, pipe, wait_row, object(), 1.2)
    assert wait_row["action"] == "pause"
    assert wait_row["reason"] == "await_ledge"
    assert wait_row["patrol_bounds"]["reason"] == "home_return_active"

    # Off-layer active home_return moving inward is still allowed until timeout.
    reader.set_next(_sample(63.5, 93.0))
    deep_hr = _row(
        "left", "ledge_approach", "left", travel=True, phase="home_return",
        feet=460, x=772, left=687, right=803, home_return={"stage": "approach"},
    )
    _run_frame(policy, pipe, deep_hr, object(), 1.3)
    assert deep_hr["action"] == "left"
    assert deep_hr["reason"] == "ledge_approach"

    # Hypothetical outward home_return direction is blocked.
    bad_hr = _row(
        "right", "ledge_approach", "right", travel=True, phase="home_return",
        feet=423, x=772, left=687, right=803, home_return={"stage": "approach"},
    )
    _run_frame(policy, pipe, bad_hr, object(), 1.4)
    assert bad_hr["action"] == "pause"
    assert bad_hr["reason"] == "bounds_home_return_blocked"


# ---------------------------------------------------------------------------
# 8. Internal ledge allowed vs outward/unsafe ledge rolled back
# ---------------------------------------------------------------------------


def test_internal_ledge_allowed_and_outward_ledge_rolled_back():
    reader = _FakeReader([_sample(50.0, 86.5)])
    policy = BoundedPatrol(reader, _sample(50.0, 86.5), _bounds(40.0, 60.0, 86.5, 2.0), SETTINGS)
    pipe = _make_pipe()
    pipe.scene.offset = (100.0, 0.0)  # player screen x=500 -> world x=400

    # Safe internal step: lip at world x=448 (+3.0 mm -> 53.0 <= 58.5), landing [448, 528] (53..58), dy=+60 (+3.75 mm <= 5).
    ok_row = _row("wait", "empty", x=500, feet=363)

    def emit_ok_ledge(p, r):
        p.route.phase = "ledge"
        p.route.ledge.active = True
        p.route.ledge.attempts = 1
        p.route.ledge_feedback.pending = SimpleNamespace(token=7)
        r.update(
            command("right", "ledge_hop_down", "right"),
            travel=True,
            phase="ledge",
            ledge_token=7,
            ledge_step_x=448,
            ledge_landing=[448, 528],
            ledge_dest=423,
        )

    _run_frame(policy, pipe, ok_row, object(), 1.0, between=emit_ok_ledge)
    assert ok_row["action"] == "right"
    assert ok_row["reason"] == "ledge_hop_down"
    assert pipe.route.phase == "ledge"
    assert ok_row["patrol_bounds"]["reason"] == "ledge_ok"

    # Unsafe ledge crossing turn margin (lip at +144 px = +9.0 mm -> 59.0 > 58.5).
    pipe.route.phase = "combat"
    pipe.route.ledge.active = False
    pipe.route.ledge.attempts = 0
    pipe.route.ledge_feedback.pending = None
    bad_row = _row("wait", "empty", x=500, feet=363)

    def emit_bad_ledge(p, r):
        p.route.phase = "ledge"
        p.route.ledge.active = True
        p.route.ledge.attempts = 1
        p.route.ledge_feedback.pending = SimpleNamespace(token=8)
        r.update(
            command("right", "ledge_hop_up", "right"),
            travel=True,
            phase="ledge",
            ledge_token=8,
            ledge_step_x=544,
            ledge_landing=[544, 624],
            ledge_dest=320,
        )

    _run_frame(policy, pipe, bad_row, object(), 1.1, between=emit_bad_ledge)
    assert bad_row["action"] == "pause"
    assert bad_row["reason"] == "bounds_ledge_blocked"
    assert bad_row["travel"] is False
    assert bad_row["phase"] == "combat"
    assert "ledge_token" not in bad_row
    assert pipe.route.phase == "combat"
    assert pipe.route.ledge.attempts == 0
    assert pipe.route.ledge_feedback.pending is None
    pipe.route.ledge.reset_active.assert_called_once()
    pipe.route.ledge_feedback.clear_approaches.assert_called_once()

    # Cross-layer ledge blocked even when horizontally inside bounds.
    tall_row = _row("wait", "empty", x=500, feet=363)

    def emit_tall_ledge(p, r):
        p.route.phase = "ledge"
        p.route.ledge.active = True
        p.route.ledge.attempts = 1
        r.update(
            command("right", "ledge_hop_down", "right"),
            travel=True,
            phase="ledge",
            ledge_token=9,
            ledge_step_x=432,
            ledge_landing=[432, 512],
            ledge_dest=460,  # +97 px -> +6.06 mm > same_layer_y_px=5
        )

    _run_frame(policy, pipe, tall_row, object(), 1.2, between=emit_tall_ledge)
    assert tall_row["action"] == "pause"
    assert tall_row["patrol_bounds"]["reason"] == "ledge_off_layer"

    # Unverified ledge (missing ledge_step_x) blocked.
    unv_row = _row("wait", "empty", x=500, feet=363)

    def emit_unverified(p, r):
        p.route.phase = "ledge"
        p.route.ledge.active = True
        p.route.ledge.attempts = 1
        r.update(command("right", "ledge_hop_up", "right"), travel=True, phase="ledge", ledge_token=10)

    _run_frame(policy, pipe, unv_row, object(), 1.3, between=emit_unverified)
    assert unv_row["action"] == "pause"
    assert unv_row["patrol_bounds"]["reason"] == "ledge_unverified"


def test_enforce_without_matching_prepare_fails_safe():
    policy = BoundedPatrol(_FakeReader(), _sample(50.0, 86.5), _bounds(), SETTINGS)
    pipe = _make_pipe()
    row = _row("right", "explore", "right")
    policy.enforce(pipe, row, 2.0)
    assert row["action"] == "pause"
    assert row["reason"] == "bounds_unprepared"
    assert row["patrol_bounds"]["allowed"] == []


def test_ledge_approach_outward_and_bad_candidate_landing_rolled_back():
    reader = _FakeReader([_sample(58.5, 86.5)])  # near_right: allowed=["left"]
    policy = BoundedPatrol(reader, _sample(50.0, 86.5), _bounds(40.0, 60.0, 86.5, 2.0), SETTINGS)
    pipe = _make_pipe()
    pipe.scene.offset = (100.0, 0.0)

    row = _row("pause", "narrow_support", x=500, feet=363)

    def emit_outward_approach(p, r):
        r.update(
            command("right", "ledge_approach", "right"),
            travel=True,
            ledge_token=21,
            ledge_step_x=432,
            ledge_candidate={"landing": [532, 612]},
        )

    _run_frame(policy, pipe, row, object(), 1.0, between=emit_outward_approach)
    assert row["action"] == "pause"
    assert row["reason"] == "bounds_ledge_blocked"
    assert row["travel"] is False
    assert row["patrol_bounds"]["reason"] == "ledge_blocked_right"
    pipe.route.ledge._clear_pending.assert_called_once()
    pipe.route.ledge_feedback.clear_approaches.assert_called_once()

    # Inside bounds, await_ledge pause stays undisturbed.
    reader.set_next(_sample(50.0, 86.5))
    pipe.route.phase = "ledge"
    wait_ledge = _row("pause", "await_ledge", travel=True, phase="ledge")
    _run_frame(policy, pipe, wait_ledge, object(), 1.1)
    assert wait_ledge["action"] == "pause"
    assert wait_ledge["reason"] == "await_ledge"
    assert wait_ledge["patrol_bounds"]["reason"] == "await_ledge"

    # Leftward ledge_approach whose lip is inside limit_l=41.5 but landing ends strictly right? Impossible;
    # test lip just outside limit_l (40.5 < 41.5) while player is at x=50.0.
    pipe.route.phase = "combat"
    pipe.route.ledge._clear_pending.reset_mock()
    bad_left = _row("wait", "empty", x=500, feet=363)

    def emit_left_outside(p, r):
        r.update(
            command("left", "ledge_approach", "left"),
            travel=True,
            ledge_token=22,
            ledge_step_x=248,  # 400 - 152 px = -9.5 mm -> 40.5 < 41.5
            ledge_candidate={"landing": [248, 348]},
        )

    _run_frame(policy, pipe, bad_left, object(), 1.2, between=emit_left_outside)
    assert bad_left["action"] == "pause"
    assert bad_left["patrol_bounds"]["reason"] == "ledge_blocked_left"
    pipe.route.ledge._clear_pending.assert_called_once()


def test_excavation_jump_apex_is_not_a_landing_or_a_lower_floor():
    reader = _FakeReader([_sample(55, 139.5)])
    policy = BoundedPatrol(reader, _sample(50, 145.5), _bounds(25, 130, 145.5, 2),
                           dict(SETTINGS, jump_rise_px=6))
    pipe = _make_pipe()
    apex = _row("pause", "await_support")
    apex["platform"] = None
    _run_frame(policy, pipe, apex, object(), 1.)
    assert apex["reason"] == "await_support" and policy.recover_since is None
    reader.set_next(_sample(55, 139.5))
    landed = _row()
    _run_frame(policy, pipe, landed, object(), 1.1)
    assert landed["reason"] == "bounds_off_layer"
    reader.set_next(_sample(55, 151.5))
    lower = _row()
    lower["platform"] = None
    _run_frame(policy, pipe, lower, object(), 1.2)
    assert lower["reason"] == "bounds_off_layer"


def test_map_review_pause_then_recover_or_stop():
    reader = _FakeReader(same_map=False)
    cfg = dict(SETTINGS, map_review=dict(confirm_sec=1., same_title_grace_sec=3.))
    pb = BoundedPatrol(reader, _sample(), _bounds(), cfg)
    pipe = _make_pipe()
    for at in (1., 1.6):
        row = _row("attack", "direct", eligible=True, supply="potion_hp")
        _run_frame(pb, pipe, row, None, at)
        assert row["action"] == "pause" and row["reason"] == "map_review"
        assert not row["eligible"] and not row["supply"] and not pipe.stop_reason
    reader.default_same_map = True
    row = _run_frame(pb, pipe, _row("right", "explore"), None, 1.7)
    assert row["action"] == "right"
    reader.default_same_map = False
    _run_frame(pb, pipe, _row("right", "explore"), None, 2.1)
    assert not pipe.stop_reason
    _run_frame(pb, pipe, _row("right", "explore"), None, 3.2)
    assert pipe.stop_reason == "patrol_bounds_map_mismatch"


def test_registered_map_review_never_reuses_coordinates_or_reads_canvas_as_title():
    reader = _FakeReader([None])
    reader.is_route_map = True
    reader.trace = dict(reason="map_mismatch", title_changed_pixels=2)
    cfg = dict(SETTINGS, map_review=dict(confirm_sec=1., same_title_grace_sec=3.))
    pb = BoundedPatrol(reader, _sample(), _bounds(), cfg)
    pipe = _make_pipe()
    row = _run_frame(pb, pipe, _row("attack", "direct", eligible=True, supply="potion_mp"), None, 1.)
    assert reader.calls == 1 and pb.review.pending is None
    assert row["action"] == "pause" and row["reason"] == "map_review"
    assert row["minimap_terrain"]["title_changed_pixels"] == 2
    assert not row["eligible"] and not row["supply"] and not pipe.stop_reason
    reader.trace = dict(reason="ok")
    reader.set_next(_sample())
    _run_frame(pb, pipe, _row("right", "explore"), None, 1.6)
    assert pb.review.start is None and not pipe.stop_reason
    reader.set_next(None)
    reader.trace = dict(reason="map_mismatch")
    _run_frame(pb, pipe, _row("right", "explore"), None, 3.)
    reader.trace = dict(reason="terrain_ambiguous")
    row = _run_frame(pb, pipe, _row("attack", "direct"), None, 3.7)
    assert row["reason"] == "map_review" and not pipe.stop_reason
    _run_frame(pb, pipe, _row("right", "explore"), None, 4.1)
    assert pipe.stop_reason == "patrol_bounds_map_mismatch"


@pytest.mark.parametrize("readback,limit", [("Tunnel I", 3.), ("Tunnel II", 1.), (None, 1.)])
def test_title_review_does_not_authorize_or_reuse_old_result(monkeypatch, readback, limit):
    from src.decision.map_review import MapReview
    from src.vision import map_title_ocr
    review = MapReview(dict(confirm_sec=1., same_title_grace_sec=3.))
    monkeypatch.setattr(map_title_ocr, "read_title", Mock(side_effect=["Tunnel I", readback]))
    crop = SimpleNamespace(shape=(100, 200, 3))
    assert not review.check(crop, crop, 0)[0]
    review.last.result(timeout=1)
    assert not review.check(None, None, limit-.1)[0]
    assert review.check(None, None, limit)[0]
    review.clear()
    assert review.check(None, None, 10)[1]["limit"] == 1.


def test_scene_loop_keeps_actual_stop_packet():
    from src.decision.scene_loop import SceneLoop
    pipe = Mock(stop_reason="patrol_bounds_map_mismatch")
    pipe.step.return_value = dict(reason=pipe.stop_reason, map_review=dict(elapsed=1.1))
    ex = Mock(hp_min=25)
    ex.stopped.is_set.return_value = False
    loop = SceneLoop(ex, pipe, lambda _: 80, Mock())
    frame = object()
    loop.frames.put((42, 5., frame))
    loop.decide()
    details, image = loop.incidents["incident"]
    assert image is frame and details["frame"] == 42 and details["map_review"]["elapsed"] == 1.1
    assert not loop.rows and loop.intents.empty()


def test_extended_marker_grace_does_not_extend_unlocated_attack():
    reader = _FakeReader()
    pb = BoundedPatrol(reader, _sample(), _bounds(), dict(SETTINGS, lost_timeout_sec=3., lost_attack_sec=1.))
    pipe = _make_pipe()
    _run_frame(pb, pipe, _row(), None, 1.)
    reader.set_next(None)
    for at, action in [(2., "attack"), (3.1, "pause"), (4.9, "pause"), (5., "pause")]:
        row = _run_frame(pb, pipe, _row("attack", "direct", "right", eligible=True), None, at)
        assert row["action"] == action
        assert bool(pipe.stop_reason) == (at == 5.)
