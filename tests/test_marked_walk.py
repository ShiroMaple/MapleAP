"""User-marked walking overrides visual terrain, never the input guards."""
from unittest.mock import Mock

import numpy as np
import pytest

from tests.test_bounded_patrol import _sample, _row, _run_frame
from tests.test_patrol_interval import interval
from tests.test_ramp_lease import _make_pair


@pytest.mark.parametrize("strategy", ["same", "paired"])
@pytest.mark.parametrize("reason", ["edge_guard", "await_support", "narrow_support"])
def test_marked_held_across_occlusion_and_release_on_missing_marker(reason, strategy):
    clock = Mock(return_value=1.04)
    pipe, ex, keys, _, _ = _make_pair(clock_fn=clock)
    pipe.floor_strategy = strategy
    pb = pipe.patrol_bounds = interval()
    pipe.patrol_lease_allowed = pb.allow_lease
    frame = np.zeros((796, 1366, 3), np.uint8)
    for i, expected in enumerate(("right", "hold_right")):
        at = 1 + i*.05
        clock.return_value = at+.04
        row = _row("pause", reason, right=505, time=at, combat_lock=True)
        if i:
            row["platform"] = None
        _run_frame(pb, pipe, row, frame, at)
        assert row["terrain_pause"] == reason and row["marked_walk"] == "right"
        ex.publish(row, Mock())
        assert ex.apply(row, at, 90) == expected
        assert pipe.move_lease.verify_and_renew(pipe, frame, at+.03, clock=clock) == "marked_hold"
    assert keys.key_down.call_count == 1
    pb.reader.set_next(None)
    clock.return_value = 1.13
    assert pipe.move_lease.verify_and_renew(pipe, frame, 1.1, clock=clock) == "patrol_limit"
    assert ex.held is None


@pytest.mark.parametrize("x,y,side", [(48.5, 105, "left"), (54, 105, "left"), (10, 105, "right"),
                                     (34, 112.5, "right"), (34, 113, None), (34, 96, None), (65, 105, None)])
def test_strict_marker_authority(x, y, side):
    pipe = _make_pair()[0]
    pb = interval()
    pb.reader.set_next(_sample(x,y))
    row = _row("pause", "await_support", left=None)
    _run_frame(pb, pipe, row, None, 1)
    assert row.get("marked_walk") == side
    if side:
        assert row["action"] == side


def test_no_override_of_combat_safety_or_small_floor():
    pipe = _make_pair()[0]
    for row in [_row("pause", "late_scan"), _row("attack", "direct", "right", eligible=True),
                _row("pause", "await_support", supply="potion_hp"), _row("wait", "local_hold")]:
        prev = row["action"]
        _run_frame(interval(), pipe, row, None, 1)
        assert "marked_walk" not in row and row["action"] == prev
    row = _row("pause", "await_support", left=None)
    _run_frame(interval(right=42), pipe, row, None, 1)
    assert "marked_walk" not in row


def test_marker_progress_not_camera_drives_stall_even_without_floor():
    pipe = _make_pair()[0]
    pb = interval()
    search = pipe.search
    search.sweep_target = pb.endpoint
    search.options = dict(search.options, stalled_sec=.8, max_leg_sec=6)
    search.explore_events.put(("start", 1, "right", 1., "explore"))
    for at,x in [(1.,34), (1.6,37), (2.2,40), (2.8,40), (3.1,40)]:
        row = _row("pause", "await_support", left=None)
        offset = (int(at*200), 0)
        search.step(row, at, offset, None)
        pb.reader.set_next(_sample(x,105.5))
        _run_frame(pb, pipe, row, None, at)
        assert search.check_stall(row, at, offset) == (at == 3.1)
    assert row["reason"] == "exploration_stalled" and "marked_walk" not in row


@pytest.mark.parametrize("side,dx", [("right", 1), ("left", -1), ("right", 0), ("right", -1)])
def test_registered_sweep_counts_real_progress_without_authorizing_marker_walks(side, dx):
    pipe = _make_pair()[0]
    pb = pipe.patrol_bounds = interval(registered=True)
    search = pipe.search
    search.sweep_target = pb.endpoint = side
    search.options = dict(search.options, stalled_sec=.8, max_leg_sec=1.5)
    search.explore_events.put(("start", 1, side, 1., "explore"))
    advancing = (dx > 0 if side == "right" else dx < 0)
    # A moving camera can report forward screen displacement while the
    # registered point stands still or gets pushed backwards.
    for index, at in enumerate((1., 1.3, 1.6, 1.9, 2.2, 2.5)):
        offset = (0 if advancing else -30 * index, 0)
        row = _row(side, "explore", side, facing=side)
        pb.reader.set_next(_sample(34 + index*dx, 105.5))
        _run_frame(pb, pipe, row, None, at)
        assert "marked_walk" not in row
        if search.check_stall(row, at, offset):
            break
    # Genuine stalls still stop, and progress never resets the whole-leg limit.
    assert at == (2.5 if advancing else 1.9)
    assert row["reason"] == "exploration_stalled"
    assert row["patrol_elapsed"]["stalled"] == (0. if advancing else .9)


@pytest.mark.parametrize("executed", [True, False])
def test_reverse_approach_rebases_patrol_only_on_execution(executed):
    search = _make_pair()[0].search
    search.sweep_target = "right"
    search.options = dict(search.options, stalled_sec=.8, max_leg_sec=6)
    def step(at, x):
        row = _row("right", "explore", marked_walk="right", patrol_progress_px=x*16)
        return search.check_stall(row, at, (0, 0))
    search.explore_events.put(("start", 1, "right", 1., "explore"))
    assert not step(1., 71.5)
    search.explore_events.put(("stop", 1, "right", 1.3, "explore"))
    if executed:
        search.explore_events.put(("start", 2, "left", 1.4, "approach"))
        search.explore_events.put(("stop", 2, "left", 3., "approach"))
    search.explore_events.put(("start", 3, "right", 3., "explore"))
    assert not step(3., 46.5)
    assert step(3.7, 55.5) == (not executed)
