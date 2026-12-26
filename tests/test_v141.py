"""Offline tests for V0.14.1 run-local exploration memory."""
from unittest.mock import Mock

import pytest
import yaml

from src.decision.rope_trip import Rope
from src.decision.v09 import ROOT, command
from src.decision.v13 import Route
from src.decision.v131 import LowerFloor
from tools import trial_v14, trial_v141


def make_pipe(strategy="auto"):
    profile = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    pipe = trial_v141.variant()[0](profile, (500, 610), Mock(waiting=False), executing=False, floor_strategy=strategy)
    pipe.discovery.active_poses = pipe.probe.poses
    pipe.targets = Mock(return_value=[])
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0, 180)
    pipe.route.phase, pipe.route.until, pipe.route.home = "combat", 180, 600
    pipe.route.vision.find = Mock(return_value=[])
    pipe.route.vision.tail_visible = Mock(return_value=False)
    return pipe


def tick(pipe, at, x=500, feet=600, *, choice=None, left=0, right=1300):
    _, dy = pipe.scene.offset
    row = dict(
        position=(x, feet + 10),
        facing="right",
        platform=dict(left=left, right=right, feet=feet, x=x),
        **(choice or command("wait", "empty")),
    )
    pipe.route.step(pipe, row, None, at)
    if pipe.route.phase == "combat":
        pipe.search.step(row, at, pipe.scene.offset, lambda ref: pipe.targets(None, ref))
    return row


def clear_and_choose(pipe, at, x=500, feet=600):
    tick(pipe, at, x, feet)
    return tick(pipe, at + 0.4, x + 60, feet)


def adopt_climb(pipe, at, origin=600, dest=420, offset=(20, 30)):
    trip = pipe.route
    pipe.scene.offset = offset
    trip.origin_world_feet = origin
    trip.switch_dir = "up"
    trip.recovering = False
    row = dict(platform=dict(left=0, right=1300, x=500, feet=dest + offset[1]))
    trip._adopt(pipe, row, at, "switch_landed")
    return row


def adopt_drop(pipe, at, origin=420, dest=600, offset=(15, 25), reason="drop_landed"):
    trip = pipe.route
    pipe.scene.offset = offset
    trip.origin_world_feet = origin
    row = dict(platform=dict(left=0, right=1300, x=500, feet=dest + offset[1]))
    trip._adopt(pipe, row, at, reason)
    return row


def test_climb_up_blocks_immediate_return_drop_and_expires(monkeypatch):
    pipe = make_pipe()
    trip = pipe.route
    slop = pipe.search.options["floor_slop_px"]
    retry = trip.drop_cfg["drop_retry_sec"]
    hint = Mock(return_value=True)
    down_rope = Rope(200, 460, 640)
    monkeypatch.setattr(trial_v141, "lower_floor_hint", hint)
    monkeypatch.setattr(
        trial_v141,
        "discover_lower_floors",
        lambda *a: [LowerFloor(600 + slop, 2, ((100, 900),), ((100, 900),))],
    )
    monkeypatch.setattr(trial_v141, "connections", lambda *a: [(Route("down", 180, 600, 2), down_rope)])

    adopt_climb(pipe, 1.0, origin=600, dest=420, offset=(20, 30))
    assert trip.travel_bias == "up" and 600 in trip.avoid_down

    # Camera shifted before exploring the upper floor.
    pipe.scene.offset = (50, 80)
    row = clear_and_choose(pipe, 2.0, feet=420 + 80)
    assert trip.travel_bias is None
    assert trip.phase == "combat"
    assert row["drop_suppressed"] == "recent_cleared"
    assert row["reason"] == "explore"
    hint.assert_called_once()

    # After drop_retry_sec elapses, the lower floor is no longer suppressed.
    row = clear_and_choose(pipe, 1.0 + retry + 0.1, feet=420 + 80)
    assert trip.phase == "drop" and row["reason"] == "drop_jump"
    assert 600 not in trip.avoid_down


def test_climb_up_still_drops_to_different_lower_floor(monkeypatch):
    pipe = make_pipe()
    trip = pipe.route
    slop = pipe.search.options["floor_slop_px"]
    monkeypatch.setattr(trial_v141, "lower_floor_hint", lambda *a: True)
    monkeypatch.setattr(trial_v141, "connections", lambda *a: [])
    monkeypatch.setattr(
        trial_v141,
        "discover_lower_floors",
        lambda *a: [
            LowerFloor(600, 2, ((100, 900),), ((100, 900),)),
            LowerFloor(600 + slop + 40, 1, ((100, 900),), ((100, 900),)),
        ],
    )
    adopt_climb(pipe, 1.0, origin=600, dest=420, offset=(0, 20))
    row = clear_and_choose(pipe, 2.0, feet=420 + 20)
    assert trip.phase == "drop" and row["drop_dest"] == 600 + slop + 40


def test_drop_down_requires_confirmed_new_target_or_expiry_to_reclimb(monkeypatch):
    pipe = make_pipe()
    trip = pipe.route
    retry = trip.options["retry_sec"]
    up_rope = Rope(220, 445, 625)
    monkeypatch.setattr(trial_v141, "lower_floor_hint", lambda *a: False)
    seen = []
    monkeypatch.setattr(trial_v141, "connections", lambda *a: list(seen))

    adopt_drop(pipe, 1.0, origin=420, dest=600, offset=(15, 25))
    assert trip.travel_bias is None and 420 in trip.avoid_up

    # First sighting alone does not immediately climb back up.
    seen[:] = [(Route("up", 205, 420, 1), up_rope)]
    row = clear_and_choose(pipe, 2.0, feet=625)
    assert trip.phase == "combat" and row["reason"] == "explore"
    assert 420 in trip.reclimb_seen

    # A blank scan clears the pending confirmation.
    seen[:] = []
    clear_and_choose(pipe, 3.0, feet=625)
    assert not trip.reclimb_seen

    # A single sighting after combat preemption still does not climb immediately.
    seen[:] = [(Route("up", 205, 420, 1), up_rope)]
    clear_and_choose(pipe, 4.0, feet=625)
    assert 420 in trip.reclimb_seen
    tick(pipe, 4.5, feet=625, choice=command("wait", "cooldown"))
    assert not trip.reclimb_seen

    # Two distinct scans with floor_slop camera drift confirm the new target.
    seen[:] = [(Route("up", 205, 420, 1), up_rope)]
    clear_and_choose(pipe, 5.0, feet=625)
    assert trip.phase == "combat"
    seen[:] = [(Route("up", 205, 430, 1), up_rope)]
    row = clear_and_choose(pipe, 6.0, feet=625)
    assert trip.phase == "switch" and row["switch_direction"] == "up"

    # Once retry_sec expires, a single sighting climbs back immediately.
    trip.phase = "combat"
    trip.avoid_up = {420: 1.0 + retry}
    trip.reclimb_seen.clear()
    trip.next_switch_scan = float("-inf")
    seen[:] = [(Route("up", 205, 420, 1), up_rope)]
    row = clear_and_choose(pipe, 1.0 + retry + 0.1, feet=625)
    assert trip.phase == "switch" and row["switch_direction"] == "up"


def test_drop_down_allows_immediate_other_floor(monkeypatch):
    pipe = make_pipe()
    trip = pipe.route
    monkeypatch.setattr(trial_v141, "lower_floor_hint", lambda *a: False)
    up_prev = Rope(220, 445, 625)
    up_other = Rope(420, 285, 625)
    monkeypatch.setattr(
        trial_v141,
        "connections",
        lambda *a: [(Route("up", 205, 420, 1), up_prev), (Route("up", 405, 260, 1), up_other)],
    )
    adopt_drop(pipe, 1.0, origin=420, dest=600, offset=(15, 25))
    row = clear_and_choose(pipe, 2.0, feet=625)
    assert trip.phase == "switch" and row["switch_dest"] == 260


def test_upward_bias_prefers_reachable_up_and_exits_when_blocked_or_empty(monkeypatch):
    pipe = make_pipe()
    trip = pipe.route
    hint = Mock(return_value=True)
    up_rope = Rope(220, 260, 440)
    monkeypatch.setattr(trial_v141, "lower_floor_hint", hint)
    monkeypatch.setattr(
        trial_v141,
        "connections",
        lambda *a: [(Route("up", 200, 240, 1), up_rope)],
    )
    adopt_climb(pipe, 1.0, origin=600, dest=420, offset=(20, 20))
    row = clear_and_choose(pipe, 2.0, feet=440)
    assert trip.phase == "switch" and row["switch_dest"] == 240
    assert row["explore_bias"] == "up"
    hint.assert_not_called()

    # Blocked or count=0 upward routes exit the upward bias and continue exploring.
    trip.phase = "combat"
    trip.travel_bias = "up"
    trip.next_switch_scan = float("-inf")
    trip.blocked[(200, 240)] = 20.0
    monkeypatch.setattr(trial_v141, "discover_lower_floors", lambda *a: [])
    row = clear_and_choose(pipe, 3.0, feet=440)
    assert trip.travel_bias is None and trip.phase == "combat" and row["reason"] == "explore"

    trip.blocked.clear()
    trip.travel_bias = "up"
    trip.next_switch_scan = float("-inf")
    monkeypatch.setattr(
        trial_v141,
        "connections",
        lambda *a: [(Route("up", 200, 240, 0), up_rope)],
    )
    clear_and_choose(pipe, 4.0, feet=440)
    assert trip.travel_bias is None and trip.phase == "combat"


def test_relocalize_clears_memory_and_preserves_v14_contracts(monkeypatch):
    pipe = make_pipe()
    trip = pipe.route
    trip.travel_bias = "up"
    trip.avoid_down[600] = 99.0
    trip.avoid_up[420] = 99.0
    trip.reclimb_seen[420] = 1.0
    monkeypatch.setattr("tools.trial_v132.locate", lambda *a: (500, 610))
    pipe._relocalize(None, 5.0)
    assert isinstance(pipe.route, trial_v141.MemoryTrip)
    assert pipe.route.travel_bias is None
    assert not pipe.route.avoid_down and not pipe.route.avoid_up and not pipe.route.reclimb_seen

    same = make_pipe("same")
    same.route._choose_passage = Mock()
    assert clear_and_choose(same, 0.0)["reason"] == "explore"
    same.route._choose_passage.assert_not_called()

    assert pipe.version == "0.14.1"
    assert pipe.v10_cfg["floor_switch"]["min_combat_after_switch"] == 0
    assert trial_v141.DEFAULT_SECONDS == trial_v14.DEFAULT_SECONDS
    assert trial_v141.main is trial_v14.main
    assert trial_v141.variant()[2] is trial_v14.TailImages
    with pytest.raises(ValueError):
        make_pipe("invalid")
    pipe.route.step(pipe, {}, None, 180)
    assert pipe.stop_reason == "deadline"


@pytest.mark.parametrize("action,reason", [
    ("attack", "direct"), ("wait", "cooldown"), ("wait", "await_target"),
    ("wait", "unconfirmed"), ("left", "approach"), ("pause", "unavailable"),
])
def test_combat_or_recovery_preempts_memory_exploration(action, reason):
    pipe = make_pipe()
    pipe.route.reclimb_seen[420] = 1.0
    row = tick(pipe, 1.1, choice=command(action, reason))
    assert (row["action"], row["reason"]) == (action, reason)
    assert not pipe.route.reclimb_seen


def test_memory_factory_preserves_execution_and_isolates_feedback_per_run():
    from tests.test_close_throw import _load_profile, _make_executor

    profile = _load_profile()
    planner, actor, _ = trial_v141.variant()
    pipe = planner(profile, (500, 373), Mock(waiting=False), executing=False, floor_strategy="same")
    executor, _ = _make_executor(actor, pipe, profile)
    assert isinstance(pipe, trial_v141.MemoryPlatform)
    assert isinstance(executor, trial_v14.PriorityExecutor)
    other = trial_v141.variant()[0]
    for name in ("strikes", "shot_events", "feed_events", "local_events",
                 "explore_events", "ledge_events", "move_lease"):
        channel = planner.keywords[name]
        assert channel is actor.keywords[name] and channel is not other.keywords[name]
    for name in ("feed_events", "local_events", "explore_events", "ledge_events", "move_lease"):
        assert getattr(pipe, name) is getattr(executor, name) is planner.keywords[name]
    assert pipe.search.explore_events is executor.explore_events
    assert pipe.policy.feedback.events is executor.shot_events
    assert pipe.policy.strikes is executor.strikes
