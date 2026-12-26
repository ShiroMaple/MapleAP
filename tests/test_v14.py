"""Fresh-frame priorities, with no capture backend or real input."""
from unittest.mock import Mock

import pytest
import yaml

from src.decision.v09 import ROOT, command
from tools import trial_v132, trial_v14


def make_pipe(strategy="auto", baseline=False, *, profile=None):
    if profile is None:
        profile = yaml.safe_load((ROOT/"config/profiles/mscw.yaml").read_text())
    module = trial_v132 if baseline else trial_v14
    opts = {} if baseline else dict(floor_strategy=strategy)
    pipe = module.variant()[0](profile, (500, 610), Mock(waiting=False), executing=False, **opts)
    pipe.discovery.active_poses = pipe.probe.poses
    pipe.targets = Mock(return_value=[])
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0, 120)
    pipe.route.phase, pipe.route.until, pipe.route.home = "combat", 120, 600
    return pipe


def tick(pipe, at, x=500, *, choice=None, left=0, right=1300):
    row = dict(position=(x, 610), facing="right",
               platform=dict(left=left, right=right, feet=600, x=x),
               **(choice or command("wait", "empty")))
    pipe.route.step(pipe, row, None, at)
    if pipe.route.phase == "combat":
        pipe.search.step(row, at, pipe.scene.offset, lambda ref: pipe.targets(None, ref))
    return row


def test_first_clear_moves_without_wait_and_keeps_baseline():
    old = make_pipe(baseline=True)
    new = make_pipe()
    assert tick(old, 0)["action"] == "wait"
    old.targets.assert_not_called()
    assert tick(new, 0)["reason"] == "explore"
    assert tick(new, .05)["action"] == "right"
    new.targets.assert_called_once()
    assert old.v10_cfg["floor_switch"]["min_combat_after_switch"] == 2


@pytest.mark.parametrize("action,reason", [
    ("attack", "direct"), ("wait", "cooldown"), ("wait", "await_target"),
    ("wait", "unconfirmed"), ("left", "approach"), ("pause", "unavailable"),
])
def test_combat_or_recovery_preempts_search(action, reason):
    pipe = make_pipe()
    pipe.targets.return_value = [100]
    assert tick(pipe, 0)["action"] == "left"
    assert tick(pipe, .06)["reason"] == "distant"
    row = tick(pipe, .11, choice=command(action, reason))
    assert (row["action"], row["reason"]) == (action, reason)
    assert pipe.search.goal is None
    pipe.targets.assert_called_once()


def test_floor_scan_can_steer_but_never_attack_or_switch():
    pipe = make_pipe()
    pipe.route._choose_passage = Mock()
    pipe.targets.side_effect = [[], [110], [300]]
    assert tick(pipe, 0)["action"] == "right"
    distant = tick(pipe, .4, 550)
    assert distant["action"] == "left" and not distant["eligible"]
    assert tick(pipe, .8, 480)["action"] == "left"
    pipe.route._choose_passage.assert_not_called()


def test_auto_requires_new_view_and_clears_evidence_on_combat(monkeypatch):
    hint = Mock(return_value=True)
    monkeypatch.setattr("src.decision.v132.lower_floor_hint", hint)
    pipe = make_pipe()
    tick(pipe, 0)
    assert tick(pipe, 5)["reason"] == "explore"
    tick(pipe, 5.1, choice=command("wait", "cooldown"))
    assert tick(pipe, 5.2, 550)["reason"] == "explore"
    hint.assert_not_called()
    assert tick(pipe, 5.6, 600)["reason"] == "drop_jump"
    assert tick(pipe, 5.7, 610)["reason"] == "await_drop"
    hint.assert_called_once()


@pytest.mark.parametrize("strategy,ready", [("same", True), ("auto", False), ("auto", True)])
def test_no_passage_keeps_patrolling(strategy, ready):
    pipe = make_pipe(strategy)
    if not ready:
        pipe.discovery.active_poses = ()
    pipe.route._choose_passage = Mock()
    for at, x in [(0, 500), (.4, 580), (.5, 600)]:
        assert tick(pipe, at, x)["reason"] == "explore"
    assert pipe.route._choose_passage.call_count == int(strategy == "auto" and ready)


def test_edge_turn_continues_after_both_ends_and_deadline_is_preserved():
    pipe = make_pipe("same")
    pipe.search.visited.add("left")
    pipe.search.direction = "right"
    for i in range(pipe.search.options["edge_frames"]):
        assert tick(pipe, i/20, 1200)["reason"] == "edge_guard"
    assert tick(pipe, .3, 1200)["action"] == "left"
    pipe.scene.pending_since = 1
    assert tick(pipe, 1)["reason"] == "camera_recovery"
    pipe.route.step(pipe, {}, None, 120)
    assert pipe.stop_reason == "deadline"


def test_unplanned_hang_requires_visible_back_then_rebinds_after_landing():
    pipe = make_pipe("same")
    def observe(at, facing, floor=False):
        row = dict(position=(500, 510), facing=facing, platform=None, **command("wait", "empty"))
        if floor:
            row["platform"] = dict(left=0, right=1300, feet=500, x=500)
        pipe.route.step(pipe, row, None, at)
        return row
    assert observe(.1, "back")["action"] == "pause"
    assert observe(.2, "back")["action"] == "pause"
    assert observe(.3, "back", True)["action"] == "up"
    assert observe(.4, None)["action"] == "pause"
    assert observe(.5, "left", True)["action"] == "pause"
    assert observe(.6, "left", True)["action"] == "pause"
    assert observe(.7, "left", True)["reason"] == "hang_landed"
    assert pipe.route.home == 500 and pipe.search.level is None
    assert observe(.9, "left", True)["action"] == "wait"


def test_hang_timeout_is_latched():
    from src.decision.hang_recovery import HangRecovery
    recovery = HangRecovery(2, 12)
    assert recovery.step(0, True, False, 100) == "confirm_hang"
    assert recovery.step(.1, True, False, 100) == "climb"
    assert recovery.step(12, True, False, 100) == "hang_timeout"
    assert recovery.step(13, True, False, 100) == "hang_timeout"


@pytest.mark.parametrize("heights", [(600, 628, 656), (656, 628, 600)])
def test_bound_ramp_tracks_both_directions_without_flattening_combat_height(heights):
    from src.scene.support import RampSupport, Support
    import numpy as np

    pipe = make_pipe("same")
    pipe.route.home = pipe.search.level = heights[0]
    original = Support(vars(pipe.scene.support.cfg), [])
    pipe.scene.support = RampSupport(original, dict(score=.8, detail_gain=1, rise=56,
        tolerance=4, run=[0, 80], anchors=[-20, 100], top=0), np.eye(10, dtype=np.uint8))
    for i, feet in enumerate(heights):
        pipe.scene.support.levels = (600, 656)
        row = dict(position=(500, feet+10), facing="right",
                   platform=dict(left=0, right=1300, feet=feet, x=500),
                   **command("wait", "empty"))
        pipe.route.step(pipe, row, None, i/20)
        pipe.search.step(row, i/20, pipe.scene.offset, lambda ref: [])
        assert row["reason"] == "explore" and row["platform"]["feet"] == feet
        assert pipe.route.home == pipe.search.level == feet and not pipe.search.fault
    pipe.scene.support.levels = None
    row["platform"]["feet"] = heights[0]
    pipe.route.step(pipe, row, None, 1)
    assert row["reason"] == "confirm_landing"


def visible_tick(pipe, at, left=96, right=950, choice=None):
    import numpy as np

    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    row = dict(position=(500, 610), facing="right",
               platform=dict(left=left, right=right, feet=600, x=500),
               **(choice or command("wait", "empty")))
    pipe.route.step(pipe, row, frame, at)
    pipe.search.step(row, at, pipe.scene.offset, None)
    return row


def test_single_floor_waits_through_scan_gaps_and_resumes_on_spawn():
    pipe = make_pipe("same")
    pipe.search.executing = True
    pipe.visible_targets = Mock(side_effect=[[], [], [940]])
    for at in (0, .1, 30, 30.1):
        row = visible_tick(pipe, at)
        assert (row["action"], row["reason"], row["side"]) == ("wait", "await_spawn", None)
    assert pipe.visible_targets.call_count == 2 and not pipe.search.fault
    row = visible_tick(pipe, 30.5)
    assert row["action"] == "right" and row["reason"] == "distant" and not row["eligible"]
    assert visible_tick(pipe, 30.55, choice=command("attack", "direct", "left"))["action"] == "attack"


def test_wait_requires_both_edges_and_single_floor():
    pipe = make_pipe("same")
    pipe.visible_targets = Mock(return_value=[])
    assert visible_tick(pipe, 0)["reason"] == "await_spawn"
    assert visible_tick(pipe, .05, left=0)["reason"] == "explore"
    assert visible_tick(pipe, .1, right=1366)["reason"] == "explore"
    pipe.scene.support.bounds.append((0, 950))
    assert visible_tick(pipe, .2)["reason"] == "explore"
    pipe.scene.support.bounds.clear()
    pipe.scene.support.ignore = [(930, 540, 1080, 660)]
    assert visible_tick(pipe, .3)["reason"] == "explore"
    assert visible_tick(make_pipe("auto"), 0)["reason"] == "explore"


def test_visible_ramp_scan_covers_both_levels_and_rejects_buried():
    from src.scene.surface import Surface
    import numpy as np

    pipe = make_pipe("same")
    pipe.corner = None
    floor = Surface(150, 950, 400, 480, 520, 56)
    left = max(0, floor.left - max(p[3] for p in pipe.discovery.active_poses))
    top = floor.top - pipe.cfg["search"]["scan_height"]
    pipe.probe.detect = Mock(return_value=[
        dict(box=[x-left-20, y-top-40, x-left+20, y-top])
        for x, y in [(230, 520), (440, 548), (880, 576), (725, 640), (100, 520)]])
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    assert pipe.visible_targets(frame, floor) == [230, 440, 880]


def test_wait_releases_held_move_and_keeps_buffs_and_potions():
    from tests.test_trial_buffs import make_actor
    ex, keys = make_actor("jump+a")
    ex.held, ex.press_row, ex.until = "right", {}, 1.
    row = dict(phase="combat", time=0., facing="left", platform=dict(x=500, left=96, right=950),
               **command("wait", "await_spawn"))
    ex.publish(row, Mock())
    keys.key_up.assert_called_once_with("right")
    assert ex.held is None
    assert ex.apply(row, 0., 90) == "buff_haste"
    ex.clock.return_value = .1
    urgent = dict(row, time=.1, supply="potion_hp")
    ex.publish(urgent, Mock())
    assert ex.apply(urgent, .1, 55) == "potion_hp"


def test_visible_scan_corner_only_guides_to_observed_boundary():
    import numpy as np
    from src.scene.surface import Surface

    pipe = make_pipe("same")
    floor = Surface(96, 950, 400, 480, 520, 56)
    pipe.corner_hit = Mock(return_value=None)
    top = floor.top - pipe.cfg["search"]["scan_height"]
    pipe.probe.detect = Mock(return_value=[dict(species=pipe.corner["species"],
        box=[18, 470-top, 82, 520-top])])
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    assert pipe.visible_targets(frame, floor) == [floor.left]
    assert floor.left == 96


def test_drop_approach_requires_clear_view_and_two_frames_and_yields_to_mobs():
    pipe = make_pipe("same")
    pipe.visible_targets = Mock(side_effect=[[], [940]])
    pipe.search.drops.detect = Mock(return_value=[280])
    assert visible_tick(pipe, 0)["reason"] == "await_spawn"
    move = visible_tick(pipe, .05)
    assert move["reason"] == "approach_drop" and move["action"] == "left"
    assert not move["eligible"] and move["drop_x"] == 280
    assert visible_tick(pipe, .4)["reason"] == "distant"
    assert pipe.search.pickup.goal is None
    assert visible_tick(pipe, .45, choice=command("attack", "direct", "left"))["action"] == "attack"
    assert visible_tick(pipe, .5, left=0)["reason"] == "explore"
    assert pipe.search.drops.detect.call_count == 2


def test_drop_at_edge_or_reached_is_not_chased_repeatedly():
    pickup = make_pipe("same").search.pickup
    def step(at, x, offset=0, points=(250,)):
        ref = dict(left=100+offset, right=950+offset, x=x+offset)
        return pickup.step([p+offset for p in points], ref, offset, 120, at)

    assert step(0, 500) is None
    assert step(.1, 480, 20) == ("left", 270)
    assert step(.2, 260) is None
    assert step(.4, 380) is None
    assert step(.6, 450) is None
    assert step(2, 480, points=()) is None
    assert step(2.1, 490, points=(102,)) is None
    assert step(2.2, 210, points=(102,)) is None
    assert step(2.3, 490, points=(102,)) is None
    assert step(2.5, 480, points=(890,)) is None
    assert step(2.6, 490, points=(890,)) == ("right", 890)
    assert step(2.7, 495, points=()) is None
