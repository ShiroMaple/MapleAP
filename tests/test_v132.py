from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from src.decision.rope_trip import Rope
from src.decision.v09 import ROOT, command
from src.decision.v13 import connections
from src.decision.v131 import LowerFloor, discover_lower_floors, drop_settings, select_drop_plan
from src.decision.v132 import Ladder, passage_settings
from tools.trial_v131 import DropPlatform
from tools.trial_v132 import PassageExecutor, PassageTrip, variant


@pytest.fixture
def rig():
    profile = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    pipe = variant()[0](profile, (300, 610), Mock(waiting=False), executing=False)
    trip = PassageTrip(pipe.cfg, pipe.v10_cfg, 0, 120)
    pipe.route = trip
    trip.phase, trip.home, trip.until = "combat", 600, trip.deadline
    return pipe, trip


def test_detect_supported_ladder_and_step_only_on_occupied_route(rig):
    pipe, trip = rig
    v = trip.vision
    frame = np.zeros((760, 1000, 3), np.uint8)
    for kind, y, patch in (("head", 300, v.head), ("tail", 470, v.ends[0]),
                           ("step", 540, v.step_patch)):
        ax, ay = v.ladder[kind + "_anchor"]
        h, w = patch.shape
        frame[y-ay:y-ay+h, 300-ax:300-ax+w] = patch[:, :, None]
    ref = dict(left=50, right=900, x=450, feet=600)
    pipe.scene.support.span = Mock(return_value=(190, 800))
    pipe.scene.offset = (50, 10)
    pipe.probe.detect = Mock(return_value=[])
    assert not list(connections(pipe, frame, ref, v))
    ladder = Ladder(300, 300, 470, 540)
    assert v.visible == [ladder]
    assert not v.nearest([Ladder(300, 300, 470)], ref, 64)
    assert not v.nearest([ladder], dict(ref, feet=640), 64)
    assert v.nearest([ladder], dict(ref, feet=540, left=265), 64)
    assert v.nearest([Rope(400, 300, 540)], ref, 64)
    bottom = pipe.cfg["search"]["scan_height"] + pipe.cfg["search"]["floor_slop"]
    pipe.probe.detect.return_value = [dict(box=(450, 0, 500, bottom))]
    [(route, found)] = list(connections(pipe, frame, ref, v))
    assert (route.direction, route.x, route.feet) == ("up", 250, 290)
    assert found.shift(-50, -10) == Ladder(250, 290, 460, 530)
    frame[400:] = 0
    assert not list(connections(pipe, frame, ref, v))
    assert not v.visible


def mount(rig):
    pipe, trip = rig
    ladder = Ladder(300, 300, 470, 540)
    trip.vision.find = Mock(return_value=[ladder])
    trip._mount(pipe, {}, 5, ladder, 300)

    def tick(at, feet=600, facing="right", x=300):
        ref = dict(x=x, left=100, right=900, feet=feet) if feet else None
        row = dict(position=(x, (feet or 400)+10), platform=ref,
                   facing=facing, **command("wait", "empty"))
        trip.step(pipe, row, None, at)
        return row
    return tick


def test_step_is_single_jump_then_grab_and_climb_after_measured_support(rig):
    pipe, trip = rig
    tick = mount(rig)
    assert tick(5.05, x=400)["action"] == "left"
    step = tick(5.2)
    assert step["reason"] == "ladder_step_jump"
    executor = PassageExecutor.__new__(PassageExecutor)
    executor.processing = step
    executor.travel = {"jump": "jump-key", "up": "up-key"}
    assert executor.key_sequence(step["action"]) == ["jump-key"]
    assert tick(5.3)["action"] == tick(5.5, None)["action"] == "pause"
    for t in (5.7, 5.8, 5.9):
        row = tick(t, 540)
        assert row["action"] == "pause"
    assert row["reason"] == "ladder_step_landed"
    executor.processing = tick(6, 540)
    assert executor.processing["reason"] == "mount_up"
    assert executor.key_sequence("grab") == ["up-key", "jump-key"]
    assert tick(6.2, None, "back")["action"] == "up"
    for t in (7, 7.1, 7.2):
        row = tick(t, 300)
    assert row["reason"] == "switch_landed" and trip.home == 300
    assert trip.phase == "combat" and not pipe.stop_reason


def test_missed_step_returns_to_patrol_and_blocks_retry(rig):
    pipe, trip = rig
    tick = mount(rig)
    assert tick(5.1)["reason"] == "ladder_step_jump"
    assert tick(7)["reason"] == "ladder_step_missed"
    assert trip.phase == "combat" and (300, 300) in trip.blocked
    assert not pipe.stop_reason


def test_position_loss_pauses_clears_focus_and_stops_if_unresolved(rig, monkeypatch):
    pipe, trip = rig
    pipe.policy.memory = object()
    monkeypatch.setattr(DropPlatform, "step",
                        lambda *a: dict(position=None, **command("left", "sweep", "left")))
    assert pipe.step(None, 1)["action"] == "pause"
    assert pipe.policy.memory is None and not pipe.stop_reason
    assert pipe.step(None, 1+pipe.recovery.timeout_s)["reason"] == "position_lost"


def test_position_recovery_resets_timeout_and_respects_camera_guard(rig, monkeypatch):
    pipe, _ = rig
    rows = iter([None, (200, 300), None])
    monkeypatch.setattr(DropPlatform, "step",
                        lambda *a: dict(position=next(rows), **command("pause", "observe")))
    assert pipe.step(None, 1)["reason"] == "position_recovery"
    assert pipe.step(None, 1.1)["position_recovered_s"] == .1
    pipe.scene.pending_since = 2
    assert pipe.step(None, 2)["reason"] == "observe"
    assert pipe.lost_at is None


def test_in_place_only_if_flanks_are_joined_and_baseline_unchanged(rig):
    pipe, _ = rig
    old = drop_settings({"profile_name": pipe.profile})
    new = pipe.cfg["drop_down"]
    ref = dict(x=600, left=50, right=1250, feet=500)
    spans = ((50, 280), (1085, 1290))

    def choose(opt, bridge):
        floor = LowerFloor(740, 1, spans, spans[:1], bridge)
        return select_drop_plan([floor], ref, (0, 0), 500, 64, [], 9, opt)

    assert not choose(old, ((50, 1290),)).in_place
    assert not choose(new, ()).in_place
    assert choose(new, ((50, 1290),)).in_place


def test_missing_profile_does_not_use_another_versions_ladder():
    with pytest.raises(ValueError, match="calibration"):
        passage_settings({"profile_name": "unknown"})


@pytest.mark.parametrize("both", [True, False])
def test_flank_retry_needs_both_sides_on_same_row(rig, both):
    pipe, _ = rig
    ref = dict(x=600, left=50, right=1250, feet=500)
    support = pipe.scene.support
    support.ignore = [(280, 700, 1080, 790)]
    image = np.zeros((800, 1366, 3), np.uint8)
    opt = pipe.cfg["drop_down"]
    top = ref["feet"] + opt["min_drop_px"] - pipe.cfg["search"]["scan_height"]
    pipe.probe.detect = Mock(return_value=[dict(box=(75, 0, 100, 740-top))])

    def span(frame, x, y):
        if x < 280 and y in (738, 740):
            return 60, 278
        if x > 1080 and y == (738 if both else 739):
            return 1082, 1250
        return None
    support.span = span
    [floor] = discover_lower_floors(pipe, image, ref, opt)
    assert bool(floor.occluded) == both


def test_ladder_direct_grab_and_climb_loss_does_not_authorize_movement(rig):
    pipe, trip = rig
    ladder = Ladder(300, 300, 530)
    trip.vision.find = Mock(return_value=[ladder])
    trip._mount(pipe, {}, 5, ladder, 300)
    ref = dict(x=300, left=100, right=900, feet=600)
    row = dict(position=(300, 610), platform=ref, facing="left")
    trip.step(pipe, row, None, 5.1)
    assert row["reason"] == "mount_up"
    row = dict(position=None, platform=None, facing=None)
    trip.step(pipe, row, None, 5.2)
    assert row["action"] == "pause" and not row["eligible"]


def test_recovery_cancels_a_held_direction_and_stale_jump(rig):
    pipe, _ = rig
    bindings = yaml.safe_load((ROOT/"config/profiles/mscw.yaml").read_text())["keybindings"]
    keys = Mock()
    executor = variant()[1](
        keys, bindings, dict(down_time_min=.001, down_time_mean=.002, down_time_max=.003),
        pipe.policy.cfg, lambda: None, 20, 45, clock=lambda: 1., cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"], supply_guard=pipe.supply_guard, supply_pulse=.001)
    move = dict(time=1., platform=dict(left=0, x=500, right=1000), **command("left", "sweep", "left"))
    executor.publish(move, Mock())
    executor.apply(move, 1., 90)
    assert executor.held == "left"
    lost = dict(time=1., platform=None, **command("pause", "position_recovery"))
    executor.publish(lost, Mock())
    keys.key_up.assert_called_once_with(bindings["left"])
    assert executor.held is None and executor.pending is None
    step = dict(time=0., travel=True, **command("grab", "ladder_step_jump"))
    executor.publish(step, Mock())
    assert executor.apply(step, 0., 90) == "discarded"
    keys.key_down.assert_called_once_with(bindings["left"])
    step["time"] = 1.
    assert executor.apply(step, 1., 90) == "grab"
    keys.key_down.assert_called_with(bindings["jump"])
    keys.key_up.assert_called_with(bindings["jump"])
    assert keys.key_down.call_count == keys.key_up.call_count == 2


@pytest.mark.parametrize("stage,feet,reason", [
    ("wait", 600, "drop_no_pass"),
    ("wait", None, "drop_recovery"),
    ("wait", 900, "drop_recovery"),
    ("align", None, "drop_recovery"),
    ("settle", 600, "drop_align_timeout"),
])
def test_drop_timeout_is_local(rig, stage, feet, reason):
    pipe, trip = rig
    trip.phase, trip.drop_stage = "drop", stage
    trip.origin_world_feet = trip.home
    trip.drop_until = trip.drop_wait_until = 10
    row = dict(position=(300, feet) if feet else None, facing=None,
               platform=dict(feet=feet) if feet else None)
    trip.step(pipe, row, None, 10)
    assert not pipe.stop_reason and trip.phase == "combat"
    assert row["action"] == "pause" and row["reason"] == reason
    assert (pipe.scene.pending_since == 10) == (reason == "drop_recovery")


@pytest.mark.parametrize("end", [10, 11])
def test_landing_with_intermittent_facing(rig, end):
    pipe, trip = rig
    trip.phase, trip.drop_stage, trip.drop_sent = "drop", "wait", True
    trip.drop_wait_until = end
    trip.origin_world_feet = trip.home
    for at, facing in [(9.9, None), (9.95, "left"), (10, None)]:
        row = dict(position=(300, 910), facing=facing,
                   platform=dict(left=0, right=1000, x=300, feet=900))
        trip.step(pipe, row, None, at)
    assert row["reason"] == "drop_landed" and row["action"] == "pause"
    assert trip.home == 900 and trip.drop_successes == 1 and not pipe.stop_reason
