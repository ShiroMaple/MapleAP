from unittest.mock import Mock
import pytest
import yaml

from src.decision.v09 import ROOT, settings
from src.decision.v10 import v10_settings
from src.decision.rope_trip import Rope
from src.decision.reset_v12 import AutoReset
from src.decision.v111 import settings as exploration


@pytest.fixture
def setup():
    profile = yaml.safe_load((ROOT/"config/profiles/mscw_classic.yaml").read_text())
    trip = AutoReset(settings(profile), v10_settings(profile), 0, 120)
    pipe = Mock(stop_reason=None)
    pipe.scene.offset = (0, 0)
    pipe.scene.pending_since = None
    pipe.scene.support.cfg.plate_offset = 0
    pipe.policy.cfg.margin = 20
    pipe.search.options = exploration(profile)
    pipe.search.level = None
    pipe.stop.side_effect = lambda reason: setattr(pipe, "stop_reason", reason)
    def tick(at, floor, facing="right", y=None):
        ref = dict(left=0, right=600, x=200, feet=floor) if floor else None
        row = dict(position=(200,y or floor), facing=facing, platform=ref, action="wait", reason="empty")
        trip.step(pipe,row,None,at)
        return row
    return trip, pipe, tick


def test_recover_after_fall(setup):
    trip, pipe, tick = setup
    trip.vision.find = Mock(return_value=[Rope(200, 100, 350)])
    pipe.scene.support.span.return_value = (0, 600)
    for i in range(5):
        tick(i*.05,100)
    assert trip.home == 100
    assert tick(.3,400)["action"] == "pause"
    tick(.35,100)
    assert trip.phase == "combat"
    for i in range(3):
        tick(1+i*.05,400)
    assert tick(1.2,400)["action"] == "grab"
    assert tick(1.3,None,"back",300)["action"] == "up"
    for i in range(4):
        tick(2+i*.05,100)
    assert trip.phase == "combat" and trip.switch_successes == 1
    pipe.stop.assert_not_called()


def test_no_connection_stops(setup):
    trip, pipe, tick = setup
    trip.vision.find = Mock(return_value=[Rope(200, 150, 350)])
    for i in range(5):
        tick(i*.05,100)
    for i in range(3):
        tick(1+i*.05,400)
    pipe.stop.assert_called_once()


def test_start_hanging_then_land(setup):
    trip, pipe, tick = setup
    trip.vision.find = Mock(return_value=[Rope(200, 100, 350)])
    trip.vision.destination = Mock(return_value=100)
    assert tick(.1,None,"back",250)["action"] == "up"
    for i in range(3):
        tick(1+i*.05,100)
    assert trip.phase == "combat" and trip.home == 100
    pipe.stop.assert_not_called()


def test_travel_keys_are_pulses():
    from tools.trial_v12 import ResetExecutor
    from src.decision.scene_policy import Policy
    from src.decision.v10 import SupplyGuard
    profile = yaml.safe_load((ROOT/"config/profiles/mscw_classic.yaml").read_text())
    opts = v10_settings(profile)
    keys = Mock()
    e = ResetExecutor(keys, profile["keybindings"],
        dict(down_time_min=.001, down_time_mean=.002, down_time_max=.003),
        Policy(.45, 3, .24, .55, 300, 64, 42), lambda: None, 20., 45,
        clock=lambda: 1., cfg=settings(profile), supply_keys=opts["keybindings"],
        supply_guard=SupplyGuard(opts["supply"]), supply_pulse=.001)
    row = dict(travel=True, action="grab", side=None, reason="mount_up", time=1., eligible=False)
    e.publish(row, Mock())
    assert e.apply(row, 1., 90) == "grab"
    assert keys.key_down.call_count == keys.key_up.call_count == 2
    assert e.held is None


@pytest.mark.parametrize("top, floor", [(484, 511), (477, 504)])
def test_depart_above_walkable_surface(setup, top, floor):
    trip, pipe, tick = setup
    trip.vision.find = Mock(return_value=[Rope(200, top, top+197)])
    trip.vision.destination = Mock(return_value=top)
    assert tick(.1, None, "back", 574)["action"] == "up"
    for i in range(4):
        tick(.2+i*.05, 574)
    assert trip.phase == "depart"
    tick(.5, floor)
    tick(.6, None, "back", floor+10)
    for i in range(2):
        tick(.7+i*.05, floor)
    assert trip.phase == "depart"
    row = tick(.9, floor)
    assert row["reason"] == "landed" and row["rope_top_offset"] == 27
    assert trip.home == floor and trip.phase == "combat"
    pipe.stop.assert_not_called()
