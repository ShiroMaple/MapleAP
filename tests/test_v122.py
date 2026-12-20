from unittest.mock import Mock
import pytest
import yaml
from src.decision.v09 import ROOT, settings
from src.decision.v10 import v10_settings, SupplyGuard
from src.decision.scene_policy import Policy
from tools.trial_v122 import EngageExecutor


def runner():
    base = ROOT/"config/profiles"
    p = yaml.safe_load((base/"mscw_classic.yaml").read_text())
    o = v10_settings(p)
    cfg = dict(settings(p), follow=yaml.safe_load((base/"mscw_classic/v121.yaml").read_text()))
    now = [0.]
    cfg["engage"] = yaml.safe_load((base/"mscw_classic/v122.yaml").read_text())
    e = EngageExecutor(Mock(), p["keybindings"],
        dict(down_time_min=.001, down_time_mean=.002, down_time_max=.003),
        Policy(.45,3,.24,.55,300,64,42),lambda:None,20.,45,clock=lambda:now[0],
        cfg=cfg,supply_keys=o["keybindings"],supply_guard=SupplyGuard(o["supply"]),supply_pulse=.001)
    e.skip_aligned_turn = True
    return e,now


def frame(t, **changes):
    row = dict(time=t, action="wait", reason="cooldown", side="left", facing="left",
               eligible=True, target_species="green_mushroom", platform=dict(x=500,left=0,right=900))
    row.update(changes)
    return row


def start(e, now, callback, species="green_mushroom"):
    first = frame(0, action="attack", target_species=species)
    e.publish(first,Mock())
    assert e.apply(first,0,90) == "aligned"
    now[0] = .05
    row = frame(.05,target_species=species)
    e.publish(row,Mock())
    e.cancel.wait = callback
    e.apply(row,.05,90)
    e.keys.key_down.assert_called_once_with(e.bindings["attack"])
    e.keys.key_up.assert_called_once_with(e.bindings["attack"])
    return row


@pytest.mark.parametrize("interrupt", [dict(action="pause"),dict(facing="right"),dict(action="left"),
                                       dict(supply="potion_hp"),dict(travel=True),dict(platform=None),
                                       dict(target_species="stump"),dict(eligible=False,target_dx=-400)])
def test_release(interrupt):
    e,now=runner()
    def wait(duration):
        assert duration == e.options["max_hold_sec"]
        now[0] = .8
        e.publish(frame(.8,side=None,eligible=False,target_species=None,facing=None),Mock())
        assert not e.cancel.is_set()
        now[0] = .9
        e.publish(frame(.9,**interrupt),Mock())
        assert e.cancel.is_set()
    assert start(e,now,wait)["release_time"] == .9


def test_hold_reconfirmed_and_lost():
    e,now=runner()
    def wait(duration):
        for t in (.4,.8,1.1,1.6):
            now[0]=t
            e.publish(frame(t),Mock())
            assert not e.cancel.is_set()
        now[0]=2.6
        e.publish(frame(2.6,eligible=False,target_species=None),Mock())
        assert e.cancel.is_set()
    assert start(e,now,wait)["release_reason"] == "target_lost"


def test_focus():
    e,now=runner()
    def wait(duration):
        e.guard=lambda:"focus"
        assert not e.check() and e.cancel.is_set()
    assert start(e,now,wait)["release_reason"] == "focus"


def test_short_tap():
    e,now=runner()
    wait=Mock()
    assert not start(e,now,wait,"stump").get("sustained")
    wait.assert_called_once_with(e.strike)
