from unittest.mock import Mock
import pytest
import yaml
from src.decision.v09 import ROOT, settings
from src.decision.v10 import v10_settings, SupplyGuard
from src.decision.scene_policy import Policy
from tools.trial_v121 import FollowExecutor


def runner():
    base = ROOT/"config/profiles"
    p = yaml.safe_load((base/"mscw_classic.yaml").read_text())
    o = v10_settings(p)
    cfg = dict(settings(p), follow=yaml.safe_load((base/"mscw_classic/v121.yaml").read_text()))
    now = [0.]
    e = FollowExecutor(Mock(), p["keybindings"],
        dict(down_time_min=.001, down_time_mean=.002, down_time_max=.003),
        Policy(.45,3,.24,.55,300,64,42),lambda:None,20.,45,clock=lambda:now[0],
        cfg=cfg,supply_keys=o["keybindings"],supply_guard=SupplyGuard(o["supply"]),supply_pulse=.001)
    e.skip_aligned_turn = True
    def send(t, action="wait", **changes):
        now[0] = t
        row = dict(time=t, action=action, reason="cooldown", side="left", facing="left",
                   eligible=True, target_species="green_mushroom", platform=dict(x=500,left=0,right=900))
        row.update(changes)
        e.publish(row,Mock())
        return e.apply(row,t,90)
    assert send(0,"attack") == "aligned"
    assert send(.05) == "attack"
    return e, send


def test_two_followups_then_normal():
    e, send = runner()
    for t in (.05,.65):
        for delay in (.2,.4,.5):
            assert send(t+delay) == "idle"
        assert send(t+.6) == "attack"
    for t in (1.4,1.6,1.8,2.0):
        assert send(t) == "idle"
    assert e.keys.key_down.call_count == 3


@pytest.mark.parametrize("changes", [dict(eligible=False),dict(facing=None),dict(side="right"),
                                     dict(target_species="slime"),dict(action="pause")])
def test_evidence_required(changes):
    e,send = runner()
    send(.25)
    send(.45)
    assert send(.65,**changes) != "attack"
    e.keys.key_down.assert_called_once()
