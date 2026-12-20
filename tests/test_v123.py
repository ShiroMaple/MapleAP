from unittest.mock import Mock
import pytest
import yaml
from src.decision.v09 import ROOT, settings
from src.decision.v10 import v10_settings, SupplyGuard
from src.decision.scene_policy import Policy
from tools.trial_v123 import RepeatExecutor


def runner():
    base = ROOT/"config/profiles"
    p = yaml.safe_load((base/"mscw_classic.yaml").read_text())
    o = v10_settings(p)
    cfg = dict(settings(p), follow=yaml.safe_load((base/"mscw_classic/v121.yaml").read_text()))
    now = [0.]
    cfg["repeat"] = yaml.safe_load((base/"mscw_classic/v123.yaml").read_text())
    e = RepeatExecutor(Mock(), p["keybindings"],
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


def submit(executor, now, at, **changes):
    now[0] = at
    row = frame(at, **changes)
    executor.publish(row, Mock())
    return executor.apply(row, at, 90)


def test_repeats_after_visibility_returns():
    e, now = runner()
    assert submit(e, now, 0, action="attack") == "aligned"
    assert submit(e, now, .1) == "attack"
    assert submit(e, now, .2) == "idle"
    assert submit(e, now, .95, eligible=False, side=None) == "idle"
    assert submit(e, now, 1.1) == "idle"
    assert submit(e, now, 1.2) == "attack"
    assert e.keys.key_down.call_count == e.keys.key_up.call_count == 2


@pytest.mark.parametrize("changes", [dict(action="pause"),dict(facing="right"),
    dict(eligible=False),dict(target_species="stump"),dict(side="right"),dict(platform=None)])
def test_no_blind_repeat(changes):
    e, now = runner()
    submit(e, now, 0)
    assert submit(e, now, .1, **changes) != "attack"
    e.keys.key_down.assert_not_called()


def test_turn_barrier_and_health():
    e, now = runner()
    submit(e, now, 0)
    e.turn_done = .15
    assert submit(e, now, .1) == "await_fresh"
    row = frame(.2)
    now[0] = .2
    e.publish(row, Mock())
    assert e.apply(row,.2,40) == "health"
    e.keys.key_down.assert_not_called()
