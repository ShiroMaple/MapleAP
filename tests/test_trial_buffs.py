from unittest.mock import Mock, call

import pytest
import yaml

from src.decision.loadout import resolve, timed_buffs
from src.decision.v09 import ROOT
from tools.trial_v14 import variant


def make_actor(trigger):
    base = yaml.safe_load((ROOT/"config/profiles/mscw.yaml").read_text())
    profile = resolve(base, "assassin", "assassin_main", attack_key=trigger, execute=True)
    pipe = variant()[0](profile, (500, 610), Mock(waiting=False), executing=False)
    keys = Mock()
    ex = variant()[1](
        keys, profile["keybindings"], dict(down_time_min=.001, down_time_mean=.002, down_time_max=.003),
        pipe.policy.cfg, lambda: None, 500, 25, clock=Mock(return_value=0.), cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"], supply_guard=Mock(), supply_pulse=.001)
    ex.cancel.wait = Mock()
    return ex, keys


def tick(ex, now, **changes):
    ex.clock.return_value = now
    row = dict(phase="combat", action="attack", facing="right", side="right", time=now,
               eligible=True, platform=dict(left=0, right=1000, x=500), reason="direct")
    row.update(changes)
    ex.latest = row
    return ex.apply(row, now, 90)


@pytest.mark.parametrize("trigger", ["ctrl", "jump+a"])
def test_attack_and_buff_exclusion(trigger):
    ex, keys = make_actor(trigger)
    assert tick(ex, 0) == "buff_haste"
    assert tick(ex, .7) == "buff_recovery"
    assert tick(ex, .8) == "buff_booster"
    assert tick(ex, 1.59) == "buff_recovery"
    assert keys.mock_calls == [call.key_down("1"), call.key_up("1"), call.key_down("2"), call.key_up("2")]
    tick(ex, 100.6)
    assert tick(ex, 100.7) == "attack"
    keys.reset_mock()
    assert tick(ex, 100.81) == "buff_wait_attack"
    assert tick(ex, 101.49) == "buff_wait_attack"
    assert not keys.mock_calls
    assert tick(ex, 101.51) == "buff_booster"
    assert tick(ex, 102) == "buff_recovery"
    assert tick(ex, 201.52) == "buff_booster"
    assert tick(ex, 302) == "buff_haste"
    assert tick(ex, 302.5) == "buff_recovery"
    assert tick(ex, 302.81) == "buff_booster"


def test_wait_for_ground_and_prioritize_supply_and_stop():
    ex, keys = make_actor("jump+a")
    assert tick(ex, 0, platform=None) == "buff_wait_ground"
    assert tick(ex, .1, facing="back") == "buff_wait_ground"
    assert not keys.mock_calls
    assert tick(ex, .2, supply="potion_hp") == "potion_hp"
    ex.guard = lambda: "focus"
    assert tick(ex, .3) == "focus"
    keys.key_down.assert_called_once_with("shift")
    keys.release_all.assert_called_once()


def test_buff_collision_and_invalid_interval():
    plan = dict(timed_buffs=dict(intervals_sec=dict(speed=10), after_attack_sec=.8, after_buff_sec=.8))
    avatar = dict(buff_keys=dict(speed="x"))
    with pytest.raises(ValueError, match="conflicting"):
        timed_buffs(plan, avatar, ["x"])
    plan["timed_buffs"]["intervals_sec"]["speed"] = 0
    with pytest.raises(ValueError, match="timing"):
        timed_buffs(plan, avatar, [])


def test_interrupted_buff_releases_key_without_advancing_timer():
    ex, keys = make_actor("ctrl")
    ex.cancel.wait.side_effect = lambda _: ex.halt("hotkey")
    assert tick(ex, 0) == "hotkey"
    keys.key_up.assert_called_once_with("1")
    assert ex.timers.due(0) == "haste"


def test_overdue_buffs_allow_hang_recovery_even_during_lockout():
    ex, keys = make_actor("jump+a")
    def climb(at):
        return tick(ex, at, travel=True, action="up", reason="hang_climb",
                    facing="back", platform=None, eligible=False)
    assert climb(0) == "up"
    assert tick(ex, .2) == "buff_haste"
    assert climb(.4) == "up"
    assert climb(2.) == "up"
    assert tick(ex, 2.2) == "buff_booster"
    assert keys.key_down.call_args_list == [call("up"), call("1"), call("up"), call("up"), call("2")]
