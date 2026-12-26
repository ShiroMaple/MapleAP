from unittest.mock import Mock, call

import pytest
import yaml

from src.decision.loadout import select_attack
from src.decision.v09 import ROOT
from tools.manual_jump import poll_trigger
from tools.trial_v14 import variant


def actor(trigger):
    profile = yaml.safe_load((ROOT/"config/profiles/mscw.yaml").read_text())
    bindings = profile["keybindings"]
    bindings.update(attack="x", jump="space")
    avatar = dict(keybindings=dict(attack="x", basic_attack="b", jump_throw_trigger="t"))
    job = dict(jump_combo=dict(delay_ms=25, hold_ms=52))
    mode = select_attack(bindings, avatar, job, trigger)
    pipe = variant()[0](profile, (500, 610), Mock(waiting=False), executing=False)
    keys = Mock()
    executor = variant()[1](
        keys, bindings, dict(down_time_min=.001, down_time_mean=.002, down_time_max=.003),
        pipe.policy.cfg, lambda: None, 20, 45, clock=lambda: 1., cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"], supply_guard=pipe.supply_guard, supply_pulse=.001)
    executor.processing = executor.latest = dict(action="attack", side="right", facing="right")
    executor.cancel.wait = Mock()
    return executor, keys, mode


@pytest.mark.parametrize("trigger,mode,key", [
    ("t", "jump_throw", "x"), ("jump+x", "jump_throw", "x"),
    ("jump+B", "jump_basic", "b"), ("b", "basic", "b"), ("x", "skill", "x"),
])
def test_output(trigger, mode, key):
    ex, keys, selected = actor(trigger)
    assert selected == mode
    assert ex.tap("attack", .02, 1.) == "attack"
    expected = [call.key_down(key), call.key_up(key)]
    if mode.startswith("jump"):
        expected = [call.key_down("space"), *expected, call.key_up("space")]
        assert ex.cancel.wait.call_args_list == [call(.025), call(.052)]
    assert keys.mock_calls == expected


@pytest.mark.parametrize("reason", ["focus", "cancel", "expired", "changed"])
def test_abort_after_jump(reason):
    ex, keys, _ = actor("t")
    def interrupt(_):
        if reason == "focus":
            ex.guard = lambda: "focus"
        elif reason == "cancel":
            ex.cancel.set()
        elif reason == "expired":
            ex.clock = lambda: 2.
        else:
            ex.latest = dict(action="pause")
    ex.cancel.wait.side_effect = interrupt
    assert ex.tap("attack", .02, 1.) != "attack"
    assert ex.last_press is None
    keys.key_down.assert_called_once_with("space")
    keys.key_up.assert_called_once_with("space")


def test_hold_repeat_and_initial_release():
    times = iter([(0, True), (.1, False), (.2, True), (.4, True), (.83, True)])
    state = [next(times)]
    presses = []
    def advance(_):
        state[0] = next(times, None)
    poll_trigger(lambda: state[0][1], lambda: state[0] is None, advance,
                 lambda: presses.append(state[0][0]) or True, .62, lambda: state[0][0])
    assert presses == [.2, .83]


def test_manual_combo_and_focus_loss(monkeypatch):
    from src.combat import jump_throw
    keys = Mock(is_input_blocked=lambda: False)
    waits = []
    def sleep(duration, stop):
        waits.append(duration)
        return not stop()
    monkeypatch.setattr(jump_throw, "_interruptible_precise_sleep", sleep)
    assert jump_throw.execute_jump_throw_combo(keys, "space", "x", 25, lambda: False, hold_ms=52)
    assert waits == [.025, .052]
    assert keys.mock_calls == [call.key_down("space"), call.key_down("x"),
                               call.key_up("x"), call.key_up("space")]
    keys.reset_mock()
    stop = Mock(side_effect=[False, True])
    assert not jump_throw.execute_jump_throw_combo(keys, "space", "x", 25, stop, hold_ms=52)
    assert keys.mock_calls == [call.key_down("space"), call.key_up("space")]


def test_jump_delay_resampled_on_each_attack(monkeypatch):
    ex, _, _ = actor("jump+x")
    ex.jump_combo["delay_jitter_ms"] = 10
    draw = Mock(side_effect=[15, 35])
    monkeypatch.setattr("src.decision.loadout.random.triangular", draw)
    for delay in (15, 35):
        assert ex.tap("attack", .02, 1.) == "attack"
        assert ex.processing["jump_delay_ms"] == delay
    assert draw.call_args_list == [call(15, 35, 25)] * 2
    assert ex.cancel.wait.call_args_list == [call(.015), call(.052), call(.035), call(.052)]


@pytest.mark.parametrize("jitter", [-1, 25, True, "10", float("nan")])
def test_invalid_jump_jitter(jitter):
    with pytest.raises(ValueError, match="jitter"):
        select_attack({"attack": "x"}, {"keybindings": {}},
                      {"jump_combo": dict(delay_ms=25, delay_jitter_ms=jitter, hold_ms=52)}, "jump+x")
