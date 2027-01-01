"""Offline tests for the shared jump-throw primitive and manual C/V runner."""
from copy import deepcopy
from pathlib import Path
import shutil
from threading import Barrier, Thread
from unittest.mock import Mock, call, patch

import pytest
import yaml

from src.combat.jump_sequence import JumpSequence, run_jump_sequence
from src.decision import loadout
from src.decision.v09 import ROOT
from tools.manual_jump import ManualJumpRunner, manual_jump_config, poll_triggers
from tests.test_trial_buffs import make_actor


def _base_profile():
    return yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())


def _manual_profile(**kwargs):
    return loadout.resolve(_base_profile(), "assassin", "assassin_main",
                           execute=True, manual_trigger=True, **kwargs)


def test_staged_sequence_order_relative_delay_and_idempotent_release():
    now = [10.0]
    keys = Mock()
    waits = []

    def key_down(k):
        if k == "alt":
            now[0] += 0.010  # Elapsed time after press_jump timestamp.

    keys.key_down.side_effect = key_down
    seq = JumpSequence(keys, "alt", "a", clock=lambda: now[0])
    assert seq.press_jump() == pytest.approx(10.0)
    assert seq.wait_delay(25.0, waits.append) == pytest.approx(0.015)
    now[0] = 10.025
    assert seq.press_attack(now[0]) == pytest.approx(10.025)
    seq.hold(0.052, waits.append)
    assert seq.release() == ["a", "alt"]
    assert seq.release() == []
    assert waits == [pytest.approx(0.015), pytest.approx(0.052)]
    assert keys.mock_calls == [
        call.key_down("alt"),
        call.key_down("a"),
        call.key_up("a"),
        call.key_up("alt"),
    ]


def test_release_unwinds_jump_even_if_attack_up_raises():
    keys = Mock()
    keys.key_up.side_effect = [RuntimeError("up failed"), None]
    seq = JumpSequence(keys, "alt", "a", clock=lambda: 1.0)
    seq.press_jump()
    seq.press_attack(1.025)
    with pytest.raises(RuntimeError, match="up failed"):
        seq.release()
    assert keys.key_up.call_args_list == [call("a"), call("alt")]


def test_run_jump_sequence_abort_timeout_clock_and_exception_paths():
    now = [0.0]
    keys = Mock()

    # Abort before jump presses nothing.
    res = run_jump_sequence(keys, "alt", "a", 25, 52, lambda _: None,
                            clock=lambda: now[0], before_jump=lambda: False)
    assert (res.completed, res.aborted_stage, res.attack_press_time) == (False, "before_jump", None)
    assert keys.mock_calls == []

    # Abort before attack releases jump only.
    res = run_jump_sequence(keys, "alt", "a", 325, 52, lambda dt: now.__setitem__(0, now[0] + dt),
                            clock=lambda: now[0], before_attack=lambda: False)
    assert (res.completed, res.aborted_stage, res.attack_press_time) == (False, "before_attack", None)
    assert keys.mock_calls == [call.key_down("alt"), call.key_up("alt")]

    # Timeout releases jump without pressing attack.
    keys.reset_mock()
    now[0] = 0.0
    res = run_jump_sequence(keys, "alt", "a", 325, 52, lambda _: now.__setitem__(0, 0.400),
                            clock=lambda: now[0], timeout_ms=390)
    assert (res.completed, res.aborted_stage, res.attack_press_time) == (False, "timeout", None)
    assert keys.mock_calls == [call.key_down("alt"), call.key_up("alt")]

    # Backward clock releases jump without pressing attack.
    keys.reset_mock()
    now[0] = 5.0
    res = run_jump_sequence(keys, "alt", "a", 25, 52, lambda _: now.__setitem__(0, 4.9),
                            clock=lambda: now[0])
    assert (res.completed, res.aborted_stage, res.attack_press_time) == (False, "clock", None)
    assert keys.mock_calls == [call.key_down("alt"), call.key_up("alt")]

    # Attack key_down failure still releases both keys in reverse order.
    keys.reset_mock()
    keys.key_down.side_effect = [None, RuntimeError("down failed")]
    now[0] = 0.0
    with pytest.raises(RuntimeError, match="down failed"):
        run_jump_sequence(keys, "alt", "a", 25, 52, lambda dt: now.__setitem__(0, now[0] + dt),
                          clock=lambda: now[0])
    assert keys.mock_calls == [
        call.key_down("alt"), call.key_down("a"), call.key_up("a"), call.key_up("alt"),
    ]


@pytest.mark.parametrize("jump_key,attack_key,delay_ms,hold_ms,timeout_ms", [
    ("", "a", 25, 52, None),
    ("alt", "alt", 25, 52, None),
    ("alt", "a", -1, 52, None),
    ("alt", "a", 25, 0, None),
    ("alt", "a", 25, 52, 0),
])
def test_run_jump_sequence_rejects_invalid_args(jump_key, attack_key, delay_ms, hold_ms, timeout_ms):
    with pytest.raises(ValueError):
        run_jump_sequence(Mock(), jump_key, attack_key, delay_ms, hold_ms,
                          lambda _: None, timeout_ms=timeout_ms)


def test_assassin_manual_config_uses_yaml_triggers_delays_and_repeat_sec():
    profile = _manual_profile()
    cfg = manual_jump_config(profile)
    job = profile["loadout"]["job"]
    assert cfg["triggers"] == {"normal": "c", "high": "v"}
    assert cfg["jump_key"] == "alt" and cfg["attack_key"] == "a"
    assert cfg["combos"]["normal"] == job["jump_combo"]
    assert cfg["combos"]["high"] == job["throw_cone"]["trajectory"]["high_jump"]
    assert cfg["hold_ms"] == job["jump_combo"]["hold_ms"]
    assert cfg["repeat_sec"] == pytest.approx(0.8)
    assert cfg["repeat_sec"] == pytest.approx(job["repeat_sec"])
    assert cfg["manual_low_repeat_sec"] == job["combat"]["attack_cooldown_sec"] == .70

    # Auto mode must not accept manual high trigger key.
    with pytest.raises(ValueError, match="Unsupported attack key"):
        loadout.resolve(_base_profile(), "assassin", "assassin_main", attack_key="v")

    # tools/manual_jump.py must never reference legacy manual_repeat_ms or 620ms.
    source = (ROOT / "tools/manual_jump.py").read_text()
    assert "manual_repeat_ms" not in source
    assert "620" not in source

    # manual_jump_config rejects invalid repeat_sec below attack cooldown.
    bad = deepcopy(profile)
    bad["loadout"]["job"]["repeat_sec"] = 0.5
    with pytest.raises(ValueError, match="repeat_sec"):
        manual_jump_config(bad)


@pytest.mark.parametrize("invalid", [.699, float("inf"), float("nan"), True, "0.70"])
def test_manual_low_setting_cannot_bypass_attack_floor(invalid):
    profile = _manual_profile()
    profile["loadout"]["job"]["manual_low_repeat_sec"] = invalid
    with pytest.raises(ValueError, match="manual_low_repeat_sec"):
        manual_jump_config(profile)


@pytest.mark.parametrize("interrupt", ["release", "high", "blocked"])
def test_interrupted_low_chain_drops_plan_and_keeps_shared_lockout(interrupt):
    cfg = manual_jump_config(_manual_profile())
    keys, now, blocked = Mock(), [1.], [False]
    sampler = Mock(side_effect=lambda combo: combo["delay_ms"])

    def create():
        return ManualJumpRunner(keys, cfg, lambda: blocked[0], lambda s: now.__setitem__(0, now[0]+s),
                                clock=lambda: now[0], delay_sampler=sampler, held_repeats=True)

    runner = create()
    _, attack = runner.fire("normal")
    assert attack == pytest.approx(1.025)
    for _ in range(4):
        assert runner.trigger_due("normal") == pytest.approx(1.7)
    assert sampler.call_count == 2
    keys.reset_mock()
    lockout = attack + cfg["repeat_sec"]
    if interrupt == "release":
        runner.trigger_due(None)
    elif interrupt == "high":
        assert runner.trigger_due("high") == lockout
    else:
        blocked[0] = True
        assert runner.fire("normal") == (False, None)
        blocked[0] = False
    now[0] = 1.71
    mode = "high" if interrupt == "high" else "normal"
    assert runner.trigger_due(mode) == lockout
    assert runner.fire(mode) == (True, None)
    assert runner.last_outcome["status"] == "cooldown"
    assert not keys.mock_calls
    now[0] = lockout
    _, cast = runner.fire(mode)
    assert cast == pytest.approx(lockout + (.325 if mode == "high" else .025))
    assert sampler.call_count == 3
    if mode == "high":
        assert runner.trigger_due("normal") == cast + cfg["repeat_sec"]


@pytest.mark.parametrize("opt_in,configured", [(False, True), (True, False)])
def test_legacy_and_patrol_deadlines_are_unchanged(opt_in, configured):
    profile = _manual_profile()
    if not configured:
        profile["loadout"]["job"].pop("manual_low_repeat_sec")
    cfg = manual_jump_config(profile)
    now = [1.]
    runner = ManualJumpRunner(Mock(), cfg, lambda: False, lambda s: now.__setitem__(0, now[0]+s),
                              clock=lambda: now[0], delay_sampler=lambda c: 25, held_repeats=opt_in)
    _, cast = runner.fire("normal")
    assert runner.trigger_due("normal") == cast + .8
    now[0] = cast + .70
    assert runner.fire("normal") == (True, None)


def test_held_low_anchors_to_delayed_key_down_and_never_catches_up():
    cfg = manual_jump_config(_manual_profile())
    keys, now, pressed = Mock(), [10.], []

    def key_down(key):
        if key == cfg["attack_key"]:
            now[0] += .009 if not pressed else 0.  # first input backend slower
            pressed.append(now[0])

    keys.key_down.side_effect = key_down
    runner = ManualJumpRunner(keys, cfg, lambda: False, lambda s: now.__setitem__(0, now[0]+s),
                              clock=lambda: now[0], delay_sampler=lambda c: 25, held_repeats=True)
    assert runner.fire("normal")[1] == pressed[0] == pytest.approx(10.034)
    now[0] = runner.trigger_due("normal")
    assert runner.fire("normal")[1] == pressed[1] >= pressed[0] + .70
    now[0] += 3.  # actuator resumed late, issue just one fresh sequence
    assert runner.fire("normal")[1] == pressed[2]
    assert runner.fire("normal") == (True, None)
    assert len(pressed) == 3
    assert runner.trigger_due("normal") == pytest.approx(pressed[-1] + .70 - .025)


@pytest.mark.parametrize("interruption", ["timeout", "stop", "early_wake", "reentry"])
def test_held_low_rechecks_before_attack_and_releases(interruption):
    keys, now, blocked = Mock(), [1.], [False]
    cfg = manual_jump_config(_manual_profile())

    def wait(seconds):
        now[0] += seconds

    runner = ManualJumpRunner(keys, cfg, lambda: blocked[0], wait, clock=lambda: now[0],
                              delay_sampler=lambda c: 25, held_repeats=True)
    _, cast = runner.fire("normal")
    now[0] = runner.trigger_due("normal")
    keys.reset_mock()

    def interrupt(seconds):
        runner.wait = wait
        if interruption == "timeout":
            now[0] += .12
        elif interruption == "stop":
            blocked[0] = True
        elif interruption == "early_wake":
            now[0] += seconds / 2
        else:
            assert runner.fire("high") == (True, None)
            assert runner.last_outcome["status"] == "busy"
            wait(seconds)

    runner.wait = interrupt
    keep, attack = runner.fire("normal")
    if interruption in ("early_wake", "reentry"):
        assert keep and attack >= cast + .7
        assert keys.mock_calls == [call.key_down("alt"), call.key_down("a"), call.key_up("a"), call.key_up("alt")]
    else:
        assert keep == (interruption == "timeout") and attack is None
        assert runner.last_outcome["stage"] == ("timeout" if keep else "before_attack")
        assert runner.fire("normal")[1] is None
        assert keys.mock_calls == [call.key_down("alt"), call.key_up("alt")]


@pytest.mark.parametrize("bad_high,field", [
    ("c", "jump_throw_high_trigger"),
    ("C", "jump_throw_high_trigger"),
    ("a", "jump_throw_high_trigger"),
    ("alt", "jump_throw_high_trigger"),
    ("ctrl", "jump_throw_high_trigger"),
    ("left", "jump_throw_high_trigger"),
    ("shift", "jump_throw_high_trigger"),
    ("end", "jump_throw_high_trigger"),
    ("1", "jump_throw_high_trigger"),
    ("4", "jump_throw_high_trigger"),
    ("5", "jump_throw_high_trigger"),
    ("", "jump_throw_high_trigger"),
    ("   ", "jump_throw_high_trigger"),
    (None, "jump_throw_high_trigger"),
    ("MISSING", "jump_throw_high_trigger"),
    ("V", "pet_food_conflict"),
])
def test_manual_trigger_conflicts_and_missing_rejected(tmp_path, monkeypatch, bad_high, field):
    root = tmp_path / "config/profiles/mscw_classic"
    shutil.copytree(ROOT / "config/profiles/mscw_classic", root)
    monkeypatch.setattr(loadout, "ROOT", tmp_path)
    assets = loadout.avatar_dir("mscw_classic", "assassin_main")
    shutil.copytree(ROOT / "assets/templates/profiles/mscw_classic/characters/assassin_main", assets)

    char_path = root / "characters/assassin_main.yaml"
    avatar = yaml.safe_load(char_path.read_text())
    if bad_high == "MISSING":
        avatar["keybindings"].pop("jump_throw_high_trigger", None)
    elif field == "pet_food_conflict":
        avatar["keybindings"]["jump_throw_high_trigger"] = "V"
        avatar["pet_food"]["key"] = "v"
    else:
        avatar["keybindings"]["jump_throw_high_trigger"] = bad_high
    char_path.write_text(yaml.safe_dump(avatar))

    with pytest.raises(ValueError):
        loadout.resolve(_base_profile(), "assassin", "assassin_main",
                        execute=True, manual_trigger=True)


def test_manual_mode_requires_high_jump_timing(tmp_path, monkeypatch):
    root = tmp_path / "config/profiles/mscw_classic"
    shutil.copytree(ROOT / "config/profiles/mscw_classic", root)
    monkeypatch.setattr(loadout, "ROOT", tmp_path)
    shutil.copytree(ROOT / "assets/templates/profiles/mscw_classic/characters/assassin_main",
                    loadout.avatar_dir("mscw_classic", "assassin_main"))
    job_path = root / "jobs/assassin.yaml"
    job = yaml.safe_load(job_path.read_text())
    job["throw_cone"].pop("trajectory")
    job_path.write_text(yaml.safe_dump(job))

    with pytest.raises(ValueError, match="high jump"):
        loadout.resolve(_base_profile(), "assassin", "assassin_main",
                        execute=True, manual_trigger=True)


def test_manual_runner_shared_cooldown_starts_at_actual_throw():
    cfg = manual_jump_config(_manual_profile())
    now = [1.0]
    keys = Mock()
    waits = []
    stop = [False]

    def advance(dt):
        waits.append(dt)
        now[0] += dt

    sampler = Mock(side_effect=[325.0, 25.0])
    runner = ManualJumpRunner(keys, cfg, lambda: stop[0], advance,
                              clock=lambda: now[0], delay_sampler=sampler)

    # High throw: jump=1.000, attack=1.325, release=1.377 -> next_due=2.125.
    assert runner.fire("high") == (True, pytest.approx(1.325))
    assert runner.next_due == pytest.approx(2.125)
    assert waits == [pytest.approx(0.325), pytest.approx(0.052)]
    assert keys.mock_calls == [
        call.key_down("alt"), call.key_down("a"), call.key_up("a"), call.key_up("alt"),
    ]

    # Switching to low before 2.125 must not bypass cooldown.
    keys.reset_mock()
    now[0] = 2.100
    assert runner.fire("normal") == (True, None)
    assert keys.mock_calls == []

    # At 2.125, low throw fires: jump=2.125, attack=2.150 -> next_due=2.950.
    now[0] = 2.125
    assert runner.fire("normal") == (True, pytest.approx(2.150))
    assert runner.next_due == pytest.approx(2.950)
    assert sampler.call_args_list == [call(cfg["combos"]["high"]), call(cfg["combos"]["normal"])]


def test_manual_runner_blocks_reentry_and_timeout_does_not_arm_cooldown():
    cfg = manual_jump_config(_manual_profile())
    now = [0.0]
    keys = Mock()
    entered = Barrier(2)
    release_first = Barrier(2)
    second_result = []

    def wait_first(dt):
        if dt > 0.1:
            entered.wait(timeout=2)
            release_first.wait(timeout=2)
        now[0] += dt

    runner = ManualJumpRunner(keys, cfg, lambda: False, wait_first,
                              clock=lambda: now[0], delay_sampler=lambda _c: 325.0)
    t = Thread(target=lambda: runner.fire("high"))
    t.start()
    entered.wait(timeout=2)
    second_result.append(runner.fire("normal"))
    release_first.wait(timeout=2)
    t.join(timeout=2)

    assert second_result == [(True, None)]
    assert keys.mock_calls == [
        call.key_down("alt"), call.key_down("a"), call.key_up("a"), call.key_up("alt"),
    ]

    # Pre-attack timeout leaves next_due unchanged and never presses attack.
    keys.reset_mock()
    now[0] = 0.0
    timeout_runner = ManualJumpRunner(
        keys, cfg, lambda: False, lambda _: now.__setitem__(0, 0.400),
        clock=lambda: now[0], delay_sampler=lambda _c: 325.0,
    )
    assert timeout_runner.fire("high") == (True, None)
    assert timeout_runner.next_due == float("-inf")
    assert keys.mock_calls == [call.key_down("alt"), call.key_up("alt")]


def test_manual_runner_interrupt_during_hold_stops_and_releases():
    cfg = manual_jump_config(_manual_profile())
    now = [0.0]
    stop = [False]
    keys = Mock()

    def wait(dt):
        now[0] += dt
        if dt == pytest.approx(0.052):
            stop[0] = True

    runner = ManualJumpRunner(keys, cfg, lambda: stop[0], wait,
                              clock=lambda: now[0], delay_sampler=lambda _c: 25.0)
    assert runner.fire("normal") == (False, pytest.approx(0.025))
    assert keys.mock_calls == [
        call.key_down("alt"), call.key_down("a"), call.key_up("a"), call.key_up("alt"),
    ]


def test_poll_triggers_arming_no_queue_and_shared_cooldown_on_switch():
    # (time, low_pressed, high_pressed)
    timeline = [
        (0.00, True, False),   # Low held at startup: must not fire; high arms.
        (0.10, False, False),  # Low arms.
        (0.20, True, False),   # Low fires; actual throw at 0.225 -> due 1.025.
        (0.30, False, True),   # Switch to high during cooldown: blocked.
        (0.40, False, False),  # Released before due: nothing queued!
        (1.10, False, False),  # After due, nothing held: nothing fires.
        (1.20, False, True),   # High fires; actual throw at 1.525 -> due 2.325.
        (1.80, True, False),   # Switch to low during cooldown: blocked.
        (2.32, True, False),   # Still 5ms short of due: blocked.
        (2.33, True, False),   # Low fires at 2.33; actual throw at 2.355 -> due 3.155.
        (3.16, True, False),   # Hold repeat low.
    ]
    idx = [0]
    events = []

    def advance(_):
        idx[0] += 1

    def fire(mode):
        t = timeline[idx[0]][0]
        throw_at = t + (0.325 if mode == "high" else 0.025)
        events.append((mode, round(t, 3), round(throw_at, 3)))
        return True, throw_at

    poll_triggers(
        [("normal", lambda: timeline[idx[0]][1]), ("high", lambda: timeline[idx[0]][2])],
        lambda: idx[0] >= len(timeline),
        advance,
        fire,
        0.8,
        clock=lambda: timeline[idx[0]][0],
    )
    assert events == [
        ("normal", 0.2, 0.225),
        ("high", 1.2, 1.525),
        ("normal", 2.33, 2.355),
        ("normal", 3.16, 3.185),
    ]


def test_v09_tap_delegates_through_shared_sequence_with_existing_patches_and_logs():
    ex, keys = make_actor("jump+a")
    row = dict(
        phase="combat", action="attack", reason="direct",
        facing="right", side="right", time=1.0, eligible=True,
        platform=dict(left=0, right=1000, x=500), throw_mode="high",
    )
    ex.latest = ex.processing = row
    ex.clock.return_value = 1.05
    waited = []

    def advance(dt):
        waited.append(dt)
        if len(waited) == 1:
            ex.clock.return_value = 1.375
            ex.publish(dict(phase="combat", action="pause", reason="await_support",
                            eligible=False, facing=None, platform=None, side=None, time=1.30), Mock())

    ex.cancel.wait.side_effect = advance
    with patch("src.decision.v09.sample_jump_delay_ms", return_value=325.0):
        assert ex.tap("attack", 0.05, 1.0) == "attack"
    assert waited == [pytest.approx(0.325), pytest.approx(0.052)]
    assert row["jump_press_time"] == pytest.approx(1.05)
    assert row["jump_delay_ms"] == pytest.approx(325.0)
    assert row["attack_press_time"] == pytest.approx(1.375)
    assert row["apex_elapsed_ms"] == 325
    assert keys.mock_calls == [
        call.key_down("alt"), call.key_down("a"), call.key_up("a"), call.key_up("alt"),
    ]
