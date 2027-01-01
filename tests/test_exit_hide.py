"""Offline mock tests for post-stop Assassin exit stealth (main keyboard '4')."""
from copy import deepcopy
import json
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import yaml

from src.version import __version__ as APP_VERSION
from src.decision import exit_hide, loadout
from src.decision.v09 import ROOT
from src.safety.lie_detector import ProfileWarningStrategy
from tools import trial_v111 as runner, trial_v14


CFG = {
    "key": "4",
    "after_attack_sec": 0.8,
    "settle_sec": 0.10,
    "poll_sec": 0.05,
    "press_sec": 0.055,
    "max_frame_age_sec": 0.24,
}


class FakeClock:
    def __init__(self, start=100.0):
        self.now = float(start)
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, dt):
        self.sleeps.append(float(dt))
        self.now += float(dt)


def _make_executor(reason="deadline", *, stopped=True, active=None, held=None,
                   timing_jump=False, hp_min=45.0, last_cast=None):
    ev = Event()
    if stopped:
        ev.set()
    return SimpleNamespace(
        reason=reason,
        stopped=ev,
        active=active,
        held=held,
        timing_jump=timing_jump,
        hp_min=hp_min,
        last_cast=last_cast,
    )


def _make_cap(hwnd=1, frame=None):
    cap = Mock(hwnd=hwnd)
    cap.grab_frame.return_value = np.zeros((4, 4, 3), dtype=np.uint8) if frame is None else frame
    return cap


def _run(cfg=CFG, *, execute=True, executor=None, keys=None, guard=None, cap=None,
         window=1, warning=None, read_hp=None, rows=(), errors=(), appearance=None,
         clock=None, buff=None):
    clock = clock or FakeClock()
    keys = Mock(_held_keys=set(), _input_blocker=None) if keys is None else keys
    cap = _make_cap(hwnd=window) if cap is None else cap
    warning = Mock(detect=Mock(return_value=(False, 0.0)), timeout=2.0) if warning is None else warning
    read_hp = (lambda _f: 80.0) if read_hp is None else read_hp
    executor = _make_executor() if executor is None else executor
    guard = (lambda: None) if guard is None else guard
    result = exit_hide.run_exit_hide(
        cfg,
        execute=execute,
        executor=executor,
        keys=keys,
        guard=guard,
        cap=cap,
        window=window,
        warning=warning,
        read_hp=read_hp,
        rows=rows,
        errors=errors,
        appearance=appearance,
        clock=clock,
        sleeper=clock.sleep, buff=buff,
    )
    return result, keys, cap, warning, clock


def test_loadout_resolves_exit_hide_only_for_assassin():
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    assassin = loadout.resolve(base, "assassin", "assassin_main", execute=True, attack_key="jump+a")
    assert assassin["keybindings"]["exit_hide"] == CFG
    magician = loadout.resolve(base, "magician", "shiftgolf", execute=True)
    assert "exit_hide" not in magician["keybindings"]


@pytest.mark.parametrize("bad_cfg", [
    "4",
    {"key": "", "after_attack_sec": 0.8, "settle_sec": 0.1, "poll_sec": 0.05, "press_sec": 0.055, "max_frame_age_sec": 0.55},
    {"key": "1", "after_attack_sec": 0.8, "settle_sec": 0.1, "poll_sec": 0.05, "press_sec": 0.055, "max_frame_age_sec": 0.55},
    {"key": "5", "after_attack_sec": 0.8, "settle_sec": 0.1, "poll_sec": 0.05, "press_sec": 0.055, "max_frame_age_sec": 0.55},
    {"key": "a", "after_attack_sec": 0.8, "settle_sec": 0.1, "poll_sec": 0.05, "press_sec": 0.055, "max_frame_age_sec": 0.55},
    {"key": "4", "after_attack_sec": 0.1, "settle_sec": 0.2, "poll_sec": 0.05, "press_sec": 0.055, "max_frame_age_sec": 0.55},
    {"key": "4", "after_attack_sec": 0.8, "settle_sec": 0.1, "poll_sec": 0.0, "press_sec": 0.055, "max_frame_age_sec": 0.55},
    {"key": "4", "after_attack_sec": 0.8, "settle_sec": 0.1, "poll_sec": 0.05, "press_sec": 0.5, "max_frame_age_sec": 0.55},
    {"key": "4", "after_attack_sec": 0.8, "settle_sec": 0.1, "poll_sec": 0.05, "press_sec": 0.055, "max_frame_age_sec": 2.0},
])
def test_loadout_rejects_invalid_or_colliding_exit_hide(bad_cfg):
    avatar = {"keybindings": {"attack": "a"}, "exit_hide": bad_cfg}
    reserved = {"a", "1", "2", "5", "shift", "end", "alt", "left", "right", "up", "down", "ctrl", "c"}
    with pytest.raises(ValueError):
        loadout.exit_hide(avatar, reserved)


@pytest.mark.parametrize("reason", sorted(exit_hide.SAFE_STOP_REASONS))
def test_safe_stop_reasons_press_once_and_record(reason):
    clock = FakeClock(100.0)
    res, keys, cap, warning, _ = _run(executor=_make_executor(reason), clock=clock)
    assert res["attempted"] is True and res["pressed"] is True
    assert res["reason"] == "sent" and res["stop_reason"] == reason
    assert res["key"] == "4" and res["hp"] == 80.0 and res["interrupted"] is False
    assert res["waited_ms"] == pytest.approx(100.0)
    assert keys.mock_calls == [call.key_down("4"), call.key_up("4")]
    assert cap.grab_frame.call_count == 1
    assert warning.detect.call_count == 1


def test_uses_real_macos_input_wrapper_with_ansi_main_keyboard_4(monkeypatch):
    if sys.platform != "darwin":
        monkeypatch.setitem(sys.modules, "Quartz", SimpleNamespace())
    from src.input import macos

    kb = Mock(spec=["press", "release"])
    monkeypatch.setattr(macos, "Controller", lambda: kb)
    controller = macos.MacOSInput()
    res, _, _, _, _ = _run(keys=controller)
    assert res["pressed"] is True and res["reason"] == "sent"
    expected = macos.KeyCode.from_vk(0x15)
    assert kb.mock_calls == [call.press(expected), call.release(expected)]
    assert kb.press.call_args.args[0].vk == 0x15
    assert kb.press.call_args.args[0].char is None
    assert controller._held_keys == set()


@pytest.mark.parametrize("reason", [
    "focus", "manual", "hotkey", "interlock", "human_required", "appearance_alert",
    "health", "hp_potion_depleted", "mp_potion_depleted", "capture", "stale_capture",
    "capture_gap", "stalled", "guard_error", "clock",
    "worker_error", "decision_error", "pipeline_error", "finished", "error",
    "input_stopped", None, "unknown_future_fault",
])
def test_forbidden_and_unknown_stop_reasons_skip_without_waiting_or_pressing(reason):
    res, keys, cap, warning, clock = _run(executor=_make_executor(reason))
    assert res["attempted"] is False and res["pressed"] is False
    assert res["reason"] == f"stop_reason:{reason}"
    assert keys.mock_calls == []
    assert cap.grab_frame.call_count == 0
    assert warning.detect.call_count == 0
    assert clock.sleeps == []


def test_read_only_and_preconditions_skip():
    res, keys, cap, _, clock = _run(execute=False)
    assert res["reason"] == "read_only" and res["pressed"] is False
    assert keys.mock_calls == [] and cap.grab_frame.call_count == 0 and clock.sleeps == []

    res, keys, _, _, _ = _run(errors=["RuntimeError('boom')"])
    assert res["reason"] == "loop_error" and keys.mock_calls == []

    res, keys, _, _, _ = _run(executor=_make_executor(stopped=False))
    assert res["reason"] == "not_stopped" and keys.mock_calls == []

    for bad_exec in (
        _make_executor(active="attack"),
        _make_executor(held="left"),
        _make_executor(timing_jump=True),
    ):
        res, keys, _, _, _ = _run(executor=bad_exec)
        assert res["reason"] == "keys_not_released" and keys.mock_calls == []

    held_keys = Mock(_held_keys={"a"}, _input_blocker=None)
    res, keys, _, _, _ = _run(keys=held_keys)
    assert res["reason"] == "keys_not_released" and keys.mock_calls == []

    blocked = Mock(_held_keys=set(), _input_blocker=lambda: True)
    blocked.is_input_blocked.return_value = True
    res, keys, _, _, _ = _run(keys=blocked)
    assert res["reason"] == "input_blocked"
    keys.key_down.assert_not_called()
    keys.key_up.assert_not_called()


def test_attack_recovery_wait_uses_recent_attack_not_stale_intent():
    clock = FakeClock(100.0)
    res, keys, _, _, _ = _run(executor=_make_executor(last_cast=99.7), clock=clock)
    assert res["pressed"] is True and res["waited_ms"] == pytest.approx(500.0)
    assert keys.mock_calls == [call.key_down("4"), call.key_up("4")]

    # Row with pressed_action='attack' and press_time newer than last_cast extends wait.
    clock = FakeClock(100.0)
    rows = [
        {"action": "attack", "sent": "superseded", "press_time": 99.95},  # stale intent, ignored
        {"action": "attack", "pressed_action": "attack", "sent": "attack", "press_time": 99.8},
        {"action": "left", "pressed_action": "left", "sent": "left", "press_time": 99.99},
    ]
    res, keys, _, _, _ = _run(executor=_make_executor(last_cast=99.0), rows=rows, clock=clock)
    assert res["pressed"] is True and res["waited_ms"] == pytest.approx(600.0)

    # Stale intent alone does not extend wait beyond settle_sec.
    clock = FakeClock(100.0)
    res, keys, _, _, _ = _run(rows=[{"action": "attack", "sent": "superseded", "press_time": 99.99}], clock=clock)
    assert res["pressed"] is True and res["waited_ms"] == pytest.approx(100.0)

    # Future attack timestamp fails closed.
    res, keys, _, _, _ = _run(executor=_make_executor(last_cast=100.5), clock=FakeClock(100.0))
    assert res["reason"] == "clock_error" and keys.mock_calls == []


def test_guard_loss_during_wait_or_after_warning_aborts():
    # Immediate guard rejection.
    res, keys, cap, _, clock = _run(guard=lambda: "focus")
    assert res["reason"] == "guard:focus" and keys.mock_calls == [] and clock.sleeps == []
    assert cap.grab_frame.call_count == 0

    # Focus lost mid-wait aborts without grabbing or pressing.
    states = iter([None, "focus"])
    clock = FakeClock(100.0)
    res, keys, cap, _, _ = _run(
        executor=_make_executor(last_cast=99.9),
        guard=lambda: next(states, "focus"),
        clock=clock,
    )
    assert res["reason"] == "wait_guard:focus" and res["pressed"] is False
    assert keys.mock_calls == [] and cap.grab_frame.call_count == 0

    # Hotkey pressed during warning check aborts after warning completes.
    guard_state = {"value": None}
    def detect(_frame):
        guard_state["value"] = "hotkey"
        return False, 0.0
    warning = Mock(detect=detect, timeout=2.0)
    res, keys, _, _, _ = _run(guard=lambda: guard_state["value"], warning=warning)
    assert res["reason"] == "post_warning_guard:hotkey" and keys.mock_calls == []


def test_warning_appearance_capture_and_hp_checks_fail_closed():
    # Lie detector detected on fresh frame.
    warning = Mock(detect=Mock(return_value=(True, 0.96)), timeout=2.0)
    res, keys, _, _, _ = _run(warning=warning)
    assert res["reason"] == "lie_detector" and res["warning_score"] == 0.96 and keys.mock_calls == []

    # OCR failure or timeout fails closed.
    warning = Mock(detect=Mock(side_effect=RuntimeError("ocr down")), timeout=2.0)
    res, keys, _, _, _ = _run(warning=warning)
    assert res["reason"] == "lie_detector_error" and keys.mock_calls == []

    import time
    warning = Mock(detect=lambda _f: (time.sleep(0.2), (False, 0.0))[1], timeout=0.03)
    res, keys, _, _, _ = _run(warning=warning)
    assert res["reason"] == "lie_detector_timeout" and keys.mock_calls == []

    # Appearance hit (already set or freshly matched).
    res, keys, _, _, _ = _run(appearance=SimpleNamespace(hit={"template": "x"}, poll=lambda *_: True))
    assert res["reason"] == "appearance_alert" and keys.mock_calls == []
    res, keys, _, _, _ = _run(appearance=SimpleNamespace(hit=None, poll=lambda *_: True))
    assert res["reason"] == "appearance_alert" and keys.mock_calls == []

    # Capture missing or window switched.
    bad_cap = Mock(hwnd=1)
    bad_cap.grab_frame.return_value = None
    res, keys, _, _, _ = _run(cap=bad_cap)
    assert res["reason"] == "capture_failed" and keys.mock_calls == []
    swapped = Mock(hwnd=2)
    swapped.grab_frame.return_value = np.zeros((4, 4, 3), dtype=np.uint8)
    res, keys, _, _, _ = _run(cap=swapped, window=1)
    assert res["reason"] == "window_changed" and keys.mock_calls == []

    # Dangerous / unreadable HP.
    for hp, expected in [
        (None, "health_unreadable"),
        (float("nan"), "health_unreadable"),
        (45.0, "health_unsafe"),
        (12.0, "health_unsafe"),
        (105.0, "health_unsafe"),
    ]:
        res, keys, _, _, _ = _run(read_hp=lambda _f, v=hp: v)
        assert res["reason"] == expected and keys.mock_calls == []
    res, keys, _, _, _ = _run(read_hp=Mock(side_effect=RuntimeError("bar fail")))
    assert res["reason"] == "health_error" and keys.mock_calls == []


def test_slow_warning_rechecks_fresh_frame_for_hp_and_title():
    clock = FakeClock(100.0)
    f1 = np.zeros((4, 4, 3), dtype=np.uint8)
    f2 = np.ones((4, 4, 3), dtype=np.uint8)
    cap = Mock(hwnd=1)
    cap.grab_frame.side_effect = [f1, f2]

    warning = object.__new__(ProfileWarningStrategy)
    warning.timeout = 2.0
    def slow_detect(_frame):
        clock.now += 0.8  # exceeds max_frame_age_sec (0.55)
        return False, 0.0
    warning.detect = slow_detect
    warning._match_title = Mock(return_value=("guide_title", 0.95))

    res, keys, _, _, _ = _run(cap=cap, warning=warning, clock=clock)
    assert res["reason"] == "lie_detector" and res["warning_score"] == 0.95
    assert cap.grab_frame.call_count == 2
    warning._match_title.assert_called_once_with(f2)
    assert keys.mock_calls == []

    # Safe fresh frame after slow OCR still presses once.
    clock = FakeClock(100.0)
    cap.grab_frame.side_effect = [f1, f2]
    warning._match_title = Mock(return_value=(None, 0.0))
    hp_seen = []
    res, keys, _, _, _ = _run(cap=cap, warning=warning, clock=clock,
                              read_hp=lambda f: (hp_seen.append(f), 72.0)[1])
    assert res["pressed"] is True and res["reason"] == "sent" and res["hp"] == 72.0
    assert hp_seen == [f2]
    assert keys.mock_calls == [call.key_down("4"), call.key_up("4")]


def test_key_up_guaranteed_when_interrupted_or_sleep_fails():
    clock = FakeClock(100.0)
    state = {"reason": None}
    keys = Mock(_held_keys=set(), _input_blocker=None)
    keys.key_down.side_effect = lambda _k: state.__setitem__("reason", "hotkey")
    res, keys, _, _, _ = _run(keys=keys, guard=lambda: state["reason"], clock=clock)
    assert res["pressed"] is True and res["interrupted"] is True and res["reason"] == "sent"
    assert keys.mock_calls == [call.key_down("4"), call.key_up("4")]

    class BoomClock(FakeClock):
        def sleep(self, dt):
            if self.now >= 100.1:
                raise RuntimeError("sleep fail")
            super().sleep(dt)
    res, keys, _, _, _ = _run(clock=BoomClock(100.0))
    assert res["attempted"] is True and res["pressed"] is True
    assert res["reason"].startswith("input_error:")
    assert keys.mock_calls == [call.key_down("4"), call.key_up("4")]


@pytest.mark.parametrize("integrated", [False, True])
def test_trial_v111_run_wires_exit_hide_for_assassin_only(monkeypatch, tmp_path, integrated):
    # The mocked screen and keyboard below are both macOS adapters. Never let
    # a Windows test host select its real capture or input implementation.
    if sys.platform == "darwin":
        import pynput.keyboard
    monkeypatch.setattr("tools.patrol_platform.is_windows", lambda: False)
    monkeypatch.setattr(runner.config, "_config", deepcopy(runner.config._config))
    monkeypatch.setattr(runner.config, "user_path", runner.config.user_path)

    cap = Mock(hwnd=1)
    cap.find_window.return_value = 1
    cap.grab_frame.return_value = np.zeros((796, 1366, 3), dtype=np.uint8)
    for name, attrs in {
        "Quartz": dict(CGPreflightScreenCaptureAccess=lambda: True, CGPreflightPostEventAccess=lambda: True),
        "src.capture.macos": dict(MacOSCapturer=lambda: cap),
        "src.capture.macos_window": dict(window_by_id=lambda _: SimpleNamespace(pid=10),
                                         is_window_focused=lambda *_: True,
                                         visible_windows=lambda: [SimpleNamespace(id=1, pid=10)]),
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))
    for flag in ("is_running", "lie_detector_active", "is_paused"):
        monkeypatch.setattr(runner.context, flag, False)
    monkeypatch.setattr(runner, "is_window_active_front", lambda *_: True)
    monkeypatch.setattr(runner, "FocusGuard", Mock(return_value=Mock(_is_key_pressed=lambda _: False)))
    monkeypatch.setattr(runner, "AppearanceWatch", lambda _: SimpleNamespace(hit=None, poll=lambda *_: False))
    monkeypatch.setattr(runner, "wait_for_plate", lambda *a, **kw: (0., None, (300, 610)))
    monkeypatch.setattr(runner, "ProfileWarningStrategy",
                        lambda _: Mock(detect=Mock(return_value=(False, 0.0)), timeout=2.0))
    announce = Mock()
    monkeypatch.setattr(runner, "announce_stop", announce)
    alarm_mock = Mock()
    monkeypatch.setattr(runner, "LieDetectorGuard", Mock(return_value=alarm_mock))

    from src.input import macos
    kb = Mock(spec=["press", "release"])
    monkeypatch.setattr(macos, "Controller", lambda: kb)
    monkeypatch.setattr(trial_v14.PriorityPlatform, "warmup_frame", lambda *_: None)
    monkeypatch.setattr(trial_v14.PriorityPlatform, "read_vitals", lambda *_: (82.0, 70.0))

    def finish_at_deadline(loop, _frames):
        loop.executor.halt("deadline")

    monkeypatch.setattr(runner.SceneLoop, "run", finish_at_deadline)
    hide_spy = Mock(wraps=exit_hide.run_exit_hide)
    monkeypatch.setattr(runner, "run_exit_hide", hide_spy)

    def invoke(name, mode, *extra):
        output = tmp_path / name
        monkeypatch.setattr(sys, "argv", [
            "trial", "--profile", "mscw_classic", mode, "--output", str(output), *extra,
        ])
        if integrated:
            from tools import trial_v15
            trial_v15.main()
        else:
            runner.main(variant=trial_v14.variant(), custom_trial=True, floor_strategy=True,
                        default_seconds=300)
        return json.loads((output / "trial.json").read_text())

    # Execute mode: 5-minute deadline -> single main-keyboard '4' press recorded.
    data = invoke("assassin_exec", "--execute", "--job", "assassin", "--character", "assassin_main",
                  "--attack-key", "jump+a", "--seconds", "300")
    assert data["seconds"] == 300
    if integrated:
        assert data["version"] == APP_VERSION
        assert data["support_settle_frames"] == 2 and data["settle_sec"] == .10
        assert data["predict_attacks"] is False
        assert data["attack_strategy"] == "throw" and data["exit_strategy"] == "dark_sight"
        assert data["attack_reach_px"] == 400 and data["vertical_reach"]["mode"] == "cone"
        assert data["repeat_sec"] == 0.80 and data["attack_cooldown_sec"] == 0.70
    assert data["exit_hide"]["pressed"] is True and data["exit_hide"]["reason"] == "sent"
    assert data["exit_hide"]["key"] == "4" and data["exit_hide"]["stop_reason"] == "deadline"
    expected_4 = macos.KeyCode.from_vk(0x15)
    assert kb.mock_calls == [call.press(expected_4), call.release(expected_4)]
    announce.assert_called_with("巡航", "deadline")

    # Read-only mode: skipped, no key press.
    kb.reset_mock()
    ro = invoke("assassin_ro", "--read-only", "--job", "assassin", "--character", "assassin_main",
                "--attack-key", "jump+a", "--seconds", "300")
    assert ro["exit_hide"]["pressed"] is False and ro["exit_hide"]["reason"] == "read_only"
    assert kb.mock_calls == []

    # Fresh lie detector during exit check -> alarm + announce human_required, no key press.
    kb.reset_mock()
    announce.reset_mock()
    monkeypatch.setattr(runner, "ProfileWarningStrategy",
                        lambda _: Mock(detect=Mock(return_value=(True, 0.99)), timeout=2.0))
    ld = invoke("assassin_ld", "--execute", "--job", "assassin", "--character", "assassin_main",
                "--attack-key", "jump+a", "--seconds", "300")
    assert ld["exit_hide"]["pressed"] is False and ld["exit_hide"]["reason"] == "lie_detector"
    assert kb.mock_calls == []
    alarm_mock.trigger_alarm.assert_called_once_with("V111_exit_hide", 0.99)
    announce.assert_called_with("巡航", "human_required")

    # Shiftgolf (no exit_hide configured): untouched.
    kb.reset_mock()
    hide_spy.reset_mock()
    mg = invoke("magician_exec", "--execute")
    assert "exit_hide" not in mg
    if integrated:
        assert mg["support_settle_frames"] == 3 and mg["settle_sec"] == .16
        assert mg["attack_strategy"] == "direct" and mg["exit_strategy"] == "release"
        assert mg["predict_attacks"] is False and mg["attack_reach_px"] == 300
        assert mg["repeat_sec"] == 0.85 and mg["attack_cooldown_sec"] == 0.45
        assert mg["vertical_reach"] == dict(mode="rect", up=90, down=55)
        assert mg["input_timing"] == dict(down_time_min=0.035, down_time_mean=0.055, down_time_max=0.095)
        forecast = invoke("mage_prediction", "--execute", "--predict-attacks", "--one-shot")
        assert forecast["predict_attacks"] and forecast["one_shot"]
        assert forecast["settings_sha256"] != mg["settings_sha256"]
        assert "exit_hide" not in forecast
    hide_spy.assert_not_called()
    assert kb.mock_calls == []

    if integrated:
        # Low HP must never fall through to the ordinary assassin exit.
        def health_stop(loop, _frames):
            loop.executor.halt("health")
            loop.stop_timing = dict(status="health_low", frame=1, hp=10)
            loop.incidents["incident"] = (dict(stop="health", frame=1, time=runner.monotonic()), cap.grab_frame())

        from src.decision import health_exit
        monkeypatch.setattr(runner.SceneLoop, "run", health_stop)
        monkeypatch.setattr(runner, "ProfileWarningStrategy",
                            lambda _: Mock(detect=Mock(return_value=(False, 0.0)), timeout=2.,
                                           _pending=None, waiting=False))
        monkeypatch.setattr(health_exit, "identify_player", lambda f, p, players: SimpleNamespace(
            matched=True, job=players[0][0], character=players[0][1]))
        monkeypatch.setattr(trial_v14.PriorityPlatform, "read_vitals", lambda *_: (10., 80.))
        stopped = invoke("hp_stop", "--execute", "--job", "assassin", "--character", "assassin_main",
                         "--attack-key", "jump+a", "--hp-stop-pct", "10")
        assert stopped["health_exit"]["reason"] == "stop_only"
        assert "exit_hide" not in stopped and not kb.mock_calls
        town = invoke("hp_town", "--execute", "--hp-stop-pct", "10",
                      "--hp-stop-action", "town", "--town-key", "9")
        assert town["health_exit"]["action"] == "town"
        assert town["health_exit"]["pressed"] and not town["health_exit"]["confirmed"]
        assert [c[0] for c in kb.mock_calls] == ["press", "release"]
        assert "exit_hide" not in town and hide_spy.call_count == 0


@pytest.mark.parametrize("reason", ["expired", "stale_result"])
def test_stale_decision_never_authorizes_hide_without_fresh_checks(reason):
    cap = _make_cap()
    cap.grab_frame.return_value = None
    result, keys, *_ = _run(executor=_make_executor(reason), cap=cap)
    assert result["reason"] == "capture_failed" and not keys.mock_calls
    result, keys, *_ = _run(executor=_make_executor(reason), read_hp=lambda _: 1)
    assert result["reason"] == "health_unsafe" and not keys.mock_calls


@pytest.mark.parametrize("stop", ["patrol_bounds_map_mismatch", "patrol_bounds_lost",
                                  "patrol_bounds_off_layer", "home_return_too_far", "exploration_stalled"])
def test_navigation_stop_uses_buff_before_and_after_one_toggle(stop):
    buff = Mock(verify_sec=.2)
    buff.active.side_effect = [False, False, True]
    result, keys, *_ = _run(executor=_make_executor(stop), buff=buff)
    assert result["confirmed"] and keys.mock_calls == [call.key_down("4"), call.key_up("4")]
    for value, reason in [(True, "already_hidden"), (None, "icon_uncertain")]:
        buff.active.side_effect = [value]
        result, keys, *_ = _run(executor=_make_executor(stop), buff=buff)
        assert result["reason"] == reason and not keys.mock_calls


def test_low_health_one_potion_then_recheck_no_repeat():
    ex = _make_executor("health")
    ex.supply_keys = dict(potion_hp="shift")
    buff = Mock(verify_sec=.2, potion_wait=.1)
    buff.active.return_value = False
    result, keys, *_ = _run(executor=ex, buff=buff, read_hp=lambda _: 15)
    assert result["potion_sent"] and not result["confirmed"]
    assert keys.mock_calls == [call.key_down("shift"), call.key_up("shift"),
                               call.key_down("4"), call.key_up("4")]
    result, keys, *_ = _run(executor=ex, buff=buff, read_hp=Mock(side_effect=[15, None]))
    assert result["reason"] == "health_unreadable"
    assert keys.mock_calls == [call.key_down("shift"), call.key_up("shift")]


@pytest.fixture
def emergency(monkeypatch):
    from src.decision import health_exit

    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    profile = loadout.resolve(base, "assassin", "assassin_main", execute=True, attack_key="jump+a")
    clock = FakeClock()
    identity = Mock(return_value=SimpleNamespace(matched=True, job="assassin", character="assassin_main"))
    monkeypatch.setattr(health_exit, "identify_player", identity)
    args = SimpleNamespace(execute=True, hp_stop_pct=10, hp_stop_action="town", town_key="9")
    cap = _make_cap()
    keys = Mock(_held_keys=set(), _input_blocker=None)
    warning = Mock(detect=Mock(return_value=(False, 0.)), _pending=None, waiting=False)
    actor = _make_executor(reason="health", hp_min=10)
    actor.supply_keys = dict(potion_hp="shift")
    defaults = dict(profile=profile, args=args, executor=actor, keys=keys,
                    guard=lambda: None, cap=cap, window=1, warning=warning, read_hp=lambda f: 10.,
                    clock=clock, sleeper=clock.sleep, trigger_hp=10.)
    return SimpleNamespace(**defaults, identity=identity, run=lambda **kwargs: health_exit.run_health_exit(
        **{**defaults, **kwargs}))


@pytest.mark.parametrize("value", [None, 0, -1, 101, 11, float("nan"), float("inf"), False])
def test_health_exit_requires_two_real_low_readings(emergency, value):
    a = emergency
    assert not a.run(trigger_hp=value)["attempted"]
    assert not a.cap.grab_frame.called
    assert not a.run(read_hp=lambda f: value)["attempted"]
    assert not a.keys.mock_calls


@pytest.mark.parametrize("reason", ["global_stop", "focus", "human_required", "expired", "stale_result",
                                    "manual", "appearance_alert", "stalled"])
def test_health_exit_never_handles_other_stop_reasons(emergency, reason):
    a = emergency
    a.executor.reason = reason
    assert not a.run()["attempted"] and not a.keys.mock_calls


def test_health_exit_scroll_only_after_identity_and_freshness(emergency):
    a = emergency
    a.identity.return_value.character = "someone_else"
    assert a.run()["reason"] == "identity_mismatch"
    a.identity.return_value.character = "assassin_main"
    a.identity.side_effect = lambda *args: (a.clock.sleep(2.), a.identity.return_value)[1]
    assert a.run()["reason"] == "stale_frame"
    a.identity.side_effect = None
    assert a.run(guard=lambda: "global_stop")["reason"] == "guard:global_stop"
    assert not a.keys.mock_calls
    result = a.run()
    assert result["pressed"] and result["reason"] == "sent" and not result["confirmed"]
    assert a.keys.mock_calls == [call.key_down("9"), call.key_up("9")]


def test_health_exit_scroll_uses_canonical_client_default_and_rejects_capture(emergency):
    a = emergency
    assert a.profile["patrol_desktop"]["town_key"] == "="
    a.args.town_key = "F7"
    assert a.run()["reason"] == "invalid_exit" and not a.keys.mock_calls
    a.args.town_key = "equals"
    assert a.run()["pressed"]
    assert a.keys.mock_calls == [call.key_down("="), call.key_up("=")]


def test_health_exit_scroll_uses_macos_ansi_equals(emergency, monkeypatch):
    if sys.platform != "darwin":
        monkeypatch.setitem(sys.modules, "Quartz", SimpleNamespace())
    from src.input import macos

    kb = Mock(spec=["press", "release"])
    monkeypatch.setattr(macos, "Controller", lambda: kb)
    controller = macos.MacOSInput()
    emergency.args.town_key = emergency.profile["patrol_desktop"]["town_key"]
    result = emergency.run(keys=controller)
    expected = macos.KeyCode.from_vk(0x18)
    assert result["pressed"] and not controller._held_keys
    assert kb.mock_calls == [call.press(expected), call.release(expected)]


def test_health_exit_pending_warning_and_rejected_input(emergency):
    from concurrent.futures import Future
    a = emergency
    a.warning._pending = Future()
    assert a.run()["reason"] == "warning_pending"
    a.warning._pending.set_result((True, .95))
    assert a.run()["reason"] == "lie_detector"
    a.warning._pending = None
    a.warning.detect.return_value = (True, .98)
    assert a.run()["reason"] == "lie_detector"
    a.warning.detect.return_value = (False, 0.)
    assert a.run(appearance=SimpleNamespace(hit=True))["reason"] == "appearance_alert"
    a.args.town_key = "shift"
    assert a.run()["reason"] == "invalid_exit"
    a.args.town_key = "9"
    a.args.execute = False
    assert a.run()["reason"] == "read_only"
    assert not a.keys.mock_calls
    a.args.execute = True

    class Refuse:
        def try_key_down(self, key):
            return False

    result = a.run(keys=Refuse())
    assert result["reason"] == "input_rejected" and not result["pressed"]


def test_health_exit_stealth_uses_single_toggle_no_implicit_potion(emergency):
    a = emergency
    a.args.hp_stop_action, a.args.town_key = "hide", None
    buff = Mock(verify_sec=.2)
    buff.active.side_effect = [True, None, False, True]
    assert a.run(buff=buff)["reason"] == "already_hidden"
    assert a.run(buff=buff)["reason"] == "icon_uncertain"
    assert not a.keys.mock_calls
    result = a.run(buff=buff)
    assert result["pressed"] and result["confirmed"]
    key = a.profile["keybindings"]["exit_hide"]["key"]
    assert a.keys.mock_calls == [call.key_down(key), call.key_up(key)]


@pytest.mark.parametrize("reason", ["stale_result", "expired", "stale_capture", "capture_gap", "stalled", "global_stop"])
def test_integrated_timing_failures_never_start_old_exit_stealth(reason):
    keys = Mock()
    cap = _make_cap()
    result = exit_hide.run_exit_hide(CFG, execute=True, executor=_make_executor(reason), keys=keys,
                                     guard=lambda: None, cap=cap, window=1, warning=Mock(),
                                     read_hp=lambda _: 90., rows=(), buff=Mock(), integrated=True)
    assert result["reason"] == f"stop_reason:{reason}"
    assert not keys.mock_calls and not cap.grab_frame.called


def test_health_exit_stale_or_unmatched_capture_is_not_authority():
    from src.decision.health_exit import automatic_trigger
    details = dict(stop="health", frame=4, time=100.)
    loop = SimpleNamespace(incidents={"incident": (details, None)},
                           stop_timing=dict(status="health_low", frame=4, hp=9.),
                           executor=SimpleNamespace(cfg=SimpleNamespace(grace=.2)))
    assert automatic_trigger(loop, FakeClock(100.1)) == 9.
    assert automatic_trigger(loop, FakeClock(100.3)) is None
    assert automatic_trigger(loop, FakeClock(99.9)) is None
    details["frame"] = 2
    assert automatic_trigger(loop, FakeClock(100.1)) is None


def test_buff_slots():
    cfg = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())["vision"]["exit_hide_icon"]
    detector = runner.HideBuff(cfg)
    w, h = cfg["frame_size"]
    frame = np.zeros((h, w, 3), np.uint8)
    assert detector.active(frame) is False and detector.active(frame[:-1]) is None
    for slot in range(cfg["slots"]):
        frame.fill(0)
        y = cfg["top"]
        x = w - cfg["right"] - cfg["stride"] * slot
        th, tw = detector.template.shape[:2]
        frame[y:y+th, x-tw:x] = detector.template
        assert detector.active(frame) is True


@pytest.mark.parametrize("reason", ["focus", "hotkey", "manual", "interlock", "human_required",
                                    "appearance_alert", "input_stopped", "unknown_future_fault"])
def test_buff_vision_does_not_override_input_prohibitions(reason):
    result, keys, cap, *_ = _run(executor=_make_executor(reason), buff=Mock())
    assert result["reason"] == f"stop_reason:{reason}"
    assert not keys.mock_calls and not cap.grab_frame.called
