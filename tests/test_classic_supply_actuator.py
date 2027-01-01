"""Offline unit tests for classic_cn supply, facing, and runtime_sec extensions."""
from __future__ import annotations

from copy import deepcopy
import threading
import time

import numpy as np
import pytest

from tools.classic_actuator import ClassicActuator
from tests.test_classic_actuator import (
    FakeClock, FakeObserver, RecordingInput, _box, _frame, _make_actuator,
    _merged_profile as _profile, _wait_until,
)


def _confirm_ocr(act: ClassicActuator, clk: FakeClock, frame: np.ndarray) -> None:
    sent, stop = act.step(frame, clk(), "wait", 90.0, 80.0)
    assert (sent, stop) == ("wait_ocr", None)
    assert _wait_until(lambda: act.warning_confirmed)


def test_optional_potion_keybindings_unconfigured_never_execute():
    # Even if root profile["keybindings"] has potion keys, classic_controls must opt in.
    prof = _profile()
    prof["keybindings"]["potion_hp"] = "page down"
    prof["keybindings"]["potion_mp"] = "page up"
    prof["classic_controls"]["keybindings"].pop("potion_hp", None)
    prof["classic_controls"]["keybindings"].pop("potion_mp", None)

    created = {"count": 0}

    def _factory():
        created["count"] += 1
        return RecordingInput()

    act, _obs, clk, _ = _make_actuator(execute=True, profile=prof, input_factory=_factory)
    try:
        frame = _frame()
        _confirm_ocr(act, clk, frame)
        clk.advance(0.05)
        assert act.step(frame, clk(), "potion_hp", 90.0, 80.0) == ("potion_hp_unconfigured", None)
        clk.advance(0.05)
        assert act.step(frame, clk(), "potion_mp", 90.0, 80.0) == ("potion_mp_unconfigured", None)
        assert created["count"] == 0
    finally:
        act.close()

    # Unconfigured potions in read-only mode must not emit dry_potion_*.
    act_ro, _obs_ro, clk_ro, _ = _make_actuator(execute=False, profile=prof)
    try:
        frame = _frame()
        _confirm_ocr(act_ro, clk_ro, frame)
        clk_ro.advance(0.05)
        assert act_ro.step(frame, clk_ro(), "potion_hp", 90.0, 80.0) == ("potion_hp_unconfigured", None)
        clk_ro.advance(0.05)
        assert act_ro.step(frame, clk_ro(), "potion_mp", 90.0, 80.0) == ("potion_mp_unconfigured", None)
    finally:
        act_ro.close()

    # Explicit null is treated as unconfigured; configuring only potion_hp leaves potion_mp blocked.
    one_side = _profile()
    one_side["classic_controls"]["keybindings"]["potion_hp"] = "insert"
    one_side["classic_controls"]["keybindings"]["potion_mp"] = None
    act_one, _obs_one, clk_one, keys_one = _make_actuator(execute=True, profile=one_side)
    assert keys_one is not None
    try:
        frame = _frame()
        _confirm_ocr(act_one, clk_one, frame)
        clk_one.advance(0.05)
        assert act_one.step(frame, clk_one(), "left", 90.0, 80.0) == ("left", None)
        assert keys_one.held == {"left"}
        clk_one.advance(0.05)
        assert act_one.step(frame, clk_one(), "potion_mp", 90.0, 80.0) == ("potion_mp_unconfigured", None)
        assert keys_one.held == set()
        assert ("down", "insert") not in keys_one.events
        clk_one.advance(0.05)
        assert act_one.step(frame, clk_one(), "potion_hp", 90.0, 80.0) == ("potion_hp", None)
        assert ("down", "insert") in keys_one.events and ("up", "insert") in keys_one.events
    finally:
        act_one.close()

    # Blank or non-string potion bindings must raise ValueError.
    for bad_key in ("", "   ", 123, False):
        bad_prof = _profile()
        bad_prof["classic_controls"]["keybindings"]["potion_hp"] = bad_key
        with pytest.raises(ValueError):
            ClassicActuator(bad_prof, 1, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)


@pytest.mark.parametrize(
    "field, value",
    [
        ("potion_hp", "left"),
        ("potion_hp", "right"),
        ("potion_hp", "ctrl"),
        ("potion_hp", "left_ctrl"),
        ("potion_hp", "right_ctrl"),
        ("potion_hp", "left ctrl"),
        ("potion_hp", "right ctrl"),
        ("potion_hp", "ctrl_l"),
        ("potion_hp", "ctrl_r"),
        ("potion_hp", "LEFT_CTRL"),
        ("potion_mp", "left_ctrl"),
        ("potion_hp", "F7"),
        ("potion_hp", "f8"),
        ("potion_mp", "F8"),
        ("potion_hp", "f12"),
        ("potion_mp", "F12"),
        ("potion_hp", "f9"),
        ("potion_mp", "f10"),
    ],
)
def test_potion_keybinding_conflicts_rejected(field: str, value: str):
    prof = _profile()
    # Exercise aliases against a user-selected modifier, independent of the default layout.
    prof["classic_controls"]["keybindings"]["attack"] = "ctrl"
    prof["classic_controls"]["keybindings"][field] = value
    with pytest.raises(ValueError, match="collide|distinct"):
        ClassicActuator(prof, 1, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)


def test_potion_pairwise_hotkey_and_alias_conflicts_and_valid_keys():
    # Pairwise conflict including case and page_up alias.
    for hp_key, mp_key in (("home", "home"), ("b", "B"), ("page_up", "page up"), ("equal", "=")):
        prof = _profile()
        prof["classic_controls"]["keybindings"]["potion_hp"] = hp_key
        prof["classic_controls"]["keybindings"]["potion_mp"] = mp_key
        with pytest.raises(ValueError, match="collide|distinct"):
            ClassicActuator(prof, 1, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)

    # Collisions with safety.focus_guard and desktop_hotkeys (stop & other entries) and esc alias.
    prof_hk = _profile()
    prof_hk["safety"] = {"focus_guard": {"pause_hotkey": "f6", "terminate_hotkey": "escape"}}
    prof_hk["desktop_hotkeys"] = {"stop": "f7", "toggle": "f5"}
    for bad_key in ("f6", "esc", "f7", "f5"):
        cand = deepcopy(prof_hk)
        cand["classic_controls"]["keybindings"]["potion_hp"] = bad_key
        with pytest.raises(ValueError, match="collide"):
            ClassicActuator(cand, 1, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)

    # Hotkey set to ctrl collides with potion_mp alias left_ctrl.
    prof_ctrl_hk = _profile()
    prof_ctrl_hk["classic_controls"]["keybindings"]["attack"] = "z"
    prof_ctrl_hk["classic_controls"]["keybindings"]["potion_mp"] = "left_ctrl"
    prof_ctrl_hk["classic_controls"]["hotkeys"]["pause"] = "ctrl"
    with pytest.raises(ValueError, match="collide"):
        ClassicActuator(prof_ctrl_hk, 1, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)

    # Unsupported modifier alias is still rejected even without collision.
    prof_alias_only = _profile()
    prof_alias_only["classic_controls"]["keybindings"]["attack"] = "z"
    prof_alias_only["classic_controls"]["keybindings"]["potion_hp"] = "left_ctrl"
    with pytest.raises(ValueError):
        ClassicActuator(prof_alias_only, 1, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)

    # Valid non-conflicting bindings normalize page_up -> "page up".
    valid = _profile()
    valid["classic_controls"]["keybindings"]["potion_hp"] = "home"
    valid["classic_controls"]["keybindings"]["potion_mp"] = "page_up"
    act, _obs, clk, keys = _make_actuator(execute=True, profile=valid)
    assert keys is not None
    try:
        frame = _frame()
        _confirm_ocr(act, clk, frame)
        clk.advance(0.05)
        assert act.step(frame, clk(), "potion_hp", 90.0, 80.0) == ("potion_hp", None)
        clk.advance(0.05)
        assert act.step(frame, clk(), "potion_mp", 90.0, 80.0) == ("potion_mp", None)
        assert keys.events == [("down", "home"), ("up", "home"), ("down", "page up"), ("up", "page up")]
        assert keys.held == set()
    finally:
        act.close()


def test_timing_config_defaults_and_validation():
    prof = _profile()
    prof["classic_controls"]["timing"].pop("potion_cooldown_sec", None)
    prof["classic_controls"]["timing"].pop("face_tap_sec", None)
    prof["classic_controls"]["timing"]["attack_tap_sec"] = 0.03
    prof["classic_controls"]["timing"]["attack_cooldown_sec"] = 0.30
    prof["classic_controls"]["keybindings"]["potion_hp"] = "insert"
    act, _obs, clk, keys = _make_actuator(execute=True, profile=prof)
    assert keys is not None
    try:
        assert act._cfg.potion_cooldown_sec == pytest.approx(0.30)
        assert act._cfg.face_tap_sec == pytest.approx(0.03)
        frame = _frame()
        _confirm_ocr(act, clk, frame)
        clk.advance(0.05)
        assert act.step(frame, clk(), "potion_hp", 90.0, 80.0) == ("potion_hp", None)
        clk.advance(0.25)
        assert act.step(frame, clk(), "potion_hp", 90.0, 80.0) == ("potion_hp_cooldown", None)
        clk.advance(0.06)
        assert act.step(frame, clk(), "potion_hp", 90.0, 80.0) == ("potion_hp", None)
    finally:
        act.close()

    for bad_potion_cd in (0.0, -0.1, 0.03, 0.02, float("nan"), float("inf"), True, "0.5"):
        bad = _profile()
        bad["classic_controls"]["timing"]["attack_tap_sec"] = 0.03
        bad["classic_controls"]["timing"]["potion_cooldown_sec"] = bad_potion_cd
        with pytest.raises(ValueError, match="potion_cooldown_sec"):
            ClassicActuator(bad, 1, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)

    for bad_face_tap in (0.0, -0.01, 0.16, float("nan"), float("inf"), False, "0.05"):
        bad = _profile()
        bad["classic_controls"]["timing"]["face_tap_sec"] = bad_face_tap
        with pytest.raises(ValueError, match="face_tap_sec"):
            ClassicActuator(bad, 1, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)


def test_independent_cooldowns_and_continuous_attack_not_swallowed():
    prof = _profile()
    prof["classic_controls"]["keybindings"]["potion_hp"] = "insert"
    prof["classic_controls"]["keybindings"]["potion_mp"] = "page_up"
    prof["classic_controls"]["timing"]["attack_tap_sec"] = 0.02
    prof["classic_controls"]["timing"]["attack_cooldown_sec"] = 0.30
    prof["classic_controls"]["timing"]["potion_cooldown_sec"] = 0.80
    prof["classic_controls"]["timing"]["face_tap_sec"] = 0.04
    act, _obs, clk, keys = _make_actuator(execute=True, profile=prof)
    assert keys is not None
    try:
        frame = _frame()
        _confirm_ocr(act, clk, frame)

        # Hold right first so we verify tap releases walk key before pressing.
        clk.advance(0.05)
        assert act.step(frame, clk(), "right", 90.0, 80.0) == ("right", None)
        assert keys.held == {"right"}

        # t = +0.05: face_left releases right and taps left.
        clk.advance(0.05)
        keys.events.clear()
        assert act.step(frame, clk(), "face_left", 90.0, 80.0) == ("face_left", None)
        assert keys.events == [("up", "right"), ("down", "left"), ("up", "left")]
        assert keys.held == set()

        # t = +0.02: face_left still in its own 0.04s cooldown; face_right and attack proceed.
        clk.advance(0.02)
        assert act.step(frame, clk(), "face_left", 90.0, 80.0) == ("face_left_cooldown", None)
        clk.advance(0.01)
        assert act.step(frame, clk(), "face_right", 90.0, 80.0) == ("face_right", None)
        clk.advance(0.02)
        assert act.step(frame, clk(), "face_left", 90.0, 80.0) == ("face_left", None)

        # Attack, potion_hp, and potion_mp do not block each other's cooldowns.
        clk.advance(0.05)
        keys.events.clear()
        assert act.step(frame, clk(), "attack", 90.0, 80.0) == ("attack", None)
        clk.advance(0.05)
        assert act.step(frame, clk(), "potion_hp", 90.0, 80.0) == ("potion_hp", None)
        clk.advance(0.05)
        assert act.step(frame, clk(), "potion_mp", 90.0, 80.0) == ("potion_mp", None)
        assert keys.events == [
            ("down", "a"),
            ("up", "a"),
            ("down", "insert"),
            ("up", "insert"),
            ("down", "page up"),
            ("up", "page up"),
        ]
        assert keys.held == set()

        # Attack cooldown elapsed (0.31s since attack) while potions are still cooling (0.80s).
        clk.advance(0.21)
        assert act.step(frame, clk(), "potion_hp", 90.0, 80.0) == ("potion_hp_cooldown", None)
        clk.advance(0.02)
        assert act.step(frame, clk(), "potion_mp", 90.0, 80.0) == ("potion_mp_cooldown", None)
        clk.advance(0.02)
        assert act.step(frame, clk(), "attack", 90.0, 80.0) == ("attack", None)

        # Continuous attack repeats cleanly when its own cooldown expires.
        clk.advance(0.10)
        assert act.step(frame, clk(), "attack", 90.0, 80.0) == ("attack_cooldown", None)
        clk.advance(0.21)
        assert act.step(frame, clk(), "attack", 90.0, 80.0) == ("attack", None)

        # Potions unlock independently once 0.80s passes.
        clk.advance(0.25)
        assert act.step(frame, clk(), "potion_hp", 90.0, 80.0) == ("potion_hp", None)
        clk.advance(0.05)
        assert act.step(frame, clk(), "potion_mp", 90.0, 80.0) == ("potion_mp", None)
        assert keys.held == set()
    finally:
        act.close()


def test_read_only_dry_prefix_and_independent_cooldowns():
    prof = _profile()
    prof["classic_controls"]["keybindings"]["potion_hp"] = "insert"
    prof["classic_controls"]["keybindings"]["potion_mp"] = "home"
    prof["classic_controls"]["timing"]["attack_tap_sec"] = 0.02
    prof["classic_controls"]["timing"]["attack_cooldown_sec"] = 0.30
    prof["classic_controls"]["timing"]["potion_cooldown_sec"] = 0.60
    prof["classic_controls"]["timing"]["face_tap_sec"] = 0.05
    act, _obs, clk, keys = _make_actuator(execute=False, profile=prof)
    assert keys is None
    try:
        frame = _frame()
        _confirm_ocr(act, clk, frame)
        clk.advance(0.05)
        assert act.step(frame, clk(), "potion_hp", 90.0, 80.0) == ("dry_potion_hp", None)
        clk.advance(0.02)
        assert act.step(frame, clk(), "potion_hp", 90.0, 80.0) == ("potion_hp_cooldown", None)
        clk.advance(0.02)
        assert act.step(frame, clk(), "potion_mp", 90.0, 80.0) == ("dry_potion_mp", None)
        clk.advance(0.02)
        assert act.step(frame, clk(), "face_left", 90.0, 80.0) == ("dry_face_left", None)
        clk.advance(0.02)
        assert act.step(frame, clk(), "face_left", 90.0, 80.0) == ("face_left_cooldown", None)
        clk.advance(0.01)
        assert act.step(frame, clk(), "face_right", 90.0, 80.0) == ("dry_face_right", None)
        clk.advance(0.01)
        assert act.step(frame, clk(), "attack", 90.0, 80.0) == ("dry_attack", None)
        clk.advance(0.05)
        assert act.step(frame, clk(), "face_left", 90.0, 80.0) == ("dry_face_left", None)
    finally:
        act.close()


def test_concurrent_tap_busy_preserves_reason_without_aborting_inflight_tap():
    prof = _profile()
    prof["classic_controls"]["keybindings"]["potion_hp"] = "insert"
    prof["classic_controls"]["timing"]["attack_tap_sec"] = 0.08
    prof["classic_controls"]["timing"]["attack_cooldown_sec"] = 0.30
    down_event = threading.Event()
    keys = RecordingInput(on_down=down_event)
    act, _obs, clk, _ = _make_actuator(execute=True, profile=prof, input_ctrl=keys)
    result_box: list[tuple[str, str | None]] = []
    try:
        frame = _frame()
        _confirm_ocr(act, clk, frame)
        clk.advance(0.05)
        t_first = clk()
        worker = threading.Thread(
            target=lambda: result_box.append(act.step(frame, t_first, "potion_hp", 90.0, 80.0)),
            daemon=True,
        )
        worker.start()
        assert down_event.wait(timeout=0.5)
        assert keys.held == {"insert"}

        clk.advance(0.01)
        assert act.step(frame, clk(), "attack", 90.0, 80.0) == ("tap_busy", None)
        clk.advance(0.01)
        assert act.step(frame, clk(), "left", 90.0, 80.0) == ("tap_busy", None)
        clk.advance(0.01)
        assert act.step(frame, clk(), "face_right", 90.0, 80.0) == ("tap_busy", None)
        clk.advance(0.01)
        assert act.step(frame, clk(), "potion_mp", 90.0, 80.0) == ("potion_mp_unconfigured", None)
        assert keys.held == {"insert"}

        worker.join(timeout=0.5)
        assert result_box == [("potion_hp", None)]
        assert keys.held == set()

        clk.advance(0.05)
        assert act.step(frame, clk(), "attack", 90.0, 80.0) == ("attack", None)
        assert keys.held == set()
    finally:
        act.close()


@pytest.mark.parametrize("action", ["potion_hp", "potion_mp", "face_left", "face_right"])
@pytest.mark.parametrize("trip_mode", ["focus", "f12"])
def test_new_actions_interruptible_by_focus_loss_and_f12(action: str, trip_mode: str):
    prof = _profile()
    prof["classic_controls"]["keybindings"]["potion_hp"] = "insert"
    prof["classic_controls"]["keybindings"]["potion_mp"] = "home"
    prof["classic_controls"]["timing"]["attack_tap_sec"] = 0.14
    prof["classic_controls"]["timing"]["attack_cooldown_sec"] = 0.30
    prof["classic_controls"]["timing"]["face_tap_sec"] = 0.14
    prof["classic_controls"]["timing"]["watchdog_interval_sec"] = 0.01

    state = {"focused": True, "f12": False}
    act, _obs, clk, keys = _make_actuator(
        execute=True,
        profile=prof,
        front_probe=lambda _w, _p: state["focused"],
        hotkey_probe=lambda k: state["f12"] if k == "f12" else False,
    )
    assert keys is not None
    try:
        frame = _frame()
        _confirm_ocr(act, clk, frame)
        clk.advance(0.05)

        def _trip() -> None:
            time.sleep(0.03)
            if trip_mode == "focus":
                state["focused"] = False
            else:
                state["f12"] = True

        tripper = threading.Thread(target=_trip, daemon=True)
        tripper.start()
        t0 = time.monotonic()
        sent, stop = act.step(frame, clk(), action, 90.0, 80.0)
        elapsed = time.monotonic() - t0
        tripper.join(timeout=0.5)
        expected_stop = "focus" if trip_mode == "focus" else "global_stop"
        assert (sent, stop) == (action, expected_stop)
        assert keys.held == set()
        assert elapsed < 0.12
    finally:
        act.close()


def test_new_actions_preserve_ocr_health_staleness_and_input_error_guards():
    prof = _profile()
    prof["classic_controls"]["keybindings"]["potion_hp"] = "insert"
    prof["classic_controls"]["keybindings"]["potion_mp"] = "home"
    prof["classic_controls"]["health"]["mp_stop_pct"] = 20.0
    frame = _frame()

    # OCR not yet confirmed blocks all new actions.
    gate = threading.Event()

    def _slow_ocr(_img: np.ndarray):
        gate.wait(timeout=1.0)
        return [_box("射手训练场")]

    act_ocr, _obs_ocr, clk_ocr, keys_ocr = _make_actuator(execute=True, profile=prof, ocr_runner=_slow_ocr)
    assert keys_ocr is not None
    try:
        for action in ("potion_hp", "potion_mp", "face_left", "face_right"):
            assert act_ocr.step(frame, clk_ocr(), action, 90.0, 80.0) == ("wait_ocr", None)
            clk_ocr.advance(0.01)
        assert keys_ocr.events == []
    finally:
        gate.set()
        act_ocr.close()

    # Low HP / low MP / NaN HP still halt before any potion key press.
    for action, hp, mp in (
        ("potion_hp", 10.0, 80.0),
        ("potion_hp", float("nan"), 80.0),
        ("potion_mp", 90.0, 15.0),
        ("face_left", 90.0, None),
    ):
        act_h, _obs_h, clk_h, keys_h = _make_actuator(execute=True, profile=prof)
        assert keys_h is not None
        try:
            _confirm_ocr(act_h, clk_h, frame)
            clk_h.advance(0.05)
            assert act_h.step(frame, clk_h(), action, hp, mp) == ("stop", "health")
            assert keys_h.events == [("release_all", "*")] and not keys_h.held
        finally:
            act_h.close()

    # Stale frame stops without pressing potion/face key.
    act_s, _obs_s, clk_s, keys_s = _make_actuator(execute=True, profile=prof)
    assert keys_s is not None
    try:
        _confirm_ocr(act_s, clk_s, frame)
        clk_s.advance(0.60)
        assert act_s.step(frame, clk_s() - 0.55, "potion_hp", 90.0, 80.0) == ("stop", "stale_frame")
        assert keys_s.events == [("release_all", "*")] and not keys_s.held
    finally:
        act_s.close()

    # Input error on key_down stops cleanly and clears held state.
    for action in ("potion_hp", "face_left"):
        bad_keys = RecordingInput(fail_on="key_down")
        act_e, _obs_e, clk_e, _ = _make_actuator(execute=True, profile=prof, input_ctrl=bad_keys)
        try:
            _confirm_ocr(act_e, clk_e, frame)
            clk_e.advance(0.05)
            assert act_e.step(frame, clk_e(), action, 90.0, 80.0) == ("stop", "input_error")
            assert bad_keys.held == set()
        finally:
            act_e.close()


def test_runtime_sec_none_zero_extended_and_invalid():
    frame = _frame()

    # runtime_sec=None preserves max_runtime_sec (120.0 in classic_cn.yaml).
    act_none, _obs_none, clk_none, _ = _make_actuator(execute=False, runtime_sec=None)
    try:
        _confirm_ocr(act_none, clk_none, frame)
        clk_none.advance(119.9)
        assert act_none.step(frame, clk_none(), "wait", 90.0, 80.0) == ("wait", None)
        clk_none.advance(0.2)
        assert act_none.step(frame, clk_none(), "wait", 90.0, 80.0) == ("stop", "deadline")
    finally:
        act_none.close()

    # runtime_sec=0 disables planned deadline only; other safety checks stay active.
    hk = {"f12": False}
    act_zero, _obs_zero, clk_zero, keys_zero = _make_actuator(
        execute=True,
        runtime_sec=0,
        hotkey_probe=lambda k: hk.get(k, False),
    )
    assert keys_zero is not None
    try:
        _confirm_ocr(act_zero, clk_zero, frame)
        clk_zero.advance(10_000.0)
        assert act_zero.step(frame, clk_zero(), "left", 90.0, 80.0) == ("left", None)
        hk["f12"] = True
        assert _wait_until(lambda: act_zero.stop_reason == "global_stop" and not keys_zero.held, timeout=0.5)
    finally:
        act_zero.close()

    # runtime_sec=0.0 still keeps health / stale checks active.
    act_zero_hp, _obs_zh, clk_zh, _ = _make_actuator(execute=False, runtime_sec=0.0)
    try:
        _confirm_ocr(act_zero_hp, clk_zh, frame)
        clk_zh.advance(500.0)
        assert act_zero_hp.step(frame, clk_zh(), "wait", 10.0, 80.0) == ("stop", "health")
    finally:
        act_zero_hp.close()

    # runtime_sec=0 still validates classic_controls.timing.max_runtime_sec.
    bad_max = _profile()
    bad_max["classic_controls"]["timing"]["max_runtime_sec"] = -1.0
    with pytest.raises(ValueError, match="max_runtime_sec"):
        ClassicActuator(bad_max, 1, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False, runtime_sec=0)

    # Positive runtime_sec may exceed 120s.
    act_long, _obs_long, clk_long, _ = _make_actuator(execute=False, runtime_sec=300.0)
    try:
        _confirm_ocr(act_long, clk_long, frame)
        clk_long.advance(150.0)
        assert act_long.step(frame, clk_long(), "wait", 90.0, 80.0) == ("wait", None)
        assert _wait_until(lambda: act_long._warning._pending is None)
        clk_long.advance(149.9)
        assert act_long.step(frame, clk_long(), "wait", 90.0, 80.0) == ("wait", None)
        assert _wait_until(lambda: act_long._warning._pending is None)
        clk_long.advance(0.2)
        assert act_long.step(frame, clk_long(), "wait", 90.0, 80.0) == ("stop", "deadline")
    finally:
        act_long.close()

    # Invalid runtime_sec values raise before creating input or starting watchdog.
    created = {"count": 0}

    def _forbid_factory():
        created["count"] += 1
        return RecordingInput()

    for bad_runtime in (-1, -0.001, float("nan"), float("inf"), float("-inf"), True, False, "60", 1e309):
        with pytest.raises(ValueError, match="runtime_sec"):
            ClassicActuator(
                _profile(),
                1001,
                2002,
                FakeObserver(),
                execute=True,
                input_factory=_forbid_factory,
                hotkey_probe=lambda _k: False,
                clock=FakeClock(),
                runtime_sec=bad_runtime,  # type: ignore[arg-type]
            )
    assert created["count"] == 0
