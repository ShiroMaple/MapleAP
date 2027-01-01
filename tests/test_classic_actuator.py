"""Pure offline unit tests for ClassicActuator."""
from __future__ import annotations

from copy import deepcopy
import threading
import time
from typing import Any

import numpy as np
import pytest

from src.core.config import config
from src.vision import stat_checker
from src.vision.stat_checker import OcrTextBox
from tools import patrol_platform
from tools.classic_actuator import ClassicActuator
from tools.patrol_worker import PatrolObserver

class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self._lock = threading.Lock()
        self._now = float(start)

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, dt: float) -> float:
        with self._lock:
            self._now += float(dt)
            return self._now


class FakeObserver:
    def __init__(self, reason: str | None = None) -> None:
        self._lock = threading.Lock()
        self._reason = reason
        self.events: list[tuple[str, dict[str, Any]]] = []

    def set_reason(self, reason: str | None) -> None:
        with self._lock:
            self._reason = reason

    def stop_reason(self) -> str | None:
        with self._lock:
            return self._reason

    def event(self, kind: str, **payload: Any) -> None:
        with self._lock:
            self.events.append((kind, payload))


class FakeContext:
    def __init__(self) -> None:
        self.is_running = False
        self.is_paused = False
        self.lie_detector_active = False


class RecordingInput:
    def __init__(self, *, fail_on: str | None = None, on_down: threading.Event | None = None) -> None:
        self._lock = threading.Lock()
        self.on_down = on_down
        self.events: list[tuple[str, str]] = []
        self.held: set[str] = set()
        self.release_all_calls = 0
        self.fail_on = fail_on

    def key_down(self, key: str) -> None:
        with self._lock:
            if self.fail_on == "key_down":
                raise RuntimeError("injected key_down failure")
            self.events.append(("down", key))
            self.held.add(key)
        if self.on_down is not None:
            self.on_down.set()

    def key_up(self, key: str) -> None:
        with self._lock:
            if self.fail_on == "key_up":
                raise RuntimeError("injected key_up failure")
            self.events.append(("up", key))
            self.held.discard(key)

    def release_all(self) -> None:
        with self._lock:
            self.release_all_calls += 1
            if self.fail_on == "release_all":
                raise RuntimeError("injected release_all failure")
            self.events.append(("release_all", "*"))
            self.held.clear()


def _merged_profile() -> dict[str, Any]:
    return deepcopy(config.profile_data("classic_cn"))


def _frame(w: int = 1366, h: int = 768) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _box(text: str, score: float = 0.95) -> OcrTextBox:
    return OcrTextBox(text=text, score=score, x1=10.0, y1=10.0, x2=100.0, y2=40.0)


def _wait_until(predicate, timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def _make_actuator(
    *,
    execute: bool = True,
    profile: dict[str, Any] | None = None,
    window: int = 1001,
    pid: int = 2002,
    observer: FakeObserver | None = None,
    input_ctrl: RecordingInput | None = None,
    input_factory=None,
    window_finder=None,
    front_probe=None,
    hotkey_probe=None,
    ocr_runner=None,
    clock: FakeClock | None = None,
    ctx: FakeContext | None = None,
    runtime_sec: float | None = None,
) -> tuple[ClassicActuator, FakeObserver, FakeClock, RecordingInput | None]:
    obs = observer or FakeObserver()
    clk = clock or FakeClock()
    keys = input_ctrl if input_ctrl is not None else (RecordingInput() if (execute and input_factory is None) else None)
    kwargs: dict[str, Any] = {
        "execute": execute,
        "window_finder": window_finder or (lambda: (window, pid)),
        "front_probe": front_probe or (lambda w, p: w == window and p == pid),
        "hotkey_probe": hotkey_probe or (lambda _k: False),
        "ocr_runner": ocr_runner or (lambda _f: [_box("射手训练场")]),
        "clock": clk,
        "context_state": ctx or FakeContext(),
        "runtime_sec": runtime_sec,
    }
    if input_factory is not None:
        kwargs["input_factory"] = input_factory
    elif keys is not None:
        kwargs["input_controller"] = keys
    act = ClassicActuator(profile or _merged_profile(), window, pid, obs, **kwargs)
    return act, obs, clk, keys


def _confirm_ocr(act: ClassicActuator, clk: FakeClock, frame: np.ndarray) -> None:
    sent, stop = act.step(frame, clk(), "left", 90.0, 80.0)
    assert (sent, stop) == ("wait_ocr", None)
    assert _wait_until(lambda: act.warning_confirmed)


def test_classic_config_yaml_contract_and_profile_validation():
    controls = _merged_profile()["classic_controls"]
    assert controls["frame_size"] == [1366, 768]
    assert controls["keybindings"] == {"left": "left", "right": "right", "attack": "a"}
    assert controls["health"]["hp_stop_pct"] == 10
    assert _merged_profile()["classic_supply"] == {"hp_key": "shift", "mp_key": "end"}
    assert controls["hotkeys"] == {"pause": "f9", "terminate": "f10", "stop": "f12"}
    assert controls["lie_detector"]["enabled"] is True
    assert controls["lie_detector"]["ocr_full_screen"] is True
    assert "测谎" in controls["lie_detector"]["warning_terms"]
    assert "人机验证" in controls["lie_detector"]["warning_terms"]
    assert "title_templates" not in controls["lie_detector"]

    base = deepcopy(config.profile_data("classic_cn"))
    del base["classic_controls"]
    with pytest.raises(ValueError, match="classic_controls"):
        ClassicActuator(base, 1, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)

    wrong = _merged_profile()
    wrong["profile_name"] = "mscw_classic"
    with pytest.raises(ValueError, match="classic_cn"):
        ClassicActuator(wrong, 1, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)

    disabled_ld = _merged_profile()
    disabled_ld["classic_controls"]["lie_detector"]["enabled"] = False
    with pytest.raises(ValueError, match="enabled must be True"):
        ClassicActuator(disabled_ld, 1, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)

    with_tpl = _merged_profile()
    with_tpl["classic_controls"]["lie_detector"]["title_templates"] = ["lie_detector/guide_title.png"]
    with pytest.raises(ValueError, match="title_templates"):
        ClassicActuator(with_tpl, 1, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)

    mscw_tpl = _merged_profile()
    mscw_tpl["safety"] = {"lie_detector": {"title_templates": ["lie_detector/dark_title.png"]}}
    with pytest.raises(ValueError, match="title_templates"):
        ClassicActuator(mscw_tpl, 1, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)

    colliding = _merged_profile()
    colliding["classic_controls"]["keybindings"]["attack"] = "f12"
    with pytest.raises(ValueError, match="collide"):
        ClassicActuator(colliding, 1, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)

    bad_window = _merged_profile()
    with pytest.raises(ValueError, match="window"):
        ClassicActuator(bad_window, True, 2, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)
    with pytest.raises(ValueError, match="pid"):
        ClassicActuator(bad_window, 1, 0, FakeObserver(), execute=False, hotkey_probe=lambda _k: False)
    with pytest.raises(ValueError, match="execute"):
        ClassicActuator(bad_window, 1, 2, FakeObserver(), execute=1, hotkey_probe=lambda _k: False)  # type: ignore[arg-type]


def test_read_only_never_creates_or_imports_input(monkeypatch):
    def _forbid_input():
        raise AssertionError("create_input must never be called in read-only mode")

    monkeypatch.setattr(patrol_platform, "create_input", _forbid_input)

    with pytest.raises(ValueError, match="Read-only"):
        _make_actuator(execute=False, input_ctrl=RecordingInput())

    # Also verifies read-only runs even when foreground window is unfocused.
    act, _obs, clk, keys = _make_actuator(
        execute=False,
        window_finder=lambda: None,
        front_probe=lambda _w, _p: False,
    )
    assert keys is None
    try:
        frame = _frame()
        sent, stop = act.step(frame, clk(), "left", 85.0, 70.0)
        assert (sent, stop) == ("wait_ocr", None)
        assert _wait_until(lambda: act.warning_confirmed)

        clk.advance(0.05)
        assert act.step(frame, clk(), "left", 85.0, 70.0) == ("dry_left", None)
        clk.advance(0.05)
        assert act.step(frame, clk(), "attack", 85.0, 70.0) == ("dry_attack", None)
        clk.advance(0.05)
        assert act.step(frame, clk(), "attack", 85.0, 70.0) == ("attack_cooldown", None)
        clk.advance(0.50)
        assert act.step(frame, clk(), "attack", 85.0, 70.0) == ("dry_attack", None)
        clk.advance(0.05)
        assert act.step(frame, clk(), "wait", 85.0, 70.0) == ("wait", None)
        clk.advance(0.05)
        assert act.step(frame, clk(), "stop", 85.0, 70.0) == ("stop", "stop")
    finally:
        act.close()


def test_initial_ocr_blocks_keys_until_confirmed():
    gate = threading.Event()
    started = threading.Event()

    def _slow_ocr(_img: np.ndarray):
        started.set()
        gate.wait(timeout=1.0)
        return [_box("HP [400/466]")]

    act, _obs, clk, keys = _make_actuator(execute=True, ocr_runner=_slow_ocr)
    assert keys is not None
    try:
        frame = _frame()
        assert act.step(frame, clk(), "left", 90.0, 90.0) == ("wait_ocr", None)
        assert started.wait(timeout=0.5)
        clk.advance(0.05)
        assert act.step(frame, clk(), "attack", 90.0, 90.0) == ("wait_ocr", None)
        assert keys.events == []

        gate.set()
        assert _wait_until(lambda: act.warning_confirmed)
        clk.advance(0.05)
        assert act.step(frame, clk(), "left", 90.0, 90.0) == ("left", None)
        assert keys.events == [("down", "left")]
    finally:
        gate.set()
        act.close()
        assert keys.held == set()


def test_walk_attack_behavior_no_jump_no_turn_no_rapid_repeat():
    profile = _merged_profile()
    profile["classic_controls"]["timing"]["attack_tap_sec"] = 0.03
    profile["classic_controls"]["timing"]["attack_cooldown_sec"] = 0.30
    act, _obs, clk, keys = _make_actuator(execute=True, profile=profile)
    assert keys is not None
    try:
        frame = _frame()
        _confirm_ocr(act, clk, frame)

        # Hold left across consecutive fresh frames without redundant key_down.
        clk.advance(0.05)
        assert act.step(frame, clk(), "left", 90.0, 90.0) == ("left", None)
        clk.advance(0.05)
        assert act.step(frame, clk(), "left", 90.0, 90.0) == ("left", None)
        assert keys.events == [("down", "left")]

        # Switching to right releases left before pressing right.
        clk.advance(0.05)
        assert act.step(frame, clk(), "right", 90.0, 90.0) == ("right", None)
        assert keys.events == [("down", "left"), ("up", "left"), ("down", "right")]

        # Attack releases right first, sends one short attack tap, then enforces cooldown.
        keys.events.clear()
        clk.advance(0.05)
        assert act.step(frame, clk(), "attack", 90.0, 90.0) == ("attack", None)
        assert act.last_tap == (clk(), "attack", clk())
        assert keys.events == [("up", "right"), ("down", "a"), ("up", "a")]
        assert keys.held == set()

        # Immediate repeat blocked by cooldown.
        keys.events.clear()
        clk.advance(0.10)
        assert act.step(frame, clk(), "attack", 90.0, 90.0) == ("attack_cooldown", None)
        assert act.last_tap is None
        assert keys.events == []

        # After cooldown elapses, another single tap fires.
        clk.advance(0.25)
        assert act.step(frame, clk(), "attack", 90.0, 90.0) == ("attack", None)
        assert keys.events == [("down", "a"), ("up", "a")]

        # Unsupported jump action immediately stops and releases.
        clk.advance(0.05)
        assert act.step(frame, clk(), "jump", 90.0, 90.0) == ("stop", "invalid_action")
        assert keys.held == set()
    finally:
        act.close()


def test_watchdog_releases_walk_key_when_frames_stop_updating():
    profile = _merged_profile()
    profile["classic_controls"]["timing"]["stale_frame_sec"] = 0.20
    profile["classic_controls"]["timing"]["max_walk_hold_sec"] = 0.30
    profile["classic_controls"]["timing"]["watchdog_interval_sec"] = 0.01
    act, obs, clk, keys = _make_actuator(execute=True, profile=profile)
    assert keys is not None
    try:
        frame = _frame()
        _confirm_ocr(act, clk, frame)
        clk.advance(0.05)
        assert act.step(frame, clk(), "left", 90.0, 90.0) == ("left", None)
        assert keys.held == {"left"}

        # Duplicate frozen timestamp must not renew hold lease.
        frozen_at = clk()
        clk.advance(0.10)
        assert act.step(frame, frozen_at, "left", 90.0, 90.0) == ("wait", None)
        assert keys.held == {"left"}

        # Once clock crosses expiry without a new frame, watchdog thread auto-releases.
        clk.advance(0.12)
        assert _wait_until(lambda: act.stop_reason == "stale_frame" and not keys.held, timeout=0.5)
        assert any(kind == "stopping" and payload["reason"] == "stale_frame" for kind, payload in obs.events)
    finally:
        act.close()


def test_window_identity_and_focus_loss_stop_and_never_create_input():
    created = {"count": 0}

    def _factory():
        created["count"] += 1
        return RecordingInput()

    # Non-unique / wrong window identity stops before creating input.
    act_bad, _obs_bad, clk_bad, _ = _make_actuator(
        execute=True,
        input_factory=_factory,
        window_finder=lambda: (9999, 2002),
    )
    try:
        assert act_bad.step(_frame(), clk_bad(), "left", 90.0, 90.0) == ("stop", "window_identity")
        assert created["count"] == 0
    finally:
        act_bad.close()

    # Focus loss during walk triggers watchdog release.
    state = {"focused": True}
    act, obs, clk, keys = _make_actuator(
        execute=True,
        front_probe=lambda _w, _p: state["focused"],
    )
    assert keys is not None
    try:
        frame = _frame()
        _confirm_ocr(act, clk, frame)
        clk.advance(0.05)
        assert act.step(frame, clk(), "left", 90.0, 90.0) == ("left", None)
        assert keys.held == {"left"}

        state["focused"] = False
        assert _wait_until(lambda: act.stop_reason == "focus" and not keys.held, timeout=0.5)
        assert any(kind == "stopping" and payload["reason"] == "focus" for kind, payload in obs.events)
    finally:
        act.close()


def test_hotkeys_observer_context_health_and_stale_frame_stops():
    frame = _frame()

    # 1. F12 global_stop
    hk_state = {"f12": False}
    act, _obs, clk, keys = _make_actuator(execute=True, hotkey_probe=lambda k: hk_state.get(k, False))
    assert keys is not None
    try:
        _confirm_ocr(act, clk, frame)
        clk.advance(0.05)
        assert act.step(frame, clk(), "right", 90.0, 90.0) == ("right", None)
        hk_state["f12"] = True
        assert _wait_until(lambda: act.stop_reason == "global_stop" and not keys.held, timeout=0.5)
    finally:
        act.close()

    # 2. F9/F10 original emergency hotkey
    hk_state2 = {"f10": False}
    act2, _obs2, clk2, keys2 = _make_actuator(execute=True, hotkey_probe=lambda k: hk_state2.get(k, False))
    assert keys2 is not None
    try:
        _confirm_ocr(act2, clk2, frame)
        clk2.advance(0.05)
        assert act2.step(frame, clk2(), "left", 90.0, 90.0) == ("left", None)
        hk_state2["f10"] = True
        assert _wait_until(lambda: act2.stop_reason == "hotkey" and not keys2.held, timeout=0.5)
    finally:
        act2.close()

    # 3. Observer takeover
    obs3 = FakeObserver()
    act3, _, clk3, keys3 = _make_actuator(execute=True, observer=obs3)
    assert keys3 is not None
    try:
        _confirm_ocr(act3, clk3, frame)
        clk3.advance(0.05)
        assert act3.step(frame, clk3(), "left", 90.0, 90.0) == ("left", None)
        obs3.set_reason("human_required")
        assert _wait_until(lambda: act3.stop_reason == "human_required" and not keys3.held, timeout=0.5)
    finally:
        act3.close()

    # 4. Shared context lie_detector_active interlock
    ctx = FakeContext()
    act4, _, clk4, keys4 = _make_actuator(execute=True, ctx=ctx)
    assert keys4 is not None
    try:
        _confirm_ocr(act4, clk4, frame)
        clk4.advance(0.05)
        assert act4.step(frame, clk4(), "left", 90.0, 90.0) == ("left", None)
        ctx.lie_detector_active = True
        assert _wait_until(lambda: act4.stop_reason == "human_required" and not keys4.held, timeout=0.5)
    finally:
        act4.close()

    # 5. Low HP / missing HP / stale frame / wrong frame size
    for hp, expected_reason in [(10.0, "health"), (None, "health"), (float("nan"), "health")]:
        act5, _, clk5, keys5 = _make_actuator(execute=True)
        assert keys5 is not None
        try:
            _confirm_ocr(act5, clk5, frame)
            clk5.advance(0.05)
            assert act5.step(frame, clk5(), "left", hp, 90.0) == ("stop", expected_reason)
            assert keys5.held == set()
        finally:
            act5.close()

    act6, _, clk6, keys6 = _make_actuator(execute=True)
    assert keys6 is not None
    try:
        _confirm_ocr(act6, clk6, frame)
        clk6.advance(0.05)
        assert act6.step(frame, clk6(), "left", 90.0, 90.0) == ("left", None)
        assert act6.step(frame, clk6() - 0.10, "left", 90.0, 90.0) == ("stop", "clock")
        assert keys6.held == set()
    finally:
        act6.close()

    act6b, _, clk6b, _ = _make_actuator(execute=True)
    try:
        _confirm_ocr(act6b, clk6b, frame)
        assert act6b.step(frame, clk6b() + 1.0, "left", 90.0, 90.0) == ("stop", "clock")
    finally:
        act6b.close()

    act7, _, clk7, keys7 = _make_actuator(execute=True)
    assert keys7 is not None
    try:
        _confirm_ocr(act7, clk7, frame)
        clk7.advance(0.60)
        assert act7.step(frame, clk7() - 0.55, "left", 90.0, 90.0) == ("stop", "stale_frame")
        assert act7.step(_frame(1280, 720), clk7(), "left", 90.0, 90.0) == ("stop", "stale_frame")
    finally:
        act7.close()

    # Optional mp_stop_pct stops when MP is low or missing.
    mp_profile = _merged_profile()
    mp_profile["classic_controls"]["health"]["mp_stop_pct"] = 20.0
    act_mp, _, clk_mp, _ = _make_actuator(execute=True, profile=mp_profile)
    try:
        _confirm_ocr(act_mp, clk_mp, frame)
        clk_mp.advance(0.05)
        assert act_mp.step(frame, clk_mp(), "left", 90.0, 15.0) == ("stop", "health")
    finally:
        act_mp.close()

    # Real PatrolObserver integration (no pipes, in-memory emit list).
    emitted: list[dict[str, Any]] = []
    clk8_clock = FakeClock()
    real_obs = PatrolObserver(emit=emitted.append, clock=clk8_clock)
    real_obs.start()
    real_obs._latch("paused")
    act_obs, _, clk_obs, keys_obs = _make_actuator(execute=True, observer=real_obs, clock=clk8_clock)
    assert keys_obs is not None
    try:
        assert act_obs.step(frame, clk_obs(), "left", 90.0, 90.0) == ("stop", "paused")
        assert not any(kind == "down" for kind, _ in keys_obs.events)
        assert keys_obs.held == set()
    finally:
        act_obs.close()
        real_obs.close()
    assert any(msg.get("kind") == "stopping" and msg.get("reason") == "paused" for msg in emitted)

    act8, _, clk8, _ = _make_actuator(execute=True)
    try:
        assert act8.step(_frame(1280, 720), clk8(), "left", 90.0, 90.0) == ("stop", "invalid_frame")
    finally:
        act8.close()


@pytest.mark.parametrize(
    "boxes, expected_detail",
    [
        ([_box("测谎仪验证", 0.92)], "lie_detector_warning"),
        ([_box("测", 0.90), _box("谎", 0.90)], "lie_detector_warning"),
        ([_box("请完成人机验证", 0.88)], "lie_detector_warning"),
        ([_box("测谎", 0.20)], "lie_detector_suspect"),
        ([_box("输入数字", 0.80)], "lie_detector_suspect"),
    ],
)
def test_chinese_ocr_warning_and_suspect_trigger_human_required(boxes, expected_detail):
    act, obs, clk, keys = _make_actuator(execute=True, ocr_runner=lambda _f: boxes)
    assert keys is not None
    try:
        assert act.step(_frame(), clk(), "left", 90.0, 90.0) == ("wait_ocr", None)
        assert _wait_until(lambda: act.stop_reason == "human_required", timeout=0.5)
        assert act.stop_detail == expected_detail
        assert not any(kind == "down" for kind, _ in keys.events)
        assert keys.held == set()
        assert any(kind == "human_required" and payload["detail"] == expected_detail for kind, payload in obs.events)
    finally:
        act.close()


def test_ocr_error_and_timeout_escalate_to_human_required():
    # OCR exception
    def _boom(_img: np.ndarray):
        raise RuntimeError("ocr backend crash")

    act_err, _obs_err, clk_err, keys_err = _make_actuator(execute=True, ocr_runner=_boom)
    assert keys_err is not None
    try:
        assert act_err.step(_frame(), clk_err(), "left", 90.0, 90.0) == ("wait_ocr", None)
        assert _wait_until(lambda: act_err.stop_reason == "human_required", timeout=0.5)
        assert act_err.stop_detail == "ocr_error:RuntimeError"
        assert not any(kind == "down" for kind, _ in keys_err.events)
        assert keys_err.held == set()
    finally:
        act_err.close()

    # OCR timeout
    release = threading.Event()

    def _hung(_img: np.ndarray):
        release.wait(timeout=2.0)
        return [_box("射手训练场")]

    profile = _merged_profile()
    profile["classic_controls"]["lie_detector"]["scan_interval_sec"] = 0.05
    profile["classic_controls"]["lie_detector"]["scan_timeout_sec"] = 0.20
    act_to, _obs_to, clk_to, keys_to = _make_actuator(execute=True, profile=profile, ocr_runner=_hung)
    assert keys_to is not None
    try:
        assert act_to.step(_frame(), clk_to(), "left", 90.0, 90.0) == ("wait_ocr", None)
        clk_to.advance(0.25)
        assert _wait_until(lambda: act_to.stop_reason == "human_required", timeout=0.5)
        assert act_to.stop_detail == "ocr_timeout"
        assert not any(kind == "down" for kind, _ in keys_to.events)
        assert keys_to.held == set()
    finally:
        release.set()
        act_to.close()


def test_default_ocr_reuses_stat_checker_runner(monkeypatch):
    calls = {"count": 0}

    def _fake_stat_ocr(frame: np.ndarray):
        calls["count"] += 1
        assert frame.shape == (768, 1366, 3)
        return [_box("明珠港")]

    monkeypatch.setattr(stat_checker, "run_ocr_on_frame", _fake_stat_ocr)
    obs = FakeObserver()
    clk = FakeClock()
    act = ClassicActuator(
        _merged_profile(),
        1001,
        2002,
        obs,
        execute=False,
        window_finder=lambda: None,
        front_probe=lambda _w, _p: False,
        hotkey_probe=lambda _k: False,
        clock=clk,
        context_state=FakeContext(),
    )
    try:
        assert act.step(_frame(), clk(), "wait", 90.0, 90.0) == ("wait_ocr", None)
        assert _wait_until(lambda: act.warning_confirmed, timeout=0.5)
        assert calls["count"] == 1
    finally:
        act.close()


def test_attack_interrupted_by_focus_loss_releases_immediately():
    profile = _merged_profile()
    profile["classic_controls"]["timing"]["attack_tap_sec"] = 0.14
    profile["classic_controls"]["timing"]["attack_cooldown_sec"] = 0.30
    profile["classic_controls"]["timing"]["watchdog_interval_sec"] = 0.01
    state = {"focused": True}
    act, _obs, clk, keys = _make_actuator(
        execute=True,
        profile=profile,
        front_probe=lambda _w, _p: state["focused"],
    )
    assert keys is not None
    try:
        frame = _frame()
        _confirm_ocr(act, clk, frame)
        clk.advance(0.05)

        def _drop_focus() -> None:
            time.sleep(0.03)
            state["focused"] = False

        dropper = threading.Thread(target=_drop_focus, daemon=True)
        dropper.start()
        t0 = time.monotonic()
        sent, stop = act.step(frame, clk(), "attack", 90.0, 90.0)
        elapsed = time.monotonic() - t0
        dropper.join(timeout=0.5)
        assert (sent, stop) == ("attack", "focus")
        assert keys.held == set()
        assert elapsed < 0.12
    finally:
        act.close()


def test_close_and_input_error_release_keys_and_stop_watchdog():
    act, _obs, clk, keys = _make_actuator(execute=True)
    assert keys is not None
    frame = _frame()
    _confirm_ocr(act, clk, frame)
    clk.advance(0.05)
    assert act.step(frame, clk(), "left", 90.0, 90.0) == ("left", None)
    assert keys.held == {"left"}
    act.close()
    assert act.closed is True
    assert keys.held == set()
    assert act.stop_reason == "closed"
    assert not act._watchdog.is_alive()
    # Idempotent close
    act.close()
    assert act.step(frame, clk(), "left", 90.0, 90.0) == ("stop", "closed")

    # Input error during key_down releases cleanly and stops.
    bad_keys = RecordingInput(fail_on="key_down")
    act_err, _obs_err, clk_err, _ = _make_actuator(execute=True, input_ctrl=bad_keys)
    try:
        _confirm_ocr(act_err, clk_err, frame)
        clk_err.advance(0.05)
        assert act_err.step(frame, clk_err(), "left", 90.0, 90.0) == ("stop", "input_error")
        assert bad_keys.held == set()
    finally:
        act_err.close()

    # Input error during release_all still stops watchdog and clears internal hold cleanly.
    bad_rel = RecordingInput(fail_on="release_all")
    act_rel, _obs_rel, clk_rel, _ = _make_actuator(execute=True, input_ctrl=bad_rel)
    _confirm_ocr(act_rel, clk_rel, frame)
    clk_rel.advance(0.05)
    assert act_rel.step(frame, clk_rel(), "left", 90.0, 90.0) == ("left", None)
    act_rel.close()
    assert act_rel.closed is True
    assert not act_rel._watchdog.is_alive()
    assert act_rel.stop_reason == "closed"


def test_periodic_ocr_warning_while_walking_releases_key():
    profile = _merged_profile()
    profile["classic_controls"]["lie_detector"]["scan_interval_sec"] = 0.10
    profile["classic_controls"]["lie_detector"]["scan_timeout_sec"] = 1.00
    profile["classic_controls"]["timing"]["watchdog_interval_sec"] = 0.01
    scans = {"n": 0}
    second_gate = threading.Event()
    second_started = threading.Event()

    def _ocr_second_hits(_img: np.ndarray):
        scans["n"] += 1
        if scans["n"] == 1:
            return [_box("正常地图")]
        second_started.set()
        second_gate.wait(timeout=1.0)
        return [_box("请输入验证码", 0.96)]

    act, obs, clk, keys = _make_actuator(execute=True, profile=profile, ocr_runner=_ocr_second_hits)
    assert keys is not None
    try:
        frame = _frame()
        _confirm_ocr(act, clk, frame)
        clk.advance(0.05)
        assert act.step(frame, clk(), "left", 90.0, 90.0) == ("left", None)
        assert keys.held == {"left"}

        # Trigger next periodic OCR scan while walking; keep walking while scan is pending.
        clk.advance(0.10)
        assert act.step(frame, clk(), "left", 90.0, 90.0) == ("left", None)
        assert second_started.wait(timeout=0.5)
        assert keys.held == {"left"}

        # Once the warning result arrives, watchdog releases key and latches human_required.
        second_gate.set()
        assert _wait_until(lambda: act.stop_reason == "human_required" and not keys.held, timeout=0.5)
        assert act.stop_detail == "lie_detector_warning"
        assert any(kind == "human_required" for kind, _ in obs.events)
    finally:
        second_gate.set()
        act.close()


def test_original_profile_hotkey_and_attack_fallback_respected():
    profile = _merged_profile()
    del profile["classic_controls"]["keybindings"]["attack"]
    profile["safety"] = {"focus_guard": {"pause_hotkey": "f6", "terminate_hotkey": "f7"}}
    profile["desktop_hotkeys"] = {"stop": "f8"}
    hk = {"f8": False}
    act, _obs, clk, keys = _make_actuator(
        execute=True,
        profile=profile,
        hotkey_probe=lambda k: hk.get(k, False),
    )
    assert keys is not None
    try:
        frame = _frame()
        _confirm_ocr(act, clk, frame)
        clk.advance(0.05)
        assert act.step(frame, clk(), "attack", 90.0, 90.0) == ("attack", None)
        assert ("down", "a") in keys.events and ("up", "a") in keys.events

        hk["f8"] = True
        assert _wait_until(lambda: act.stop_reason == "global_stop" and not keys.held, timeout=0.5)
    finally:
        act.close()


def test_profile_ocr_and_frame_isolation_no_buffer_aliasing():
    seen: list[np.ndarray] = []

    def _capture_ocr(img: np.ndarray):
        seen.append(img)
        return [_box("射手训练场")]

    act, _obs, clk, _keys = _make_actuator(execute=False, ocr_runner=_capture_ocr)
    try:
        buf = _frame()
        assert act.step(buf, clk(), "wait", 90.0, 90.0) == ("wait_ocr", None)
        buf[:, :, :] = 255
        assert _wait_until(lambda: act.warning_confirmed, timeout=0.5)
        assert len(seen) == 1
        assert int(seen[0].max()) == 0
    finally:
        act.close()


def test_desktop_focus_loss_waits_for_new_checks_without_replaying_walk():
    observer = FakeObserver()
    observer.recover_transient = True
    front = [True]
    act, obs, clk, keys = _make_actuator(observer=observer, front_probe=lambda *_: front[0])
    frame = _frame()
    with act:
        _confirm_ocr(act, clk, frame)
        assert act.step(frame, clk.advance(.02), "left", 90., 80.) == ("left", None)
        front[0] = False
        assert _wait_until(lambda: act.waiting == "focus")
        assert not keys.held and not act.stop_reason
        front[0] = True
        assert act.step(frame, clk.advance(.02), "right", 90., 80.) == ("waiting", None)
        assert act.step(frame, clk.advance(.02), "wait", 90., 80., resume=True) == ("wait_ocr", None)
        assert _wait_until(lambda: act.warning_confirmed)
        for confirmed in [True, False, True]:
            assert act.step(frame, clk.advance(.02), "wait", 90., 80., resume=confirmed) == ("waiting", None)
        assert act.step(frame, clk.advance(.02), "wait", 90., 80., resume=True) == ("resumed", None)
        assert not act.waiting and not keys.held
        assert sum(event[0] == "down" for event in keys.events) == 1
        assert act.step(frame, clk.advance(.02), "wait", None, 80.) == ("waiting", None)
        assert act.step(frame, clk.advance(.02), "wait", 0., 80., resume=True) == ("stop", "health")
        assert not keys.held
