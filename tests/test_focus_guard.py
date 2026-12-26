"""
Unit tests for FocusGuard safety watchdog.
"""

import time
import pytest
from src.safety.focus_guard import FocusGuard, GuardState


def test_focus_guard_init_and_states():
    released = []

    def mock_release():
        released.append(True)

    guard = FocusGuard(
        target_hwnd=12345,
        release_keys_callback=mock_release,
        sound_feedback=False,
    )

    assert guard.state == GuardState.RUNNING
    assert guard.is_running() is True
    assert guard.is_paused() is False
    assert guard.is_terminated() is False

    show, msg, color = guard.get_banner_info()
    assert show is False

    # Simulate manual state transition to PAUSED_USER
    guard.state = GuardState.PAUSED_USER
    assert guard.is_running() is False
    assert guard.is_paused() is True
    show, msg, color = guard.get_banner_info()
    assert show is True
    assert "暂停" in msg
    assert "F9" in msg

    # Simulate transition to PAUSED_FOCUS_LOST
    guard.state = GuardState.PAUSED_FOCUS_LOST
    assert guard.is_paused() is True
    show, msg, color = guard.get_banner_info()
    assert show is True
    assert "失焦" in msg

    # Simulate transition to PAUSED_WAITING_RESUME
    guard.state = GuardState.PAUSED_WAITING_RESUME
    assert guard.is_paused() is True
    show, msg, color = guard.get_banner_info()
    assert show is True
    assert "聚焦" in msg

    # Simulate TERMINATED
    guard.state = GuardState.TERMINATED
    assert guard.is_terminated() is True
    show, msg, color = guard.get_banner_info()
    assert show is True
    assert "终止" in msg


def test_focus_guard_release_callback():
    released_count = 0

    def mock_release():
        nonlocal released_count
        released_count += 1

    guard = FocusGuard(
        target_hwnd=12345,
        release_keys_callback=mock_release,
        sound_feedback=False,
    )

    guard._trigger_release_keys()
    assert released_count == 1


def test_focus_guard_process_aware_and_grace():
    guard = FocusGuard(
        target_hwnd=12345,
        sound_feedback=False,
        startup_grace_seconds=1.0,
    )
    assert guard._grace_until > time.time()
    assert guard.state == GuardState.RUNNING

    # Test activating target window returns bool
    res = guard.activate_target_window()
    assert isinstance(res, bool)

    # Test status text
    guard.state = GuardState.RUNNING
    assert "运行中" in guard.get_status_text()
    guard.state = GuardState.PAUSED_USER
    assert "F9" in guard.get_status_text()
    guard.state = GuardState.PAUSED_FOCUS_LOST
    assert "失焦" in guard.get_status_text()


def test_engine_sync_focus_guard_state_pause_and_terminate():
    from src.core.config import config
    from src.core.context import context
    from src.engine import MSAPEngine

    prev_fg = config.get("safety.focus_guard.enabled", True)
    config.set("safety.focus_guard.enabled", True)
    eng = MSAPEngine()
    guard = FocusGuard(target_hwnd=12345, sound_feedback=False)
    eng.focus_guard = guard
    eng._is_active = True
    context.is_running = True
    context.is_paused = False
    context.set_focus_input_blocked(False)
    try:
        # Focus lost -> blocks outgoing keys ONLY while keeping running & unpaused state!
        guard.state = GuardState.BLOCKED_FOCUS_LOST
        assert eng._sync_focus_guard_state() is True
        assert context.is_running is True
        assert context.is_paused is False
        assert context.focus_input_blocked is True
        assert eng.input_ctrl.is_input_blocked() is True

        # Focus regained -> clears key block silently & continues without user confirmation
        guard.state = GuardState.RUNNING
        assert eng._sync_focus_guard_state() is True
        assert context.is_paused is False
        assert context.focus_input_blocked is False
        assert eng.input_ctrl.is_input_blocked() is False

        # Manual user pause -> flips context.is_paused to True
        guard.state = GuardState.PAUSED_USER
        assert eng._sync_focus_guard_state() is True
        assert context.is_paused is True

        # User resumes via F9 -> restores running
        guard.state = GuardState.RUNNING
        assert eng._sync_focus_guard_state() is True
        assert context.is_paused is False

        # Emergency terminate -> shuts down subsystems and returns False
        guard.state = GuardState.TERMINATED
        assert eng._sync_focus_guard_state() is False
        assert context.is_running is False
        assert context.focus_input_blocked is False
        assert eng.focus_guard is None
    finally:
        config.set("safety.focus_guard.enabled", prev_fg)
        context.is_running = False
        context.is_paused = False
        context.set_focus_input_blocked(False)
        eng.focus_guard = None


def test_engine_read_only_preview_lifecycle():
    from src.core.context import context
    from src.engine import MSAPEngine

    class DummyCapturer:
        def __init__(self):
            self.started = 0
            self.stopped = 0

        def start(self):
            self.started += 1

        def stop(self):
            self.stopped += 1

    eng = MSAPEngine()
    eng.capturer = DummyCapturer()
    context.is_running = False

    eng.start_preview()
    assert eng._preview_active is True
    assert eng.capturer.started == 1
    assert eng.focus_guard is None

    eng.stop_preview()
    assert eng._preview_active is False
    assert eng.capturer.stopped == 1


def test_engine_capture_preview_and_run_pause_state_machine(monkeypatch):
    import numpy as np
    from src.core.config import config
    from src.core.context import context
    from src.engine import MSAPEngine

    class DummyCapturer:
        def __init__(self):
            self.started = 0
            self.stopped = 0
            self.hwnd = 0

        def find_window(self):
            return 0

        def start(self):
            self.started += 1

        def stop(self):
            self.stopped += 1

    calls = {"minimap": 0, "health": 0, "detect": 0, "input_release": 0}
    prev_det_enabled = config.get("vision.detection.enabled", True)
    config.set("vision.detection.enabled", True)

    eng = MSAPEngine()
    eng.capturer = DummyCapturer()
    monkeypatch.setattr(eng.minimap_tracker, "update", lambda f: calls.__setitem__("minimap", calls["minimap"] + 1))
    monkeypatch.setattr(eng.health_reader, "analyze", lambda f: calls.__setitem__("health", calls["health"] + 1))
    monkeypatch.setattr(eng.detector, "detect", lambda f: calls.__setitem__("detect", calls["detect"] + 1))
    monkeypatch.setattr(eng.input_ctrl, "release_all", lambda: calls.__setitem__("input_release", calls["input_release"] + 1))

    try:
        # 1. Default idle state
        assert context.is_capturing is False
        assert context.is_running is False
        assert context.is_paused is False

        # 2. Capture preview runs full read-only perception without starting bot or FocusGuard
        context.latest_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        eng.start_capture()
        assert context.is_capturing is True
        assert context.is_running is False
        assert eng.focus_guard is None

        import time
        deadline = time.time() + 1.0
        while time.time() < deadline and (calls["minimap"] == 0 or calls["health"] == 0 or calls["detect"] == 0):
            time.sleep(0.02)
        assert calls["minimap"] >= 1
        assert calls["health"] >= 1
        assert calls["detect"] >= 1

        # Opening & closing RopeCalibrator preview must preserve active user capture
        eng.start_preview()
        eng.stop_preview()
        assert context.is_capturing is True
        assert eng._preview_active is True

        # 3. Stop capture shuts down cleanly
        eng.stop_capture()
        assert context.is_capturing is False
        assert context.is_running is False

        # 4. Run while uncaptured must keep capture OFF; Pause/Resume toggles properly without forcing capture
        eng.toggle_run_pause()
        assert context.is_capturing is False
        assert context.is_running is True
        assert context.is_paused is False

        eng.toggle_run_pause()
        assert context.is_running is True
        assert context.is_paused is True
        assert calls["input_release"] >= 1

        eng.toggle_run_pause()
        assert context.is_running is True
        assert context.is_paused is False

        # 5. Starting and stopping capture mid-run keeps non-vision automation alive until eng.stop()
        eng.start_capture()
        assert context.is_capturing is True
        assert context.is_running is True

        eng.stop_capture()
        assert context.is_capturing is False
        assert context.is_running is True

        # 6. Stopping automation while capture is active preserves user capture cleanly
        eng.start_capture()
        assert context.is_capturing is True
        eng.stop()
        assert context.is_running is False
        assert context.is_paused is False
        assert context.is_capturing is True
        eng.stop_capture()
        assert context.is_capturing is False
    finally:
        eng.stop()
        eng.stop_capture()
        context.latest_frame = None
        config.set("vision.detection.enabled", prev_det_enabled)


def test_engine_perception_fps_cap_and_frame_seq_dedup():
    from src.core.config import config
    from src.engine import MSAPEngine

    eng = MSAPEngine()
    prev_cap = config.get("vision.perception_fps_limit", 15)
    try:
        # Clamping bounds: [5, 60] FPS
        config.set("vision.perception_fps_limit", 120)
        assert eng._get_perception_period() == pytest.approx(1.0 / 60.0)
        config.set("vision.perception_fps_limit", 1)
        assert eng._get_perception_period() == pytest.approx(1.0 / 5.0)

        config.set("vision.perception_fps_limit", 15)
        period = eng._get_perception_period()
        assert period == pytest.approx(1.0 / 15.0)

        # First tick always runs
        assert eng._should_run_perception(now=10.0, frame_seq=1, period=period) is True
        eng._last_perception_time = 10.0
        eng._last_perception_frame_seq = 1

        # Inside period window -> throttled even for a new frame
        assert eng._should_run_perception(now=10.02, frame_seq=2, period=period) is False
        # Same unchanged frame_seq past period -> deduplicated until long keepalive
        assert eng._should_run_perception(now=10.08, frame_seq=1, period=period) is False
        # New frame_seq past period -> runs immediately
        assert eng._should_run_perception(now=10.08, frame_seq=2, period=period) is True
        # Unchanged frame past long keepalive (>= 0.35s) -> refreshes safely
        assert eng._should_run_perception(now=10.40, frame_seq=1, period=period) is True
    finally:
        config.set("vision.perception_fps_limit", prev_cap)


def test_engine_f10_emergency_stop_preserves_capture_if_requested():
    from src.core.config import config
    from src.core.context import context
    from src.engine import MSAPEngine

    class DummyCapturer:
        def start(self): pass
        def stop(self): pass

    prev_fg = config.get("safety.focus_guard.enabled", True)
    config.set("safety.focus_guard.enabled", True)
    eng = MSAPEngine()
    eng.capturer = DummyCapturer()
    guard = FocusGuard(target_hwnd=12345, sound_feedback=False)
    eng.focus_guard = guard
    eng._is_active = True
    eng._capture_requested = True
    context.is_capturing = True
    context.is_running = True
    try:
        guard.state = GuardState.TERMINATED
        assert eng._sync_focus_guard_state() is False
        assert context.is_running is False
        assert context.is_capturing is True
        assert eng.focus_guard is None

        eng.stop_capture()
        assert context.is_capturing is False
    finally:
        config.set("safety.focus_guard.enabled", prev_fg)
        context.is_running = False
        context.is_capturing = False
        eng.focus_guard = None


def test_engine_bidirectional_pause_sync_with_focus_guard():
    from src.core.config import config
    from src.core.context import context
    from src.engine import MSAPEngine

    prev_fg = config.get("safety.focus_guard.enabled", True)
    config.set("safety.focus_guard.enabled", True)
    eng = MSAPEngine()
    guard = FocusGuard(target_hwnd=12345, sound_feedback=False)
    eng.focus_guard = guard
    eng._is_active = True
    context.is_running = True
    context.is_paused = False
    try:
        # Pause from GUI updates FocusGuard to PAUSED_USER
        eng.pause()
        assert context.is_paused is True
        assert guard.state == GuardState.PAUSED_USER

        # Simulate in-game F9 resume directly on FocusGuard -> clears GUI manual pause cleanly
        guard.resume(activate=False, play_sound=False)
        assert eng._sync_focus_guard_state() is True
        assert context.is_paused is False

        # Simulate focus-lost key block -> Run/Pause stays unpaused while Pause button still pauses cleanly
        guard.state = GuardState.BLOCKED_FOCUS_LOST
        assert eng._sync_focus_guard_state() is True
        assert context.is_paused is False
        assert context.focus_input_blocked is True
        eng.pause()
        assert context.is_paused is True
        assert guard.state == GuardState.PAUSED_USER
        eng.resume()
        assert context.is_paused is False
        assert guard.state == GuardState.RUNNING
    finally:
        config.set("safety.focus_guard.enabled", prev_fg)
        context.is_running = False
        context.is_paused = False
        context.set_focus_input_blocked(False)
        context.is_capturing = False
        eng.focus_guard = None


def test_engine_captureless_run_executes_timed_buffs_and_skips_potions(tmp_path, monkeypatch):
    from src.core.config import config
    from src.core.context import context
    from src.engine import MSAPEngine
    import src.safety.focus_guard as fg_mod

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    config.set("combat.buffs_enabled", True)
    config.set("combat.buff_scheduler.focus_delay_ms", 150)
    config.set(
        "combat.buff_scheduler.entries",
        [
            {
                "id": "b_nocap",
                "name": "Haste",
                "duration_sec": 120.0,
                "cooldown_sec": 0.0,
                "hotkey": "4",
                "enabled": True,
                "preset_key": "",
            }
        ],
    )
    config.set("safety.health_monitor.enabled", True)
    config.set("safety.health_monitor.hp_enabled", True)
    config.set("safety.health_monitor.mp_enabled", True)
    config.set("safety.focus_guard.enabled", True)

    focus_state = {"hwnd": 0, "focused": False}
    monkeypatch.setattr(
        fg_mod,
        "is_window_focused",
        lambda hwnd, pid=0: bool(hwnd > 0 and focus_state["focused"]),
    )

    class _DummyCapturer:
        @property
        def hwnd(self):
            return focus_state["hwnd"]

        def find_window(self):
            return focus_state["hwnd"]

        def start(self):
            raise AssertionError("Capture must NOT auto-start on uncaptured Run")

        def stop(self):
            pass

    pressed = []

    class _MockInput:
        def is_input_blocked(self):
            return bool(context.focus_input_blocked)

        def press(self, key, down_time=None):
            if not self.is_input_blocked():
                pressed.append(("press", key))

        def key_down(self, key):
            if not self.is_input_blocked():
                pressed.append(("down", key))

        def key_up(self, key):
            pressed.append(("up", key))

        def release_all(self):
            pressed.append(("release_all", "*"))

    eng = MSAPEngine()
    eng.capturer = _DummyCapturer()
    mock_in = _MockInput()
    eng.input_ctrl = mock_in
    eng.navigator.input_ctrl = mock_in
    eng.health_monitor.input_ctrl = mock_in
    context.set_health(hp=10.0, mp=10.0, valid=True)
    context.health_updated_at = time.time()

    try:
        # 1. With no game HWND detected -> wait silently without sending keys onto companion UI
        eng.start()
        assert context.is_running is True
        assert context.is_capturing is False
        time.sleep(0.20)
        assert ("press", "4") not in pressed
        assert context.buff_focus_blocked is True

        # 2. Game window appears but is still unfocused -> still waits without casting
        focus_state["hwnd"] = 54321
        focus_state["focused"] = False
        time.sleep(0.25)
        assert ("press", "4") not in pressed

        # 3. Focus switches to target game window and settles -> buff fires while potions stay skipped
        focus_state["focused"] = True
        deadline = time.time() + 2.0
        while time.time() < deadline and ("press", "4") not in pressed:
            time.sleep(0.02)

        assert ("press", "4") in pressed
        hp_key = config.get("keybindings.potion_hp", "page down")
        mp_key = config.get("keybindings.potion_mp", "page up")
        assert ("press", hp_key) not in pressed
        assert ("press", mp_key) not in pressed
    finally:
        eng.stop()
        context.set_health(hp=100.0, mp=100.0, valid=True)
        config.set("combat.buff_scheduler.focus_delay_ms", 1000)
        config.set("combat.buff_scheduler.entries", [])
        config.switch_profile("mscw_modern", persist=False)


def test_focus_guard_dynamic_hotkey_labels_from_config():
    from src.core.config import config

    prev_p = config.get("safety.focus_guard.pause_hotkey", "f9")
    prev_t = config.get("safety.focus_guard.terminate_hotkey", "f10")
    try:
        config.set("safety.focus_guard.pause_hotkey", "f8")
        config.set("safety.focus_guard.terminate_hotkey", "f12")
        guard = FocusGuard(target_hwnd=12345, sound_feedback=False)
        guard.state = GuardState.PAUSED_USER
        assert "F8" in guard.get_status_text()
        _, msg, _ = guard.get_banner_info()
        assert "F8" in msg
        guard.state = GuardState.TERMINATED
        assert "F12" in guard.get_status_text()
    finally:
        config.set("safety.focus_guard.pause_hotkey", prev_p)
        config.set("safety.focus_guard.terminate_hotkey", prev_t)


def test_focus_guard_run_loop_blocks_keys_silently_without_pausing_and_auto_resumes():
    from src.core.context import context
    from src.input.base import BaseInput

    class _DummyInput(BaseInput):
        def __init__(self) -> None:
            self.pressed: list[str] = []

        def key_down(self, key: str) -> None:
            if not self.is_input_blocked():
                self.pressed.append(f"down:{key}")

        def key_up(self, key: str) -> None:
            self.pressed.append(f"up:{key}")

        def press(self, key: str, down_time=None) -> None:
            if not self.is_input_blocked():
                self.pressed.append(f"press:{key}")

        def click(self, target, button="left") -> None:
            pass

        def release_all(self) -> None:
            self.pressed.append("release_all")

    inp = _DummyInput()
    inp.set_input_blocker(lambda: bool(context.focus_input_blocked))
    releases: list[str] = []
    block_events: list[bool] = []
    sounds: list[str] = []
    focus_state = {"focused": True}

    guard = FocusGuard(
        target_hwnd=12345,
        release_keys_callback=lambda: (releases.append("rel"), inp.release_all()),
        sound_feedback=True,
        check_interval_ms=10,
        startup_grace_seconds=0.0,
        focus_settle_ms=0.0,
        on_focus_block_changed=lambda b: (block_events.append(b), context.set_focus_input_blocked(b)),
    )
    guard._is_target_focused = lambda: focus_state["focused"]
    guard._is_key_pressed = lambda _vk: False
    guard._play_sound = lambda sound_type: sounds.append(sound_type)

    try:
        context.set_focus_input_blocked(False)
        guard.start()

        # Lose focus past 250ms debounce -> key-block ONLY (running=True, paused=False, silent)
        focus_state["focused"] = False
        deadline = time.time() + 1.5
        while time.time() < deadline and guard.state != GuardState.BLOCKED_FOCUS_LOST:
            time.sleep(0.02)

        assert guard.state == GuardState.BLOCKED_FOCUS_LOST
        assert guard.is_running() is True
        assert guard.is_paused() is False
        assert guard.is_input_blocked() is True
        assert context.focus_input_blocked is True
        assert "rel" in releases
        assert block_events == [True]
        assert sounds == []  # No pause beep

        # Outgoing press is blocked while key_up remains allowed
        inp.press("ctrl")
        assert "press:ctrl" not in inp.pressed

        # Regain focus -> silently unblocks immediately without pressing F9 or playing resume sound
        focus_state["focused"] = True
        deadline = time.time() + 1.0
        while time.time() < deadline and guard.state != GuardState.RUNNING:
            time.sleep(0.02)

        assert guard.state == GuardState.RUNNING
        assert guard.is_running() is True
        assert guard.is_paused() is False
        assert guard.is_input_blocked() is False
        assert context.focus_input_blocked is False
        assert block_events == [True, False]
        assert sounds == []

        inp.press("ctrl")
        assert "press:ctrl" in inp.pressed
    finally:
        guard.stop()
        context.set_focus_input_blocked(False)


def test_focus_guard_blocks_startup_and_requires_continuous_1000ms_settle():
    from src.core.config import config
    from src.safety.focus_guard import TargetFocusSettleTracker

    # 1. Deterministic monotonic-time contract for default 1000ms settle + interruption reset
    tracker = TargetFocusSettleTracker()
    s0 = tracker.update(target_hwnd=0, is_focused=False, required_delay_sec=1.0, now=10.0)
    assert s0.ready is False and s0.reason == "no_target"

    s1 = tracker.update(target_hwnd=12345, is_focused=True, required_delay_sec=1.0, now=10.0)
    assert s1.ready is False and s1.reason == "settling" and s1.remaining_sec == pytest.approx(1.0)

    s2 = tracker.update(target_hwnd=12345, is_focused=True, required_delay_sec=1.0, now=10.65)
    assert s2.ready is False and s2.reason == "settling" and s2.remaining_sec == pytest.approx(0.35)

    # Momentary focus loss at 0.65s must reset settle progress cleanly
    s_lost = tracker.update(target_hwnd=12345, is_focused=False, required_delay_sec=1.0, now=10.70)
    assert s_lost.ready is False and s_lost.reason == "unfocused"

    s_re1 = tracker.update(target_hwnd=12345, is_focused=True, required_delay_sec=1.0, now=11.0)
    assert s_re1.ready is False and s_re1.remaining_sec == pytest.approx(1.0)

    s_re2 = tracker.update(target_hwnd=12345, is_focused=True, required_delay_sec=1.0, now=11.99)
    assert s_re2.ready is False and s_re2.reason == "settling"

    s_done = tracker.update(target_hwnd=12345, is_focused=True, required_delay_sec=1.0, now=12.01)
    assert s_done.ready is True and s_done.reason == "ready" and s_done.remaining_sec == 0.0

    # 2. Live FocusGuard with default 1000ms config blocks immediately on start & on brief interrupt
    prev_delay = config.get("combat.buff_scheduler.focus_delay_ms", 1000)
    config.set("combat.buff_scheduler.focus_delay_ms", 1000)
    focus_state = {"focused": True}
    guard = FocusGuard(
        target_hwnd=12345,
        sound_feedback=False,
        check_interval_ms=15,
    )
    guard._is_target_focused = lambda: focus_state["focused"]
    guard._is_key_pressed = lambda _vk: False

    try:
        guard.start()
        assert guard.state == GuardState.BLOCKED_FOCUS_LOST
        assert guard.is_input_blocked() is True

        # Wait ~250ms while focused -> still blocked (not 1000ms yet)
        time.sleep(0.25)
        assert guard.is_input_blocked() is True

        # Brief loss of focus resets timer
        focus_state["focused"] = False
        time.sleep(0.06)
        focus_state["focused"] = True
        time.sleep(0.45)
        assert guard.is_input_blocked() is True

        # Hold focus continuously past 1000ms -> unlocks silently
        deadline = time.time() + 1.5
        while time.time() < deadline and guard.state != GuardState.RUNNING:
            time.sleep(0.02)
        assert guard.state == GuardState.RUNNING
        assert guard.is_input_blocked() is False
    finally:
        guard.stop()
        config.set("combat.buff_scheduler.focus_delay_ms", prev_delay)


@pytest.mark.windows
def test_engine_and_standalone_buff_focus_gate_parity_when_focus_guard_disabled(tmp_path, monkeypatch):
    from src.buff_app import StandaloneBuffRunner
    from src.core.config import config
    from src.core.context import context
    from src.engine import MSAPEngine
    import src.buff_app as buff_app_mod
    import src.safety.focus_guard as fg_mod

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    # Exact user scenario: focus_guard OFF, buffs ON
    config.set("safety.focus_guard.enabled", False)
    config.set("window.auto_focus", True)
    config.set("combat.buffs_enabled", True)
    config.set("combat.buff_scheduler.focus_delay_ms", 250)
    config.set(
        "combat.buff_scheduler.entries",
        [
            {
                "id": "b_parity",
                "name": "Shadow Partner",
                "duration_sec": 120.0,
                "cooldown_sec": 0.0,
                "hotkey": "7",
                "enabled": True,
                "preset_key": "",
            }
        ],
    )

    focused = {"flag": False}
    auto_focus_calls: list[int] = []
    monkeypatch.setattr(
        fg_mod,
        "is_window_focused",
        lambda hwnd, pid=0: bool(hwnd > 0 and focused["flag"]),
    )
    monkeypatch.setattr(
        buff_app_mod,
        "focus_target_window",
        lambda hwnd: (auto_focus_calls.append(hwnd), False)[1],
    )

    class _DummyCapturer:
        hwnd = 77777

        def find_window(self):
            return 77777

        def focus_window(self, hwnd):
            auto_focus_calls.append(hwnd)
            return False

        def start(self):
            pass

        def stop(self):
            pass

    class _RecInput:
        def __init__(self):
            self.pressed: list[str] = []

        def is_input_blocked(self):
            return False

        def press(self, key, down_time=None):
            self.pressed.append(key)

        def key_down(self, key):
            self.pressed.append(key)

        def key_up(self, key):
            pass

        def release_all(self):
            pass

    eng = MSAPEngine()
    eng.capturer = _DummyCapturer()
    eng_in = _RecInput()
    eng.input_ctrl = eng_in
    eng.navigator.input_ctrl = eng_in

    stand_in = _RecInput()
    runner = StandaloneBuffRunner(
        input_ctrl=stand_in,
        hwnd_resolver=lambda: 77777,
        focus_probe=lambda hwnd, _pid: bool(hwnd > 0 and focused["flag"]),
    )

    try:
        eng.start()
        runner.start()
        assert auto_focus_calls == [77777, 77777]
        assert eng_in.pressed == []
        assert stand_in.pressed == []
        assert context.buff_focus_blocked is True
        assert runner.is_buff_focus_blocked() is True

        # Wait unfocused well past 250ms -> STILL neither casts onto companion UI
        time.sleep(0.32)
        assert eng_in.pressed == []
        assert stand_in.pressed == []

        # Focus lands on target game window -> still held during settle (< 250ms), then fires on both
        focused["flag"] = True
        time.sleep(0.08)
        assert eng_in.pressed == []
        assert stand_in.pressed == []

        deadline = time.time() + 1.5
        while time.time() < deadline and (not eng_in.pressed or not stand_in.pressed):
            time.sleep(0.02)

        assert "7" in eng_in.pressed
        assert "7" in stand_in.pressed
        assert context.buff_focus_blocked is False
        assert runner.is_buff_focus_blocked() is False
    finally:
        eng.stop()
        runner.stop()
        config.set("combat.buff_scheduler.focus_delay_ms", 1000)
        config.set("combat.buff_scheduler.entries", [])
        config.set("safety.focus_guard.enabled", True)
        config.switch_profile("mscw_modern", persist=False)
