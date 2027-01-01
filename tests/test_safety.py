"""
Unit tests for Safety module (HealthMonitor, Notifier, Watchdog, SessionManager).
"""

from copy import deepcopy
import time
import pytest
from src.core.context import context
from src.core.event_bus import event_bus, StrangerDetectedEvent
from src.safety.notifier import Notifier
from src.safety.watchdog import Watchdog
from src.safety.session import SessionManager


@pytest.fixture(autouse=True)
def _isolate_safety_profile(monkeypatch, tmp_path):
    """Safety tests switch to MSCW Modern and change live options on the singleton."""
    from src.core.config import config

    monkeypatch.setattr(config, "_config", deepcopy(config.raw))
    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))


class MockInput:
    def __init__(self):
        self.pressed = []

    def press(self, key, down_time=None):
        self.pressed.append(key)

    def key_down(self, key):
        self.pressed.append(f"down_{key}")

    def key_up(self, key):
        self.pressed.append(f"up_{key}")

    def click(self, target, button="left"):
        self.pressed.append(f"click_{target}")

    def release_all(self):
        self.pressed.append("release_all")


def test_notifier_stranger_event(tmp_path, monkeypatch):
    from src.core.config import config

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    config.set("safety.player_alert.enabled", True)
    config.set("safety.player_alert.stage_fright_pause", True)

    context.stage_fright = False
    mock_input = MockInput()
    notifier = Notifier(mock_input)

    assert context.stage_fright is False
    event_bus.publish(StrangerDetectedEvent(stranger_count=1, positions=[(50, 50)]))
    assert context.stage_fright is True

    # When clear
    event_bus.publish(StrangerDetectedEvent(stranger_count=0, positions=[]))
    assert context.stage_fright is False


def test_watchdog_stuck_detection():
    mock_input = MockInput()
    watchdog = Watchdog(mock_input)

    context.is_running = True
    context.is_paused = False
    context.last_move_time = time.time() - 10.0  # Set stationary for 10s

    try:
        recovered = watchdog.check()
        assert recovered is True
        assert "release_all" in mock_input.pressed
    finally:
        context.is_running = False
        context.is_paused = False


def test_watchdog_profile_keys_and_no_blind_jump():
    from src.core.config import config
    from src.navigation.routine import Routine
    from src.navigation.components import Point

    config.switch_profile("mscw_modern", persist=False)
    config.set("navigation.watchdog_allow_jump", False)

    mock_input = MockInput()
    watchdog = Watchdog(mock_input)
    routine = Routine("watchdog_dir_test")
    routine.sequence = [Point(150.0, 210.0)]
    routine.index = 0
    context.routine = routine
    context.player_pos = (100.0, 210.0)
    context.is_running = True
    context.is_paused = False
    context.last_move_time = time.time() - 10.0

    try:
        assert watchdog.check() is True
        # Target X is right of player -> mscw_modern uses 'd', without blind jump ('space')
        assert "down_d" in mock_input.pressed
        assert "up_d" in mock_input.pressed
        assert "space" not in mock_input.pressed
        assert "right" not in mock_input.pressed
    finally:
        context.is_running = False
        context.is_paused = False
        context.routine = None


def test_session_runtime_limit():
    session = SessionManager()
    context.start_time = time.time() - (9 * 3600)  # Ran 9 hours
    context.is_running = True

    try:
        exceeded = session.check_runtime_limit()
        assert exceeded is True
        assert context.is_running is False
    finally:
        context.is_running = False


def test_health_monitor_failsafe(tmp_path, monkeypatch):
    from src.core.config import config
    from src.safety.health_monitor import HealthMonitor

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    config.set("safety.health_monitor.enabled", True)
    config.set("safety.health_monitor.hp_enabled", True)
    config.set("safety.health_monitor.mp_enabled", True)
    config.set("safety.health_monitor.hp_threshold", 60.0)

    mock_input = MockInput()
    monitor = HealthMonitor(mock_input)

    try:
        monitor.start()

        # 0. Paused or stopped: must NEVER leak potion keys externally
        context.is_running = False
        context.is_paused = False
        context.set_health(hp=30.0, mp=30.0, valid=True)
        time.sleep(0.1)
        assert len(mock_input.pressed) == 0

        context.is_running = True
        context.is_paused = True
        context.set_health(hp=30.0, mp=30.0, valid=True)
        time.sleep(0.1)
        assert len(mock_input.pressed) == 0

        # Active running state without capture -> skips vision-dependent potions
        context.is_capturing = False
        context.is_paused = False
        context.set_health(hp=20.0, mp=20.0, valid=True)
        time.sleep(0.1)
        assert len(mock_input.pressed) == 0

        # Active running state WITH capture enabled
        context.is_capturing = True

        # 1. Invalid HUD: should NOT drink potion even if hp is low
        context.set_health(hp=20.0, mp=20.0, valid=False)
        time.sleep(0.1)
        assert len(mock_input.pressed) == 0

        # 2. HP is 0.0 (dead or black screen): should NOT spam potion
        context.set_health(hp=0.0, mp=100.0, valid=True)
        time.sleep(0.1)
        assert len(mock_input.pressed) == 0

        # 3. Valid HUD and damaged HP (e.g. 50%): should drink potion!
        context.set_health(hp=50.0, mp=100.0, valid=True)
        time.sleep(0.15)
        assert len(mock_input.pressed) >= 1
    finally:
        monitor.stop()
        context.is_running = False
        context.is_paused = False
        context.is_capturing = False


def test_notifier_channel_hotkey_and_rune_custom_keys(monkeypatch):
    from src.core.config import config
    from src.vision.rune_solver import RuneSolver

    monkeypatch.setattr(time, "sleep", lambda _s: None)
    config.switch_profile("mscw_modern", persist=False)

    mock_input = MockInput()
    notifier = Notifier(mock_input)
    config.set("safety.player_alert.use_channel_hotkey", True)
    notifier.change_channel()
    assert mock_input.pressed[0] == ","

    mock_input.pressed.clear()
    solver = RuneSolver(mock_input)
    config.set("safety.rune_solver.use_movement_keybindings", False)
    assert solver.execute_solution(["up", "left"]) is True
    assert mock_input.pressed == ["up", "left"]

    mock_input.pressed.clear()
    config.set("safety.rune_solver.use_movement_keybindings", True)
    assert solver.execute_solution(["up", "left"]) is True
    assert mock_input.pressed == ["w", "a"]
    config.set("safety.rune_solver.use_movement_keybindings", False)


def test_health_monitor_independent_hp_mp_toggles(tmp_path, monkeypatch):
    from src.core.config import config
    from src.safety.health_monitor import HealthMonitor

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    mock_input = MockInput()
    monitor = HealthMonitor(mock_input)
    hp_key = config.get("keybindings.potion_hp", "page down")
    mp_key = config.get("keybindings.potion_mp", "page up")

    prev_hp_en = config.get("safety.health_monitor.hp_enabled", True)
    prev_mp_en = config.get("safety.health_monitor.mp_enabled", True)
    try:
        context.is_running = True
        context.is_capturing = True
        context.is_paused = False
        context.set_health(hp=20.0, mp=10.0, valid=True)

        # Only MP enabled -> skips HP key
        config.set("safety.health_monitor.hp_enabled", False)
        config.set("safety.health_monitor.mp_enabled", True)
        monitor.start()
        time.sleep(0.15)
        assert hp_key not in mock_input.pressed
        assert mp_key in mock_input.pressed

        # Only HP enabled -> skips MP key
        context.is_paused = True
        time.sleep(0.08)
        mock_input.pressed.clear()
        monitor.last_hp_potion_time = 0.0
        monitor.last_mp_potion_time = 0.0
        config.set("safety.health_monitor.hp_enabled", True)
        config.set("safety.health_monitor.mp_enabled", False)
        context.is_paused = False
        time.sleep(0.15)
        assert hp_key in mock_input.pressed
        assert mp_key not in mock_input.pressed
    finally:
        monitor.stop()
        config.set("safety.health_monitor.hp_enabled", prev_hp_en)
        config.set("safety.health_monitor.mp_enabled", prev_mp_en)
        context.is_running = False
        context.is_paused = False
        context.is_capturing = False


def test_watchdog_disabled_toggle_and_engine_runtime_sync():
    from src.core.config import config
    from src.core.context import DetectionBox
    from src.engine import engine

    mock_input = MockInput()
    watchdog = Watchdog(mock_input)
    prev_wd = config.get("safety.watchdog.enabled", True)
    prev_det = config.get("vision.detection.enabled", True)
    try:
        # This engine has no platform or local session. Select the matching
        # mode so a user's saved patrol choice cannot trigger a mode change.
        config.set("navigation.patrol_mode", "generic")
        context.is_running = True
        context.is_paused = False
        context.last_move_time = time.time() - 10.0
        config.set("safety.watchdog.enabled", False)
        assert watchdog.check() is False
        assert len(mock_input.pressed) == 0

        # Toggling YOLO detection off clears stale boxes via sync_runtime_toggles
        context.detected_mobs = [DetectionBox("mob", 0.9, (0, 0, 10, 10), (5, 5), 5.0)]
        config.set("vision.detection.enabled", False)
        engine.sync_runtime_toggles()
        assert len(context.detected_mobs) == 0
    finally:
        config.set("safety.watchdog.enabled", prev_wd)
        config.set("vision.detection.enabled", prev_det)
        context.detected_mobs = []
        context.is_running = False
        context.is_paused = False


def test_lie_detector_guard_pluggable_trigger_and_toggle(tmp_path, monkeypatch):
    import numpy as np
    from src.core.config import config
    from src.core.event_bus import LieDetectorDetectedEvent, event_bus
    from src.safety import BaseLieDetectorStrategy, LieDetectorGuard, UnconfiguredLieDetectorStrategy

    class _FakeStrategy(BaseLieDetectorStrategy):
        strategy_id = "synthetic_test"

        def __init__(self) -> None:
            self.should_detect = True

        def detect(self, frame):
            return (True, 0.91) if self.should_detect else (False, 0.0)

    class _CountingInput(MockInput):
        def __init__(self) -> None:
            super().__init__()
            self.release_calls = 0

        def release_all(self) -> None:
            self.release_calls += 1

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)

    dummy_frame = np.zeros((120, 160, 3), dtype=np.uint8)
    mock_input = _CountingInput()
    events = []
    handler = lambda ev: events.append(ev)
    event_bus.subscribe(LieDetectorDetectedEvent, handler)

    prev_en = config.get("safety.lie_detector.enabled", True)
    prev_pause = config.get("safety.lie_detector.pause_on_detect", True)
    prev_sound = config.get("safety.lie_detector.alert_sound", True)
    try:
        context.is_running = True
        context.is_paused = False
        context.lie_detector_active = False

        # 1. Default unconfigured strategy obeys Version Decoupling Principle (never false-positives)
        guard = LieDetectorGuard(mock_input, strategy=UnconfiguredLieDetectorStrategy())
        assert guard.check_and_handle(dummy_frame) is False
        assert context.lie_detector_active is False

        # 2. Pluggable strategy disabled via toggle -> no alert / pause
        fake_strat = _FakeStrategy()
        guard.set_strategy(fake_strat)
        config.set("safety.lie_detector.enabled", False)
        config.set("safety.lie_detector.alert_sound", False)
        config.set("safety.lie_detector.pause_on_detect", True)
        assert guard.check_and_handle(dummy_frame) is False
        assert context.is_paused is False

        # 3. Enabled -> immediately releases inputs, pauses automation, and publishes LieDetectorDetectedEvent
        config.set("safety.lie_detector.enabled", True)
        assert guard.check_and_handle(dummy_frame) is True
        assert mock_input.release_calls >= 1
        assert context.lie_detector_active is True
        assert context.is_paused is True
        assert any(ev.state == "detected" and ev.confidence == pytest.approx(0.91) for ev in events)

        # 4. Reset clears active state and publishes cleared event
        guard.reset()
        assert context.lie_detector_active is False
        assert events[-1].state == "cleared"
    finally:
        event_bus.unsubscribe(LieDetectorDetectedEvent, handler)
        config.set("safety.lie_detector.enabled", prev_en)
        config.set("safety.lie_detector.pause_on_detect", prev_pause)
        config.set("safety.lie_detector.alert_sound", prev_sound)
        context.lie_detector_active = False
        context.is_running = False
        context.is_paused = False


def test_health_monitor_1s_cooldown_and_fresh_sample_gate(tmp_path, monkeypatch):
    from src.core.config import config
    from src.safety.health_monitor import HealthMonitor

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    default_cd = float(config.get("safety.health_monitor.cooldown_seconds", 0.0))
    assert default_cd >= 1.0

    mock_input = MockInput()
    monitor = HealthMonitor(mock_input)

    prev_hp_en = config.get("safety.health_monitor.hp_enabled", True)
    prev_mp_en = config.get("safety.health_monitor.mp_enabled", True)
    prev_thresh = config.get("safety.health_monitor.hp_threshold", 65)
    prev_cd = config.get("safety.health_monitor.cooldown_seconds", 1.0)
    try:
        config.set("safety.health_monitor.hp_enabled", True)
        config.set("safety.health_monitor.mp_enabled", False)
        config.set("safety.health_monitor.hp_threshold", 70.0)
        config.set("safety.health_monitor.cooldown_seconds", 1.0)
        config.set("keybindings.potion_hp", "page down")

        # Simulate active HUD perception sampling
        context.set_health(hp=35.0, mp=100.0, valid=True)
        context.health_updated_at = 100.0
        monitor._try_consume_potion(
            "hp", "safety.health_monitor.hp_enabled", context.hp_percent, 70.0,
            "keybindings.potion_hp", "page down", now=100.0, cooldown=1.0,
        )
        assert len(mock_input.pressed) == 1

        # 1. At +0.7s (< 1.0s min cooldown), even with fresh sample -> blocked
        context.set_health(hp=35.0, mp=100.0, valid=True)
        context.health_updated_at = 100.7
        monitor._try_consume_potion(
            "hp", "safety.health_monitor.hp_enabled", context.hp_percent, 70.0,
            "keybindings.potion_hp", "page down", now=100.7, cooldown=1.0,
        )
        assert len(mock_input.pressed) == 1

        # 2. Simulate stale reading (e.g. perception sample hasn't advanced >= +0.25s post-drink) -> blocked even >= 1.0s
        context.health_updated_at = 100.1
        monitor._try_consume_potion(
            "hp", "safety.health_monitor.hp_enabled", context.hp_percent, 70.0,
            "keybindings.potion_hp", "page down", now=101.2, cooldown=1.0,
        )
        assert len(mock_input.pressed) == 1

        # 3. Fresh post-drink visual sample arrives at t=100.8 and cooldown >= 1.0s -> drinks 2nd potion cleanly
        context.set_health(hp=35.0, mp=100.0, valid=True)
        context.health_updated_at = 100.8
        monitor._try_consume_potion(
            "hp", "safety.health_monitor.hp_enabled", context.hp_percent, 70.0,
            "keybindings.potion_hp", "page down", now=101.2, cooldown=1.0,
        )
        assert len(mock_input.pressed) == 2
    finally:
        config.set("safety.health_monitor.hp_enabled", prev_hp_en)
        config.set("safety.health_monitor.mp_enabled", prev_mp_en)
        config.set("safety.health_monitor.hp_threshold", prev_thresh)
        config.set("safety.health_monitor.cooldown_seconds", prev_cd)
        context.set_health(hp=100.0, mp=100.0, valid=True)
