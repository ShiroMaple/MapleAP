"""
Unit tests for Safety module (HealthMonitor, Notifier, Watchdog, SessionManager).
"""

import time
import pytest
from src.core.context import context
from src.core.event_bus import event_bus, StrangerDetectedEvent
from src.safety.notifier import Notifier
from src.safety.watchdog import Watchdog
from src.safety.session import SessionManager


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


def test_notifier_stranger_event():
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

    recovered = watchdog.check()
    assert recovered is True
    assert "release_all" in mock_input.pressed
    context.is_running = False


def test_session_runtime_limit():
    session = SessionManager()
    context.start_time = time.time() - (9 * 3600)  # Ran 9 hours
    context.is_running = True

    exceeded = session.check_runtime_limit()
    assert exceeded is True
    assert context.is_running is False
