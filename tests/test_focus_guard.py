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
