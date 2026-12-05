"""
Safety package containing HealthMonitor, Notifier, Watchdog, SessionManager, LieDetector, and FocusGuard.
Uses lazy attribute resolution so lightweight utilities (such as standalone buff timer) importing
`src.safety.focus_guard` never pull OpenCV/NumPy via `session` or `lie_detector`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from src.safety.focus_guard import (
        FocusGuard,
        FocusSettleSnapshot,
        GuardState,
        TargetFocusGate,
        TargetFocusSettleTracker,
        focus_target_window,
        get_configured_focus_delay_sec,
        is_window_focused,
    )
    from src.safety.health_monitor import HealthMonitor
    from src.safety.lie_detector import BaseLieDetectorStrategy, LieDetectorGuard, UnconfiguredLieDetectorStrategy
    from src.safety.notifier import Notifier
    from src.safety.session import SessionManager
    from src.safety.watchdog import Watchdog

_EXPORTS = {
    "HealthMonitor": ("src.safety.health_monitor", "HealthMonitor"),
    "Notifier": ("src.safety.notifier", "Notifier"),
    "Watchdog": ("src.safety.watchdog", "Watchdog"),
    "SessionManager": ("src.safety.session", "SessionManager"),
    "FocusGuard": ("src.safety.focus_guard", "FocusGuard"),
    "FocusSettleSnapshot": ("src.safety.focus_guard", "FocusSettleSnapshot"),
    "GuardState": ("src.safety.focus_guard", "GuardState"),
    "TargetFocusGate": ("src.safety.focus_guard", "TargetFocusGate"),
    "TargetFocusSettleTracker": ("src.safety.focus_guard", "TargetFocusSettleTracker"),
    "focus_target_window": ("src.safety.focus_guard", "focus_target_window"),
    "get_configured_focus_delay_sec": ("src.safety.focus_guard", "get_configured_focus_delay_sec"),
    "is_window_focused": ("src.safety.focus_guard", "is_window_focused"),
    "BaseLieDetectorStrategy": ("src.safety.lie_detector", "BaseLieDetectorStrategy"),
    "LieDetectorGuard": ("src.safety.lie_detector", "LieDetectorGuard"),
    "UnconfiguredLieDetectorStrategy": ("src.safety.lie_detector", "UnconfiguredLieDetectorStrategy"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'src.safety' has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val


__all__ = list(_EXPORTS.keys())
