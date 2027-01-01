"""Shared profile isolation and cancellation for patrol and read-only map editing."""
from contextlib import contextmanager
from pathlib import Path
import tempfile

from src.core.config import config

_OBSERVER_STOP_REASONS = ("paused", "global_stop", "human_required", "interlock")


def observer_stop(observer):
    if observer is None:
        return None
    try:
        reason = observer.stop_reason()
    except Exception:
        return "interlock"
    if not reason:
        return None
    if reason in _OBSERVER_STOP_REASONS:
        return reason
    return "interlock"


@contextmanager
def trial_settings():
    """A CLI check or an embedded run must not leave the next caller in the trial profile."""
    with tempfile.TemporaryDirectory() as tmp:
        path, current = config.user_path, config._config
        try:
            config.user_path = str(Path(tmp) / "unused.yaml")
            yield
        finally:
            config.user_path, config._config = path, current
