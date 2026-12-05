"""
Screen capture factory module.
"""

import sys
from typing import TYPE_CHECKING

from src.core.config import config

if TYPE_CHECKING:
    from src.capture.base import BaseCapturer


def create_capturer() -> "BaseCapturer":
    """Instantiate the platform-appropriate screen capturer based on current OS."""
    title = config.get("window.title", "MapleStory Worlds")
    process_name = config.get("window.process", "")
    fps_limit = config.get("vision.fps_limit", 30)

    if sys.platform == "win32":
        from src.capture.windows import WindowsCapturer
        return WindowsCapturer(target_title=title, target_process=process_name, fps_limit=fps_limit)
    else:
        from src.capture.macos import MacOSCapturer
        return MacOSCapturer(target_title=title, fps_limit=fps_limit)


def __getattr__(name: str):
    if name == "BaseCapturer":
        from src.capture.base import BaseCapturer
        return BaseCapturer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["BaseCapturer", "create_capturer"]
