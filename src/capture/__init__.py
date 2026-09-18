"""
Screen capture factory module.
"""

import sys
from src.capture.base import BaseCapturer
from src.core.config import config


def create_capturer() -> BaseCapturer:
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


__all__ = ["BaseCapturer", "create_capturer"]
