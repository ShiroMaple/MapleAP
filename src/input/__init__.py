"""
Input simulation factory module.
"""

import sys
from src.input.base import BaseInput
from src.input.humanizer import Humanizer
from src.core.config import config


def create_input_controller() -> BaseInput:
    """Instantiate the platform-appropriate input controller."""
    backend = config.get("input.backend", "auto")

    if backend == "directinput" or (backend == "auto" and sys.platform == "win32"):
        from src.input.windows import WindowsDirectInput
        return WindowsDirectInput()
    else:
        from src.input.macos import MacOSInput
        return MacOSInput()


__all__ = ["BaseInput", "Humanizer", "create_input_controller"]
