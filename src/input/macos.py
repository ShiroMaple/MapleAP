"""
macOS keyboard and mouse simulation using pynput/pyautogui with humanized timing.
"""

from __future__ import annotations
import logging
import time
from typing import Optional, Set, Tuple
from pynput.keyboard import Controller, Key
import pyautogui

from src.input.base import BaseInput
from src.input.humanizer import Humanizer

logger = logging.getLogger("MaplePilot.Input.MacOS")

KEY_MAP = {
    "alt": Key.alt,
    "ctrl": Key.ctrl,
    "shift": Key.shift,
    "space": Key.space,
    "enter": Key.enter,
    "up": Key.up,
    "down": Key.down,
    "left": Key.left,
    "right": Key.right,
    "page up": Key.page_up,
    "page down": Key.page_down,
    "delete": Key.delete,
    "insert": Key.insert,
    "escape": Key.esc,
    "f1": Key.f1,
    "f2": Key.f2,
    "f3": Key.f3,
    "f4": Key.f4,
    "f5": Key.f5,
    "f6": Key.f6,
    "f7": Key.f7,
}


class MacOSInput(BaseInput):
    """macOS input controller utilizing pynput and pyautogui."""

    def __init__(self) -> None:
        self._kb = Controller()
        self._held_keys: Set[str] = set()

    def _get_key(self, key_str: str):
        key_str = key_str.lower().strip()
        return KEY_MAP.get(key_str, key_str)

    def key_down(self, key: str) -> None:
        k = self._get_key(key)
        try:
            self._kb.press(k)
            self._held_keys.add(key)
        except Exception as e:
            logger.error(f"key_down error for {key}: {e}")

    def key_up(self, key: str) -> None:
        k = self._get_key(key)
        try:
            self._kb.release(k)
            self._held_keys.discard(key)
        except Exception as e:
            logger.error(f"key_up error for {key}: {e}")

    def press(self, key: str, down_time: Optional[float] = None) -> None:
        dur = Humanizer.get_down_time(down_time)
        self.key_down(key)
        time.sleep(dur)
        self.key_up(key)

    def click(self, target: Tuple[int, int], button: str = "left") -> None:
        target_x, target_y = Humanizer.jitter_coordinates(target[0], target[1])
        pyautogui.click(target_x, target_y, button=button)

    def release_all(self) -> None:
        for k in list(self._held_keys):
            self.key_up(k)
        self._held_keys.clear()
