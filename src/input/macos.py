"""
macOS keyboard and mouse simulation using pynput/pyautogui with humanized timing.
"""

from __future__ import annotations
import logging
from threading import RLock
import time
from typing import Optional, Set, Tuple
from pynput.keyboard import Controller, Key, KeyCode
import pyautogui
import Quartz

from src.core.keys import canonical_key_name
from src.input.base import BaseInput
from src.input.humanizer import Humanizer

logger = logging.getLogger("MSAP.Input.MacOS")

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
    "end": Key.end,
    "delete": Key.delete,
    "escape": Key.esc,
    "f1": Key.f1,
    "f2": Key.f2,
    "f3": Key.f3,
    "f4": Key.f4,
    "f5": Key.f5,
    "f6": Key.f6,
    "f7": Key.f7,
    # Apple ANSI main keyboard row. Avoid pynput's alternative keypad mapping.
    "=": KeyCode.from_vk(0x18),
    "0": KeyCode.from_vk(0x1D),
    "1": KeyCode.from_vk(0x12),
    "2": KeyCode.from_vk(0x13),
    "3": KeyCode.from_vk(0x14),
    "4": KeyCode.from_vk(0x15),
    "5": KeyCode.from_vk(0x17),
    "6": KeyCode.from_vk(0x16),
    "7": KeyCode.from_vk(0x1A),
    "8": KeyCode.from_vk(0x1C),
    "9": KeyCode.from_vk(0x19),
}


class MacOSInput(BaseInput):
    """macOS input controller utilizing pynput and pyautogui."""

    def __init__(self) -> None:
        self._kb = Controller()
        self._lock = RLock()
        self._held_keys: Set[str] = set()

    def _get_key(self, key_str: str):
        key_str = canonical_key_name(key_str)
        return KEY_MAP.get(key_str, key_str)

    def request_control_access(self) -> bool:
        if Quartz.CGPreflightPostEventAccess():
            return True
        return bool(Quartz.CGRequestPostEventAccess())

    def checked_key_down(self, key: str) -> None:
        """Manual assists need to distinguish a rejected post from a sent key."""
        key = canonical_key_name(key)
        with self._lock:
            if self.is_input_blocked():
                raise RuntimeError("macOS keyboard input blocked")
            self._kb.press(self._get_key(key))
            self._held_keys.add(key)

    def key_down(self, key: str) -> None:
        try:
            self.checked_key_down(key)
        except Exception as exc:
            logger.error("key_down error for %s: %s", key, exc)

    def key_up(self, key: str) -> None:
        key = canonical_key_name(key)
        with self._lock:
            try:
                self._kb.release(self._get_key(key))
                self._held_keys.discard(key)
            except Exception as e:
                logger.error(f"key_up error for {key}: {e}")

    def press(self, key: str, down_time: Optional[float] = None) -> None:
        if self.is_input_blocked():
            return
        dur = Humanizer.get_down_time(down_time)
        self.key_down(key)
        time.sleep(dur)
        self.key_up(key)

    def click(self, target: Tuple[int, int], button: str = "left") -> None:
        if self.is_input_blocked():
            return
        target_x, target_y = Humanizer.jitter_coordinates(target[0], target[1])
        pyautogui.click(target_x, target_y, button=button)

    def release_all(self) -> None:
        with self._lock:
            for key in tuple(self._held_keys):
                self.key_up(key)
            self._held_keys.clear()
