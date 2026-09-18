"""
DirectInput hardware scan-code input simulation using Windows SendInput API.
"""

from __future__ import annotations
import ctypes
from ctypes import wintypes
import logging
import threading
import time
from typing import Dict, Optional, Set, Tuple

from src.input.base import BaseInput
from src.input.humanizer import Humanizer

logger = logging.getLogger("MSAP.Input.Windows")

# Win32 Constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
INPUT_HARDWARE = 2

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_SCANCODE = 0x0008

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010

# CStruct Definitions
ULONG_PTR = ctypes.c_ulong if ctypes.sizeof(ctypes.c_void_p) == 4 else ctypes.c_ulonglong


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("ki", KEYBDINPUT),
        ("mi", MOUSEINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUT_UNION),
    ]


LPINPUT = ctypes.POINTER(INPUT)
SendInput = ctypes.windll.user32.SendInput
SendInput.argtypes = [wintypes.UINT, LPINPUT, ctypes.c_int]
SendInput.restype = wintypes.UINT

# DirectInput Scan Codes mapping
SCAN_CODES: Dict[str, Tuple[int, bool]] = {
    # Key name -> (scan_code, is_extended)
    "escape": (0x01, False),
    "1": (0x02, False),
    "2": (0x03, False),
    "3": (0x04, False),
    "4": (0x05, False),
    "5": (0x06, False),
    "6": (0x07, False),
    "7": (0x08, False),
    "8": (0x09, False),
    "9": (0x0A, False),
    "0": (0x0B, False),
    "-": (0x0C, False),
    "=": (0x0D, False),
    "backspace": (0x0E, False),
    "tab": (0x0F, False),
    "q": (0x10, False),
    "w": (0x11, False),
    "e": (0x12, False),
    "r": (0x13, False),
    "t": (0x14, False),
    "y": (0x15, False),
    "u": (0x16, False),
    "i": (0x17, False),
    "o": (0x18, False),
    "p": (0x19, False),
    "enter": (0x1C, False),
    "ctrl": (0x1D, False),
    "left_ctrl": (0x1D, False),
    "a": (0x1E, False),
    "s": (0x1F, False),
    "d": (0x20, False),
    "f": (0x21, False),
    "g": (0x22, False),
    "h": (0x23, False),
    "j": (0x24, False),
    "k": (0x25, False),
    "l": (0x26, False),
    ";": (0x27, False),
    "'": (0x28, False),
    "`": (0x29, False),
    "shift": (0x2A, False),
    "left_shift": (0x2A, False),
    "\\": (0x2B, False),
    "z": (0x2C, False),
    "x": (0x2D, False),
    "c": (0x2E, False),
    "v": (0x2F, False),
    "b": (0x30, False),
    "n": (0x31, False),
    "m": (0x32, False),
    ",": (0x33, False),
    ".": (0x34, False),
    "/": (0x35, False),
    "right_shift": (0x36, False),
    "alt": (0x38, False),
    "left_alt": (0x38, False),
    "space": (0x39, False),
    "caps_lock": (0x3A, False),
    "f1": (0x3B, False),
    "f2": (0x3C, False),
    "f3": (0x3D, False),
    "f4": (0x3E, False),
    "f5": (0x3F, False),
    "f6": (0x40, False),
    "f7": (0x41, False),
    "f8": (0x42, False),
    "f9": (0x43, False),
    "f10": (0x44, False),
    "f11": (0x57, False),
    "f12": (0x58, False),
    # Extended keys
    "insert": (0x52, True),
    "delete": (0x53, True),
    "home": (0x47, True),
    "end": (0x4F, True),
    "page up": (0x49, True),
    "page down": (0x51, True),
    "up": (0x48, True),
    "left": (0x4B, True),
    "right": (0x4D, True),
    "down": (0x50, True),
    "right_ctrl": (0x1D, True),
    "right_alt": (0x38, True),
}


class WindowsDirectInput(BaseInput):
    """Windows SendInput implementation targeting DirectInput hardware scan-codes."""

    def __init__(self) -> None:
        self._held_keys: Set[str] = set()
        self._lock = threading.RLock()

    def _send_key_event(self, scan_code: int, is_extended: bool, is_up: bool) -> None:
        flags = KEYEVENTF_SCANCODE
        if is_extended:
            flags |= KEYEVENTF_EXTENDEDKEY
        if is_up:
            flags |= KEYEVENTF_KEYUP

        inp = INPUT()
        inp.type = INPUT_KEYBOARD
        inp.u.ki = KEYBDINPUT(
            wVk=0,
            wScan=scan_code,
            dwFlags=flags,
            time=0,
            dwExtraInfo=0
        )
        SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

    def key_down(self, key: str) -> None:
        norm_key = key.lower().strip()
        if norm_key not in SCAN_CODES:
            logger.warning(f"Unmapped key: '{key}'")
            return

        scan_code, is_extended = SCAN_CODES[norm_key]
        with self._lock:
            self._send_key_event(scan_code, is_extended, is_up=False)
            self._held_keys.add(norm_key)

    def key_up(self, key: str) -> None:
        norm_key = key.lower().strip()
        if norm_key not in SCAN_CODES:
            return

        scan_code, is_extended = SCAN_CODES[norm_key]
        with self._lock:
            self._send_key_event(scan_code, is_extended, is_up=True)
            self._held_keys.discard(norm_key)

    def press(self, key: str, down_time: Optional[float] = None) -> None:
        norm_key = key.lower().strip()
        duration = Humanizer.get_down_time(down_time)
        self.key_down(norm_key)
        time.sleep(duration)
        self.key_up(norm_key)

    def click(self, target: Tuple[int, int], button: str = "left") -> None:
        import pyautogui
        target_x, target_y = Humanizer.jitter_coordinates(target[0], target[1])
        pyautogui.click(target_x, target_y, button=button)

    def release_all(self) -> None:
        with self._lock:
            for k in list(self._held_keys):
                if k in SCAN_CODES:
                    scan_code, is_extended = SCAN_CODES[k]
                    self._send_key_event(scan_code, is_extended, is_up=True)
            self._held_keys.clear()
