"""
DirectInput hardware scan-code input simulation using Windows SendInput API.
"""

from __future__ import annotations
import ctypes
from ctypes import wintypes
import logging
import sys
import threading
import time
from typing import Callable, Dict, Optional, Set, Tuple

from src.core.keys import canonical_key_name
from src.input.base import BaseInput
from src.input.humanizer import Humanizer

if sys.platform != "win32":
    raise ImportError("The Windows input backend requires Windows")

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

# Signature embedded in SendInput dwExtraInfo so LL hooks never re-intercept MSAP's own synthetic keys
MSAP_INPUT_EXTRA_INFO = 0x4D534150  # "MSAP"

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
user32 = ctypes.windll.user32
SendInput = user32.SendInput
SendInput.argtypes = [wintypes.UINT, LPINPUT, ctypes.c_int]
SendInput.restype = wintypes.UINT

# Enable 1ms Windows multimedia timer resolution to prevent 15.6ms sleep quantization
try:
    ctypes.windll.winmm.timeBeginPeriod(1)
except Exception:
    pass


def precise_sleep(seconds: float) -> None:
    """High-precision sleep with sub-millisecond tail spin for physics-accurate combos."""
    if seconds <= 0:
        return
    deadline = time.perf_counter() + seconds
    coarse = seconds - 0.0025
    if coarse > 0:
        time.sleep(coarse)
    while time.perf_counter() < deadline:
        pass


def resolve_vk(scan_code: int, is_extended: bool) -> int:
    """Resolve virtual key code (wVk) from hardware scan code."""
    vsc = (0xE000 | scan_code) if is_extended else scan_code
    vk = user32.MapVirtualKeyW(vsc, 3)  # MAPVK_VSC_TO_VK_EX
    if vk == 0:
        vk = user32.MapVirtualKeyW(scan_code, 1)  # MAPVK_VSC_TO_VK
    return int(vk)


def key_name_to_vk(key_name: str) -> int:
    """Resolve a human-readable key name (e.g. 'f8') into a Windows Virtual Key code."""
    norm = canonical_key_name(key_name)
    if norm not in SCAN_CODES:
        return 0
    scan_code, is_extended = SCAN_CODES[norm]
    return resolve_vk(scan_code, is_extended)


_GENERIC_MODIFIER_VK_ALIASES: Dict[str, Set[int]] = {
    "ctrl": {0x11, 0xA2, 0xA3},     # VK_CONTROL, VK_LCONTROL, VK_RCONTROL
    "shift": {0x10, 0xA0, 0xA1},    # VK_SHIFT, VK_LSHIFT, VK_RSHIFT
    "alt": {0x12, 0xA4, 0xA5},      # VK_MENU, VK_LMENU, VK_RMENU
}


def key_name_to_vks(key_name: str) -> Set[int]:
    """Resolve a key name into all matching Windows VK codes (handling generic Left/Right modifiers)."""
    norm = canonical_key_name(key_name)
    if not norm:
        return set()
    if norm in _GENERIC_MODIFIER_VK_ALIASES:
        return set(_GENERIC_MODIFIER_VK_ALIASES[norm])
    vk = key_name_to_vk(norm)
    return {vk} if vk > 0 else set()


def is_vk_pressed(vk: int) -> bool:
    """Non-blocking check whether a Windows virtual key is currently held down."""
    if vk <= 0:
        return False
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)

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
        self._uipi_warned = False
        self._input_blocker: Optional[Callable[[], bool]] = None

    def _is_input_blocked(self) -> bool:
        return self.is_input_blocked()

    def _send_key_event(self, scan_code: int, is_extended: bool, is_up: bool) -> bool:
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
            dwExtraInfo=MSAP_INPUT_EXTRA_INFO,
        )
        sent = SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        if sent == 0 and not self._uipi_warned:
            self._uipi_warned = True
            err = ctypes.windll.kernel32.GetLastError()
            logger.warning(f"SendInput failed/blocked (err={err}). Target window may require Administrator privileges (UIPI).")
        return sent > 0

    def is_key_held(self, key: str) -> bool:
        with self._lock:
            return canonical_key_name(key) in self._held_keys

    def key_down(self, key: str) -> None:
        self.try_key_down(key)

    def try_key_down(self, key: str) -> bool:
        """True means Windows queued the event. It cannot prove the game acted on it."""
        norm_key = canonical_key_name(key)
        if norm_key not in SCAN_CODES:
            logger.warning(f"Unmapped key: '{key}'")
            return False

        scan_code, is_extended = SCAN_CODES[norm_key]
        with self._lock:
            if self._is_input_blocked() or not self._send_key_event(scan_code, is_extended, is_up=False):
                return False
            self._held_keys.add(norm_key)
            return True

    def key_up(self, key: str) -> None:
        self.try_key_up(key)

    def try_key_up(self, key: str) -> bool:
        norm_key = canonical_key_name(key)
        if norm_key not in SCAN_CODES:
            return False

        scan_code, is_extended = SCAN_CODES[norm_key]
        with self._lock:
            if not self._send_key_event(scan_code, is_extended, is_up=True):
                return False  # Leave it tracked so release_all can retry.
            self._held_keys.discard(norm_key)
            return True

    def press(self, key: str, down_time: Optional[float] = None, precise: bool = False) -> None:
        if self._is_input_blocked():
            return
        norm_key = canonical_key_name(key)
        if precise:
            duration = Humanizer.get_precise_duration(down_time or 0.05)
        else:
            duration = Humanizer.get_down_time(down_time)
        self.key_down(norm_key)
        if self._is_input_blocked():
            self.key_up(norm_key)
            return
        if precise:
            precise_sleep(duration)
        else:
            time.sleep(duration)
        self.key_up(norm_key)

    def click(self, target: Tuple[int, int], button: str = "left") -> None:
        if self._is_input_blocked():
            return
        import pyautogui
        target_x, target_y = Humanizer.jitter_coordinates(target[0], target[1])
        pyautogui.click(target_x, target_y, button=button)

    def release_all(self) -> None:
        with self._lock:
            for k in list(self._held_keys):
                if k in SCAN_CODES:
                    scan_code, is_extended = SCAN_CODES[k]
                    if self._send_key_event(scan_code, is_extended, is_up=True):
                        self._held_keys.discard(k)


class BackgroundWindowInput(BaseInput):
    """
    Non-foreground Win32 PostMessageW input backend targeting a specific HWND.
    Note: Effectiveness depends on whether the game client processes WM_KEYDOWN/WM_KEYUP
    messages when unfocused (DirectInput/RawInput clients often drop background messages).
    """

    WM_KEYDOWN = 0x0100
    WM_KEYUP = 0x0101
    WM_SYSKEYDOWN = 0x0104
    WM_SYSKEYUP = 0x0105

    def __init__(self, target_hwnd: int) -> None:
        self.target_hwnd = target_hwnd
        self._held_keys: Set[str] = set()
        self._lock = threading.RLock()
        self._input_blocker: Optional[Callable[[], bool]] = None

    def _is_input_blocked(self) -> bool:
        return self.is_input_blocked()

    @staticmethod
    def _build_lparam(scan_code: int, is_extended: bool, is_up: bool) -> int:
        lparam = 1  # repeat count = 1
        lparam |= (scan_code & 0xFF) << 16
        if is_extended:
            lparam |= 1 << 24
        if is_up:
            lparam |= 1 << 30  # previous key state = 1
            lparam |= 1 << 31  # transition state = 1
        return lparam

    def _post_key_event(self, norm_key: str, scan_code: int, is_extended: bool, is_up: bool) -> bool:
        if not self.target_hwnd:
            return False
        vk = resolve_vk(scan_code, is_extended)
        if vk == 0:
            return False
        is_alt = norm_key in ("alt", "left_alt", "right_alt")
        msg = (self.WM_SYSKEYUP if is_up else self.WM_SYSKEYDOWN) if is_alt else (self.WM_KEYUP if is_up else self.WM_KEYDOWN)
        lparam = self._build_lparam(scan_code, is_extended, is_up)
        if is_alt and not is_up:
            lparam |= 1 << 29  # context code for Alt
        return bool(user32.PostMessageW(self.target_hwnd, msg, vk, lparam))

    def key_down(self, key: str) -> None:
        if self._is_input_blocked():
            return
        norm_key = canonical_key_name(key)
        if norm_key not in SCAN_CODES:
            return
        scan_code, is_extended = SCAN_CODES[norm_key]
        with self._lock:
            self._post_key_event(norm_key, scan_code, is_extended, is_up=False)
            self._held_keys.add(norm_key)

    def key_up(self, key: str) -> None:
        norm_key = canonical_key_name(key)
        if norm_key not in SCAN_CODES:
            return
        scan_code, is_extended = SCAN_CODES[norm_key]
        with self._lock:
            self._post_key_event(norm_key, scan_code, is_extended, is_up=True)
            self._held_keys.discard(norm_key)

    def press(self, key: str, down_time: Optional[float] = None, precise: bool = False) -> None:
        if self._is_input_blocked():
            return
        norm_key = canonical_key_name(key)
        duration = Humanizer.get_precise_duration(down_time or 0.05) if precise else Humanizer.get_down_time(down_time)
        self.key_down(norm_key)
        if self._is_input_blocked():
            self.key_up(norm_key)
            return
        precise_sleep(duration) if precise else time.sleep(duration)
        self.key_up(norm_key)

    def click(self, target: Tuple[int, int], button: str = "left") -> None:
        # Fallback or WM_LBUTTONDOWN if needed later
        pass

    def release_all(self) -> None:
        with self._lock:
            for k in list(self._held_keys):
                if k in SCAN_CODES:
                    scan_code, is_extended = SCAN_CODES[k]
                    self._post_key_event(k, scan_code, is_extended, is_up=True)
            self._held_keys.clear()
