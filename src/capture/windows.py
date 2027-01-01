"""
High-performance Windows screen capture using Win32 API and MSS.
"""

from __future__ import annotations
from contextlib import ExitStack
import ctypes
from ctypes import wintypes
import logging
import os
import threading
import time
from typing import Dict, List, Optional, Set, Tuple
import cv2
import mss
import numpy as np
import win32con
import win32gui

from src.capture.base import BaseCapturer
from src.capture.win32_window import (
    attach_default_desktop as _attach_default_desktop,
    compute_window_area as _compute_window_area,
    find_game_window_hwnd,
    get_pids_by_name as _get_pids_by_name,
    is_msap_own_title as _is_msap_own_title,
    safe_enum_windows as _safe_enum_windows,
)
from src.core.context import context

logger = logging.getLogger("MSAP.Capture.Windows")

_print_window = ctypes.windll.user32.PrintWindow
_print_window.argtypes = (wintypes.HWND, wintypes.HDC, wintypes.UINT)
_print_window.restype = wintypes.BOOL
_bitmap_bits = ctypes.windll.gdi32.GetBitmapBits
_bitmap_bits.argtypes = (wintypes.HBITMAP, wintypes.LONG, ctypes.c_void_p)
_bitmap_bits.restype = wintypes.LONG

# Ensure DPI awareness for crisp coordinates
try:
    ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass


class WindowsCapturer(BaseCapturer):
    """Windows-specific screen capturer utilizing Win32 window management and MSS capture."""

    def __init__(self, target_title: str = "MapleStory Worlds", target_process: str = "", fps_limit: int = 30) -> None:
        super().__init__()
        self.target_title = target_title
        self.target_process = target_process
        self.fps_limit = max(1, fps_limit)
        self.frame_delay = 1.0 / self.fps_limit
        self.hwnd: Optional[int] = None
        self._thread: Optional[threading.Thread] = None
        self._sct: Optional[mss.mss] = None
        self.last_backend: Optional[str] = None
        self._use_print_window: Optional[bool] = None  # Auto-probed: True when PrintWindow works (faster & occlusion-proof)

    @staticmethod
    def _attach_default_desktop() -> None:
        """Ensure current thread is attached to the interactive Default desktop."""
        _attach_default_desktop()

    @staticmethod
    def _compute_window_area(hwnd: int) -> int:
        """Compute client area (or restored placement area if minimized)."""
        return _compute_window_area(hwnd)

    def find_window(self, title_query: str = "", process_query: str = "") -> Optional[int]:
        """
        Find top-level game window by matching process executable name or title substring.
        Uses native Win32 Toolhelp32 + ctypes EnumWindows (zero subprocess overhead).
        """
        return find_game_window_hwnd(
            title_query=title_query or self.target_title,
            process_query=process_query or self.target_process,
        )

    def get_window_rect(self, hwnd: int) -> Optional[Dict[str, int]]:
        """Get the true client area rectangle to exclude borders and titlebars."""
        if not win32gui.IsWindow(hwnd):
            return None

        # Check if minimized
        if win32gui.IsIconic(hwnd):
            return None

        try:
            # Client coordinates
            client_left, client_top, client_right, client_bottom = win32gui.GetClientRect(hwnd)
            # Map client (0,0) to screen coordinates
            screen_pt = win32gui.ClientToScreen(hwnd, (0, 0))
            
            width = client_right - client_left
            height = client_bottom - client_top
            
            if width <= 0 or height <= 0:
                return None

            return {
                "left": screen_pt[0],
                "top": screen_pt[1],
                "width": width,
                "height": height
            }
        except Exception as e:
            logger.error(f"Failed to get window rect for HWND {hwnd}: {e}")
            return None

    def focus_window(self, hwnd: int) -> bool:
        """Activate and bring window to the front reliably across threads."""
        if not hwnd or not win32gui.IsWindow(hwnd):
            return False
        user32 = ctypes.windll.user32
        try:
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
            target_tid = user32.GetWindowThreadProcessId(hwnd, None)
            if cur_tid != target_tid:
                user32.AttachThreadInput(cur_tid, target_tid, True)
                user32.SetForegroundWindow(hwnd)
                user32.SetFocus(hwnd)
                user32.AttachThreadInput(cur_tid, target_tid, False)
            else:
                user32.SetForegroundWindow(hwnd)
                user32.SetFocus(hwnd)
            return user32.GetForegroundWindow() == hwnd
        except Exception as e:
            logger.debug(f"Could not focus window {hwnd}: {e}")
            return False

    def _grab_print_window(self, hwnd: int, width: int, height: int) -> Optional[np.ndarray]:
        """Read native client pixels without requiring the optional Microsoft MFC runtime."""
        try:
            with ExitStack() as cleanup:
                dc = win32gui.GetWindowDC(hwnd)
                if not dc:
                    return None
                cleanup.callback(win32gui.ReleaseDC, hwnd, dc)
                memory = win32gui.CreateCompatibleDC(dc)
                cleanup.callback(win32gui.DeleteDC, memory)
                bitmap = win32gui.CreateCompatibleBitmap(dc, width, height)
                cleanup.callback(win32gui.DeleteObject, bitmap)
                original = win32gui.SelectObject(memory, bitmap)
                # A bitmap cannot be deleted until it is deselected from the DC.
                cleanup.callback(win32gui.SelectObject, memory, original)
                if not _print_window(int(hwnd), int(memory), 3):  # PW_CLIENTONLY | PW_RENDERFULLCONTENT
                    return None
                bgra = np.empty((height, width, 4), dtype=np.uint8)
                if _bitmap_bits(int(bitmap), bgra.nbytes, bgra.ctypes.data) != bgra.nbytes:
                    return None
            return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        except Exception as e:
            logger.debug(f"PrintWindow capture error: {e}")
            return None

    def _grab_mss(self, rect: Dict[str, int]) -> Optional[np.ndarray]:
        """Grab desktop region via MSS as fallback."""
        if self._sct is None:
            self._sct = mss.mss()
        try:
            screenshot = self._sct.grab(rect)
            frame = np.asarray(screenshot, dtype=np.uint8)
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        except Exception as e:
            logger.error(f"MSS capture failed: {e}")
            return None

    def grab_frame(self) -> Optional[np.ndarray]:
        """Grab a single frame, preferring fast/occlusion-safe PrintWindow when supported."""
        self.last_backend = None
        if not self.hwnd or not self.window_info:
            return None

        w = self.window_info.get("width", 0)
        h = self.window_info.get("height", 0)
        if w <= 0 or h <= 0:
            return None

        if self._use_print_window is None:
            pw_frame = self._grab_print_window(self.hwnd, w, h)
            if pw_frame is not None and float(pw_frame.std()) > 3.0:
                self._use_print_window = True
                self.last_backend = "PrintWindow"
                logger.info("Capture backend selected: PrintWindow (occlusion-proof, high speed)")
                return pw_frame
            self._use_print_window = False
            logger.info("Capture backend selected: MSS (desktop region)")

        if self._use_print_window:
            pw_frame = self._grab_print_window(self.hwnd, w, h)
            if pw_frame is not None:
                self.last_backend = "PrintWindow"
                return pw_frame

        self.last_backend = "MSS"
        return self._grab_mss(self.window_info)

    def start(self) -> None:
        """Start background capture loop."""
        if self.is_running:
            return
        self.is_running = True
        self._thread = threading.Thread(target=self._capture_loop, name="CaptureThread", daemon=True)
        self._thread.start()
        logger.info("WindowsCapturer background thread started.")

    def stop(self) -> None:
        """Stop background capture loop."""
        self.is_running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._sct:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None
        logger.info("WindowsCapturer stopped.")

    def _capture_loop(self) -> None:
        """Internal background loop running at specified FPS."""
        while self.is_running:
            start_t = time.perf_counter()

            # Refresh window handle if missing or invalid
            if not self.hwnd or not win32gui.IsWindow(self.hwnd):
                self._use_print_window = None
                self.hwnd = self.find_window(self.target_title, self.target_process)
                if not self.hwnd:
                    time.sleep(0.5)
                    continue

            rect = self.get_window_rect(self.hwnd)
            if not rect:
                time.sleep(0.2)
                continue

            self.window_info = rect
            bgr = self.grab_frame()
            if bgr is not None:
                context.update_frame(bgr, self.window_info, window_handle=self.hwnd)
            else:
                time.sleep(0.05)

            elapsed = time.perf_counter() - start_t
            sleep_time = self.frame_delay - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
