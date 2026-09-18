"""
High-performance Windows screen capture using Win32 API and MSS.
"""

from __future__ import annotations
import ctypes
import logging
import threading
import time
from typing import Dict, Optional
import cv2
import mss
import numpy as np
import win32con
import win32gui

from src.capture.base import BaseCapturer
from src.core.context import context

logger = logging.getLogger("MSAP.Capture.Windows")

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

    @staticmethod
    def _attach_default_desktop() -> None:
        """Ensure current thread is attached to the interactive Default desktop."""
        try:
            hdesk = ctypes.windll.user32.OpenDesktopW("Default", 0, False, 0x10000000)
            if hdesk:
                ctypes.windll.user32.SetThreadDesktop(hdesk)
        except Exception:
            pass

    def find_window(self, title_query: str = "", process_query: str = "") -> Optional[int]:
        """
        Find top-level game window by matching title substring or process executable name.
        Supports dual-mode locking.
        """
        self._attach_default_desktop()
        query_title = (title_query or self.target_title or "").strip()
        query_proc = (process_query or self.target_process or "").strip().lower()
        if query_proc.endswith(".exe"):
            query_proc = query_proc[:-4]

        # 1. First attempt: match by process name if specified
        if query_proc:
            try:
                import win32process
                import subprocess

                # Retrieve all PIDs matching target process name
                ps_cmd = f"Get-Process -Name '{query_proc}' -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id"
                output = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps_cmd], text=True).strip()
                pids = {int(p) for p in output.split() if p.isdigit()}

                if pids:
                    proc_candidates = []

                    def enum_proc_handler(hwnd, extra):
                        if win32gui.IsWindowVisible(hwnd) and not win32gui.IsIconic(hwnd):
                            _, pid = win32process.GetWindowThreadProcessId(hwnd)
                            if pid in pids:
                                cr = win32gui.GetClientRect(hwnd)
                                # Filter out zero-size or invisible utility windows (IME, tooltips)
                                if cr[2] > 200 and cr[3] > 200:
                                    title = win32gui.GetWindowText(hwnd)
                                    proc_candidates.append((hwnd, title, cr[2] * cr[3]))
                        return True

                    win32gui.EnumWindows(enum_proc_handler, None)
                    if proc_candidates:
                        # Pick the candidate with largest client area (main game viewport)
                        proc_candidates.sort(key=lambda x: x[2], reverse=True)
                        best_hwnd, best_title, _ = proc_candidates[0]
                        logger.info(f"Attached to process '{query_proc}' window: '{best_title}' (HWND: {best_hwnd})")
                        return best_hwnd
            except Exception as e:
                logger.debug(f"Process-based window search error: {e}")

        # 2. Second attempt: match by window title query
        if query_title:
            title_candidates = []

            def enum_title_handler(hwnd, extra):
                if win32gui.IsWindowVisible(hwnd):
                    title = win32gui.GetWindowText(hwnd)
                    if title and query_title.lower() in title.lower():
                        cr = win32gui.GetClientRect(hwnd)
                        title_candidates.append((hwnd, title, cr[2] * cr[3]))
                return True

            win32gui.EnumWindows(enum_title_handler, None)
            if title_candidates:
                title_candidates.sort(key=lambda x: x[2], reverse=True)
                hwnd, title, _ = title_candidates[0]
                logger.info(f"Attached to title '{query_title}' window: '{title}' (HWND: {hwnd})")
                return hwnd

        logger.debug(f"No window found matching title='{query_title}', process='{query_proc}'")
        return None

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
        """Activate and bring window to the front."""
        if not hwnd or not win32gui.IsWindow(hwnd):
            return False
        try:
            if win32gui.IsIconic(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            win32gui.SetForegroundWindow(hwnd)
            return True
        except Exception as e:
            logger.debug(f"Could not focus window {hwnd}: {e}")
            return False

    def grab_frame(self) -> Optional[np.ndarray]:
        """Grab a single frame using MSS from the cached window geometry."""
        if not self.hwnd or not self.window_info:
            return None

        if self._sct is None:
            self._sct = mss.mss()

        try:
            screenshot = self._sct.grab(self.window_info)
            frame = np.array(screenshot, dtype=np.uint8)
            # Convert BGRA to BGR
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        except Exception as e:
            logger.error(f"MSS capture failed: {e}")
            return None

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
        self._sct = mss.mss()
        while self.is_running:
            start_t = time.perf_counter()

            # Refresh window handle if missing or invalid
            if not self.hwnd or not win32gui.IsWindow(self.hwnd):
                self.hwnd = self.find_window(self.target_title, self.target_process)
                if not self.hwnd:
                    time.sleep(0.5)
                    continue
                context.window_handle = self.hwnd

            rect = self.get_window_rect(self.hwnd)
            if not rect:
                time.sleep(0.2)
                continue

            self.window_info = rect
            try:
                screenshot = self._sct.grab(self.window_info)
                frame = np.array(screenshot, dtype=np.uint8)
                bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                context.update_frame(bgr, self.window_info)
            except Exception as e:
                logger.error(f"Error in capture loop: {e}")
                time.sleep(0.1)

            elapsed = time.perf_counter() - start_t
            sleep_time = self.frame_delay - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
