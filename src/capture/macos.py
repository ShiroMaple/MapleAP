"""
Screen capture adapter for macOS using MSS / Quartz.
"""

from __future__ import annotations
import logging
import threading
import time
from typing import Dict, Optional
import cv2
import mss
import numpy as np

from src.capture.base import BaseCapturer
from src.core.context import context

logger = logging.getLogger("MaplePilot.Capture.MacOS")


class MacOSCapturer(BaseCapturer):
    """macOS screen capturer using MSS."""

    def __init__(self, target_title: str = "MapleStory Worlds", fps_limit: int = 30) -> None:
        super().__init__()
        self.target_title = target_title
        self.fps_limit = max(1, fps_limit)
        self.frame_delay = 1.0 / self.fps_limit
        self._thread: Optional[threading.Thread] = None
        self._sct: Optional[mss.mss] = None

    def find_window(self, title_query: str) -> Optional[int]:
        logger.info(f"[macOS] Finding window matching '{title_query}'")
        return 1

    def get_window_rect(self, hwnd: int) -> Optional[Dict[str, int]]:
        return {"left": 0, "top": 50, "width": 1280, "height": 720}

    def focus_window(self, hwnd: int) -> bool:
        return True

    def grab_frame(self) -> Optional[np.ndarray]:
        if self._sct is None:
            self._sct = mss.mss()
        try:
            shot = self._sct.grab(self.window_info)
            frame = np.array(shot, dtype=np.uint8)
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        except Exception as e:
            logger.error(f"macOS grab failed: {e}")
            return None

    def start(self) -> None:
        self.is_running = True
        self._thread = threading.Thread(target=self._capture_loop, name="CaptureThreadMac", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.is_running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._sct:
            self._sct.close()
            self._sct = None

    def _capture_loop(self) -> None:
        self._sct = mss.mss()
        while self.is_running:
            frame = self.grab_frame()
            if frame is not None:
                context.update_frame(frame, self.window_info)
            time.sleep(self.frame_delay)
