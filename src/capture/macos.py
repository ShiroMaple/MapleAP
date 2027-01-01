"""Capture only the configured game window using macOS ScreenCaptureKit."""

from __future__ import annotations

import logging
from queue import Empty, SimpleQueue
import threading
import time

import cv2
import numpy as np
import Quartz
import ScreenCaptureKit as SCK

from src.capture.base import BaseCapturer
from src.capture.macos_geometry import normalize_frame
from src.capture.macos_window import MacWindow, activate_window, find_visible_window, window_by_id
from src.core import game_view
from src.core.config import config
from src.core.context import context

logger = logging.getLogger("MSAP.Capture.MacOS")


def _capture_result(request):
    result = SimpleQueue()
    request(lambda value, error: result.put((value, error)))
    try:
        value, error = result.get(timeout=1.0)
    except Empty as exc:
        raise RuntimeError("ScreenCaptureKit did not complete its request") from exc
    if error is not None or value is None:
        raise RuntimeError(f"ScreenCaptureKit: {error or 'no image returned'}")
    return value


def _image_to_bgr(image) -> np.ndarray:
    width, height = Quartz.CGImageGetWidth(image), Quartz.CGImageGetHeight(image)
    bitmap = Quartz.CGBitmapContextCreate(
        None, width, height, 8, width * 4, Quartz.CGColorSpaceCreateDeviceRGB(),
        Quartz.kCGBitmapByteOrder32Little | Quartz.kCGImageAlphaPremultipliedFirst,
    )
    if bitmap is None:
        raise RuntimeError("Could not allocate the game-window bitmap")
    Quartz.CGContextDrawImage(bitmap, Quartz.CGRectMake(0, 0, width, height), image)
    pixels = Quartz.CGBitmapContextGetData(bitmap).as_buffer(width * height * 4)
    bgra = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 4)
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)


class MacOSCapturer(BaseCapturer):
    """Track a visible game window and let ScreenCaptureKit isolate its pixels."""

    def __init__(self, target_title: str = "", fps_limit: int = 30) -> None:
        super().__init__()
        self.target_title = target_title
        self.frame_delay = 1.0 / max(1, fps_limit)
        self.hwnd: int | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._window: MacWindow | None = None
        self._target = None
        self._filter = None
        self._screenshot_config = None
        self._status = None
        self._permission_requested = False
        self.request_started_at: float | None = None

    def _target_settings(self, title_query: str = "") -> tuple[str, str, str]:
        return (
            title_query or config.get("window.title", self.target_title),
            config.get("window.macos_bundle_id", ""),
            config.get("window.match_mode", "contains"),
        )

    def find_window(self, title_query: str = "") -> int | None:
        window = find_visible_window(*self._target_settings(title_query))
        return window.window_id if window else None

    def get_window_rect(self, hwnd: int) -> dict[str, int] | None:
        window = window_by_id(hwnd)
        return window.rect() if window else None

    def focus_window(self, hwnd: int) -> bool:
        return hwnd == self.find_window() and activate_window(hwnd)

    def _select_window(self) -> MacWindow | None:
        target = self._target_settings()
        previous = self._window
        window = window_by_id(previous.window_id) if previous and target == self._target else None
        if window is None or (previous and (window.pid != previous.pid or window.title != previous.title)):
            window = find_visible_window(*target)
        if previous != window or target != self._target:
            self._filter = self._screenshot_config = None
        self._target, self._window = target, window
        self.hwnd = window.window_id if window else None
        return window

    def _prepare_capture(self, window: MacWindow) -> None:
        shareable = _capture_result(
            lambda done: SCK.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
                True, True, done,
            ),
        )
        capture_window = next(
            (
                item for item in shareable.windows()
                if item.windowID() == window.window_id
                and item.owningApplication() is not None
                and item.owningApplication().processID() == window.pid
            ),
            None,
        )
        if capture_window is None:
            raise RuntimeError("The selected game window is no longer available to ScreenCaptureKit")
        self._filter = SCK.SCContentFilter.alloc().initWithDesktopIndependentWindow_(capture_window)
        self._screenshot_config = SCK.SCStreamConfiguration.alloc().init()
        self._screenshot_config.setWidth_(window.width)
        self._screenshot_config.setHeight_(window.height)
        self._screenshot_config.setShowsCursor_(False)
        self._screenshot_config.setIgnoreShadowsSingleWindow_(True)

    def _report(self, status: str | None) -> None:
        if status != self._status:
            self._status = status
            if status:
                logger.warning("%s", status)

    def grab_frame(self) -> np.ndarray | None:
        if not Quartz.CGPreflightScreenCaptureAccess():
            self._report("Enable Screen Recording for the application running MapleAP")
            return None
        if not hasattr(SCK, "SCScreenshotManager"):
            self._report("Game-window capture requires macOS 14 or newer")
            return None

        selection = config.get("active_profile")
        window = self._select_window()
        if window is None:
            self._report("No unique visible game window matched the active Profile")
            return None

        try:
            if self._filter is None:
                self._prepare_capture(window)
            # Window enumeration does not sample pixels. Date the frame at
            # request start, never on delivery or after conversion.
            self.request_started_at = time.monotonic()
            image = _capture_result(
                lambda done: SCK.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_(
                    self._filter, self._screenshot_config, done,
                ),
            )
            if self._target_settings() != self._target or selection != config.get("active_profile"):
                return None
            raw = _image_to_bgr(image)
            frame = normalize_frame(raw, config)
            if frame is not raw:
                # Never normalize a stale request across a window or client change.
                if (self._window != window or self.hwnd != window.window_id
                        or window_by_id(window.window_id) != window
                        or selection != config.get("active_profile")):
                    self._filter = self._screenshot_config = None
                    self._report("Game window changed during capture")
                    return None
                self._report(f"Verified HUD geometry {raw.shape[1]}x{raw.shape[0]} "
                             f"-> {frame.shape[1]}x{frame.shape[0]}")
            else:
                self._report(None)
            self.window_info = window.rect()
            game_view.offer(frame, "ScreenCaptureKit", config)
            return frame
        except Exception as exc:
            self._filter = self._screenshot_config = None
            self._report(str(exc))
            return None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if not self._permission_requested and not Quartz.CGPreflightScreenCaptureAccess():
            self._permission_requested = True
            Quartz.CGRequestScreenCaptureAccess()
        self._stop_event.clear()
        self.is_running = True
        self._thread = threading.Thread(target=self._capture_loop, name="CaptureThreadMac", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.is_running = False
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.1)
        self.hwnd = None
        context.clear_captured_frame()

    def _capture_loop(self) -> None:
        while not self._stop_event.is_set():
            started = time.monotonic()
            frame = self.grab_frame()
            if self._stop_event.is_set():
                break
            if frame is None:
                context.clear_captured_frame()
                self._stop_event.wait(0.25)
                continue
            context.update_frame(frame, self.window_info, window_handle=self.hwnd)
            self._stop_event.wait(max(0.0, self.frame_delay - (time.monotonic() - started)))
