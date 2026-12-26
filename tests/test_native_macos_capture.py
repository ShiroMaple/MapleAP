"""Screen capture and foreground checks against deterministic macOS window data."""

from types import SimpleNamespace
import sys

import pytest

if sys.platform != "darwin":
    pytest.skip("macOS window APIs", allow_module_level=True)

import Quartz
import numpy as np

from src.capture import macos, macos_window
from src.capture.macos_window import MacWindow

pytestmark = pytest.mark.macos
from src.core.context import AppContext


BUNDLE_ID = "org.example.test"
GAME = MacWindow(6, 123, "", -700, 30, 1366, 796, layer=26)
OTHER = MacWindow(7, 456, "Game", 0, 0, 1280, 720)


def test_selects_untitled_elevated_game_window_by_bundle_id(monkeypatch):
    monkeypatch.setattr(macos_window, "visible_windows", lambda: [OTHER, GAME])
    monkeypatch.setattr(macos_window, "NSRunningApplication", SimpleNamespace(
        runningApplicationsWithBundleIdentifier_=lambda bundle: (
            [SimpleNamespace(processIdentifier=lambda: GAME.pid)] if bundle == BUNDLE_ID else []
        ),
    ))
    assert macos_window.find_visible_window("Game", BUNDLE_ID) == GAME
    assert macos_window.find_visible_window("Game", "org.example.missing") is None


def test_exact_foreground_identity_rejects_another_window_of_same_app(monkeypatch):
    foreground = SimpleNamespace(processIdentifier=lambda: GAME.pid)
    monkeypatch.setattr(macos_window, "NSWorkspace", SimpleNamespace(
        sharedWorkspace=lambda: SimpleNamespace(frontmostApplication=lambda: foreground),
    ))
    monkeypatch.setattr(macos_window, "visible_windows", lambda: [GAME])
    assert macos_window.is_window_focused(GAME.window_id, GAME.pid)
    assert not macos_window.is_window_focused(GAME.window_id, OTHER.pid)
    game_popup = MacWindow(8, GAME.pid, "Popup", 0, 0, 240, 160)
    monkeypatch.setattr(macos_window, "visible_windows", lambda: [game_popup, GAME])
    assert not macos_window.is_window_focused(GAME.window_id, GAME.pid)


def test_capture_does_not_read_pixels_when_permission_is_missing(monkeypatch):
    monkeypatch.setattr(macos.Quartz, "CGPreflightScreenCaptureAccess", lambda: False)
    capture = macos.MacOSCapturer()
    monkeypatch.setattr(capture, "_select_window", lambda: pytest.fail("Must check permission first"))
    assert capture.grab_frame() is None
    assert capture._status == "Enable Screen Recording for the application running MapleAP"


def test_converts_native_cgimage_channels_to_bgr():
    bitmap = Quartz.CGBitmapContextCreate(
        None, 2, 1, 8, 8, Quartz.CGColorSpaceCreateDeviceRGB(),
        Quartz.kCGBitmapByteOrder32Little | Quartz.kCGImageAlphaPremultipliedFirst,
    )
    Quartz.CGContextSetRGBFillColor(bitmap, 1, 0, 0, 1)
    Quartz.CGContextFillRect(bitmap, Quartz.CGRectMake(0, 0, 2, 1))
    image = Quartz.CGBitmapContextCreateImage(bitmap)
    np.testing.assert_array_equal(macos._image_to_bgr(image), [[[0, 0, 255], [0, 0, 255]]])


def test_window_loss_invalidates_published_observation():
    context = AppContext()
    frame = np.zeros((1, 1, 3), dtype=np.uint8)
    context.update_frame(frame, GAME.rect(), window_handle=GAME.window_id)
    before = context.latest_frame_seq
    assert context.capture_time(frame, before) is not None
    context.clear_captured_frame()
    assert context.window_handle == 0
    assert context.capture_time(frame, before) is None
    context.update_frame(frame, GAME.rect(), window_handle=GAME.window_id)
    assert context.latest_frame_seq == before + 1
