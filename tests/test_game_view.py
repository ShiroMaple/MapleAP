from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from src.core import game_view
from src.core.config import config
from src.telemetry import view
from tests.test_classic_patrol import _make_cn_client


@pytest.fixture
def sharing(tmp_path, monkeypatch):
    monkeypatch.setenv("MAPLEAP_TELEMETRY_DIR", str(tmp_path))
    monkeypatch.setenv("MAPLEAP_TELEMETRY", "1")
    yield tmp_path
    game_view.set_view(None, None)


def _wait(folder, region="minimap"):
    until = time.monotonic() + 4
    while time.monotonic() < until:
        info, data = view.read_view(folder, region)
        if info["status"] != "no_frame":
            return info, data
        time.sleep(.01)
    pytest.fail("No frame")


def test_explicit_grant_freshness_and_cancellation(sharing, monkeypatch):
    p = config.profile_data("classic_cn")
    frame = _make_cn_client(p, with_marker=False, canvas_size=(194, 114))
    game_view.offer(frame, "PrintWindow", p)
    assert not list(sharing.iterdir())  # No disk writes while disabled.
    token = view.approve(sharing, "classic_cn", "minimap")
    with pytest.raises(ValueError):
        view.approve(sharing, "classic_cn", "game")
    game_view.set_view(token, "classic_cn")
    game_view.offer(frame, "PrintWindow", config.profile_data("mscw_classic"))
    assert view.read_view(sharing) == ({"status": "no_frame"}, None)
    game_view.offer(frame, "PrintWindow", p)
    meta, png = _wait(sharing)
    assert meta["status"] == "ok" and meta["region"] == "minimap" and meta["profile"] == "classic_cn"
    assert meta["width"] == 206 and meta["height"] == 200
    assert np.array_equal(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR), frame[:200, :206])
    for region in ("game", "../bad", "desktop"):
        assert view.read_view(sharing, region) == ({"status": "not_shared"}, None)
    view.revoke(sharing, "b" * 32)
    assert view.read_view(sharing)[1] == png
    monkeypatch.setattr(view, "time", lambda: meta["captured_at"] + view.MAX_AGE + 1)
    assert view.read_view(sharing) == ({"status": "stale"}, None)
    monkeypatch.setattr(view, "time", lambda: meta["captured_at"] + view.GRANT_SECONDS + 1)
    assert view.read_view(sharing) == ({"status": "not_shared"}, None)
    view.revoke(sharing, token)
    assert not list(sharing.iterdir())


@pytest.mark.parametrize("backend", ["MSS", None, "unknown", "PrintWindow", "ScreenCaptureKit"])
def test_only_isolated_game_pixels_can_leave_capture(sharing, backend):
    p = config.profile_data("classic_cn")
    frame = _make_cn_client(p)
    frame[:300] = 0  # Minimap hidden. Never silently give the full image.
    token = view.approve(sharing, "classic_cn", "game")
    game_view.set_view(token, "classic_cn")
    game_view.offer(frame, backend, p)
    info, png = _wait(sharing, "game")
    if backend in ("PrintWindow", "ScreenCaptureKit"):
        assert info["status"] == "ok"
        assert np.array_equal(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR), frame)
        assert view.read_view(sharing) == ({"status": "minimap_not_visible"}, None)
    else:
        assert info == {"status": "window_only"} and png is None
        assert view.read_view(sharing) == ({"status": "window_only"}, None)
    view.revoke(sharing, token)
    assert view.read_view(sharing, "game")[1] is None


def test_mscw_profile_crop_is_not_a_cn_box(sharing):
    from tests.test_map_observation import _widget
    p = config.profile_data("mscw_modern")
    token = view.approve(sharing, "mscw_modern", "minimap")
    game_view.set_view(token, "mscw_modern")
    widget = _widget()
    w, h = p["vision"]["detection"]["mob_appearance"]["frame_size"]
    frame = np.zeros((h, w, 3), np.uint8)
    frame[:widget.shape[0], :widget.shape[1]] = widget
    game_view.offer(frame, "ScreenCaptureKit", p)
    meta, png = _wait(sharing)
    assert meta["status"] == "ok" and meta["profile"] == "mscw_modern"
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(image, widget)
    view.revoke(sharing, token)


def test_revoked_during_encoding_does_not_republish(sharing, monkeypatch):
    import threading
    p = config.profile_data("classic_cn")
    token = view.approve(sharing, "classic_cn", "game")
    started, done = threading.Event(), threading.Event()
    original = cv2.imencode

    def block(*args):
        started.set()
        done.wait(3)
        return original(*args)

    monkeypatch.setattr(cv2, "imencode", block)
    game_view.set_view(token, "classic_cn")
    current = game_view._current
    frame = _make_cn_client(p)
    game_view.offer(frame, "PrintWindow", p)
    assert started.wait(2)
    # No second encode, no blocking on cancellation, no delayed frame after revocation.
    game_view.offer(frame, "PrintWindow", p)
    game_view.set_view(None, None)
    view.revoke(sharing, token)
    done.set()
    current.thread.join(3)
    assert not current.thread.is_alive() and not list(sharing.iterdir())


def test_gui_view_grants_and_releases_on_close(qapp, sharing):
    from src.gui.patrol_window import PatrolWindow
    from tests.test_v018_integration import FakeTransport
    tx = FakeTransport()
    commands = []
    tx.set_view = commands.append
    win = PatrolWindow("classic_cn", transport=tx)
    try:
        assert win.view_actions["off"].isChecked() and not win._view_timer.isActive()
        assert "MCP" in win.view_menu.title()
        win.view_actions["minimap"].trigger()
        assert win._view_timer.isActive() and commands[-1] == win._view_token
        assert view.authorized(sharing, win._view_token, "classic_cn")["region"] == "minimap"
        assert "MCP" in win.tools.text()
        win.view_actions["off"].trigger()
        assert not win._view_timer.isActive() and not list(sharing.iterdir())
        win.view_actions["game"].trigger()
        assert view.authorized(sharing, win._view_token, "classic_cn")["region"] == "game"
        assert not tx.starts
    finally:
        win.close()
    assert not list(sharing.iterdir()) and commands[-1] is None


@pytest.mark.parametrize("end", ["pause", "stop", "expires"])
def test_authorized_preview_cannot_outlive_gui_stop(qapp, sharing, end):
    from types import SimpleNamespace
    from src.gui.patrol_window import PatrolWindow
    from tests.test_v018_integration import FakeTransport

    source = SimpleNamespace(start=lambda: None, stop=lambda: None)
    tx = FakeTransport()
    commands = []
    tx.set_view = commands.append
    win = PatrolWindow("classic_cn", transport=tx, preview_factory=lambda: source)
    try:
        win.view_actions["game"].trigger()
        first = win._view_token
        win.view_actions["minimap"].trigger()
        second = win._view_token
        assert first != second and view.authorized(sharing, first, "classic_cn") is None
        assert view.authorized(sharing, second, "classic_cn")["region"] == "minimap"
        win.capture.click()
        assert win.source is source and win._view_timer.isActive()
        if end == "stop":
            win._stop_all()
        elif end == "pause":
            win.capture.click()
        else:
            win._view_timer.timeout.emit()
        assert view.read_view(sharing) == ({"status": "not_shared"}, None)
        assert win.view_actions["off"].isChecked() and "MCP" not in win.tools.text()
        assert not win._view_timer.isActive() and commands[-1] is None
        assert not tx.starts and not list(sharing.iterdir())
    finally:
        win.close()


def test_desktop_view_relay_keeps_heartbeat_and_stop_priority(qapp, monkeypatch):
    from src.gui.patrol_transport import PatrolTransport
    from src.gui.qt_compat import QtCore
    from tests.test_patrol_transport import _FakeProcess

    tx = PatrolTransport()
    proc = _FakeProcess(tx)
    monkeypatch.setattr(tx, "_create_process", lambda: proc)
    token = "b" * 32
    tx.start(["--classic-patrol"])
    tx.set_view(token)
    assert not proc.writes
    proc.started.emit()
    assert proc.writes == [b"ping\n", f"view {token}\n".encode("ascii")]
    tx.set_view(None)
    assert proc.writes[-1] == b"view off\n" and tx._heartbeat_timer.isActive()
    assert tx.request("global_stop")
    tx.set_view(token)
    assert proc.writes[-1] == b"global_stop\n"
    proc.finished.emit(0, QtCore.QProcess.ExitStatus.NormalExit)
    assert not tx.busy and not tx._heartbeat_timer.isActive()


def test_worker_only_attaches_to_locally_granted_profile(monkeypatch):
    from tools.patrol_worker import PatrolObserver

    received = []
    monkeypatch.setattr(game_view, "set_view", lambda tok, prof: received.append((tok, prof)))
    a, b = "a" * 32, "b" * 32
    monkeypatch.setenv("MAPLEAP_VIEW_TOKEN", a)
    monkeypatch.setenv("MAPLEAP_VIEW_PROFILE", "classic_cn")
    obs = PatrolObserver()
    try:
        assert received == [(a, "classic_cn")]
        assert obs._handle_line(b"view off")
        assert obs._handle_line(b"view " + b.encode("ascii"))
        assert received[-2:] == [("", "classic_cn"), (b, "classic_cn")]
        assert obs.stop_reason() is None
        # Unknown optional commands are ignored without interrupting the
        # heartbeat. A rejected value must never reach the publisher.
        assert obs._handle_line(b"view ../bad")
        assert obs.stop_reason() is None and len(received) == 3 and obs._view == b
        assert obs._handle_line(b"global_stop") and obs.stop_reason() == "global_stop"
    finally:
        obs.close()
    assert received[-1] == ("", "classic_cn")


@pytest.mark.parametrize("canvas", [(194, 114), (150, 93)])
def test_checked_windows_capture_hands_off_just_the_widget(canvas, sharing, monkeypatch):
    from types import SimpleNamespace
    from tools import patrol_platform

    profile = config.profile_data("classic_cn")
    frame = _make_cn_client(profile, with_marker=False, canvas_size=canvas)
    inner = SimpleNamespace(
        last_backend="PrintWindow", grab_frame=lambda: frame,
        get_window_rect=lambda _: dict(width=frame.shape[1], height=frame.shape[0]),
    )
    cap = patrol_platform.WindowsPatrolCapturer(profile, inner=inner, user32=object())
    monkeypatch.setattr(patrol_platform, "_win32_window_usable", lambda *_: True)
    token = view.approve(sharing, "classic_cn", "minimap")
    game_view.set_view(token, "classic_cn")
    # Reject a window replacement between capture and verification.
    windows = iter([(3, 4), (3, 5), (3, 4), (3, 4)])
    monkeypatch.setattr(cap, "_find_unique", lambda: next(windows))
    try:
        assert cap.grab_frame() is None
        assert game_view._current.next_at == 0
        assert view.read_view(sharing) == ({"status": "no_frame"}, None)
        assert cap.grab_frame() is not None
        meta, png = _wait(sharing)
        w, h = meta["width"], meta["height"]
        assert (w, h) == (canvas[0] + 12, canvas[1] + 86)
        assert np.array_equal(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR), frame[:h, :w])
        assert view.read_view(sharing, "game")[1] is None
    finally:
        view.revoke(sharing, token)
