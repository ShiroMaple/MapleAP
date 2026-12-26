"""macOS application bundle paths and platform adapter tests."""

import sys

import pytest

pytestmark = pytest.mark.macos


def test_app_bundle_keeps_user_files_outside_signed_contents(tmp_path, monkeypatch):
    from src.core.paths import get_runtime_root, resolve_resource_path
    from src.core.paths import resolve_writable_from_path, resolve_writable_path

    home = tmp_path / "home"
    contents = tmp_path / "MSAP.app" / "Contents"
    bundle = contents / "Frameworks"
    sample = bundle / "resources" / "routines" / "sample.csv"
    sample.parent.mkdir(parents=True)
    sample.write_text("sample", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.setattr(sys, "executable", str(contents / "MacOS" / "MSAP"))

    runtime = home / "Library" / "Application Support" / "MSAP"
    assert get_runtime_root() == str(runtime)
    assert resolve_writable_path("config/config_user.yaml") == str(runtime / "config/config_user.yaml")
    assert resolve_resource_path("resources/routines/sample.csv") == str(sample)
    rope_file = sample.with_suffix(".ropes.yaml")
    assert resolve_writable_from_path(str(rope_file)) == str(runtime / "resources/routines/sample.ropes.yaml")


def test_auto_input_backend_translates_and_releases_macos_keys(monkeypatch):
    from src.core.config import config
    from src.input import create_input_controller, macos

    actions = []

    class FakeKeyboard:
        def press(self, key):
            actions.append(("down", key))

        def release(self, key):
            actions.append(("up", key))

    monkeypatch.setattr(macos, "Controller", FakeKeyboard)
    monkeypatch.setattr(config, "get", lambda key, default=None: "auto" if key == "input.backend" else default)
    controller = create_input_controller()
    assert isinstance(controller, macos.MacOSInput)

    controller.key_down("left")
    controller.key_down("x")
    controller.key_down("shift")
    controller.key_down("end")
    controller.release_all()
    expected_keys = [macos.Key.left, "x", macos.Key.shift, macos.Key.end]
    assert actions[:4] == [("down", key) for key in expected_keys]
    assert set(actions[4:]) == {("up", key) for key in expected_keys}
    controller.release_all()
    assert len(actions) == 8


def test_macos_requests_keyboard_permission_only_when_needed(monkeypatch):
    from src.input import macos

    requests = []
    monkeypatch.setattr(macos, "Controller", lambda: object())
    monkeypatch.setattr(macos.Quartz, "CGRequestPostEventAccess", lambda: requests.append(True) or False)
    controller = macos.MacOSInput()

    monkeypatch.setattr(macos.Quartz, "CGPreflightPostEventAccess", lambda: True)
    assert controller.request_control_access()
    assert not requests

    monkeypatch.setattr(macos.Quartz, "CGPreflightPostEventAccess", lambda: False)
    assert not controller.request_control_access()
    assert requests == [True]


def test_macos_focus_distinguishes_a_titlebar_overlay_from_another_focused_window(monkeypatch):
    from types import SimpleNamespace
    from src.capture import macos_window

    game = macos_window.MacWindow(591, 5139, "MapleStory", 4, 32, 1366, 796, layer=26)
    overlay = macos_window.MacWindow(623, 5139, "Window", 16, 36, 66, 20, layer=26)
    app = SimpleNamespace(processIdentifier=lambda: game.pid)
    workspace = SimpleNamespace(frontmostApplication=lambda: app)
    monkeypatch.setattr(macos_window, "NSWorkspace", SimpleNamespace(sharedWorkspace=lambda: workspace))
    monkeypatch.setattr(macos_window, "visible_windows", lambda: [overlay, game])

    monkeypatch.setattr(macos_window, "_accessibility_focused_bounds", lambda pid: (4, 32, 1366, 796))
    assert macos_window.is_window_focused(game.window_id, game.pid)
    assert not macos_window.is_window_focused(game.window_id, game.pid + 1)

    monkeypatch.setattr(macos_window, "_accessibility_focused_bounds", lambda pid: (16, 36, 66, 20))
    assert not macos_window.is_window_focused(game.window_id, game.pid)

    monkeypatch.setattr(macos_window, "_accessibility_focused_bounds", lambda pid: None)
    assert not macos_window.is_window_focused(game.window_id, game.pid)


def test_macos_focused_bounds_decodes_native_accessibility_values(monkeypatch):
    from ApplicationServices import AXValueCreate
    from Quartz import CGPoint, CGSize
    from src.capture import macos_window

    values = [
        AXValueCreate(macos_window.kAXValueCGPointType, CGPoint(4, 32)),
        AXValueCreate(macos_window.kAXValueCGSizeType, CGSize(1366, 796)),
    ]
    monkeypatch.setattr(macos_window, "AXUIElementCreateApplication", lambda pid: "app")
    monkeypatch.setattr(macos_window, "AXUIElementSetMessagingTimeout", lambda *_: None)
    monkeypatch.setattr(macos_window, "AXUIElementCopyAttributeValue", lambda *_: (0, "window"))
    monkeypatch.setattr(macos_window, "AXUIElementCopyMultipleAttributeValues", lambda *_: (0, values))

    assert macos_window._accessibility_focused_bounds(5139) == (4, 32, 1366, 796)
