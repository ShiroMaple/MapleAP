"""Exercise GDI on an owned, hidden window without capturing the desktop or a game."""
import pytest


@pytest.mark.windows
def test_window_lookup_reuses_current_desktop_without_leaking_handles():
    import ctypes
    from ctypes import wintypes
    from concurrent.futures import ThreadPoolExecutor
    from src.capture import win32_window as windows

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetProcessHandleCount.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))

    def handle_count():
        count = wintypes.DWORD()
        assert kernel32.GetProcessHandleCount(kernel32.GetCurrentProcess(), ctypes.byref(count))
        return count.value

    def check():
        windows.attach_default_desktop()
        before = handle_count()
        for _ in range(128):
            windows.attach_default_desktop()
        # An unrelated background handle can be opened during the sample.
        assert handle_count() <= before + 2

    # Use a fresh thread just like the producer. Threads with Qt windows
    # can reject desktop attachment, hiding the leak on the GUI thread.
    with ThreadPoolExecutor(1) as pool:
        pool.submit(check).result(timeout=5)


@pytest.mark.windows
def test_alternate_desktop_releases_unused_and_shares_attached_handle(monkeypatch):
    from unittest.mock import Mock, call
    from src.capture import win32_window as windows

    api = Mock()
    api.GetThreadDesktop.return_value = 100
    api.GetUserObjectInformationW.return_value = False
    api.OpenDesktopW.side_effect = [200, 201]
    api.SetThreadDesktop.side_effect = [False, True, True]
    monkeypatch.setattr(windows, "_desktop_api", lambda: api)
    monkeypatch.setattr(windows, "_owned_default", None)
    for _ in range(3):
        windows.attach_default_desktop()
    assert api.OpenDesktopW.call_count == 2
    assert api.SetThreadDesktop.call_args_list == [call(200), call(201), call(201)]
    api.CloseDesktop.assert_called_once_with(200)


@pytest.mark.windows
def test_native_bitmap_pixels_and_cleanup(monkeypatch):
    import ctypes
    import win32con
    import win32gui
    from src.capture import windows

    width, height = 37, 19
    hwnd = win32gui.CreateWindow("STATIC", "MSAP bitmap test", win32con.WS_POPUP, 0, 0,
                                 width, height, 0, 0, 0, None)
    try:
        used = []

        def draw(target, dc, flags):
            used.append((target, flags))
            for rect, color in [((0, 0, width, 8), 0x0000FF), ((0, 8, width, height), 0xFF0000)]:
                brush = win32gui.CreateSolidBrush(color)
                try:
                    win32gui.FillRect(dc, rect, brush)
                finally:
                    win32gui.DeleteObject(brush)
            return True

        monkeypatch.setattr(windows, "_print_window", draw)
        capture = windows.WindowsCapturer()
        proc = ctypes.c_void_p(ctypes.windll.kernel32.GetCurrentProcess())
        # Windows can recycle the two deleted brushes in draw(). Compare
        # repeated captures after priming that per-process cache.
        assert capture._grab_print_window(hwnd, width, height) is not None
        used.clear()
        before = ctypes.windll.user32.GetGuiResources(proc, 0)
        # Validate the 64-bit process handle with a non-cached live object.
        probe_dc = win32gui.CreateCompatibleDC(0)
        try:
            assert ctypes.windll.user32.GetGuiResources(proc, 0) > before
        finally:
            win32gui.DeleteDC(probe_dc)
        for _ in range(12):
            frame = capture._grab_print_window(hwnd, width, height)
            assert frame is not None and frame.shape == (height, width, 3)
            assert frame.flags.c_contiguous
            assert frame[0, -1].tolist() == [0, 0, 255]
            assert frame[-1, 0].tolist() == [255, 0, 0]
        assert used == [(hwnd, 3)] * 12
        monkeypatch.setattr(windows, "_print_window", lambda *_: False)
        assert capture._grab_print_window(hwnd, width, height) is None
        assert ctypes.windll.user32.GetGuiResources(proc, 0) <= before
    finally:
        win32gui.DestroyWindow(hwnd)


@pytest.mark.windows
@pytest.mark.parametrize("job, character", [("magician", "shiftgolf"), ("assassin", "assassin_main")])
def test_configured_keys_have_native_mappings(job, character, monkeypatch):
    from pathlib import Path

    import yaml
    from src.decision.loadout import resolve
    from src.input import windows

    monkeypatch.setattr(windows, "SendInput", lambda *_: pytest.fail("Must not send input"))
    root = Path(__file__).resolve().parents[1]
    raw = yaml.safe_load((root / "config/profiles/mscw.yaml").read_text(encoding="utf8"))
    resolved = resolve(raw, job, character, execute=False)
    keys = resolved["loadout"]["character"]
    expected = [*keys["keybindings"].values(), *keys.get("buff_keys", {}).values()]
    expected.extend(keys[k]["key"] for k in ("pet_food", "exit_hide") if k in keys)
    expected.extend(raw["keybindings"][k] for k in ("left", "right", "up", "down"))
    defaults = yaml.safe_load((root / "config/config_default.yaml").read_text(encoding="utf8"))
    guard = {**defaults["safety"]["focus_guard"], **raw.get("safety", {}).get("focus_guard", {})}
    expected.extend(guard[k] for k in ("pause_hotkey", "terminate_hotkey"))
    for name in expected:
        assert name.lower() in windows.SCAN_CODES
        assert windows.key_name_to_vks(name), name
