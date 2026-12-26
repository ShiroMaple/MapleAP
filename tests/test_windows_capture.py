"""Exercise GDI on an owned, hidden window without capturing the desktop or a game."""
import pytest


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
        proc = ctypes.windll.kernel32.GetCurrentProcess()
        before = ctypes.windll.user32.GetGuiResources(proc, 0)
        for _ in range(12):
            frame = capture._grab_print_window(hwnd, width, height)
            assert frame is not None and frame.shape == (height, width, 3)
            assert frame.flags.c_contiguous
            assert frame[0, -1].tolist() == [0, 0, 255]
            assert frame[-1, 0].tolist() == [255, 0, 0]
        assert used == [(hwnd, 3)] * 12
        monkeypatch.setattr(windows, "_print_window", lambda *_: False)
        assert capture._grab_print_window(hwnd, width, height) is None
        assert ctypes.windll.user32.GetGuiResources(proc, 0) <= before + 1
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
