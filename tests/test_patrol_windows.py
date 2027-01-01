"""Isolated offline tests for Windows x64 patrol/assist/annotation/preview adaptation.

All tests run on any OS (including macOS) using fake Win32 state and fake input backends.
No real windows are enumerated, no frames captured, no keys sent, and no network used.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import sys
import threading
import time
import types
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from src.core.config import config
from src.core.context import context
from src.decision import patrol_bounds as pb
from tools import (
    patrol_annotation as pa_ann,
    patrol_assist as pa,
    patrol_platform as pp,
    trial_v111 as runner,
    trial_v14,
    trial_v15,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PROFILE = yaml.safe_load((REPO_ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf-8"))
CLIENT_W, CLIENT_H = RAW_PROFILE["navigation"]["single_platform"]["capture_sizes"]["win32"][0]
FRAME_W, FRAME_H = RAW_PROFILE["vision"]["detection"]["mob_appearance"]["frame_size"]
PAD_TOP = FRAME_H - CLIENT_H


class _FakeUser32:
    def __init__(self, windows: dict[int, dict], fg_hwnd: int = 0) -> None:
        self.windows = windows
        self.fg_hwnd = fg_hwnd
        self.key_states: dict[int, bool] = {}

    def IsWindow(self, hwnd: int) -> int:
        return int(hwnd in self.windows and self.windows[hwnd].get("alive", True))

    def IsWindowVisible(self, hwnd: int) -> int:
        w = self.windows.get(hwnd)
        return int(bool(w and w.get("alive", True) and w.get("visible", True)))

    def IsIconic(self, hwnd: int) -> int:
        w = self.windows.get(hwnd)
        return int(bool(w and w.get("iconic", False)))

    def GetForegroundWindow(self) -> int:
        return self.fg_hwnd

    def GetAsyncKeyState(self, vk: int) -> int:
        return 0x8000 if self.key_states.get(vk, False) else 0

    def GetWindowThreadProcessId(self, hwnd: int, pid_ptr) -> int:
        w = self.windows.get(hwnd)
        pid = int(w["pid"]) if w and w.get("alive", True) else 0
        if pid_ptr is not None:
            pid_ptr._obj.value = pid
        return 1


class _FakeWin32WindowMod:
    def __init__(self, user32: _FakeUser32, pids_by_proc: dict[str, set[int]] | None = None) -> None:
        self.user32 = user32
        self.pids_by_proc = pids_by_proc if pids_by_proc is not None else {"maplestory": {100}}
        self.attach_calls = 0

    def attach_default_desktop(self) -> None:
        self.attach_calls += 1

    def get_pids_by_name(self, name: str) -> set[int]:
        return set(self.pids_by_proc.get(name.lower(), set()))

    def safe_enum_windows(self) -> list[tuple[int, int, str]]:
        out = []
        for hwnd, meta in self.user32.windows.items():
            if meta.get("alive", True) and meta.get("visible", True):
                out.append((hwnd, meta["pid"], meta.get("title", "")))
        return out

    @staticmethod
    def is_msap_own_title(title: str) -> bool:
        return title.startswith("🍁 MSAP") or title.startswith("⏱ MSAP") or title.startswith("MASP_Buffer")


class _FakeInnerCapturer:
    def __init__(self, user32: _FakeUser32, frame=None, *, on_grab=None) -> None:
        self.user32 = user32
        self.hwnd: int | None = None
        self.window_info: dict[str, int] | None = None
        self._use_print_window: bool | None = True
        self.frame = frame
        self.on_grab = on_grab
        self.focus_calls: list[int] = []
        self.grab_calls = 0
        self.stopped = False

    def get_window_rect(self, hwnd: int) -> dict[str, int] | None:
        w = self.user32.windows.get(hwnd)
        if not w or not w.get("alive", True) or w.get("iconic", False):
            return None
        return dict(w.get("rect", {"left": 10, "top": 20, "width": CLIENT_W, "height": CLIENT_H}))

    def focus_window(self, hwnd: int) -> bool:
        self.focus_calls.append(hwnd)
        w = self.user32.windows.get(hwnd)
        if not w or not w.get("alive", True) or w.get("iconic", False):
            return False
        self.user32.fg_hwnd = hwnd
        return True

    def grab_frame(self):
        self.grab_calls += 1
        if self.on_grab is not None:
            return self.on_grab(self)
        return None if self.frame is None else self.frame.copy()

    def stop(self) -> None:
        self.stopped = True


class _FakeDirectInput:
    def __init__(self, recorder: dict) -> None:
        self.recorder = recorder
        recorder["input_inits"] += 1

    def key_down(self, key: str) -> None:
        with self.recorder["lock"]:
            self.recorder["calls"].append(("down", key))
            if key not in self.recorder["held"]:
                self.recorder["held"].append(key)

    def key_up(self, key: str) -> None:
        with self.recorder["lock"]:
            self.recorder["calls"].append(("up", key))
            if key in self.recorder["held"]:
                self.recorder["held"].remove(key)

    def release_all(self) -> None:
        with self.recorder["lock"]:
            self.recorder["calls"].append(("release_all",))
            self.recorder["held"].clear()


class _FakeObserver:
    supports_handoff = True

    def __init__(self, resume_support=None) -> None:
        self.resume_support = resume_support
        self.events: list[tuple[str, dict]] = []
        self.decisions: list[tuple[dict, object]] = []
        self._stop: str | None = None
        self._lock = threading.Lock()

    def stop_reason(self) -> str | None:
        with self._lock:
            return self._stop

    def set_stop(self, reason: str | None) -> None:
        with self._lock:
            self._stop = reason

    def event(self, kind: str, **payload) -> None:
        with self._lock:
            self.events.append((kind, copy.deepcopy(payload)))

    def decision(self, row: dict, frame=None) -> None:
        with self._lock:
            self.decisions.append((copy.deepcopy(row), None if frame is None else frame.copy()))

    def of_kind(self, kind: str) -> list[dict]:
        with self._lock:
            return [payload for k, payload in self.events if k == kind]


def _make_client_frame(w: int = CLIENT_W, h: int = CLIENT_H, c: int = 3) -> np.ndarray:
    arr = np.full((h, w, c), 37, dtype=np.uint8)
    arr[0, 0] = 200
    arr[-1, -1] = 150
    return arr


def _block_macos_modules(monkeypatch) -> None:
    for mod in (
        "Quartz",
        "Foundation",
        "AppKit",
        "ApplicationServices",
        "ScreenCaptureKit",
        "pynput",
        "pynput._util",
        "pynput._util.darwin",
        "pynput.keyboard",
        "src.capture.macos",
        "src.capture.macos_window",
        "src.input.macos",
    ):
        monkeypatch.setitem(sys.modules, mod, None)


def _install_fake_windows(
    monkeypatch,
    windows: dict[int, dict],
    *,
    fg_hwnd: int = 42,
    pids_by_proc: dict[str, set[int]] | None = None,
    frame=None,
    on_grab=None,
    forbid_input: bool = False,
):
    _block_macos_modules(monkeypatch)
    monkeypatch.setattr(sys, "platform", "win32")

    user32 = _FakeUser32(windows, fg_hwnd=fg_hwnd)
    ww = _FakeWin32WindowMod(user32, pids_by_proc=pids_by_proc)
    inner = _FakeInnerCapturer(
        user32,
        frame=_make_client_frame() if frame is None else frame,
        on_grab=on_grab,
    )
    key_states: dict[int, bool] = {}
    recorder = {
        "lock": threading.Lock(),
        "calls": [],
        "held": [],
        "input_inits": 0,
        "key_states": key_states,
        "inner": inner,
        "user32": user32,
        "ww": ww,
    }

    fake_ctypes = types.ModuleType("ctypes")
    import ctypes as _real_ctypes

    fake_ctypes.c_ulong = _real_ctypes.c_ulong
    fake_ctypes.byref = _real_ctypes.byref
    fake_ctypes.windll = SimpleNamespace(user32=user32)
    monkeypatch.setitem(sys.modules, "ctypes", fake_ctypes)
    import src.safety.focus_guard as fg_mod

    monkeypatch.setattr(fg_mod.ctypes, "windll", SimpleNamespace(user32=user32), raising=False)
    user32.key_states = key_states

    # Another capture test may already have imported the native module.
    import src.capture
    monkeypatch.setitem(sys.modules, "src.capture.win32_window", ww)
    monkeypatch.setattr(src.capture, "win32_window", ww, raising=False)

    fake_win_cap_mod = types.ModuleType("src.capture.windows")

    def _ctor(**_kwargs):
        return inner

    fake_win_cap_mod.WindowsCapturer = _ctor
    monkeypatch.setitem(sys.modules, "src.capture.windows", fake_win_cap_mod)

    vk_table = {
        "a": {0x41},
        "c": {0x43},
        "v": {0x56},
        "1": {0x31},
        "2": {0x32},
        "4": {0x34},
        "5": {0x35},
        "escape": {0x1B},
        "alt": {0x12, 0xA4, 0xA5},
        "ctrl": {0x11, 0xA2, 0xA3},
        "shift": {0x10, 0xA0, 0xA1},
        "left_ctrl": {0xA2},
        "f9": {0x78},
        "f10": {0x79},
    }
    fake_win_input_mod = types.ModuleType("src.input.windows")

    class _WrappedDirectInput(_FakeDirectInput):
        def __init__(self) -> None:
            if forbid_input:
                raise AssertionError("read-only/annotation must not initialize WindowsDirectInput")
            super().__init__(recorder)

    fake_win_input_mod.WindowsDirectInput = _WrappedDirectInput
    fake_win_input_mod.BackgroundWindowInput = lambda *_a, **_kw: (_ for _ in ()).throw(
        AssertionError("BackgroundWindowInput is forbidden")
    )
    fake_win_input_mod.key_name_to_vks = lambda name: set(vk_table.get(name.strip().lower(), set()))
    fake_win_input_mod.key_name_to_vk = lambda name: next(
        iter(sorted(vk_table.get(name.strip().lower(), set()))), 0
    )
    fake_win_input_mod.is_vk_pressed = lambda vk: bool(key_states.get(vk, False))
    monkeypatch.setitem(sys.modules, "src.input.windows", fake_win_input_mod)

    return recorder


def _wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


# ---------------------------------------------------------------------------
# Strict Win32 identity, uniqueness, foreground, focus, and calibration
# ---------------------------------------------------------------------------

def test_win32_window_matching_uses_profile_only_and_enforces_uniqueness(monkeypatch):
    monkeypatch.setattr(config, "get", lambda *_a, **_kw: (_ for _ in ()).throw(
        AssertionError("must use profile window config, not global config")
    ))
    profile = copy.deepcopy(RAW_PROFILE)
    windows = {
        42: {"pid": 100, "title": "MapleStory", "visible": True, "iconic": False},
        43: {"pid": 100, "title": "", "visible": True, "iconic": False},
        44: {"pid": 999, "title": "🍁 MSAP Control", "visible": True, "iconic": False},
    }
    u32 = _FakeUser32(windows, fg_hwnd=42)
    ww = _FakeWin32WindowMod(u32, pids_by_proc={"maplestory": {100}})
    assert pp.find_unique_win32_window(profile, win32_window_mod=ww, user32=u32) == (42, 100)
    assert ww.attach_calls == 1

    # Same-PID sibling window in foreground MUST be rejected.
    assert pp.is_win32_window_active_front(42, 100, user32=u32) is True
    u32.fg_hwnd = 43
    assert pp.is_win32_window_active_front(42, 100, user32=u32) is False
    u32.fg_hwnd = 42

    # Multi-match (same PID or different PID) MUST return None.
    windows[50] = {"pid": 200, "title": "MapleStory", "visible": True, "iconic": False}
    ww.pids_by_proc["maplestory"] = {100, 200}
    assert pp.find_unique_win32_window(profile, win32_window_mod=ww, user32=u32) is None
    # Even a minimized second match makes matching ambiguous.
    windows[50]["iconic"] = True
    assert pp.find_unique_win32_window(profile, win32_window_mod=ww, user32=u32) is None
    del windows[50]
    ww.pids_by_proc["maplestory"] = {100}

    # Minimized / destroyed / invisible single match MUST return None.
    windows[42]["iconic"] = True
    assert pp.find_unique_win32_window(profile, win32_window_mod=ww, user32=u32) is None
    assert pp.is_win32_window_active_front(42, 100, user32=u32) is False
    windows[42]["iconic"] = False
    windows[42]["alive"] = False
    assert pp.find_unique_win32_window(profile, win32_window_mod=ww, user32=u32) is None
    assert pp.is_win32_window_active_front(42, 100, user32=u32) is False

    # Process missing must NOT fall back to title-only browser tab.
    browser = {77: {"pid": 555, "title": "MapleStory Wiki", "visible": True, "iconic": False}}
    u32_b = _FakeUser32(browser, fg_hwnd=77)
    ww_b = _FakeWin32WindowMod(u32_b, pids_by_proc={})
    assert pp.find_unique_win32_window(profile, win32_window_mod=ww_b, user32=u32_b) is None

    # Exact match mode rejects substring titles.
    profile_exact = copy.deepcopy(RAW_PROFILE)
    profile_exact["window"]["match_mode"] = "exact"
    u32_e = _FakeUser32(
        {80: {"pid": 300, "title": "MapleStory Launcher", "visible": True, "iconic": False}},
        fg_hwnd=80,
    )
    ww_e = _FakeWin32WindowMod(u32_e, pids_by_proc={"maplestory": {300}})
    assert pp.find_unique_win32_window(profile_exact, win32_window_mod=ww_e, user32=u32_e) is None

    # Process-only profile (empty title) still matches a single visible process window.
    profile_proc_only = copy.deepcopy(RAW_PROFILE)
    profile_proc_only["window"]["title"] = ""
    u32_p = _FakeUser32(
        {81: {"pid": 300, "title": "", "visible": True, "iconic": False}},
        fg_hwnd=81,
    )
    ww_p = _FakeWin32WindowMod(u32_p, pids_by_proc={"maplestory": {300}})
    assert pp.find_unique_win32_window(profile_proc_only, win32_window_mod=ww_p, user32=u32_p) == (81, 300)


def test_windows_frame_pacing_is_interruptible_and_preserves_capture_time(monkeypatch):
    cap = pp.WindowsPatrolCapturer(RAW_PROFILE)
    stopped = threading.Event()
    assert not cap.wait_frame_slot(stopped)
    cap.request_started_at = 100.
    cap._request_tick = 41.
    monkeypatch.setattr(pp, "perf_counter", lambda: 41. + cap.frame_delay / 2)
    wait = Mock(return_value=False)
    monkeypatch.setattr(stopped, "wait", wait)
    assert not cap.wait_frame_slot(stopped)
    wait.assert_called_once_with(pytest.approx(cap.frame_delay / 2))
    assert cap.request_started_at == 100.
    wait.return_value = True
    assert cap.wait_frame_slot(stopped)
    monkeypatch.setattr(pp, "perf_counter", lambda: 41. + cap.frame_delay * 2)
    assert not cap.wait_frame_slot(stopped)
    assert wait.call_count == 2
    stopped.set()
    assert cap.wait_frame_slot(stopped)


def test_title_first_checks_all_matching_windows_again_after_grab():
    profile = copy.deepcopy(RAW_PROFILE)
    title = profile["window"]["title"]
    u32 = _FakeUser32({42: {"pid": 100, "title": title}, 44: {"pid": 999, "title": ""}})
    ww = _FakeWin32WindowMod(u32)
    ww.get_pids_by_name = Mock(side_effect=AssertionError("unexpected full process scan"))
    ww.matching_window_pids = Mock(side_effect=lambda name, candidates: candidates & {100, 200})

    def duplicate(capturer):
        u32.windows[43] = {"pid": 200, "title": title, "iconic": True}
        return capturer.frame.copy()

    inner = _FakeInnerCapturer(u32, np.zeros((CLIENT_H, CLIENT_W, 3), np.uint8), on_grab=duplicate)
    cap = pp.WindowsPatrolCapturer(profile, inner=inner, user32=u32, win32_window_mod=ww)
    cap.pin_window(42, 100)
    assert cap.grab_frame() is None
    assert cap.request_started_at is None and not cap.capture_timing
    assert [c.args[1] for c in ww.matching_window_pids.call_args_list] == [{100}, {100, 200}]
    u32.windows[43]["pid"] = 100
    assert pp.find_unique_win32_window(profile, win32_window_mod=ww, user32=u32) is None
    del u32.windows[43]
    ww.matching_window_pids.side_effect = lambda *_: set()
    assert cap.grab_frame() is None and inner.grab_calls == 1


@pytest.mark.skipif(sys.platform != "win32", reason="native Windows process adapter")
def test_process_names_are_checked_without_pid_cache_and_fallback_is_complete(monkeypatch):
    from src.capture import win32_window as ww

    names = {10: "prefix-GAME.EXE", 20: "browser.exe"}
    snapshot = Mock(return_value={10, 20, 30})
    monkeypatch.setattr(ww, "get_pids_by_name", snapshot)
    monkeypatch.setattr(ww, "_process_basename", names.get)
    assert ww.matching_window_pids("game", {10, 20}) == {10}
    names[10] = "other.exe"
    assert not ww.matching_window_pids("game", {10, 20})
    snapshot.assert_not_called()
    names[20] = None
    assert ww.matching_window_pids("game", {10, 20}) == {10, 20}
    snapshot.assert_called_once_with("game")
    snapshot.return_value = set()
    assert not ww.matching_window_pids("game", {10, 20})


@pytest.mark.skipif(sys.platform != "win32", reason="native Windows process adapter")
@pytest.mark.parametrize("success", [True, False])
def test_process_basename_always_closes_query_handle(monkeypatch, success):
    from src.capture import win32_window as ww

    def read_name(handle, flags, output, size):
        output.value = r"C:\测试\example.exe"
        return success

    close = Mock()
    monkeypatch.setattr(ww, "_process_query_api", lambda: (lambda *_: 123, read_name, close))
    assert ww._process_basename(10) == ("example.exe" if success else None)
    close.assert_called_once_with(123)


def test_windows_capturer_calibrates_top_border_and_rejects_bad_states():
    profile = copy.deepcopy(RAW_PROFILE)
    windows = {42: {"pid": 100, "title": "MapleStory", "visible": True, "iconic": False}}
    u32 = _FakeUser32(windows, fg_hwnd=0)
    ww = _FakeWin32WindowMod(u32)
    raw = _make_client_frame()
    inner = _FakeInnerCapturer(user32=u32, frame=raw)
    ticks = iter([10.0, 10.5])
    cap = pp.WindowsPatrolCapturer(
        profile, allow_focus=True, inner=inner, win32_window_mod=ww, user32=u32, clock=lambda: next(ticks)
    )
    assert cap.find_window() == 42
    cap.pin_window(42, 100)

    # Valid client size pads upward with black border without scaling.
    frame = cap.grab_frame()
    assert frame.shape == (FRAME_H, FRAME_W, 3)
    assert cap.hwnd == 42 and cap.request_started_at == 10.0
    timing = cap.capture_timing.copy()
    assert timing["lookup_ms"] >= 0
    assert timing["capture_ms"] == pytest.approx(
        timing["grab_ms"] + timing["verify_ms"] + timing["normalize_ms"], abs=.003)
    assert np.all(frame[:PAD_TOP] == 0)
    assert np.array_equal(frame[PAD_TOP:], raw)
    assert inner._use_print_window is None

    # Wrong client rect rejected before capture.
    before_grabs = inner.grab_calls
    windows[42]["rect"] = {"left": 0, "top": 0, "width": 1280, "height": 720}
    with pytest.raises(ValueError, match="Unsupported win32 capture 1280x720"):
        cap.grab_frame()
    assert inner.grab_calls == before_grabs
    assert cap.hwnd is None
    assert cap.capture_timing == {}

    # Including titlebar height (1366x796) on win32 is also rejected.
    windows[42]["rect"] = {"left": 0, "top": 0, "width": FRAME_W, "height": FRAME_H}
    with pytest.raises(ValueError, match="Unsupported win32 capture 1366x796"):
        cap.grab_frame()

    # Minimized / handle change / multi-match refuse activation without calling inner.focus_window.
    windows[42]["rect"] = {"left": 0, "top": 0, "width": CLIENT_W, "height": CLIENT_H}
    windows[42]["iconic"] = True
    with pytest.raises(RuntimeError, match="拒绝激活"):
        cap.focus_window(42)
    assert inner.focus_calls == []
    windows[42]["iconic"] = False

    # Valid window activates cleanly.
    assert cap.focus_window(42) is True
    assert inner.focus_calls == [42]

    # Mid-capture duplicate window invalidates frame.
    def _spawn_dup(inner_obj):
        windows[99] = {"pid": 200, "title": "MapleStory", "visible": True, "iconic": False}
        ww.pids_by_proc["maplestory"].add(200)
        return raw.copy()

    inner.on_grab = _spawn_dup
    assert cap.grab_frame() is None
    assert cap.hwnd is None

    # Cannot repin capturer to a different window.
    with pytest.raises(RuntimeError, match="repin"):
        cap.pin_window(99, 200)


def test_create_preview_is_read_only_and_clears_bad_frames(monkeypatch):
    windows = {42: {"pid": 100, "title": "MapleStory", "visible": True, "iconic": False}}
    rec = _install_fake_windows(monkeypatch, windows, fg_hwnd=0, forbid_input=True)
    monkeypatch.setattr(context, "clear_captured_frame", Mock())
    monkeypatch.setattr(context, "update_frame", Mock())

    preview = pp.create_preview(copy.deepcopy(RAW_PROFILE), fps_limit=20)
    assert isinstance(preview, pp.WindowsPatrolCapturer)
    assert preview.allow_focus is False
    assert preview.fps_limit == 20
    with pytest.raises(RuntimeError, match="read-only"):
        preview.focus_window(42)

    preview.start()
    try:
        assert _wait_until(lambda: context.update_frame.called)
        pushed_frame, _info = context.update_frame.call_args.args[:2]
        assert pushed_frame.shape == (FRAME_H, FRAME_W, 3)
        assert context.update_frame.call_args.kwargs["window_handle"] == 42

        # Resizing to unsupported client area clears preview instead of crashing thread.
        windows[42]["rect"] = {"left": 0, "top": 0, "width": 1280, "height": 720}
        assert _wait_until(lambda: context.clear_captured_frame.called)
        assert rec["inner"].focus_calls == []
    finally:
        preview.stop()
    assert rec["inner"].stopped is True


# ---------------------------------------------------------------------------
# Windows key resolution and shared HeldTriggers
# ---------------------------------------------------------------------------

def test_win32_macro_and_activity_readers_share_held_triggers_no_hardcoded_vks(monkeypatch):
    windows = {42: {"pid": 100, "title": "MapleStory", "visible": True, "iconic": False}}
    rec = _install_fake_windows(monkeypatch, windows, fg_hwnd=42)
    ks = rec["key_states"]

    cfg = pa.load_macro_config(copy.deepcopy(RAW_PROFILE), "assassin", "assassin_main")
    reader = pa.macro_reader(cfg, [0x78, 0x79])
    # Must start released before firing; last newly pressed wins.
    ks[0x43] = True  # c held at startup
    ks[0x56] = False
    assert reader() is None
    ks[0x43] = False
    assert reader() is None
    ks[0x43] = True
    assert reader() == "normal"
    ks[0x56] = True
    assert reader() == "high"
    ks[0x56] = False
    assert reader() == "normal"
    reader.reset()
    assert reader() is None

    # Generic modifier & alias resolution without hardcoded VKs in patrol_platform.
    pollers, reserved = pp.resolve_win32_trigger_pollers({"normal": "alt", "high": "esc"}, {0x78})
    assert reserved == {0x12, 0xA4, 0xA5, 0x1B}
    ks[0xA5] = True  # right alt
    assert pollers["normal"]() is True
    ks[0xA5] = False

    # Collision & unknown key rejections.
    with pytest.raises(RuntimeError, match="Emergency hotkeys"):
        pp.resolve_win32_trigger_pollers({"normal": "c", "high": "v"}, {0x43})
    with pytest.raises(RuntimeError, match="share a keycode"):
        pp.resolve_win32_trigger_pollers({"normal": "alt", "high": "alt"}, {0x78})
    with pytest.raises(RuntimeError, match="无法解析按键"):
        pp.resolve_win32_trigger_pollers({"normal": "no_such_key", "high": "v"}, {0x78})
    with pytest.raises(RuntimeError, match="conflicts with manual trigger"):
        pp.build_win32_activity_reader(["c"], {0x78}, reserved_vks=reader.reserved_vks)

    act = pp.build_win32_activity_reader(["a", "ctrl"], {0x78}, reserved_vks=reader.reserved_vks)
    assert act() is False
    ks[0xA2] = True
    assert act() is True


# ---------------------------------------------------------------------------
# Three subprocess entry paths on fake Windows (no Quartz/Foundation/pynput)
# ---------------------------------------------------------------------------

def test_annotation_windows_calibrates_and_rejects_bad_size_or_window(monkeypatch, tmp_path):
    windows = {42: {"pid": 100, "title": "MapleStory", "visible": True, "iconic": False}}
    rec = _install_fake_windows(monkeypatch, windows, fg_hwnd=0, forbid_input=True)
    monkeypatch.setattr(context, "is_running", False)
    monkeypatch.setattr(context, "is_paused", False)
    monkeypatch.setattr(context, "lie_detector_active", False)
    monkeypatch.setattr(pb, "get_runtime_root", lambda: tmp_path)

    seen_shapes = []

    class _FakeSetup:
        def __init__(self, *_a, **_kw) -> None:
            pass

        def select(self, image, **_kw):
            seen_shapes.append(image.shape)
            return {"bounds": {"left": 20.0, "right": 100.0, "y": 60.0, "tolerance": 2.0}}

    monkeypatch.setitem(
        sys.modules, "tools.patrol_setup",
        SimpleNamespace(route_settings=lambda *_a, **_kw: {"enabled": True}, PatrolSetup=_FakeSetup),
    )

    argv = ["--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main", "--floor-strategy", "same"]
    obs = _FakeObserver()
    pa_ann.annotate(argv, observer=obs)
    assert seen_shapes == [(FRAME_H, FRAME_W, 3)]
    assert obs.of_kind("annotation_saved")[0]["mode"] == "same"
    assert rec["inner"].focus_calls == []
    assert rec["input_inits"] == 0

    # Wrong resume_support PID is rejected.
    obs_bad = _FakeObserver(resume_support={"window": 42, "pid": 999})
    with pytest.raises(RuntimeError, match="窗口已变化"):
        pa_ann.annotate(argv, observer=obs_bad)

    # Wrong client size is rejected.
    windows[42]["rect"] = {"left": 0, "top": 0, "width": 1280, "height": 720}
    with pytest.raises(ValueError, match="Unsupported win32 capture 1280x720"):
        pa_ann.annotate(argv, observer=_FakeObserver())


def test_patrol_assist_windows_read_only_and_same_pid_sibling_blur(monkeypatch):
    # Read-only mode never imports/constructs input backend and never steals focus.
    windows = {
        42: {"pid": 100, "title": "MapleStory", "visible": True, "iconic": False},
        43: {"pid": 100, "title": "", "visible": True, "iconic": False},
    }
    rec = _install_fake_windows(monkeypatch, windows, fg_hwnd=42, forbid_input=True)
    monkeypatch.setattr(context, "is_running", False)
    monkeypatch.setattr(context, "lie_detector_active", False)
    monkeypatch.setattr(context, "is_paused", False)
    monkeypatch.setattr(pa, "ProfileWarningStrategy", lambda _c: SimpleNamespace(waiting=False, poll=lambda _f: (False, 0.0)))
    monkeypatch.setattr(pa, "AppearanceWatch", lambda _p: SimpleNamespace(hit=None, poll=lambda _f, _t: False))
    monkeypatch.setattr(pa, "HealthBarReader", lambda: object())
    monkeypatch.setattr(pa.V10Pipeline, "read_vitals", staticmethod(lambda _h, _f: (90.0, 80.0)))
    monkeypatch.setattr(pa, "announce_stop", lambda *_a: None)
    monkeypatch.setattr(pa, "announce_appearance", lambda *_a: None)

    obs_ro = _FakeObserver()
    orig_decision = obs_ro.decision

    def _stop_after_preview(row, frame=None):
        assert frame.shape == (FRAME_H, FRAME_W, 3)
        orig_decision(row, frame)
        obs_ro.set_stop("paused")

    obs_ro.decision = _stop_after_preview
    pa.run_manual(
        ["--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main", "--read-only"],
        observer=obs_ro,
    )
    assert rec["input_inits"] == 0
    assert rec["inner"].focus_calls == []
    assert obs_ro.of_kind("final")[0]["reason"] == "paused"

    # A fresh startup or a changed PID must never authorize a minimized window.
    windows[42]["iconic"] = True
    args = ["--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main", "--read-only"]
    support = pa.make_support("mscw_classic", "assassin", "assassin_main", 42, 100, None, None)
    for old in (None, dict(support, pid=101), dict(support, window=43)):
        with pytest.raises(RuntimeError, match="唯一的可见"):
            pa.run_manual(args, observer=_FakeObserver(resume_support=old))
    # With an exact automatic handoff the manual worker can wait, without
    # reactivating the game or capturing anything while it is minimized.
    handoff = _FakeObserver(resume_support=support)
    before = rec["inner"].grab_calls
    record = handoff.event

    def on_event(kind, **payload):
        record(kind, **payload)
        if kind == "manual":
            assert payload["focused"] is False
            handoff.set_stop("paused")

    handoff.event = on_event
    pa.run_manual(args, observer=handoff)
    assert handoff.of_kind("manual") and handoff.of_kind("final")[0]["reason"] == "paused"
    assert rec["inner"].grab_calls == before and not rec["inner"].focus_calls
    assert rec["input_inits"] == 0
    windows[42]["iconic"] = False

    # Execute mode with jump macros releases keys on same-PID different-HWND focus switch.
    rec_exec = _install_fake_windows(monkeypatch, windows, fg_hwnd=42, forbid_input=False)
    obs_ex = _FakeObserver()
    switched = {"done": False}

    def _after_first_manual(kind, **payload):
        obs_ex.events.append((kind, copy.deepcopy(payload)))
        if kind == "manual" and payload.get("focused") is True and not switched["done"]:
            switched["done"] = True
            # Move foreground to sibling window sharing PID=100!
            rec_exec["user32"].fg_hwnd = 43
        elif kind == "manual" and payload.get("focused") is False and switched["done"]:
            obs_ex.set_stop("paused")

    obs_ex.event = _after_first_manual
    pa.run_manual(
        [
            "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
            "--execute", "--jump-macros", "--disable-buff", "haste", "--disable-buff", "booster",
        ],
        observer=obs_ex,
    )
    assert rec_exec["input_inits"] == 1
    assert rec_exec["inner"].focus_calls == []
    assert ("release_all",) in rec_exec["calls"]
    assert obs_ex.of_kind("final")[0]["reason"] == "paused"


def test_model_preparation_observes_stop_before_and_during_loading():
    started, release = threading.Event(), threading.Event()

    def load():
        started.set()
        release.wait(2)

    with pytest.raises(RuntimeError, match="global_stop"):
        runner._prepare_warning_model(load, lambda: "global_stop", time.monotonic() + 1)
    assert not started.is_set()
    try:
        with pytest.raises(RuntimeError, match="focus"):
            runner._prepare_warning_model(load, lambda: "focus" if started.is_set() else None,
                                          time.monotonic() + 1)
    finally:
        release.set()


def test_model_preparation_does_not_ignore_failures_or_extend_warmup():
    def fail():
        raise TimeoutError("engine failed")

    with pytest.raises(TimeoutError, match="engine failed"):
        runner._prepare_warning_model(fail, lambda: None, time.monotonic() + 1)
    with pytest.raises(RuntimeError, match="预热超时"):
        runner._prepare_warning_model(fail, lambda: None, time.monotonic() - 1)


def test_trial_v15_windows_handoff_and_no_macos_deps(monkeypatch, tmp_path):
    windows = {
        42: {"pid": 100, "title": "MapleStory", "visible": True, "iconic": False},
        43: {"pid": 100, "title": "", "visible": True, "iconic": False},
    }
    rec = _install_fake_windows(monkeypatch, windows, fg_hwnd=42, forbid_input=False)
    slept: list[float] = []
    monkeypatch.setattr(pp, "sleep", lambda s: slept.append(s))
    runner.pump_events(0.01)
    assert slept == [0.01]

    for flag in ("is_running", "lie_detector_active", "is_paused"):
        monkeypatch.setattr(runner.context, flag, False)
    monkeypatch.setattr(runner, "AppearanceWatch", lambda _: SimpleNamespace(hit=None, poll=lambda *_: False))
    monkeypatch.setattr(
        runner, "ProfileWarningStrategy",
        lambda _: Mock(detect=Mock(return_value=(False, 0.0)), timeout=2.0),
    )
    monkeypatch.setattr(runner, "announce_stop", Mock())
    monkeypatch.setattr(runner, "LieDetectorGuard", Mock(return_value=Mock()))
    monkeypatch.setattr(
        runner, "wait_for_plate",
        lambda *_a, **_kw: (0.0, np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8), (300, 610)),
    )
    monkeypatch.setattr(trial_v14.PriorityPlatform, "warmup_frame", lambda *_: None)

    def _switch_to_sibling(loop, _frames):
        actor = loop.executor
        assert actor.macro is not None
        # Switch foreground to another window in the SAME process (PID=100).
        rec["user32"].fg_hwnd = 43
        assert not actor.check() and actor.reason == "focus"

    original_run = runner.SceneLoop.run
    monkeypatch.setattr(runner.SceneLoop, "run", _switch_to_sibling)
    observer = _FakeObserver()
    out = tmp_path / "win_auto"
    monkeypatch.setattr(sys, "argv", [
        "trial_v15", "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
        "--attack-key", "ctrl", "--floor-strategy", "auto", "--execute", "--jump-macros",
        "--unlimited", "--final-only", "--output", str(out),
    ])
    trial_v15.main(observer=observer)
    assert rec["input_inits"] == 1
    assert rec["inner"].focus_calls == []
    final = observer.of_kind("final")[0]
    assert final["reason"] == "focus"
    assert final["support"]["window"] == 42 and final["support"]["pid"] == 100

    # Minimized window on Windows cannot authorize activation during startup.
    windows[42]["iconic"] = True
    with pytest.raises(RuntimeError, match="拒绝激活"):
        cap = pp.create_capturer(copy.deepcopy(RAW_PROFILE), allow_focus=True)
        cap.pin_window(42, 100)
        cap.focus_window(42)
    assert rec["inner"].focus_calls == []

    # Read-only trial_v15 on Windows never instantiates WindowsDirectInput or steals focus.
    windows[42]["iconic"] = False
    rec_ro = _install_fake_windows(monkeypatch, windows, fg_hwnd=42, forbid_input=True)
    def stop_in_decision(loop, frames):
        # Run through the real worker and JSON writer with a synthetic stop
        # before publication. The capture metadata must survive the early exit.
        assert loop.vision_pool is not None
        loop.health = lambda _: 82.
        def stop(_frame, _at):
            loop.pipeline.stop_reason = "stale_result"
            return dict(reason="stale_result", age_ms=360., process_ms=157., warning_ms=47., detect_ms=0.)
        loop.pipeline.step = stop
        original_run(loop, [next(frames)])
    monkeypatch.setattr(runner.SceneLoop, "run", stop_in_decision)
    obs_ro = _FakeObserver()
    monkeypatch.setattr(sys, "argv", [
        "trial_v15", "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
        "--floor-strategy", "auto", "--read-only", "--seconds", "10", "--final-only",
        "--output", str(tmp_path / "win_ro"),
    ])
    trial_v15.main(observer=obs_ro)
    assert rec_ro["input_inits"] == 0
    assert rec_ro["inner"].focus_calls == []
    stats = json.loads((tmp_path / "win_ro/trial.json").read_bytes())["stats"]
    assert stats["stop"] == "stale_result" and stats["frames"] == 0
    assert stats["startup_timing"]["warmup_ms"] >= stats["startup_timing"]["ocr_load_ms"] >= 0
    for stage in ("first_frame_ms", "output_ms", "session_setup_ms", "worker_start_ms"):
        assert stats["startup_timing"][stage] >= 0
    assert stats["stop_timing"]["age_ms"] == 360
    assert stats["stop_timing"]["timing"]["capture_ms"] >= 0
    assert stats["timing"]["stages"]["wait_ms"]["n"] == 1
    assert obs_ro.of_kind("final")[0]["support"]["window"] == 42


def test_windows_modules_have_no_top_level_macos_or_qt_imports():
    for rel in (
        "tools/patrol_platform.py",
        "tools/patrol_annotation.py",
        "tools/patrol_assist.py",
        "tools/trial_v111.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module)
        for forbidden in ("Quartz", "Foundation", "AppKit", "pynput", "PyQt", "PySide", "qtpy", "subprocess"):
            assert not any(m == forbidden or m.startswith(forbidden + ".") for m in top_imports), (rel, forbidden)
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "BackgroundWindowInput" not in src
