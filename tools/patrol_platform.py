"""Lazy platform adapter for V0.15 patrol, manual assist, annotation, and preview."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import logging
import os
import sys
import threading
from time import monotonic, perf_counter, sleep
from typing import Any

from src.core import game_view

logger = logging.getLogger("MSAP.PatrolPlatform")

_WIN32_KEY_ALIASES = {
    "esc": "escape",
    "page_up": "page up",
    "page_down": "page down",
    "ctrl_l": "left_ctrl",
    "ctrl_r": "right_ctrl",
    "alt_l": "left_alt",
    "alt_r": "right_alt",
    "shift_l": "left_shift",
    "shift_r": "right_shift",
    "left ctrl": "left_ctrl",
    "right ctrl": "right_ctrl",
    "left alt": "left_alt",
    "right alt": "right_alt",
    "left shift": "left_shift",
    "right shift": "right_shift",
}


def is_windows() -> bool:
    """Return True when running on Windows (evaluated dynamically for tests)."""
    return sys.platform == "win32"


def _load_user32() -> Any:
    import ctypes
    return ctypes.windll.user32


def _load_win32_window() -> Any:
    from src.capture import win32_window
    return win32_window


def _profile_window_target(profile: Mapping[str, Any]) -> tuple[str, str, str]:
    win_cfg = profile.get("window")
    if not isinstance(win_cfg, Mapping):
        raise ValueError("Profile missing window configuration")
    title = str(win_cfg.get("title") or "").strip()
    process = str(win_cfg.get("process") or "").strip()
    match_mode = str(win_cfg.get("match_mode") or "contains").strip().lower()
    if match_mode not in ("contains", "exact"):
        raise ValueError(f"Unsupported window.match_mode: {match_mode!r}")
    if not title and not process:
        raise ValueError("Profile missing window title/process configuration")
    return title, process, match_mode


def _title_matches(candidate: str, query_casefold: str, match_mode: str) -> bool:
    name = (candidate or "").strip().casefold()
    if not query_casefold:
        return False
    return name == query_casefold if match_mode == "exact" else query_casefold in name


def _win32_window_pid(user32: Any, hwnd: int) -> int:
    import ctypes
    pid = ctypes.c_ulong()
    user32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(pid))
    return int(pid.value or 0)


def _win32_window_usable(user32: Any, hwnd: int, pid: int, *, standby: bool = False) -> bool:
    if type(hwnd) is not int or hwnd <= 0 or type(pid) is not int or pid <= 0:
        return False
    if not user32.IsWindow(hwnd):
        return False
    if not user32.IsWindowVisible(hwnd):
        return False
    if not standby and user32.IsIconic(hwnd):
        return False
    return _win32_window_pid(user32, hwnd) == pid


def find_unique_win32_window(
    profile: Mapping[str, Any],
    *,
    win32_window_mod: Any = None,
    user32: Any = None,
    standby: bool = False,
) -> tuple[int, int] | None:
    """Match a unique window. Only a manual handoff may wait on a minimized target."""
    title, process, match_mode = _profile_window_target(profile)
    ww = _load_win32_window() if win32_window_mod is None else win32_window_mod
    u32 = _load_user32() if user32 is None else user32

    ww.attach_default_desktop()
    current_pid = os.getpid()
    proc_q = process.lower()
    if proc_q.endswith(".exe"):
        proc_q = proc_q[:-4]
    title_q = title.casefold()

    visible = [
        (int(hwnd), int(pid), str(wtitle or ""))
        for hwnd, pid, wtitle in ww.safe_enum_windows()
        if type(hwnd) is int and hwnd > 0
        and type(pid) is int and pid > 0
        and pid != current_pid
        and not ww.is_msap_own_title(str(wtitle or ""))
    ]

    matched = [entry for entry in visible if not title_q or _title_matches(entry[2], title_q, match_mode)]
    if proc_q and matched:
        # Filter by title first. Check *every* candidate before and after the
        # grab, even when pinned. Never trust a previously validated handle.
        lookup = getattr(ww, "matching_window_pids", None)
        if title_q and callable(lookup):
            pids = lookup(proc_q, {pid for _, pid, _ in matched})
        else:
            pids = ww.get_pids_by_name(proc_q)
        matched = [entry for entry in matched if entry[1] in pids]
    if not proc_q and not title_q:
        return None

    if len(matched) != 1:
        return None
    hwnd, pid, _ = matched[0]
    if not _win32_window_usable(u32, hwnd, pid, standby=standby):
        return None
    return hwnd, pid


def is_win32_window_active_front(hwnd: int, pid: int, *, user32: Any = None) -> bool:
    """Require foreground HWND to be the exact target HWND owned by ``pid``."""
    if type(hwnd) is not int or hwnd <= 0 or type(pid) is not int or pid <= 0:
        return False
    u32 = _load_user32() if user32 is None else user32
    if not _win32_window_usable(u32, hwnd, pid):
        return False
    fg_hwnd = int(u32.GetForegroundWindow() or 0)
    if fg_hwnd != hwnd:
        return False
    return _win32_window_pid(u32, fg_hwnd) == pid


class CaptureUnavailable(ValueError):
    """No usable frame this time, distinct from an invalid profile."""


def _validate_capture_size(w: int, h: int, profile: Mapping[str, Any], system: str) -> None:
    sizes = ((profile.get("navigation") or {}).get("single_platform") or {}).get("capture_sizes")
    frame_size = (
        ((profile.get("vision") or {}).get("detection") or {}).get("mob_appearance") or {}
    ).get("frame_size")
    if not isinstance(sizes, Mapping):
        raise ValueError("Profile missing navigation.single_platform.capture_sizes")
    if (
        not isinstance(frame_size, (list, tuple))
        or len(frame_size) != 2
        or not all(type(v) is int and v > 0 for v in frame_size)
    ):
        raise ValueError("Profile missing valid vision.detection.mob_appearance.frame_size")
    allowed = sizes.get(system, [])
    width, height = int(frame_size[0]), int(frame_size[1])
    if [w, h] not in allowed or w != width or h > height:
        raise CaptureUnavailable(f"Unsupported {system} capture {w}x{h}, expected {allowed}")


class WindowsPatrolCapturer:
    """Strict single-window, calibrated-pixel wrapper over ``WindowsCapturer``."""

    def __init__(
        self,
        profile: Mapping[str, Any],
        *,
        fps_limit: int = 30,
        allow_focus: bool = False,
        inner: Any = None,
        win32_window_mod: Any = None,
        user32: Any = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if not isinstance(profile, Mapping):
            raise ValueError("Profile must be a mapping")
        title, process, _ = _profile_window_target(profile)
        self.profile = profile
        self.title = title
        self.process = process
        self.fps_limit = max(1, int(fps_limit))
        self.frame_delay = 1.0 / self.fps_limit
        self.allow_focus = bool(allow_focus)
        self._win32_window = win32_window_mod
        self._user32 = user32
        self._clock = clock
        self._inner = inner
        self.hwnd: int | None = None
        self.window_info: dict[str, int] | None = None
        self.request_started_at: float | None = None
        self._request_tick: float | None = None
        self.capture_timing: dict[str, Any] = {}
        self._pinned: tuple[int, int] | None = None
        self._last_rect_size: tuple[int, int] | None = None
        self._last_inner_hwnd: int | None = None
        self.is_running = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._status: str | None = None

    def _u32(self) -> Any:
        return _load_user32() if self._user32 is None else self._user32

    def _capturer(self) -> Any:
        if self._inner is None:
            from src.capture.windows import WindowsCapturer
            self._inner = WindowsCapturer(
                target_title=self.title,
                target_process=self.process,
                fps_limit=self.fps_limit,
            )
        return self._inner

    def _find_unique(self) -> tuple[int, int] | None:
        return find_unique_win32_window(
            self.profile,
            win32_window_mod=self._win32_window,
            user32=self._u32(),
        )

    def find_window(self) -> int | None:
        found = self._find_unique()
        if found is None:
            return None
        if self._pinned is not None and found != self._pinned:
            return None
        return found[0]

    def pin_window(self, hwnd: int, pid: int) -> None:
        if type(hwnd) is not int or hwnd <= 0 or type(pid) is not int or pid <= 0:
            raise ValueError("Invalid pinned window identity")
        if self._pinned is not None and self._pinned != (hwnd, pid):
            raise RuntimeError("Cannot repin capturer to a different window")
        self._pinned = (hwnd, pid)

    def _clear_capture(self) -> None:
        self.capture_timing = {}
        self.hwnd = None
        self.window_info = None
        self.request_started_at = None
        self._request_tick = None

    def wait_frame_slot(self, stopped: threading.Event) -> bool:
        """Pace the integrated producer before lookup, never delay a captured image.

        Fast desktop grabs can otherwise have identical monotonic timestamps
        on Windows. Preserve the original capture clock and strict gap check.
        """
        if self._request_tick is None:
            return stopped.is_set()
        remaining = self.frame_delay - (perf_counter() - self._request_tick)
        return stopped.wait(remaining) if remaining > 0 else stopped.is_set()

    def focus_window(self, hwnd: int) -> bool:
        if not self.allow_focus:
            raise RuntimeError("Focus activation is disabled in read-only mode")
        if type(hwnd) is not int or hwnd <= 0:
            raise RuntimeError("游戏窗口句柄无效，拒绝激活")
        found = self._find_unique()
        if found is None or found[0] != hwnd:
            self._clear_capture()
            raise RuntimeError("游戏窗口已变化、最小化、关闭或存在多个匹配窗口，拒绝激活")
        if self._pinned is not None and self._pinned != found:
            self._clear_capture()
            raise RuntimeError("游戏窗口句柄或进程已变化，拒绝激活")
        _, pid = found
        u32 = self._u32()
        if not _win32_window_usable(u32, hwnd, pid):
            self._clear_capture()
            raise RuntimeError("游戏窗口不可见或已最小化，拒绝激活")
        inner = self._capturer()
        inner.focus_window(hwnd)
        return is_win32_window_active_front(hwnd, pid, user32=u32)

    def grab_frame(self) -> Any:
        lookup = perf_counter()
        found = self._find_unique()
        if found is None:
            self._clear_capture()
            return None
        if self._pinned is not None and found != self._pinned:
            self._clear_capture()
            return None
        hwnd, pid = found
        u32 = self._u32()
        if not _win32_window_usable(u32, hwnd, pid):
            self._clear_capture()
            return None

        inner = self._capturer()
        rect = inner.get_window_rect(hwnd)
        if not isinstance(rect, Mapping):
            self._clear_capture()
            return None
        try:
            w, h = int(rect["width"]), int(rect["height"])
        except (KeyError, TypeError, ValueError):
            self._clear_capture()
            return None
        if w <= 0 or h <= 0:
            self._clear_capture()
            return None
        try:
            _validate_capture_size(w, h, self.profile, "win32")
        except Exception:
            self._clear_capture()
            raise

        if self._last_inner_hwnd != hwnd or self._last_rect_size != (w, h):
            if hasattr(inner, "_use_print_window"):
                inner._use_print_window = None
            self._last_inner_hwnd = hwnd
            self._last_rect_size = (w, h)
        inner.hwnd = hwnd
        inner.window_info = dict(rect)
        request = perf_counter()
        previous_tick, self._request_tick = self._request_tick, request
        self.request_started_at = self._clock()
        frame = inner.grab_frame()
        grabbed = perf_counter()
        if frame is None:
            self._clear_capture()
            return None
        if inner.hwnd != hwnd or self._find_unique() != (hwnd, pid):
            self._clear_capture()
            return None
        if getattr(frame, "ndim", None) != 3 or frame.shape[2] != 3:
            self._clear_capture()
            raise CaptureUnavailable("Unsupported win32 capture format")
        from src.decision.single_platform import calibrated_frame
        verified = perf_counter()
        try:
            calibrated = calibrated_frame(frame, self.profile, "win32")
        except Exception:
            self._clear_capture()
            raise
        self.hwnd = hwnd
        self.window_info = dict(rect)
        finished = perf_counter()
        # The safety timestamp remains request_started_at. These high-resolution
        # intervals are diagnostics only and travel with this exact image.
        self.capture_timing = dict(
            backend=getattr(inner, "last_backend", None),
            lookup_ms=round(1000 * (request - lookup), 3),
            grab_ms=round(1000 * (grabbed - request), 3),
            verify_ms=round(1000 * (verified - grabbed), 3),
            normalize_ms=round(1000 * (finished - verified), 3),
            capture_ms=round(1000 * (finished - request), 3),
            finished=finished,
        )
        if previous_tick is not None:
            self.capture_timing["request_interval_ms"] = round((request - previous_tick) * 1000, 3)
        game_view.offer(calibrated, self.capture_timing["backend"], self.profile)
        return calibrated

    def _report(self, status: str | None) -> None:
        if status != self._status:
            self._status = status
            if status:
                logger.warning("%s", status)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.is_running = True
        self._thread = threading.Thread(target=self._capture_loop, name="CaptureThreadWinPatrol", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.is_running = False
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.1)
        self._thread = None
        if self._inner is not None and hasattr(self._inner, "stop"):
            self._inner.stop()
        self._clear_capture()
        from src.core.context import context
        context.clear_captured_frame()

    def _capture_loop(self) -> None:
        from src.core.context import context
        while not self._stop_event.is_set():
            started = self._clock()
            try:
                frame = self.grab_frame()
            except ValueError as exc:
                self._clear_capture()
                self._report(str(exc))
                context.clear_captured_frame()
                self._stop_event.wait(0.25)
                continue
            if self._stop_event.is_set():
                break
            if frame is None:
                self._report("No unique visible game window matched the active profile")
                context.clear_captured_frame()
                self._stop_event.wait(0.25)
                continue
            self._report(None)
            context.update_frame(frame, self.window_info, window_handle=self.hwnd)
            self._stop_event.wait(max(0.0, self.frame_delay - (self._clock() - started)))


def require_capture_access(message: str) -> None:
    if is_windows():
        return
    import Quartz
    if not Quartz.CGPreflightScreenCaptureAccess():
        raise RuntimeError(message)


def require_input_access(message: str, *, exc_type: type[Exception] = RuntimeError) -> None:
    if is_windows():
        return
    import Quartz
    if not Quartz.CGPreflightPostEventAccess():
        raise exc_type(message)


def require_key_monitor_access(message: str) -> None:
    if is_windows():
        return
    import Quartz
    if not Quartz.CGPreflightListenEventAccess():
        raise RuntimeError(message)


def create_capturer(profile: Mapping[str, Any], *, allow_focus: bool = False) -> Any:
    """Create the patrol capturer for the active OS without leaking global window config."""
    if is_windows():
        return WindowsPatrolCapturer(profile, allow_focus=allow_focus)
    from src.capture.macos import MacOSCapturer
    return MacOSCapturer()


def create_preview(profile: Mapping[str, Any], fps_limit: int = 5) -> Any:
    """Build a read-only, profile-scoped preview capturer suitable for GUI display."""
    if not isinstance(profile, Mapping):
        raise ValueError("Profile must be a mapping")
    limit = max(1, int(fps_limit))
    if is_windows():
        return WindowsPatrolCapturer(profile, fps_limit=limit, allow_focus=False)
    from src.capture.macos import MacOSCapturer
    title = str((profile.get("window") or {}).get("title") or "")
    return MacOSCapturer(target_title=title, fps_limit=limit)


def pin_window(capturer: Any, hwnd: int, pid: int) -> None:
    if hasattr(capturer, "pin_window"):
        capturer.pin_window(hwnd, pid)


def window_pid(window: int, *, user32: Any = None) -> int | None:
    if type(window) is not int or window <= 0:
        return None
    if is_windows():
        u32 = _load_user32() if user32 is None else user32
        pid = _win32_window_pid(u32, window)
        if not _win32_window_usable(u32, window, pid):
            return None
        return pid
    from src.capture.macos_window import window_by_id
    target = window_by_id(window)
    return int(target.pid) if target is not None else None


def create_input() -> Any:
    """Instantiate the foreground input backend for the active OS (never background input)."""
    if is_windows():
        from src.input.windows import WindowsDirectInput
        return WindowsDirectInput()
    from src.input.macos import MacOSInput
    return MacOSInput()


def pump_events(seconds: float) -> None:
    if is_windows():
        sleep(max(0.0, float(seconds)))
        return
    from Foundation import NSDate, NSRunLoop
    NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(seconds))


def _resolve_win32_vks(key_name: str, key_name_to_vks: Callable[[str], Any]) -> tuple[int, ...]:
    if not isinstance(key_name, str) or not key_name.strip():
        raise RuntimeError(f"无效的按键配置: {key_name!r}")
    norm = key_name.strip().lower()
    norm = _WIN32_KEY_ALIASES.get(norm, norm)
    raw = key_name_to_vks(norm)
    found: list[int] = []
    for vk in raw or ():
        if type(vk) is int and vk > 0 and vk not in found:
            found.append(vk)
    if not found:
        raise RuntimeError(f"无法解析按键 {key_name!r}，请确认配置和英文键盘布局")
    return tuple(found)


def _build_win32_poller(is_vk_pressed: Callable[[int], Any], vks: tuple[int, ...]) -> Callable[[], bool]:
    return lambda: any(bool(is_vk_pressed(vk)) for vk in vks)


def resolve_win32_trigger_vks_by_mode(names: Mapping[str, str]) -> dict[str, tuple[int, ...]]:
    """Resolve configured trigger key names into Windows VK tuples for diagnostics."""
    from src.input.windows import key_name_to_vks

    return {mode: _resolve_win32_vks(name, key_name_to_vks) for mode, name in names.items()}


def resolve_win32_trigger_pollers(
    names: Mapping[str, str],
    stops: set[int],
) -> tuple[dict[str, Callable[[], bool]], set[int]]:
    """Resolve configured trigger key names into Windows VK pollers with no hardcoded VKs."""
    from src.input.windows import is_vk_pressed, key_name_to_vks

    trigger_vks = {mode: _resolve_win32_vks(name, key_name_to_vks) for mode, name in names.items()}
    if set(trigger_vks["normal"]) & set(trigger_vks["high"]):
        raise RuntimeError("Manual jump triggers share a keycode")
    if any(vk in stops for vks in trigger_vks.values() for vk in vks):
        raise RuntimeError("Emergency hotkeys unavailable")
    pollers = {mode: _build_win32_poller(is_vk_pressed, vks) for mode, vks in trigger_vks.items()}
    return pollers, set().union(*trigger_vks.values())


def build_win32_activity_reader(
    key_names: Iterable[str],
    stops: set[int],
    *,
    reserved_vks: set[int] | frozenset[int] = frozenset(),
) -> Callable[[], bool]:
    """Resolve configured activity key names into one Windows VK poller with no hardcoded VKs."""
    from src.input.windows import is_vk_pressed, key_name_to_vks

    all_vks: list[int] = []
    for name in key_names:
        for vk in _resolve_win32_vks(name, key_name_to_vks):
            if vk in stops:
                raise RuntimeError("Emergency hotkeys unavailable")
            if vk in reserved_vks:
                raise RuntimeError(f"Physical activity key conflicts with manual trigger: {name!r}")
            if vk not in all_vks:
                all_vks.append(vk)
    if not all_vks:
        raise ValueError("Missing physical activity keys")
    return _build_win32_poller(is_vk_pressed, tuple(all_vks))
