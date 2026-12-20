"""
MSAP FocusGuard & Global Safety Watchdog.
Monitors foreground window focus and global hotkeys (F9 Pause/Resume, F10 Terminate)
using platform keyboard state and foreground window probes.
"""

from __future__ import annotations
import ctypes
from dataclasses import dataclass
from enum import Enum
import logging
import sys
import threading
import time
from typing import Callable, Optional, Tuple

from src.core.config import config

logger = logging.getLogger("MSAP.Safety.FocusGuard")

# Win32 Virtual Key Codes
VK_F9 = 0x78
VK_F10 = 0x79


def resolve_window_pid(hwnd: int) -> int:
    """Resolve the owning process ID for a native window handle."""
    if not hwnd or int(hwnd) <= 0:
        return 0
    if sys.platform == "darwin":
        from src.capture.macos_window import window_by_id

        window = window_by_id(hwnd)
        return window.pid if window else 0
    if sys.platform != "win32":
        return 0
    try:
        pid_val = ctypes.c_ulong()
        ctypes.windll.user32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(pid_val))
        return int(pid_val.value or 0)
    except Exception:
        return 0


def is_window_focused(target_hwnd: int, target_pid: int = 0) -> bool:
    """Return True if foreground window belongs to `target_hwnd` or its `target_pid`."""
    if not target_hwnd or int(target_hwnd) <= 0:
        return False
    if sys.platform == "darwin":
        from src.capture.macos_window import is_window_focused as macos_window_focused

        return macos_window_focused(target_hwnd, target_pid)
    if sys.platform != "win32":
        return False
    user32 = ctypes.windll.user32
    fg_hwnd = int(user32.GetForegroundWindow() or 0)
    if not fg_hwnd:
        return False
    if fg_hwnd == int(target_hwnd):
        return True
    pid = int(target_pid or 0) or resolve_window_pid(int(target_hwnd))
    if pid > 0:
        fg_pid = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(fg_hwnd, ctypes.byref(fg_pid))
        if int(fg_pid.value or 0) == pid:
            return True
    return False


def is_configured_game_window_focused(target_hwnd: int = 0) -> bool:
    """Return True if the configured target game window is currently focused."""
    hwnd = int(target_hwnd or 0)
    if hwnd <= 0 and sys.platform == "darwin":
        from src.capture.macos_window import find_visible_window

        window = find_visible_window(
            config.get("window.title", ""),
            config.get("window.macos_bundle_id", ""),
            config.get("window.match_mode", "contains"),
        )
        hwnd = window.window_id if window else 0
    elif hwnd <= 0 and sys.platform == "win32":
        from src.capture.win32_window import find_game_window_hwnd

        title_q = str(config.get("window.title", "") or "")
        proc_q = str(config.get("window.process", "") or "")
        hwnd = int(find_game_window_hwnd(title_q, proc_q) or 0)
    return is_window_focused(hwnd) if hwnd > 0 else False


def focus_target_window(hwnd: int) -> bool:
    """Safely restore and bring `hwnd` to foreground focus across threads."""
    if not hwnd or int(hwnd) <= 0:
        return False
    if sys.platform == "darwin":
        from src.capture.macos_window import activate_window

        return activate_window(hwnd)
    if sys.platform != "win32":
        return False
    user32 = ctypes.windll.user32
    try:
        target = int(hwnd)
        if not user32.IsWindow(target):
            return False
        if user32.IsIconic(target):
            user32.ShowWindow(target, 9)  # SW_RESTORE
        cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
        target_tid = user32.GetWindowThreadProcessId(target, None)
        if cur_tid != target_tid:
            user32.AttachThreadInput(cur_tid, target_tid, True)
            user32.SetForegroundWindow(target)
            user32.SetFocus(target)
            user32.AttachThreadInput(cur_tid, target_tid, False)
        else:
            user32.SetForegroundWindow(target)
            user32.SetFocus(target)
        return is_window_focused(target)
    except Exception as e:
        logger.debug(f"focus_target_window error: {e}")
        return False


def get_configured_focus_delay_sec(override_ms: Optional[float] = None) -> float:
    """Read target-window continuous focus settle requirement in seconds (default 1.0s)."""
    if override_ms is not None:
        return max(0.0, float(override_ms)) / 1000.0
    try:
        ms = max(0.0, float(config.get("combat.buff_scheduler.focus_delay_ms", 1000.0)))
        return ms / 1000.0
    except (TypeError, ValueError):
        return 1.0


@dataclass(frozen=True)
class FocusSettleSnapshot:
    """Point-in-time target-window presence and continuous-focus settle status."""

    has_target: bool
    is_focused: bool
    focused_elapsed_sec: float
    required_delay_sec: float
    remaining_sec: float
    ready: bool
    reason: str  # "no_target" | "unfocused" | "settling" | "ready"


class TargetFocusSettleTracker:
    """Tracks continuous foreground focus duration; any focus loss resets progress."""

    def __init__(self) -> None:
        self._focused_since: Optional[float] = None

    def reset(self) -> None:
        self._focused_since = None

    def update(
        self,
        target_hwnd: int,
        is_focused: bool,
        required_delay_sec: float,
        now: Optional[float] = None,
    ) -> FocusSettleSnapshot:
        t = time.monotonic() if now is None else float(now)
        delay = max(0.0, float(required_delay_sec))
        has_target = int(target_hwnd or 0) > 0
        if not has_target or not is_focused:
            self._focused_since = None
            return FocusSettleSnapshot(
                has_target=has_target,
                is_focused=False,
                focused_elapsed_sec=0.0,
                required_delay_sec=delay,
                remaining_sec=delay,
                ready=False,
                reason="no_target" if not has_target else "unfocused",
            )
        if self._focused_since is None:
            self._focused_since = t
        elapsed = max(0.0, t - self._focused_since)
        remaining = max(0.0, delay - elapsed)
        ready = elapsed >= delay
        return FocusSettleSnapshot(
            has_target=True,
            is_focused=True,
            focused_elapsed_sec=elapsed,
            required_delay_sec=delay,
            remaining_sec=remaining,
            ready=ready,
            reason="ready" if ready else "settling",
        )


class TargetFocusGate:
    """
    Shared target-window resolution & continuous-focus settle gate.
    Ensures automated timed buffs never execute onto companion UI or desktop
    until the game window exists and has held continuous focus for `focus_delay_ms`.
    """

    def __init__(
        self,
        hwnd_resolver: Optional[Callable[[], int]] = None,
        focus_probe: Optional[Callable[[int, int], bool]] = None,
        reprobe_interval_sec: float = 1.2,
        delay_ms_override: Optional[float] = None,
    ) -> None:
        self._hwnd_resolver = hwnd_resolver
        self._focus_probe = focus_probe
        self._reprobe_interval_sec = max(0.2, float(reprobe_interval_sec))
        self._delay_ms_override = delay_ms_override
        self._hwnd: int = 0
        self._pid: int = 0
        self._last_probe_time: float = -1e9
        self._tracker = TargetFocusSettleTracker()
        self._last_snapshot = FocusSettleSnapshot(
            has_target=False,
            is_focused=False,
            focused_elapsed_sec=0.0,
            required_delay_sec=get_configured_focus_delay_sec(delay_ms_override),
            remaining_sec=get_configured_focus_delay_sec(delay_ms_override),
            ready=False,
            reason="no_target",
        )

    @property
    def hwnd(self) -> int:
        return self._hwnd

    @property
    def last_snapshot(self) -> FocusSettleSnapshot:
        return self._last_snapshot

    def is_currently_focused(self) -> bool:
        """Synchronously check whether the resolved target window currently owns foreground focus."""
        return self._check_focus()

    def set_hwnd(self, hwnd: int) -> None:
        norm = max(0, int(hwnd or 0))
        if norm != self._hwnd:
            self._hwnd = norm
            self._pid = resolve_window_pid(norm) if norm > 0 else 0
            self._tracker.reset()

    def reset(self, clear_target: bool = True) -> None:
        self._tracker.reset()
        if clear_target:
            self._hwnd = 0
            self._pid = 0
            self._last_probe_time = -1e9
        delay = get_configured_focus_delay_sec(self._delay_ms_override)
        self._last_snapshot = FocusSettleSnapshot(
            has_target=self._hwnd > 0,
            is_focused=False,
            focused_elapsed_sec=0.0,
            required_delay_sec=delay,
            remaining_sec=delay,
            ready=False,
            reason="no_target" if self._hwnd <= 0 else "unfocused",
        )

    def _check_focus(self) -> bool:
        if self._hwnd <= 0:
            return False
        if self._focus_probe is not None:
            return bool(self._focus_probe(self._hwnd, self._pid))
        return is_window_focused(self._hwnd, self._pid)

    def evaluate(
        self,
        now: Optional[float] = None,
        force_probe_hwnd: bool = False,
    ) -> FocusSettleSnapshot:
        t = time.monotonic() if now is None else float(now)
        if self._hwnd_resolver is not None:
            should_probe = force_probe_hwnd or (
                (t - self._last_probe_time) >= self._reprobe_interval_sec
                and (self._hwnd <= 0 or not self._last_snapshot.is_focused)
            )
            if should_probe:
                self._last_probe_time = t
                try:
                    resolved = int(self._hwnd_resolver() or 0)
                except Exception:
                    resolved = 0
                self.set_hwnd(resolved)

        focused = self._check_focus()
        delay_sec = get_configured_focus_delay_sec(self._delay_ms_override)
        snap = self._tracker.update(self._hwnd, focused, delay_sec, now=t)
        self._last_snapshot = snap
        return snap


class GuardState(Enum):
    RUNNING = "RUNNING"
    BLOCKED_FOCUS_LOST = "BLOCKED_FOCUS_LOST"
    PAUSED_USER = "PAUSED_USER"
    PAUSED_FOCUS_LOST = "PAUSED_FOCUS_LOST"
    PAUSED_WAITING_RESUME = "PAUSED_WAITING_RESUME"
    TERMINATED = "TERMINATED"


class FocusGuard:
    """
    Global safety watchdog providing:
    - Global Pause / Resume hotkey (with optional game activation & grace period)
    - Global Emergency Stop hotkey
    - Process-aware focus checking (PID matching for child/IME windows)
    - Automatic focus-loss key blocking with 250ms debounce and instant key release
      (preserves running/paused state and silently resumes when focus returns)
    - Windows system sound feedback (winsound.Beep) for manual Pause / Terminate
    """

    def __init__(
        self,
        target_hwnd: int,
        release_keys_callback: Optional[Callable[[], None]] = None,
        sound_feedback: bool = True,
        check_interval_ms: int = 30,
        startup_grace_seconds: float = 2.5,
        on_focus_block_changed: Optional[Callable[[bool], None]] = None,
        focus_settle_ms: Optional[float] = None,
    ) -> None:
        self.target_hwnd = target_hwnd
        self.release_keys_cb = release_keys_callback
        self.on_focus_block_changed = on_focus_block_changed
        self.sound_feedback = sound_feedback
        self.check_interval = check_interval_ms / 1000.0
        self._focus_settle_ms = focus_settle_ms

        # Resolve target PID for process-aware focus validation
        self.target_pid = resolve_window_pid(self.target_hwnd)

        self.state: GuardState = GuardState.RUNNING
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Timing controls
        self._grace_until = time.time() + startup_grace_seconds
        self._out_of_focus_start = 0.0
        self._settle_tracker = TargetFocusSettleTracker()
        self._last_settle_snapshot: Optional[FocusSettleSnapshot] = None

        # Key state tracking to avoid rapid repeat triggers
        self._last_f9_down = False
        self._last_f10_down = False

    def _get_focus_settle_sec(self) -> float:
        return get_configured_focus_delay_sec(self._focus_settle_ms)

    def get_settle_snapshot(self) -> Optional[FocusSettleSnapshot]:
        return self._last_settle_snapshot

    def _evaluate_startup_or_resume_block(self) -> None:
        """Apply immediate focus + settle gate so unfocused startup never leaks keypresses."""
        self._out_of_focus_start = 0.0
        self._settle_tracker.reset()
        self._last_settle_snapshot = None
        if self.target_hwnd > 0:
            delay_sec = self._get_focus_settle_sec()
            is_focused = self._is_target_focused()
            snap = self._settle_tracker.update(self.target_hwnd, is_focused, delay_sec)
            self._last_settle_snapshot = snap
            if snap.ready:
                self._set_state(GuardState.RUNNING)
            else:
                self._set_state(GuardState.BLOCKED_FOCUS_LOST)

    def start(self) -> None:
        """Start the background guard thread with immediate focus-settle protection."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._evaluate_startup_or_resume_block()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="FocusGuardThread", daemon=True)
        self._thread.start()
        logger.info(
            f"FocusGuard started. Target HWND={self.target_hwnd}, PID={self.target_pid}, "
            f"state={self.state.value} (F9: Pause/Resume, F10: Emergency Stop)"
        )

    def stop(self) -> None:
        """Stop the background guard thread."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        logger.info("FocusGuard stopped.")

    def is_running(self) -> bool:
        return self.state in (GuardState.RUNNING, GuardState.BLOCKED_FOCUS_LOST)

    def is_input_blocked(self) -> bool:
        return self.state in (GuardState.BLOCKED_FOCUS_LOST, GuardState.PAUSED_FOCUS_LOST)

    def is_paused(self) -> bool:
        return self.state in (
            GuardState.PAUSED_USER,
            GuardState.PAUSED_FOCUS_LOST,
            GuardState.PAUSED_WAITING_RESUME,
        )

    def is_terminated(self) -> bool:
        return self.state == GuardState.TERMINATED

    def _notify_focus_block_changed(self, blocked: bool) -> None:
        if self.on_focus_block_changed is not None:
            try:
                self.on_focus_block_changed(bool(blocked))
            except Exception as e:
                logger.error(f"Error in on_focus_block_changed callback: {e}")

    def _set_state(self, new_state: GuardState) -> None:
        was_blocked = self.is_input_blocked()
        self.state = new_state
        now_blocked = self.is_input_blocked()
        if was_blocked != now_blocked:
            self._notify_focus_block_changed(now_blocked)

    def pause(self, play_sound: bool = False) -> None:
        """Transition guard to PAUSED_USER (used by Pause hotkey and GUI Pause button)."""
        if self.state in (GuardState.RUNNING, GuardState.BLOCKED_FOCUS_LOST):
            self._trigger_release_keys()
            self._set_state(GuardState.PAUSED_USER)
            if play_sound:
                self._play_sound("pause")

    def resume(self, activate: bool = True, play_sound: bool = False) -> None:
        """Transition guard from paused state back to active running (enforcing live settle if running)."""
        if self.is_paused():
            if activate:
                self.activate_target_window()
            delay_sec = self._get_focus_settle_sec()
            self._grace_until = time.time() + delay_sec
            self._out_of_focus_start = 0.0
            self._settle_tracker.reset()
            self._last_settle_snapshot = None
            if self._thread is not None and self._thread.is_alive() and self.target_hwnd > 0:
                is_focused = self._is_target_focused()
                snap = self._settle_tracker.update(self.target_hwnd, is_focused, delay_sec)
                self._last_settle_snapshot = snap
                self._set_state(GuardState.RUNNING if snap.ready else GuardState.BLOCKED_FOCUS_LOST)
            else:
                self._set_state(GuardState.RUNNING)
            if play_sound:
                self._play_sound("resume")

    def activate_target_window(self) -> bool:
        """Bring target game window to the foreground and focus it."""
        return focus_target_window(self.target_hwnd)

    def _play_sound(self, sound_type: str) -> None:
        if not self.sound_feedback or sys.platform != "win32":
            return

        def _beep():
            try:
                import winsound
                if sound_type == "pause":
                    winsound.Beep(800, 150)
                elif sound_type == "resume":
                    winsound.Beep(1500, 200)
                elif sound_type == "terminate":
                    winsound.Beep(500, 400)
            except Exception:
                pass

        threading.Thread(target=_beep, daemon=True).start()

    def _trigger_release_keys(self) -> None:
        """Call release keys callback safely."""
        if self.release_keys_cb:
            try:
                self.release_keys_cb()
            except Exception as e:
                logger.error(f"Error releasing keys: {e}")

    @staticmethod
    def _hotkey_label(config_path: str, default_key: str) -> str:
        raw = str(config.get(config_path, default_key) or "").strip().lower()
        if not raw:
            return default_key.upper()
        if raw.startswith("f") and raw[1:].isdigit():
            return raw.upper()
        return raw.upper() if len(raw) == 1 else raw.capitalize()

    @staticmethod
    def _resolve_hotkey_vk(config_path: str, default_key: str, fallback_vk: int) -> int:
        raw = str(config.get(config_path, default_key) or "").strip().lower()
        if not raw:
            return 0
        if sys.platform == "darwin":
            # Read the configured physical key only. Do not install a keyboard listener.
            from pynput.keyboard import Key
            key = Key.__members__.get(raw)
            return int(key.value.vk or 0) if key else 0
        if sys.platform == "win32":
            try:
                from src.input.windows import key_name_to_vk
                vk = int(key_name_to_vk(raw) or 0)
                if vk > 0:
                    return vk
            except Exception:
                pass
        return fallback_vk if raw == default_key.lower() else 0

    def _is_key_pressed(self, vk: int) -> bool:
        if sys.platform == "darwin" and vk > 0:
            import Quartz
            return bool(Quartz.CGEventSourceKeyState(Quartz.kCGEventSourceStateCombinedSessionState, vk))
        if sys.platform != "win32" or vk <= 0:
            return False
        state = ctypes.windll.user32.GetAsyncKeyState(vk)
        return bool(state & 0x8000)

    def _is_target_focused(self) -> bool:
        """Process-aware focus check: True if foreground window belongs to game HWND or game PID."""
        if not self.target_hwnd:
            return True
        return is_window_focused(self.target_hwnd, self.target_pid)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            time.sleep(self.check_interval)

            pause_vk = self._resolve_hotkey_vk("safety.focus_guard.pause_hotkey", "f9", VK_F9)
            term_vk = self._resolve_hotkey_vk("safety.focus_guard.terminate_hotkey", "f10", VK_F10)
            pause_lbl = self._hotkey_label("safety.focus_guard.pause_hotkey", "f9")
            term_lbl = self._hotkey_label("safety.focus_guard.terminate_hotkey", "f10")

            # 1. Check Global Emergency Stop Hotkey
            f10_down = self._is_key_pressed(term_vk)
            if f10_down and not self._last_f10_down:
                logger.warning(f"[SAFETY] {term_lbl} Emergency Stop hotkey pressed! Terminating...")
                self._set_state(GuardState.TERMINATED)
                self._trigger_release_keys()
                self._play_sound("terminate")
                break
            self._last_f10_down = f10_down

            # 2. Check Global Pause / Resume Toggle Hotkey
            f9_down = self._is_key_pressed(pause_vk)
            if f9_down and not self._last_f9_down:
                if self.is_running():
                    logger.info(f"[SAFETY] {pause_lbl} Pause pressed. Pausing execution and releasing keys.")
                    self.pause(play_sound=True)
                elif self.is_paused():
                    logger.info(
                        f"[SAFETY] {pause_lbl} Resume pressed. Activating game window and resuming execution."
                    )
                    self.resume(activate=True, play_sound=True)
            self._last_f9_down = f9_down

            if self.state == GuardState.TERMINATED:
                break

            # 3. Check Foreground Window Focus (250ms loss debounce + continuous focus settle unblock)
            if self.target_hwnd > 0:
                is_focused = self._is_target_focused()
                delay_sec = self._get_focus_settle_sec()

                if self.state == GuardState.RUNNING:
                    if not is_focused:
                        self._settle_tracker.reset()
                        now = time.time()
                        if self._out_of_focus_start == 0.0:
                            self._out_of_focus_start = now
                        elif now - self._out_of_focus_start >= 0.25:  # 250ms debounce
                            fg_hwnd = ctypes.windll.user32.GetForegroundWindow() if sys.platform == "win32" else 0
                            logger.warning(
                                f"[SAFETY] Game window lost focus (FG HWND: {fg_hwnd} != Target: {self.target_hwnd}). "
                                "Blocking outgoing keys (run state preserved)."
                            )
                            self._last_settle_snapshot = self._settle_tracker.update(
                                self.target_hwnd, False, delay_sec
                            )
                            self._trigger_release_keys()
                            self._set_state(GuardState.BLOCKED_FOCUS_LOST)
                    else:
                        self._out_of_focus_start = 0.0

                elif self.state == GuardState.BLOCKED_FOCUS_LOST:
                    snap = self._settle_tracker.update(self.target_hwnd, is_focused, delay_sec)
                    self._last_settle_snapshot = snap
                    if snap.ready:
                        # Regained focus continuously for configured settle duration -> unblock silently
                        self._out_of_focus_start = 0.0
                        logger.info(
                            f"[SAFETY] Game window held focus for {snap.required_delay_sec:.2f}s. "
                            "Unblocking outgoing keys and resuming silently."
                        )
                        self._set_state(GuardState.RUNNING)

                elif self.state == GuardState.PAUSED_FOCUS_LOST:
                    if is_focused:
                        # Regained focus: keep paused, prompt user to press pause/resume hotkey
                        logger.info(
                            f"[SAFETY] Game window regained focus. Bot is held in PAUSE. Press {pause_lbl} to resume."
                        )
                        self._set_state(GuardState.PAUSED_WAITING_RESUME)

    def get_status_text(self) -> str:
        pause_lbl = self._hotkey_label("safety.focus_guard.pause_hotkey", "f9")
        term_lbl = self._hotkey_label("safety.focus_guard.terminate_hotkey", "f10")
        if self.state == GuardState.RUNNING:
            return "运行中"
        elif self.state == GuardState.BLOCKED_FOCUS_LOST:
            snap = self._last_settle_snapshot
            if snap is not None and snap.reason == "settling":
                return f"运行中 (目标窗口已聚焦 · {snap.remaining_sec:.1f}s 后解除按键阻塞)"
            delay = self._get_focus_settle_sec()
            return f"运行中 (窗口失焦 · 已阻塞按键，切回满 {delay:.1f}s 自动继续)"
        elif self.state == GuardState.PAUSED_USER:
            return f"[PAUSED] 用户主动暂停 (按 {pause_lbl} 恢复)"
        elif self.state == GuardState.PAUSED_FOCUS_LOST:
            return f"[PAUSED] 游戏窗口已失焦 (切回游戏后按 {pause_lbl} 恢复)"
        elif self.state == GuardState.PAUSED_WAITING_RESUME:
            return f"[PAUSED] 游戏已重新聚焦 (按 {pause_lbl} 确认恢复)"
        elif self.state == GuardState.TERMINATED:
            return f"[TERMINATED] 紧急终止 ({term_lbl})"
        return "未知状态"

    def get_banner_info(self) -> Tuple[bool, str, Tuple[int, int, int]]:
        """Returns (show_banner, message, bgr_color) for HUD rendering."""
        pause_lbl = self._hotkey_label("safety.focus_guard.pause_hotkey", "f9")
        term_lbl = self._hotkey_label("safety.focus_guard.terminate_hotkey", "f10")
        if self.state == GuardState.BLOCKED_FOCUS_LOST:
            snap = self._last_settle_snapshot
            if snap is not None and snap.reason == "settling":
                return (
                    True,
                    f"[SETTLING] 目标窗口已聚焦，{snap.remaining_sec:.1f}s 后生效（切离重置）",
                    (0, 215, 255),
                )
            return (True, "[BLOCKED] 游戏窗口失焦 - 按键已阻塞（运行中，切回稳定后自动继续）", (0, 215, 255))
        elif self.state == GuardState.PAUSED_USER:
            return (True, f"[PAUSED] 用户主动暂停 - 按 {pause_lbl} 恢复", (0, 140, 255))  # Orange
        elif self.state == GuardState.PAUSED_FOCUS_LOST:
            return (True, f"[PAUSED] 游戏窗口已失焦 - 请切回游戏后按 {pause_lbl} 恢复", (0, 0, 255))  # Red
        elif self.state == GuardState.PAUSED_WAITING_RESUME:
            return (True, f"[PAUSED] 游戏已重新聚焦 - 请按 {pause_lbl} 确认恢复", (0, 215, 255))  # Amber
        elif self.state == GuardState.TERMINATED:
            return (True, f"[TERMINATED] 已触发 {term_lbl} 紧急终止", (0, 0, 180))  # Dark Red
        return (False, "", (0, 255, 0))
