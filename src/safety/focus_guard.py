"""
MSAP FocusGuard & Global Safety Watchdog.
Monitors foreground window focus and global hotkeys (F9 Pause/Resume, F10 Terminate)
using Win32 GetAsyncKeyState and GetForegroundWindow without window focus dependency.
"""

from __future__ import annotations
import ctypes
from enum import Enum
import logging
import sys
import threading
import time
from typing import Callable, Optional, Tuple

logger = logging.getLogger("MSAP.Safety.FocusGuard")

# Win32 Virtual Key Codes
VK_F9 = 0x78
VK_F10 = 0x79


class GuardState(Enum):
    RUNNING = "RUNNING"
    PAUSED_USER = "PAUSED_USER"
    PAUSED_FOCUS_LOST = "PAUSED_FOCUS_LOST"
    PAUSED_WAITING_RESUME = "PAUSED_WAITING_RESUME"
    TERMINATED = "TERMINATED"


class FocusGuard:
    """
    Global safety watchdog providing:
    - Global F9 hotkey to toggle Pause / Resume (with auto game activation & grace period)
    - Global F10 hotkey for immediate Emergency Stop
    - Process-aware focus checking (PID matching for child/IME windows)
    - Automatic focus loss protection with debounce (250ms) and instant key release
    - Safe resume policy: regaining focus prompts user to press F9
    - Windows system sound feedback (winsound.Beep)
    """

    def __init__(
        self,
        target_hwnd: int,
        release_keys_callback: Optional[Callable[[], None]] = None,
        sound_feedback: bool = True,
        check_interval_ms: int = 30,
        startup_grace_seconds: float = 2.5,
    ) -> None:
        self.target_hwnd = target_hwnd
        self.release_keys_cb = release_keys_callback
        self.sound_feedback = sound_feedback
        self.check_interval = check_interval_ms / 1000.0

        # Resolve target PID for process-aware focus validation
        self.target_pid = 0
        if self.target_hwnd and sys.platform == "win32":
            pid_val = ctypes.c_ulong()
            ctypes.windll.user32.GetWindowThreadProcessId(self.target_hwnd, ctypes.byref(pid_val))
            self.target_pid = pid_val.value

        self.state: GuardState = GuardState.RUNNING
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Timing controls
        self._grace_until = time.time() + startup_grace_seconds
        self._out_of_focus_start = 0.0

        # Key state tracking to avoid rapid repeat triggers
        self._last_f9_down = False
        self._last_f10_down = False

    def start(self) -> None:
        """Start the background guard thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="FocusGuardThread", daemon=True)
        self._thread.start()
        logger.info(
            f"FocusGuard started. Target HWND={self.target_hwnd}, PID={self.target_pid} "
            f"(F9: Pause/Resume, F10: Emergency Stop)"
        )

    def stop(self) -> None:
        """Stop the background guard thread."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        logger.info("FocusGuard stopped.")

    def is_running(self) -> bool:
        return self.state == GuardState.RUNNING

    def is_paused(self) -> bool:
        return self.state in (
            GuardState.PAUSED_USER,
            GuardState.PAUSED_FOCUS_LOST,
            GuardState.PAUSED_WAITING_RESUME,
        )

    def is_terminated(self) -> bool:
        return self.state == GuardState.TERMINATED

    def activate_target_window(self) -> bool:
        """Bring target game window to the foreground and focus it."""
        if sys.platform != "win32" or not self.target_hwnd:
            return False
        hwnd = self.target_hwnd
        user32 = ctypes.windll.user32
        try:
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, 9)
            cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
            target_tid = user32.GetWindowThreadProcessId(hwnd, None)
            if cur_tid != target_tid:
                user32.AttachThreadInput(cur_tid, target_tid, True)
                user32.SetForegroundWindow(hwnd)
                user32.SetFocus(hwnd)
                user32.AttachThreadInput(cur_tid, target_tid, False)
            else:
                user32.SetForegroundWindow(hwnd)
                user32.SetFocus(hwnd)
            return True
        except Exception as e:
            logger.debug(f"activate_target_window error: {e}")
            return False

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

    def _is_key_pressed(self, vk: int) -> bool:
        if sys.platform != "win32":
            return False
        state = ctypes.windll.user32.GetAsyncKeyState(vk)
        return bool(state & 0x8000)

    def _is_target_focused(self) -> bool:
        """Process-aware focus check: True if foreground window belongs to game HWND or game PID."""
        if sys.platform != "win32" or not self.target_hwnd:
            return True
        user32 = ctypes.windll.user32
        fg_hwnd = user32.GetForegroundWindow()
        if not fg_hwnd:
            return False
        if fg_hwnd == self.target_hwnd:
            return True
        if self.target_pid > 0:
            fg_pid = ctypes.c_ulong()
            user32.GetWindowThreadProcessId(fg_hwnd, ctypes.byref(fg_pid))
            if fg_pid.value == self.target_pid:
                return True
        return False

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            time.sleep(self.check_interval)

            # 1. Check Global F10 (Emergency Stop)
            f10_down = self._is_key_pressed(VK_F10)
            if f10_down and not self._last_f10_down:
                logger.warning("[SAFETY] F10 Emergency Stop hotkey pressed! Terminating...")
                self._trigger_release_keys()
                self.state = GuardState.TERMINATED
                self._play_sound("terminate")
                break
            self._last_f10_down = f10_down

            # 2. Check Global F9 (Pause / Resume Toggle)
            f9_down = self._is_key_pressed(VK_F9)
            if f9_down and not self._last_f9_down:
                if self.state == GuardState.RUNNING:
                    logger.info("[SAFETY] F9 Pause pressed. Pausing execution and releasing keys.")
                    self._trigger_release_keys()
                    self.state = GuardState.PAUSED_USER
                    self._play_sound("pause")
                elif self.is_paused():
                    logger.info("[SAFETY] F9 Resume pressed. Activating game window and resuming execution.")
                    self.activate_target_window()
                    self._grace_until = time.time() + 1.2  # 1.2s grace period for focus switch
                    self._out_of_focus_start = 0.0
                    self.state = GuardState.RUNNING
                    self._play_sound("resume")
            self._last_f9_down = f9_down

            if self.state == GuardState.TERMINATED:
                break

            # 3. Check Foreground Window Focus (with Grace Period & Debounce)
            if self.target_hwnd > 0:
                is_focused = self._is_target_focused()

                if self.state == GuardState.RUNNING:
                    # During grace period, do not trigger pause
                    if time.time() < self._grace_until:
                        self._out_of_focus_start = 0.0
                        continue

                    if not is_focused:
                        now = time.time()
                        if self._out_of_focus_start == 0.0:
                            self._out_of_focus_start = now
                        elif now - self._out_of_focus_start >= 0.25:  # 250ms debounce
                            fg_hwnd = ctypes.windll.user32.GetForegroundWindow()
                            logger.warning(
                                f"[SAFETY] Game window lost focus (FG HWND: {fg_hwnd} != Target: {self.target_hwnd}). "
                                "Pausing bot and releasing keys."
                            )
                            self._trigger_release_keys()
                            self.state = GuardState.PAUSED_FOCUS_LOST
                            self._play_sound("pause")
                    else:
                        self._out_of_focus_start = 0.0

                elif self.state == GuardState.PAUSED_FOCUS_LOST:
                    if is_focused:
                        # Regained focus: keep paused, prompt user to press F9
                        logger.info(
                            "[SAFETY] Game window regained focus. Bot is held in PAUSE. Press F9 to resume."
                        )
                        self.state = GuardState.PAUSED_WAITING_RESUME

    def get_status_text(self) -> str:
        if self.state == GuardState.RUNNING:
            return "运行中"
        elif self.state == GuardState.PAUSED_USER:
            return "[PAUSED] 用户主动暂停 (按 F9 恢复)"
        elif self.state == GuardState.PAUSED_FOCUS_LOST:
            return "[PAUSED] 游戏窗口已失焦 (切回游戏后按 F9 恢复)"
        elif self.state == GuardState.PAUSED_WAITING_RESUME:
            return "[PAUSED] 游戏已重新聚焦 (按 F9 确认恢复)"
        elif self.state == GuardState.TERMINATED:
            return "[TERMINATED] 紧急终止 (F10)"
        return "未知状态"

    def get_banner_info(self) -> Tuple[bool, str, Tuple[int, int, int]]:
        """Returns (show_banner, message, bgr_color) for HUD rendering."""
        if self.state == GuardState.PAUSED_USER:
            return (True, "[PAUSED] 用户主动暂停 - 按 F9 恢复", (0, 140, 255))  # Orange
        elif self.state == GuardState.PAUSED_FOCUS_LOST:
            return (True, "[PAUSED] 游戏窗口已失焦 - 请切回游戏后按 F9 恢复", (0, 0, 255))  # Red
        elif self.state == GuardState.PAUSED_WAITING_RESUME:
            return (True, "[PAUSED] 游戏已重新聚焦 - 请按 F9 确认恢复", (0, 215, 255))  # Amber
        elif self.state == GuardState.TERMINATED:
            return (True, "[TERMINATED] 已触发 F10 紧急终止", (0, 0, 180))  # Dark Red
        return (False, "", (0, 255, 0))
