"""
Thief / Assassin one-key Jump-Throw execution primitive and manual hotkey macro guard.

Provides a unified millisecond-accurate Jump+Attack sequence shared by:
1. Automated CommandBook combat (`JumpThrow` in `resources/command_books/thief.py`)
2. Global manual trigger listener (`JumpThrowMacroGuard` via Win32 `WH_KEYBOARD_LL`)

By overlapping `Attack` immediately after `Jump` takeoff rather than waiting for jump apex
and never releasing orthogonal directional keys (`Left`/`Right`), both standing and moving
jump-throws preserve grounded hitboxes against flat-ground monsters.

Trigger vs Skill Key Separation:
- `combat.jump_throw.hotkey` configures ONLY the manual trigger hotkey (e.g. `a`).
- Actual emitted Attack/Skill key reuses `keybindings.attack` (e.g. `page down`) so manual
  macro and automated hunting stay unified without swallowing the raw physical trigger key.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
import sys
import threading
import time
from typing import Callable, Optional, Set, Tuple

from src.core.config import config
from src.input.base import BaseInput
from src.input.humanizer import Humanizer

logger = logging.getLogger("MSAP.Combat.JumpThrow")

try:
    from src.input.windows import (
        MSAP_INPUT_EXTRA_INFO,
        is_vk_pressed,
        key_name_to_vks,
        precise_sleep,
    )
except Exception:  # pragma: no cover - non-Windows fallback
    MSAP_INPUT_EXTRA_INFO = 0x4D534150

    def is_vk_pressed(vk: int) -> bool:
        return False

    def key_name_to_vks(key_name: str) -> Set[int]:
        return set()

    def precise_sleep(seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


# Windows LL hook constants
WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105
WM_QUIT = 0x0012
LLKHF_INJECTED = 0x00000010

# Physical modifier VKs tracked outside the trigger key (Shift, Ctrl, Alt, Win)
_MODIFIER_VKS: Set[int] = {
    0x10, 0xA0, 0xA1,  # VK_SHIFT, VK_LSHIFT, VK_RSHIFT
    0x11, 0xA2, 0xA3,  # VK_CONTROL, VK_LCONTROL, VK_RCONTROL
    0x12, 0xA4, 0xA5,  # VK_MENU, VK_LMENU, VK_RMENU
    0x5B, 0x5C,        # VK_LWIN, VK_RWIN
}


def get_jump_throw_hotkey() -> str:
    """Return configured Jump-Throw trigger hotkey string (lowercased, empty when unbound)."""
    return str(config.get("combat.jump_throw.hotkey", "") or "").strip().lower()


def get_jump_throw_attack_delay_ms() -> float:
    """Return clamped post-Jump Attack press delay in milliseconds [0, 200]."""
    raw = config.get("combat.jump_throw.attack_delay_ms", 25.0)
    try:
        val = float(25.0 if raw is None else raw)
    except (TypeError, ValueError):
        val = 25.0
    return max(0.0, min(200.0, val))


def get_jump_throw_repeat_interval_ms() -> float:
    """Return clamped continuous hold-repeat cycle cadence in milliseconds [150, 3000]."""
    raw = config.get("combat.jump_throw.repeat_interval_ms", 620.0)
    try:
        val = float(620.0 if raw is None else raw)
    except (TypeError, ValueError):
        val = 620.0
    return max(150.0, min(3000.0, val))


def is_jump_throw_feature_enabled(command_book=None) -> bool:
    """Return whether the active job supports Jump-Throw and has its feature toggle enabled."""
    if command_book is not None:
        try:
            states = command_book.get_feature_states()
            return bool(states.get("jump_throw", False))
        except Exception:
            pass
    active_job = str(config.get("combat.active_job", "beginner") or "beginner").strip().lower()
    raw = config.get(f"combat.jobs.{active_job}.features.jump_throw", None)
    if raw is not None:
        return bool(raw)
    return active_job in ("thief", "assassin", "hermit")


def resolve_jump_throw_keys(attack_override: Optional[str] = None) -> Tuple[str, str]:
    """
    Resolve `(jump_key, attack_key)` for a Jump-Throw combo.

    Jump key resolves from `keybindings.jump`. Output attack/skill key reuses `keybindings.attack`
    directly unless explicitly overridden, keeping `combat.jump_throw.hotkey` strictly as the
    manual trigger key so trigger and skill bindings stay cleanly decoupled.
    """
    jump_key = str(config.get("keybindings.jump", "alt") or "alt").strip().lower()
    if attack_override and str(attack_override).strip():
        attack_key = str(attack_override).strip().lower()
    else:
        attack_key = str(config.get("keybindings.attack", "ctrl") or "ctrl").strip().lower()
    return jump_key, attack_key


def _interruptible_precise_sleep(seconds: float, stop_check: Optional[Callable[[], bool]] = None) -> bool:
    """Sleep with sub-millisecond tail accuracy, aborting promptly when `stop_check` becomes True."""
    if seconds <= 0.0:
        return not (stop_check and stop_check())
    if stop_check is None:
        precise_sleep(seconds)
        return True
    deadline = time.perf_counter() + seconds
    while True:
        if stop_check():
            return False
        rem = deadline - time.perf_counter()
        if rem <= 0.0:
            return True
        precise_sleep(min(rem, 0.008))


def execute_jump_throw_combo(
    input_ctrl: Optional[BaseInput],
    jump_key: Optional[str] = None,
    attack_key: Optional[str] = None,
    attack_delay_ms: Optional[float] = None,
    stop_check: Optional[Callable[[], bool]] = None,
    *, hold_ms: Optional[float] = None,
) -> bool:
    """
    Execute an instant-takeoff Jump-Throw combo without disturbing held movement keys.

    Sequence:
    1. `key_down(jump_key)`
    2. Wait `attack_delay_ms` (default 25 ms) so client enters airborne takeoff cleanly
    3. `key_down(attack_key)` immediately while still near ground height
    4. Brief overlap hold (~45 ms), then cleanly release `attack_key` and `jump_key` in `finally`
    """
    if input_ctrl is None:
        return False
    if hasattr(input_ctrl, "is_input_blocked") and input_ctrl.is_input_blocked():
        return False
    if stop_check and stop_check():
        return False

    def_jump, def_attack = resolve_jump_throw_keys(attack_override=attack_key)
    eff_jump = str(jump_key).strip().lower() if jump_key and str(jump_key).strip() else def_jump
    eff_attack = def_attack

    delay_ms = get_jump_throw_attack_delay_ms() if attack_delay_ms is None else max(0.0, min(200.0, float(attack_delay_ms)))
    delay_sec = delay_ms / 1000.0
    jump_tap_ms = max(25.0, min(80.0, float(config.get("physics.jump_tap_ms", 52.0))))
    overlap_hold_sec = (Humanizer.get_precise_duration(jump_tap_ms / 1000.0)
                        if hold_ms is None else hold_ms / 1000.0)

    if eff_attack == eff_jump:
        input_ctrl.press(eff_jump, down_time=overlap_hold_sec)
        return True

    jump_down = False
    attack_down = False
    try:
        input_ctrl.key_down(eff_jump)
        jump_down = True

        if not _interruptible_precise_sleep(delay_sec, stop_check):
            return False
        if hasattr(input_ctrl, "is_input_blocked") and input_ctrl.is_input_blocked():
            return False

        input_ctrl.key_down(eff_attack)
        attack_down = True

        _interruptible_precise_sleep(overlap_hold_sec, stop_check)
        return True
    finally:
        if attack_down:
            try:
                input_ctrl.key_up(eff_attack)
            except Exception:
                pass
        if jump_down:
            try:
                input_ctrl.key_up(eff_jump)
            except Exception:
                pass


class JumpThrowMacroGuard:
    """
    Global Windows `WH_KEYBOARD_LL` hotkey listener implementing Scheme-A hold-to-repeat
    manual Jump-Throw while isolating MSAP-synthetic keystrokes and extra modifier combos.

    By default (`suppress_raw=False`), physical trigger keystrokes pass through undisturbed
    while MSAP injects the unified `keybindings.jump` + `keybindings.attack` sequence cleanly.
    Hook logic is separated into `handle_hook_event(...)` for deterministic testing.
    """

    def __init__(
        self,
        input_provider: Callable[[], Optional[BaseInput]],
        is_active_fn: Optional[Callable[[], bool]] = None,
        vk_resolver: Optional[Callable[[str], Set[int]]] = None,
        physical_vk_down_fn: Optional[Callable[[int], Optional[bool]]] = None,
        combo_runner: Optional[Callable[..., bool]] = None,
        install_os_hook: bool = True,
        suppress_raw: bool = False,
    ) -> None:
        self._input_provider = input_provider
        self._is_active_fn = is_active_fn or (lambda: True)
        self._vk_resolver = vk_resolver or key_name_to_vks
        # Returning None tells the guard to trust event-tracked modifier state (used in tests)
        self._physical_vk_down_fn = physical_vk_down_fn or (
            lambda vk: bool(is_vk_pressed(vk)) if sys.platform == "win32" else None
        )
        self._combo_runner = combo_runner or execute_jump_throw_combo
        self._install_os_hook = install_os_hook
        self._suppress_raw = bool(suppress_raw)

        self._lock = threading.RLock()
        self._running = False
        self._hotkey_name: str = ""
        self._trigger_vks: Set[int] = set()

        self._physical_mods_down: Set[int] = set()
        self._trigger_physical_down: bool = False
        self._suppressed_trigger_down: bool = False
        self._tap_pending: bool = False
        self._release_seq: int = 0
        self._last_combo_end_ts: float = 0.0

        self._wake_event = threading.Event()
        self._stop_repeat_event = threading.Event()
        self._worker_stop_event = threading.Event()

        self._worker_thread: Optional[threading.Thread] = None
        self._pump_thread: Optional[threading.Thread] = None
        self._pump_thread_id: int = 0
        self._pump_ready_event = threading.Event()
        self._hook_handle: Optional[int] = None
        self._hook_proc_ref = None

    @property
    def hotkey_name(self) -> str:
        with self._lock:
            return self._hotkey_name

    @property
    def trigger_vks(self) -> Set[int]:
        with self._lock:
            return set(self._trigger_vks)

    def sync_config(self, enabled: bool, hotkey: Optional[str] = None) -> None:
        """Synchronize active state & trigger key binding dynamically without restarting the engine."""
        norm_hotkey = (hotkey if hotkey is not None else get_jump_throw_hotkey()).strip().lower()
        new_vks = self._vk_resolver(norm_hotkey) if (enabled and norm_hotkey) else set()
        should_hook = bool(self._running and enabled and norm_hotkey and new_vks)

        with self._lock:
            changed_binding = (norm_hotkey != self._hotkey_name) or (new_vks != self._trigger_vks)
            self._hotkey_name = norm_hotkey if (enabled and norm_hotkey) else ""
            self._trigger_vks = set(new_vks)
            if not should_hook or changed_binding:
                self._reset_press_state_locked()

        if should_hook:
            self._ensure_started_threads()
        else:
            self._teardown_threads()

    def start(self, enabled: Optional[bool] = None, hotkey: Optional[str] = None) -> None:
        """Enable the guard (attaching OS hook immediately if feature & hotkey are active)."""
        with self._lock:
            self._running = True
        eff_enabled = is_jump_throw_feature_enabled() if enabled is None else bool(enabled)
        self.sync_config(enabled=eff_enabled, hotkey=hotkey)

    def stop(self) -> None:
        """Completely uninstall the OS hook and stop worker threads."""
        with self._lock:
            self._running = False
            self._reset_press_state_locked()
            self._physical_mods_down.clear()
        self._teardown_threads()

    def reset_input_state(self) -> None:
        """Clear transient physical hold/modifier tracking (e.g. on pause or focus loss)."""
        with self._lock:
            self._reset_press_state_locked()
            self._physical_mods_down.clear()

    def _reset_press_state_locked(self) -> None:
        self._trigger_physical_down = False
        self._suppressed_trigger_down = False
        self._tap_pending = False
        self._release_seq += 1
        self._stop_repeat_event.set()

    def _prune_stale_modifiers_locked(self) -> None:
        if not self._physical_mods_down:
            return
        for vk in list(self._physical_mods_down):
            probe = self._physical_vk_down_fn(vk)
            if probe is False:
                self._physical_mods_down.discard(vk)

    def handle_hook_event(
        self,
        is_down: bool,
        vk_code: int,
        is_injected: bool = False,
        extra_info: int = 0,
    ) -> bool:
        """
        Process a keyboard transition inside `WH_KEYBOARD_LL`.

        Returns:
            True if the OS event must be suppressed (`return 1`); False to forward via `CallNextHookEx`.
        """
        if is_injected or int(extra_info) == MSAP_INPUT_EXTRA_INFO:
            return False

        vk = int(vk_code)
        with self._lock:
            if vk in _MODIFIER_VKS:
                if is_down:
                    self._physical_mods_down.add(vk)
                else:
                    self._physical_mods_down.discard(vk)

            if not self._running or not self._trigger_vks or vk not in self._trigger_vks:
                return False

            if not is_down:
                was_suppressed = self._suppressed_trigger_down
                self._trigger_physical_down = False
                self._suppressed_trigger_down = False
                self._release_seq += 1
                self._stop_repeat_event.set()
                return was_suppressed

            # Key is physically pressed down (initial press or OS hardware auto-repeat)
            if self._trigger_physical_down:
                # Already held physically -> suppress OS auto-repeat while macro cadence owns repeats
                return self._suppressed_trigger_down

            self._prune_stale_modifiers_locked()
            extra_mods = self._physical_mods_down - self._trigger_vks
            if extra_mods:
                return False

            try:
                active = bool(self._is_active_fn())
            except Exception:
                active = False
            if not active:
                return False

            self._trigger_physical_down = True
            self._suppressed_trigger_down = bool(self._suppress_raw)
            self._tap_pending = True
            self._stop_repeat_event.clear()
            self._wake_event.set()
            return bool(self._suppressed_trigger_down)

    def _should_abort_combo(self) -> bool:
        if self._worker_stop_event.is_set() or not self._running:
            return True
        try:
            return not bool(self._is_active_fn())
        except Exception:
            return True

    def _is_hold_continuing(self) -> bool:
        with self._lock:
            if not self._running or not self._trigger_physical_down or not self._trigger_vks:
                return False
            probes = [self._physical_vk_down_fn(vk) for vk in self._trigger_vks]
            if probes and all(p is False for p in probes):
                self._reset_press_state_locked()
                return False
            self._prune_stale_modifiers_locked()
            if self._physical_mods_down - self._trigger_vks:
                return False
        try:
            return bool(self._is_active_fn())
        except Exception:
            return False

    def _run_one_cycle(self) -> None:
        input_ctrl = self._input_provider()
        if input_ctrl is None:
            return
        self._combo_runner(
            input_ctrl,
            stop_check=self._should_abort_combo,
        )
        self._last_combo_end_ts = time.perf_counter()

    def _worker_loop(self) -> None:
        while not self._worker_stop_event.is_set():
            triggered = self._wake_event.wait(timeout=0.25)
            if self._worker_stop_event.is_set():
                break
            if not triggered:
                continue
            self._wake_event.clear()

            with self._lock:
                first_fire = self._tap_pending or self._trigger_physical_down
                self._tap_pending = False
                cycle_seq = self._release_seq
            if not first_fire:
                continue

            # Tiny debounce floor so frantic physical double-taps cannot stack overlapping jumps
            since_last = time.perf_counter() - self._last_combo_end_ts
            if since_last < 0.045:
                if self._stop_repeat_event.wait(timeout=0.045 - since_last):
                    continue

            if not self._should_abort_combo():
                self._run_one_cycle()

            # Scheme A: hold-to-repeat continuously until physical release or focus/state drop
            while not self._worker_stop_event.is_set():
                with self._lock:
                    if self._release_seq != cycle_seq or not self._trigger_physical_down:
                        break
                interval_sec = get_jump_throw_repeat_interval_ms() / 1000.0
                interrupted = self._stop_repeat_event.wait(timeout=interval_sec)
                if interrupted or self._worker_stop_event.is_set():
                    break
                if not self._is_hold_continuing():
                    break
                self._run_one_cycle()

    def _ensure_started_threads(self) -> None:
        with self._lock:
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_stop_event.clear()
                self._wake_event.clear()
                self._worker_thread = threading.Thread(
                    target=self._worker_loop,
                    name="MSAP-JumpThrow-Worker",
                    daemon=True,
                )
                self._worker_thread.start()

            if self._install_os_hook and sys.platform == "win32":
                if self._pump_thread is None or not self._pump_thread.is_alive():
                    self._pump_ready_event.clear()
                    self._pump_thread = threading.Thread(
                        target=self._win32_hook_pump,
                        name="MSAP-JumpThrow-LLHook",
                        daemon=True,
                    )
                    self._pump_thread.start()
                    self._pump_ready_event.wait(timeout=1.5)

    def _teardown_threads(self) -> None:
        self._stop_repeat_event.set()
        self._worker_stop_event.set()
        self._wake_event.set()

        tid = self._pump_thread_id
        if sys.platform == "win32" and tid:
            try:
                user32_msg = ctypes.WinDLL("user32", use_last_error=True)
                user32_msg.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
                user32_msg.PostThreadMessageW.restype = wintypes.BOOL
                user32_msg.PostThreadMessageW(tid, WM_QUIT, 0, 0)
            except Exception:
                pass

        pump_thread = self._pump_thread
        if pump_thread is not None and pump_thread.is_alive() and pump_thread is not threading.current_thread():
            pump_thread.join(timeout=1.5)
        self._pump_thread = None

        worker_thread = self._worker_thread
        if worker_thread is not None and worker_thread.is_alive() and worker_thread is not threading.current_thread():
            worker_thread.join(timeout=1.5)
        self._worker_thread = None

    def _win32_hook_pump(self) -> None:  # pragma: no cover - live Win32 OS hook message loop
        ULONG_PTR = ctypes.c_ulong if ctypes.sizeof(ctypes.c_void_p) == 4 else ctypes.c_ulonglong
        LRESULT = ctypes.c_ssize_t
        HHOOK = ctypes.c_void_p
        HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

        class KBDLLHOOKSTRUCT(ctypes.Structure):
            _fields_ = [
                ("vkCode", wintypes.DWORD),
                ("scanCode", wintypes.DWORD),
                ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR),
            ]

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        kernel32.GetCurrentThreadId.argtypes = []
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE

        user32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]
        user32.PeekMessageW.restype = wintypes.BOOL
        user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        user32.GetMessageW.restype = ctypes.c_int
        user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.TranslateMessage.restype = wintypes.BOOL
        user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.DispatchMessageW.restype = LRESULT
        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
        user32.SetWindowsHookExW.restype = HHOOK
        user32.CallNextHookEx.argtypes = [HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        user32.CallNextHookEx.restype = LRESULT
        user32.UnhookWindowsHookEx.argtypes = [HHOOK]
        user32.UnhookWindowsHookEx.restype = wintypes.BOOL

        self._pump_thread_id = int(kernel32.GetCurrentThreadId())
        msg = wintypes.MSG()
        # Materialize this thread's Win32 message queue before signaling ready so PostThreadMessageW never races
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)

        def _low_level_cb(nCode: int, wParam: int, lParam: int) -> int:
            if nCode >= 0 and lParam:
                kb = ctypes.cast(lParam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                msg_id = int(wParam)
                is_down = msg_id in (WM_KEYDOWN, WM_SYSKEYDOWN)
                is_up = msg_id in (WM_KEYUP, WM_SYSKEYUP)
                if is_down or is_up:
                    is_injected = bool(kb.flags & LLKHF_INJECTED)
                    try:
                        suppress = self.handle_hook_event(
                            is_down=is_down,
                            vk_code=int(kb.vkCode),
                            is_injected=is_injected,
                            extra_info=int(kb.dwExtraInfo),
                        )
                    except Exception:
                        suppress = False
                    if suppress:
                        return 1
            return user32.CallNextHookEx(self._hook_handle, nCode, wParam, lParam)

        self._hook_proc_ref = HOOKPROC(_low_level_cb)
        ctypes.set_last_error(0)
        hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._hook_proc_ref, None, 0)
        if not hook:
            # Fallback to proper 64-bit HMODULE if system policy insists on explicit module handle
            hmod = kernel32.GetModuleHandleW(None)
            ctypes.set_last_error(0)
            hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._hook_proc_ref, hmod, 0)

        self._hook_handle = hook
        self._pump_ready_event.set()

        if not hook:
            err = ctypes.get_last_error()
            logger.warning(f"Failed to install WH_KEYBOARD_LL hook for Jump-Throw macro (Win32 error {err})")
            self._hook_proc_ref = None
            self._pump_thread_id = 0
            return

        _, eff_attack = resolve_jump_throw_keys()
        logger.info(
            f"Jump-Throw WH_KEYBOARD_LL listener active "
            f"(trigger='{self._hotkey_name}', skill='{eff_attack}', suppress_raw={self._suppress_raw})"
        )
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            try:
                user32.UnhookWindowsHookEx(hook)
            except Exception:
                pass
            self._hook_handle = None
            self._hook_proc_ref = None
            self._pump_thread_id = 0
            logger.info("Jump-Throw WH_KEYBOARD_LL listener removed")
