"""Desktop-only entry gate. A click can focus one verified target, never refocus a running session."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import logging
import sys
from time import monotonic, sleep

from src.core.context import context
from src.core.keys import _conflict_key, profile_capture_keys
from src.decision.runtime_bindings import profile_hotkeys
from src.gui.qt_compat import QApplication, Qt, QtCore, QTimer, Signal
from src.safety.focus_guard import FocusGuard
from src.vision.player_identity import identify_player
from tools import patrol_platform

logger = logging.getLogger("MSAP.Entry")


@dataclass(frozen=True)
class Target:
    window: int
    pid: int

    @classmethod
    def find(cls, cap):
        window = cap.find_window()
        pid = patrol_platform.window_pid(window) if window else None
        if not pid:
            raise RuntimeError("未找到唯一可见的游戏窗口，请检查客户端配置和窗口状态。")
        return cls(window, pid)

    def in_front(self):
        if patrol_platform.is_windows():
            return patrol_platform.is_win32_window_active_front(self.window, self.pid)
        from src.capture.macos_window import is_window_focused
        return is_window_focused(self.window, self.pid)


def capture_keys(profile):
    """Only expose desktop-only physical keys supported by this client and OS."""
    configured = profile_capture_keys(profile, sys.platform)
    reserved = set(profile_hotkeys(profile, include_capture=False).values())

    def group(*path):
        node = profile
        for field in path:
            node = node.get(field)
            if not isinstance(node, Mapping):
                return {}
        return node

    # The coordinate recorder belongs to the legacy editor. Otherwise an
    # existing game binding takes precedence over the new preview default.
    game_keys = [key for name, key in group("keybindings").items() if name != "record_point"]
    for keys in (
        group("classic_controls", "keybindings"), group("classic_supply"),
        group("keybindings", "timed_buffs", "keys"),
        group("loadout", "character", "keybindings"), group("loadout", "character", "buff_keys"),
    ):
        game_keys.extend(keys.values())
    for settings in (
        group("keybindings", "exit_hide"), group("vision", "pet_food"),
        group("loadout", "character", "exit_hide"), group("loadout", "character", "pet_food"),
    ):
        game_keys.append(settings.get("key"))
    desktop = group("patrol_desktop")
    if desktop.get("hp_stop_action") == "town":
        game_keys.append(desktop.get("town_key"))
    reserved.update(_conflict_key(key) for key in game_keys if isinstance(key, str))
    return {key: vk for key in configured if key not in reserved and (vk := _capture_vk(key))}


def _capture_vk(key):
    # Virtual keys for polling only. These are independent of injection scan codes.
    if sys.platform == "win32":
        return {"f7": 0x76, "pause": 0x13, "f13": 0x7C, "f14": 0x7D, "f15": 0x7E}.get(key, 0)
    if sys.platform == "darwin":
        try:
            from pynput.keyboard import Key
            code = Key.__members__.get(key)
            return int(code.value.vk or 0) if code else 0
        except (ImportError, OSError):
            return 0
    return 0


class DesktopKeys:
    """Physical key edges only. A held key never repeats or acknowledges a stop."""

    def __init__(self, hotkeys, guard=None):
        self.guard = guard or FocusGuard(0)
        self.keys = tuple(self.guard._resolve_hotkey_vk(f"desktop_hotkeys.{action}", hotkeys[action], 0)
                          for action in ("stop", "toggle"))
        if not all(self.keys) or len(set(self.keys)) != len(self.keys):
            raise ValueError("Invalid desktop hotkeys")
        self.previous = (False, True)
        self.set_capture(0)

    def set_capture(self, vk):
        self.capture_vk = vk if vk not in self.keys else 0
        self.capture_held = True  # wait for a release after launch or rebinding

    def poll(self):
        stop, toggle = (self.guard._is_key_pressed(key) for key in self.keys)
        old_stop, old_toggle = self.previous
        self.previous = stop, toggle
        capture = bool(self.capture_vk and self.guard._is_key_pressed(self.capture_vk))
        edge = capture and not self.capture_held
        self.capture_held = capture
        if stop:
            return "stop" if not old_stop else None
        if toggle and not old_toggle and not old_stop:
            return "toggle"
        if edge and not (old_stop or toggle or old_toggle):
            return "capture"
        return None


class DesktopEntry(QtCore.QObject):
    """Read an isolated frame off the UI thread, and coordinate one activation on the UI thread."""

    scanned = Signal(int, object, object, str)
    focused = Signal()
    failed = Signal(str)
    shortcut = Signal(str)

    def __init__(self, parent, profile, characters):
        super().__init__(parent)
        self.profile, self.characters = profile, tuple(characters)
        self.generation = 0
        self.target: Target | None = None
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._focus)
        self.poller = QTimer(self)
        self.poller.setTimerType(Qt.TimerType.PreciseTimer)
        self.poller.timeout.connect(self._poll)
        self.keys = None
        self.key_error = ""
        # The CN console can preview on macOS. Its native patrol stays Windows-only.
        self.preview_only = not characters and not patrol_platform.is_windows()
        if not characters and not ((patrol_platform.is_windows() or sys.platform == "darwin")
                                   and profile.get("classic_patrol", {}).get("enabled")
                                   and profile.get("desktop_hotkeys")):
            # Only the emergency stop may interrupt a pending CN focus request.
            stop = (profile.get("classic_controls") or {}).get("hotkeys", {}).get("stop")
            if stop and patrol_platform.is_windows():
                self.guard = FocusGuard(0)
                self.stop_vk = self.guard._resolve_hotkey_vk("classic_controls.hotkeys.stop", stop, 0)
                if not self.stop_vk:
                    self.key_error = "全局停机键不可用"
                else:
                    self.poller.start(20)
            return
        try:
            if sys.platform == "darwin":
                import Quartz
                if not Quartz.CGPreflightListenEventAccess():
                    self.key_error = "请在系统设置中授权输入监控，以便在游戏内使用模式切换与全局停机快捷键。"
            self.keys = DesktopKeys(profile["desktop_hotkeys"])
            self.poller.start(20)
        except (ImportError, KeyError, ValueError, OSError) as exc:
            self.key_error = f"全局快捷键不可用 · {exc}"

    def _poll(self):
        if not self.keys:
            owner = self.parent()
            if (self.timer.isActive() or owner._scan_mode or owner.transport.busy
                    or owner._deferred_args) and self.guard._is_key_pressed(self.stop_vk):
                self.shortcut.emit("stop")
            return
        action = self.keys.poll()
        if action == "toggle" and self.preview_only:
            return
        if action == "stop" and getattr(self.parent(), "_cn", False):
            owner = self.parent()
            if not (self.timer.isActive() or owner._scan_mode or owner.transport.busy
                    or owner._deferred_args or owner._monitor):
                return
        if action:
            self.shortcut.emit(action)

    def accepts_toggle(self):
        if QApplication.applicationState() == Qt.ApplicationState.ApplicationActive:
            return True
        try:
            target = Target.find(patrol_platform.create_capturer(self.profile))
            return target.in_front()
        except (OSError, ValueError, RuntimeError):
            return False

    def cancel(self):
        self.generation += 1
        self.timer.stop()
        self.target = None

    def scan(self, frame=None):
        self.cancel()
        epoch = self.generation

        def read():
            target = identity = None
            error = ""
            try:
                if frame is None:
                    cap = patrol_platform.create_capturer(self.profile, allow_focus=False)
                    target = Target.find(cap)
                    patrol_platform.pin_window(cap, target.window, target.pid)
                    for attempt in range(3):
                        # Space retries on this thread so a moving pointer can
                        # clear the name before the next capture. A confirmed
                        # first frame does not incur any additional delay.
                        if attempt:
                            sleep(.12)
                        if epoch != self.generation:
                            return
                        image = cap.grab_frame()
                        if image is None or cap.hwnd != target.window or Target.find(cap) != target:
                            raise RuntimeError("未能读取目标窗口，请检查屏幕录制权限及窗口状态。")
                        w, h = self.profile["vision"]["detection"]["mob_appearance"]["frame_size"]
                        native = self.profile["vision"].get("player_identity", {}).get("native_window_size")
                        if image.shape[:2] != (h, w) and list(image.shape[1::-1]) != native:
                            raise RuntimeError(f"窗口尺寸为 {image.shape[1]}×{image.shape[0]}，需要 {w}×{h}。")
                        identity = identify_player(image, self.profile, self.characters)
                        if identity and (identity.matched or (identity.hud is not None and identity.name and identity.job)):
                            break
                else:
                    identity = identify_player(frame, self.profile, self.characters)
            except Exception as exc:
                error = str(exc)
            if epoch == self.generation:
                try:
                    self.scanned.emit(epoch, target, identity, error)
                except RuntimeError:
                    pass  # Window closed after the last cancellation check.

        QtCore.QThreadPool.globalInstance().start(read)

    def arm(self, target):
        self.cancel()
        self.target = target
        self.requested_at = None
        self.timer.start(1000)

    def _focus(self):
        """Foreground transfer happens here, never from a background worker."""
        if self.target is None:
            return
        try:
            if context.is_running or context.is_paused or context.lie_detector_active:
                raise RuntimeError("当前有其他控制任务或人工接管要求，已取消切窗。")
            target = self.target
            cap = patrol_platform.create_capturer(self.profile, allow_focus=True)
            if Target.find(cap) != target:
                raise RuntimeError("游戏窗口或进程已变化，请重新启动。")
            if target.in_front():
                self.cancel()
                self.focused.emit()
                return
            if self.requested_at is None:
                if QApplication.applicationState() != Qt.ApplicationState.ApplicationActive:
                    raise RuntimeError("焦点已切换到其他应用，已取消自动启动。")
                patrol_platform.pin_window(cap, target.window, target.pid)
                self.requested_at = monotonic()
                cap.focus_window(target.window)
                logger.info("Requested initial focus after 1s for window=%s pid=%s", target.window, target.pid)
            if monotonic() - self.requested_at >= 2:
                raise RuntimeError("目标窗口未取得焦点，未开始巡航。")
            # AppKit activation may complete asynchronously. Only observe the result.
            self.timer.start(40)
        except Exception as exc:
            self.cancel()
            self.failed.emit(str(exc))
