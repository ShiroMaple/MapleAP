"""
Real-time safety alerting, stranger handling, and channel hopping.
"""

from __future__ import annotations
import logging
import subprocess
import sys
import time
from typing import Optional

from src.core.config import config
from src.core.context import context
from src.core.event_bus import event_bus, LieDetectorDetectedEvent, StrangerDetectedEvent, RuneStateEvent
from src.input.base import BaseInput

logger = logging.getLogger("MSAP.Safety.Notifier")


def _spawn_detached(cmd: list[str]) -> None:
    subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )


def _play_stop_sound(sound: str) -> None:
    path = f"/System/Library/Sounds/{sound}.aiff"
    script = 'for n in 1 2 3; do /usr/bin/afplay "$1" || break; done'
    try:
        _spawn_detached(["/bin/sh", "-c", script, "msap-sound", path])
    except (OSError, subprocess.SubprocessError):
        print("\a", end="", flush=True)


def announce_appearance(hit: dict) -> None:
    """Report a visual match after stopping. Do not publish a stranger or verification event."""
    logger.warning("Marked appearance matched, manual review required: %s", hit)
    if not config.get("safety.player_alert.alert_sound", True):
        return
    try:
        if sys.platform == "darwin":
            _play_stop_sound("Ping")
        elif sys.platform == "win32":
            import winsound
            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        else:
            print("\a", end="", flush=True)
    except (OSError, RuntimeError, subprocess.SubprocessError):
        logger.warning("Appearance alarm audio unavailable", exc_info=True)
        print("\a", end="", flush=True)


class Notifier:
    """Monitors hazardous events (strangers, lie detectors, runes) and applies anti-detection policies."""

    def __init__(self, input_controller: Optional[BaseInput] = None) -> None:
        self.input_ctrl = input_controller
        self.stranger_first_seen = 0.0
        self.last_alert_time = 0.0

        # Subscribe to events
        event_bus.subscribe(StrangerDetectedEvent, self._on_stranger_detected)
        event_bus.subscribe(RuneStateEvent, self._on_rune_event)
        event_bus.subscribe(LieDetectorDetectedEvent, self._on_lie_detector_event)

    def _on_stranger_detected(self, event: StrangerDetectedEvent) -> None:
        now = time.time()
        if event.stranger_count > 0:
            if self.stranger_first_seen == 0.0:
                self.stranger_first_seen = now
                logger.warning(f"Stranger detected! Count: {event.stranger_count}")

            # Enable Stage Fright (mimic human distraction/hesitation)
            if config.get("safety.player_alert.stage_fright", True):
                context.stage_fright = True

            # Sound Alert (throttle to once per 10s)
            if config.get("safety.player_alert.alert_sound", True) and (now - self.last_alert_time >= 10.0):
                self._play_alert_sound()
                self.last_alert_time = now

            # Check Channel Change
            timeout = config.get("safety.player_alert.stranger_stay_timeout", 30)
            if config.get("safety.player_alert.auto_change_channel", False):
                if now - self.stranger_first_seen >= timeout:
                    logger.warning("Stranger stayed too long! Triggering channel change.")
                    self.change_channel()
        else:
            self.stranger_first_seen = 0.0
            context.stage_fright = False

    def _on_rune_event(self, event: RuneStateEvent) -> None:
        if event.state == "detected":
            logger.info("Rune detected on minimap! Audio alert.")
            if config.get("safety.player_alert.alert_sound", True):
                self._play_alert_sound(freq=1200)

    def _on_lie_detector_event(self, event: LieDetectorDetectedEvent) -> None:
        if event.state == "detected":
            logger.warning(
                f"Lie Detector alert active (source={event.source}, conf={event.confidence:.2f})!"
            )

    def _play_alert_sound(self, freq: int = 800) -> None:
        try:
            if sys.platform == "win32":
                import winsound
                winsound.Beep(freq, 250)
        except Exception:
            pass

    def change_channel(self) -> None:
        """Simulate channel change sequence via configured hotkey or system menu fallback."""
        if not self.input_ctrl:
            return
        logger.info("Executing change_channel sequence...")
        if config.get("safety.player_alert.use_channel_hotkey", True):
            channel_key = str(config.get("keybindings.channel", ","))
            self.input_ctrl.press(channel_key, down_time=0.08)
        else:
            menu_key = str(config.get("keybindings.menu", "escape"))
            self.input_ctrl.press(menu_key, down_time=0.1)
            time.sleep(0.3)
            self.input_ctrl.press("enter", down_time=0.1)
        time.sleep(0.3)
        self.input_ctrl.press("right", down_time=0.08)
        time.sleep(0.2)
        self.input_ctrl.press("enter", down_time=0.1)
        time.sleep(3.0)  # Wait for loading screen
        self.stranger_first_seen = 0.0


_STOP_REASONS = {
    "deadline": "已到设定时长", "finished": "运行结束",
    "manual": "手动停止", "hotkey": "按下急停键",
    "focus": "游戏窗口失去焦点", "health": "血量过低或无法读取",
    "home_return_timeout": "未在时限内返回原平台，请接管",
    "home_return_unverified": "未能确认原平台边缘，已停止返跳",
    "home_return_max_attempts": "返跳次数已用完，未确认回到原平台",
    "home_return_caught_rope": "返跳时挂绳，请接管",
    "home_return_hop_timeout": "返跳后未确认落地，请接管",
    "home_return_unexpected_landing": "返跳时落到其他平台，请接管",
    "home_return_too_far": "已超出可返跳距离，请接管",
    "home_return_approach_blocked": "返跳路线受阻，请接管",
    "hang_timeout": "爬绳后未确认落地，请检查角色位置",
    "rope_lost": "绳梯定位丢失", "capture": "无法采集游戏画面",
    "stalled": "画面更新超时", "interlock": "安全保护触发",
    "appearance_alert": "检测到标记角色，请人工确认",
    "human_required": "测谎提示，请立即接管",
    "decision_error": "决策异常", "worker_error": "后台任务异常",
    "input_stopped": "按键任务中断", "error": "运行异常，请检查终端",
}


def announce_stop(task: str, reason: str) -> None:
    """Best-effort notification after key release. Never activate another window."""
    normal = reason in {"deadline", "finished", "manual"}
    title = f"MapleAP · {task}" + ("已结束" if normal else "已停机")
    detail = _STOP_REASONS.get(reason, "请检查终端记录")
    message = f"{detail}（{reason}）"
    print(f"\n\033[1;31m===== {title} · {message} =====\033[0m", flush=True)
    if sys.platform != "darwin":
        return
    # Pass text as arguments, never interpolate it into AppleScript.
    script = ("on run argv\n"
              "display notification (item 2 of argv) with title (item 1 of argv)\n"
              "end run")
    try:
        _spawn_detached(["/usr/bin/osascript", "-e", script, title, message])
    except (OSError, subprocess.SubprocessError):
        logger.warning("停机通知不可用")
    if reason == "appearance_alert":
        return  # announce_appearance handles the dedicated Ping alert.
    if reason == "human_required" and not config.get("safety.lie_detector.alert_sound", True):
        return
    _play_stop_sound("Glass" if normal else "Sosumi")
