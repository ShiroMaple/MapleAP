"""
Real-time safety alerting, stranger handling, and channel hopping.
"""

from __future__ import annotations
import logging
import sys
import time
from typing import Optional

from src.core.config import config
from src.core.context import context
from src.core.event_bus import event_bus, LieDetectorDetectedEvent, StrangerDetectedEvent, RuneStateEvent
from src.input.base import BaseInput

logger = logging.getLogger("MSAP.Safety.Notifier")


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
