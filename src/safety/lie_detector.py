"""
Pluggable Anti-Bot Lie Detector safeguard with fail-safe release, pause, and alarm escalation.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
import logging
import sys
import time
from typing import Optional, Tuple
import numpy as np

from src.core.config import config
from src.core.context import context
from src.core.event_bus import BotStatusChangedEvent, LieDetectorDetectedEvent, event_bus
from src.input.base import BaseInput

logger = logging.getLogger("MSAP.Safety.LieDetector")


class BaseLieDetectorStrategy(ABC):
    """Strategy interface for version-specific Lie Detector UI visual detectors."""

    strategy_id: str = "base"

    @abstractmethod
    def detect(self, frame: np.ndarray) -> Tuple[bool, float]:
        """Inspect `frame` and return `(is_detected, confidence)` without mutating bot state."""
        pass


class UnconfiguredLieDetectorStrategy(BaseLieDetectorStrategy):
    """
    Defensive placeholder strategy obeying AGENTS.md Version Decoupling Principle:
    returns False until real MSCW Lie Detector UI captures are collected and verified.
    """

    strategy_id = "unconfigured_placeholder"

    def detect(self, frame: np.ndarray) -> Tuple[bool, float]:
        return False, 0.0


class LieDetectorGuard:
    """
    Coordinates Lie Detector detection and immediate fail-safe escalation:
    releases all inputs, pauses automation, publishes alerts, and sounds audible warning beeps.
    """

    def __init__(
        self,
        input_controller: Optional[BaseInput] = None,
        strategy: Optional[BaseLieDetectorStrategy] = None,
    ) -> None:
        self.input_ctrl = input_controller
        self._strategy: BaseLieDetectorStrategy = strategy or UnconfiguredLieDetectorStrategy()
        self._last_alarm_time: float = 0.0

    def set_strategy(self, strategy: BaseLieDetectorStrategy) -> None:
        """Swap in a live profile-specific visual Lie Detector strategy."""
        self._strategy = strategy

    def reset(self) -> None:
        """Clear active Lie Detector flag when automation resets or stops."""
        if context.lie_detector_active:
            context.lie_detector_active = False
            event_bus.publish(LieDetectorDetectedEvent(state="cleared", source=self._strategy.strategy_id, confidence=0.0))

    @staticmethod
    def _play_alarm_beeps() -> None:
        if sys.platform != "win32":
            return
        try:
            import winsound
            for freq in (1100, 1450):
                winsound.Beep(freq, 220)
        except Exception:
            pass

    def trigger_alarm(self, source: str = "manual", confidence: float = 1.0) -> None:
        """Immediately halt all inputs, pause engine if configured, and emit Lie Detector alerts."""
        now = time.time()
        context.lie_detector_active = True

        if self.input_ctrl is not None:
            self.input_ctrl.release_all()

        if bool(config.get("safety.lie_detector.pause_on_detect", True)):
            context.is_paused = True

        logger.warning(
            f"[LieDetector] Alert triggered (source={source}, conf={confidence:.2f}). "
            f"All keys released & bot paused awaiting manual intervention."
        )

        event_bus.publish(
            LieDetectorDetectedEvent(
                state="detected",
                source=source,
                confidence=float(confidence),
            )
        )
        event_bus.publish(
            BotStatusChangedEvent(
                is_running=context.is_running,
                is_capturing=context.is_capturing,
                routine_name=context.routine.name if context.routine else "",
                current_step=getattr(context.routine, "index", 0) if context.routine else 0,
                status_text="Paused (Lie Detector Alert)",
            )
        )

        if bool(config.get("safety.lie_detector.alert_sound", True)) and (now - self._last_alarm_time >= 2.0):
            self._last_alarm_time = now
            self._play_alarm_beeps()

    def check_and_handle(self, frame: Optional[np.ndarray]) -> bool:
        """
        Evaluate current frame via the active strategy when Lie Detector guard is enabled.
        Returns True if a Lie Detector popup triggered a safety pause/alert.
        """
        if not bool(config.get("safety.lie_detector.enabled", True)):
            if context.lie_detector_active:
                self.reset()
            return False

        if frame is None or frame.size == 0:
            return False

        detected, score = self._strategy.detect(frame)
        if not detected:
            if context.lie_detector_active and not context.is_paused:
                self.reset()
            return False

        self.trigger_alarm(source=self._strategy.strategy_id, confidence=score)
        return True
