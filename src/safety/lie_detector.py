"""
Pluggable Anti-Bot Lie Detector safeguard with fail-safe release, pause, and alarm escalation.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from concurrent.futures import Future
import logging
from math import isfinite
from pathlib import Path
import sys
from threading import Thread
import time
from typing import Optional, Tuple
import cv2
import numpy as np

from src.core import frame_work
from src.core.image_io import read_image
from src.core.config import config
from src.core.context import context
from src.core.event_bus import BotStatusChangedEvent, LieDetectorDetectedEvent, event_bus
from src.core.paths import resolve_resource_path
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
    """No cross-profile fallback when this mode has no detector."""

    strategy_id = "unconfigured_placeholder"

    def detect(self, frame: np.ndarray) -> Tuple[bool, float]:
        return False, 0.0


class WarningScanDelayed(TimeoutError):
    """The original scan is still running and must not be bypassed."""


class ProfileWarningStrategy(BaseLieDetectorStrategy):
    """Match known warning titles at any position and poll OCR for other text warnings."""

    strategy_id = "profile_text_warning"

    def __init__(self, settings, ocr=None):
        self.prepare_ocr = None
        if ocr is None:
            from src.vision.stat_checker import prepare_ocr_engine, run_ocr_on_frame
            self.prepare_ocr = prepare_ocr_engine
            ocr = run_ocr_on_frame
        self._ocr = ocr
        from src.core.game_profiles import calibration_id
        profile = calibration_id(config.get("active_profile"))
        if not profile or profile in (".", "..") or Path(profile).name != profile:
            raise ValueError("Invalid warning profile")
        if not isinstance(settings["title_templates"], list):
            raise ValueError("Expected a list of profile title templates")
        self._titles = []
        for name in settings["title_templates"]:
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError("Warning asset must belong to the active profile")
            location = resolve_resource_path(str(Path("assets/templates/profiles") / profile / relative))
            title = read_image(location, cv2.IMREAD_GRAYSCALE) if Path(location).is_file() else None
            if title is None or not title.size or title.min() == title.max():
                raise ValueError(f"Missing or invalid warning title: {name}")
            self._titles.append((relative.stem, title))
        self.title_threshold = float(settings["title_min_similarity"])
        self.title_interval = float(settings["title_interval_sec"])
        self.interval = float(settings["scan_interval_sec"])
        if not self._titles or not 0 < self.title_threshold <= 1 or not 0 < self.title_interval <= self.interval:
            raise ValueError("Invalid warning title configuration")
        self._last_title_scan = None
        terms = settings["warning_terms"]
        if not isinstance(terms, list) or not terms or not all(isinstance(t, str) and t.strip() for t in terms):
            raise ValueError("Missing profile warning terms")
        self.terms = tuple(self._normalize(term) for term in terms)
        self.timeout = float(settings["scan_timeout_sec"])
        if not all(self.terms) or not 0 < self.interval < self.timeout or not isfinite(self.timeout):
            raise ValueError("Invalid profile warning scan settings")
        self._pending: Future | None = None
        self._started: float | None = None
        self._ocr_ms = None
        self.waiting = True
        self._discard_clean = False

    @staticmethod
    def _normalize(text):
        return "".join(ch for ch in text.casefold() if ch.isalnum())

    def prepare_pixels(self, frame):
        # Speculation never advances the interval or consumes an OCR result.
        if self._last_title_scan is None or time.monotonic() - self._last_title_scan >= self.title_interval:
            frame_work.prepare_templates(frame_work.grayscale(frame), (t for _, t in self._titles))

    def _match_title(self, frame):
        gray = frame_work.grayscale(frame)
        frame_work.prepare_templates(gray, (t for _, t in self._titles))
        for name, title in self._titles:
            if any(s < t for s, t in zip(gray.shape, title.shape)):
                continue
            score = frame_work.resolve("title_match_max_ms", frame_work.template_peak, gray, title)[1]
            if score >= self.title_threshold:
                return name, score
        return None, 0.0

    def detect(self, frame):
        name, score = self._match_title(frame)
        return (True, score) if name else self._read_text(frame)

    def _read_text(self, frame):
        boxes = self._ocr(frame)
        text = "".join(self._normalize(box.text) for box in boxes)
        matched = any(term in text for term in self.terms)
        return matched, 1.0 if matched else 0.0

    def _read(self, pending, snapshot):
        try:
            started = time.perf_counter()
            result = self._read_text(snapshot)
            self._ocr_ms = frame_work.elapsed(started)
            pending.set_result(result)
        except Exception as exc:
            pending.set_exception(exc)

    def invalidate(self):
        """An earlier positive still counts. Only a new scan may clear the wait."""
        self.waiting = True
        self._last_title_scan = None
        self._discard_clean = self._pending is not None
        if self._pending is None:
            self._started = None

    def poll(self, frame):
        # Never queue frames or publish from the worker. A new run gets its own
        # strategy, so late results from an old game window have no authority.
        now = time.monotonic()
        if self._last_title_scan is None or now - self._last_title_scan >= self.title_interval:
            self._last_title_scan = now
            name, score = self._match_title(frame)
            if name:
                self.strategy_id = f"profile_title/{name}"
                return True, score
        if self._pending is not None:
            frame_work.note("ocr_age_ms", round((now - self._started) * 1000, 3))
            if self._pending.done():
                detected, score = self._pending.result()
                if self._ocr_ms is not None:
                    frame_work.note("ocr_ms", self._ocr_ms)
                self._pending = None
                self.waiting = self._discard_clean
                if self._discard_clean:
                    self._started = None
                    self._discard_clean = False
                if detected:
                    return True, score
            elif now - self._started >= self.timeout:
                raise WarningScanDelayed("Warning OCR stalled")
        if self._pending is None and (self._started is None or now - self._started >= self.interval):
            self._started = now
            self._pending = Future()
            Thread(target=self._read, args=(self._pending, frame.copy()),
                   name="WarningOCR", daemon=True).start()
        frame_work.note("ocr_pending", self._pending is not None)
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
        self.source = ""

    def configure_local(self, settings):
        self.set_strategy(ProfileWarningStrategy(settings) if settings is not None else UnconfiguredLieDetectorStrategy())

    def set_strategy(self, strategy: BaseLieDetectorStrategy) -> None:
        """Swap in a live profile-specific visual Lie Detector strategy."""
        self._strategy = strategy

    def reset(self) -> None:
        """Clear a latched warning only after operator acknowledgement."""
        if context.lie_detector_active:
            context.lie_detector_active = False
            self.source = ""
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
        if context.lie_detector_active:
            return
        now = time.time()
        self.source = source
        context.lie_detector_active = True

        if self.input_ctrl is not None:
            self.input_ctrl.release_all()

        if bool(config.get("safety.lie_detector.pause_on_detect", True)):
            context.is_paused = True

        logger.warning("Manual takeover requested (source=%s, score=%.2f). Input blocked.", source, confidence)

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
        True means block input, including while the first OCR result is pending.
        """
        if context.lie_detector_active:
            return True
        if not bool(config.get("safety.lie_detector.enabled", True)):
            return False

        if frame is None or frame.size == 0:
            return False

        try:
            if isinstance(self._strategy, ProfileWarningStrategy):
                detected, score = self._strategy.poll(frame)
                if not detected and self._strategy.waiting:
                    return True
            else:
                detected, score = self._strategy.detect(frame)
        except Exception:
            logger.exception("Warning scan failed, stopping for manual review")
            self.trigger_alarm("scan_error", 0.0)
            return True
        if detected:
            self.trigger_alarm(source=self._strategy.strategy_id, confidence=score)
        return detected
