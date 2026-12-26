from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np


def _non_negative_float(options: Mapping[str, Any], key: str, default: float) -> float:
    value = float(options.get(key, default))
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{key} must be a finite non-negative number")
    return value


class PetFeed:
    def __init__(self, options: Mapping[str, Any] | None, template: np.ndarray | None) -> None:
        opts = dict(options or {})
        self.interval_sec = _non_negative_float(opts, "interval_sec", 0.5)
        self.score = float(opts.get("score", 0.85))
        if not math.isfinite(self.score) or not (-1.0 <= self.score <= 1.0):
            raise ValueError("score must be a finite number in [-1.0, 1.0]")
        self.confirmations = int(opts.get("confirmations", 2))
        if self.confirmations < 1:
            raise ValueError("confirmations must be >= 1")
        self.absent_sec = _non_negative_float(opts, "absent_sec", 1.0)
        self.cooldown_sec = _non_negative_float(opts, "cooldown_sec", 1.0)

        if template is None or template.ndim != 2 or not template.std():
            raise ValueError("Missing or invalid hungry pet template")
        self.retry_sec = _non_negative_float(opts, "retry_sec", 0)
        if self.retry_sec and not self.absent_sec <= self.retry_sec < self.cooldown_sec:
            raise ValueError("Invalid pet food retry interval")
        self._pending_until = float("-inf")
        self._retried = False
        self._template = template
        self._last_check_at: float | None = None
        self._hits = 0
        self._latched = False
        self._sent_at: float | None = None
        self._absent_since: float | None = None
        self.last_score = 0.0

    @property
    def latched(self) -> bool:
        return self._latched

    def pending(self, at: float) -> bool:
        """Keep a confirmed need across combat and between sampled frames."""
        return at <= self._pending_until

    def sent(self, at: float) -> None:
        now = float(at)
        if not math.isfinite(now):
            raise ValueError("at must be a finite number")
        self._pending_until = float("-inf")
        self._retried = self._latched
        self._latched = True
        self._sent_at = now
        self._hits = 0
        self._absent_since = None

    def observe(self, gray: np.ndarray | None, at: float) -> bool:
        if self._template is None or gray is None:
            return False

        now = float(at)
        if not math.isfinite(now):
            return False

        if self._last_check_at is not None and (now - self._last_check_at) < self.interval_sec:
            return False

        frame = np.asarray(gray)
        if frame.size == 0:
            return False
        if frame.ndim == 3 and frame.shape[2] == 1:
            frame = frame[:, :, 0]
        if frame.ndim != 2:
            return False
        if (
            frame.shape[0] < self._template.shape[0]
            or frame.shape[1] < self._template.shape[1]
            or frame.dtype != self._template.dtype
        ):
            return False

        self._last_check_at = now
        max_val = max(cv2.minMaxLoc(cv2.matchTemplate(frame, tile, cv2.TM_CCOEFF_NORMED))[1]
                      for tile in (self._template, self._template[:, ::-1]))
        score = float(max_val)
        matched = math.isfinite(score) and score >= self.score
        self.last_score = score if math.isfinite(score) else 0.0

        if self._latched:
            if matched:
                self._absent_since = None
                if (self.retry_sec and not self._retried and self._sent_at is not None
                        and now >= self._sent_at + self.retry_sec):
                    self._hits += 1
                    if self._hits >= self.confirmations:
                        self._pending_until = now + self.absent_sec
                        return True
                return False
            self._hits = 0
            if self._absent_since is None:
                self._absent_since = now
            absent_ready = (now - self._absent_since) >= self.absent_sec
            cooldown_ready = (
                self._sent_at is None or (now - self._sent_at) >= self.cooldown_sec
            )
            if absent_ready and cooldown_ready:
                self._latched = False
                self._sent_at = None
                self._absent_since = None
                self._hits = 0
            return False

        if matched:
            self._hits += 1
            if self._hits >= self.confirmations:
                self._pending_until = now + self.absent_sec
                return True
            return False

        self._hits = 0
        return False
