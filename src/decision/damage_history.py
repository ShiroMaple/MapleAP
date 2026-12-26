"""Per-species rolling HP-drop history for adaptive hit thresholds."""

from __future__ import annotations

from collections import deque
import math
from statistics import median
from typing import Any, Optional

_REQUIRED_KEYS = ("window", "min_samples", "cap", "fraction")


def _parse_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int")
    return value


def _parse_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _parse_drop(drop: Any) -> Optional[float]:
    if isinstance(drop, bool) or not isinstance(drop, (int, float)):
        return None
    try:
        value = float(drop)
    except OverflowError:
        return None
    if not math.isfinite(value) or value <= 0.0 or value > 1.0:
        return None
    return value


class DamageHistory:
    """Tracks bounded rolling normalized HP drops per species."""

    def __init__(self, config: Optional[dict[str, Any]], floor: float) -> None:
        """Initialize history tracking or disable it when config is None.

        Raises ValueError if floor or any config field is invalid.
        """
        self._floor = _parse_finite_float(floor, "floor")
        if not 0.0 <= self._floor <= 1.0:
            raise ValueError("floor must be in [0, 1]")

        self._samples: dict[Any, deque[float]] = {}
        if config is None:
            self._enabled = False
            self._window = 0
            self._min_samples = 0
            self._cap = self._floor
            self._fraction = 0.0
            return

        if not isinstance(config, dict):
            raise ValueError("config must be a dict or None")

        missing = [key for key in _REQUIRED_KEYS if key not in config]
        if missing:
            raise ValueError(f"config missing required keys: {', '.join(missing)}")

        window = _parse_positive_int(config["window"], "window")
        min_samples = _parse_positive_int(config["min_samples"], "min_samples")
        if min_samples > window:
            raise ValueError("min_samples must be <= window")

        cap = _parse_finite_float(config["cap"], "cap")
        if not 0.0 < cap <= 1.0:
            raise ValueError("cap must be in (0, 1]")
        if cap < self._floor:
            raise ValueError("cap must be >= floor")

        fraction = _parse_finite_float(config["fraction"], "fraction")
        if not 0.0 < fraction <= 1.0:
            raise ValueError("fraction must be in (0, 1]")

        self._enabled = True
        self._window = window
        self._min_samples = min_samples
        self._cap = cap
        self._fraction = fraction

    def observe(self, species: Any, drop: Any) -> None:
        """Append one measured normalized same-monster HP drop for a shot.

        The caller handles attribution; invalid, non-positive, or out-of-range
        drops and empty/unhashable species keys are ignored.
        """
        if not self._enabled:
            return
        if species is None or (isinstance(species, str) and not species):
            return
        value = _parse_drop(drop)
        if value is None:
            return

        try:
            history = self._samples.get(species)
        except TypeError:
            return
        if history is None:
            history = deque(maxlen=self._window)
            self._samples[species] = history
        history.append(value)

    def threshold(self, species: Any) -> float:
        """Return floor until min_samples are recorded, else clamped median * fraction."""
        if not self._enabled:
            return self._floor
        if species is None or (isinstance(species, str) and not species):
            return self._floor

        try:
            history = self._samples.get(species)
        except TypeError:
            return self._floor
        if history is None or len(history) < self._min_samples:
            return self._floor

        scaled = float(median(history)) * self._fraction
        return min(max(scaled, self._floor), self._cap)
