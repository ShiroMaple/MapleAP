"""
Gaussian randomized timing and jitter engine for realistic anti-detection input simulation.
"""

from __future__ import annotations
import random
import time
from typing import Tuple
from src.core.config import config


class Humanizer:
    """Provides randomized human-like timing distributions and micro-jitters."""

    def __init__(self) -> None:
        pass

    @staticmethod
    def get_down_time(base_down_time: float | None = None) -> float:
        """Calculate a randomized key press duration using Gaussian distribution."""
        if not config.get("input.humanizer.enabled", True):
            return base_down_time or 0.05

        mean = base_down_time or config.get("input.humanizer.down_time_mean", 0.055)
        std = config.get("input.humanizer.down_time_std", 0.012)
        min_val = config.get("input.humanizer.down_time_min", 0.035)
        max_val = config.get("input.humanizer.down_time_max", 0.095)

        val = random.gauss(mean, std)
        return max(min_val, min(max_val, val))

    @staticmethod
    def get_precise_duration(base_seconds: float, max_jitter_seconds: float = 0.004) -> float:
        """
        Sub-frame micro-randomization for physics-critical combos (e.g. jump timing, rope grab).
        Keeps timing deterministic within +/- ~0.25 frame while avoiding robotic exact repeats.
        """
        if not config.get("input.humanizer.enabled", True) or max_jitter_seconds <= 0:
            return max(0.005, base_seconds)
        jitter = random.uniform(-max_jitter_seconds, max_jitter_seconds)
        return max(0.005, base_seconds + jitter)

    @staticmethod
    def sleep_action_interval(base_interval: float | None = None) -> None:
        """Sleep for a randomized interval between consecutive actions."""
        if not config.get("input.humanizer.enabled", True):
            time.sleep(base_interval or 0.05)
            return

        mean = base_interval or config.get("input.humanizer.action_interval_mean", 0.08)
        std = config.get("input.humanizer.action_interval_std", 0.02)
        val = max(0.02, random.gauss(mean, std))
        time.sleep(val)

    @staticmethod
    def jitter_coordinates(x: int, y: int, radius: int = 2) -> Tuple[int, int]:
        """Add slight pixel jitter to mouse coordinates."""
        dx = random.randint(-radius, radius)
        dy = random.randint(-radius, radius)
        return x + dx, y + dy
