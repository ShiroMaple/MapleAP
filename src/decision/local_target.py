"""Confirm a forward target from direct observations on a local patrol."""
from dataclasses import dataclass
from math import dist, isfinite

from src.core.context import DetectionBox


@dataclass(frozen=True)
class TargetSettings:
    feet_offset_px: float
    floor_tolerance_px: float
    match_distance_px: float
    max_age_sec: float
    interval_sec: float

    def __post_init__(self):
        if not all(isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("Invalid local target settings")


class LocalTarget:
    """Never extrapolate into a missing frame or carry evidence across a turn."""

    def __init__(self, settings: TargetSettings):
        self.settings = settings
        self.clear()

    def clear(self):
        self._previous = ()
        self._time = None
        self._sequence = None
        self._direction = None

    def observe(self, *, sequence, captured, now, direction, anchor, mobs, reach) -> DetectionBox | None:
        cfg = self.settings
        if (not anchor or not all(isfinite(v) and v > 0 for v in anchor)
                or captured is None or not 0 <= now - captured <= cfg.max_age_sec
                or not all(isfinite(v) and v > 0 for v in reach)):
            self.clear()
            return None
        if self._sequence is not None and sequence <= self._sequence:
            return None
        ax, ay = anchor
        width, up, down = reach
        sign = 1 if direction == "right" else -1
        candidates = []
        for mob in mobs:
            if mob.class_name != "mob" or mob.status != "detected":
                continue
            cx, cy = mob.center
            if (0 < sign * (cx - ax) <= width and -up <= cy - ay <= down
                    and abs(mob.bbox[3] - ay - cfg.feet_offset_px) <= cfg.floor_tolerance_px):
                candidates.append(mob)

        confirmed = []
        if (self._direction == direction and self._time is not None
                and 0 < captured - self._time <= cfg.max_age_sec):
            confirmed = [mob for mob in candidates if any(
                dist(mob.center, previous) <= cfg.match_distance_px for previous in self._previous
            )]
        self._previous = tuple(mob.center for mob in candidates)
        self._time, self._sequence, self._direction = captured, sequence, direction
        return min(confirmed, key=lambda mob: abs(mob.center[0] - ax), default=None)
