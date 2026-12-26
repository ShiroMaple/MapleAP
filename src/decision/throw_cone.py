from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
from typing import Any

_REQUIRED_OPTIONS = ("up_deg", "down_deg", "minimum_px", "jump_lift_px")


def _try_finite_float(value: object) -> float | None:
    if isinstance(value, (bool, str, bytes)):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    return 0.0 if number == 0.0 else number


def _as_finite_float(value: object, name: str) -> float:
    number = _try_finite_float(value)
    if number is None:
        raise ValueError(f"{name} must be a finite real number")
    return number


class ThrowCone:
    """Platform-independent vertical throw-cone geometry check."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        if not isinstance(options, Mapping):
            raise ValueError("options must be a mapping")

        missing = [key for key in _REQUIRED_OPTIONS if key not in options]
        if missing:
            raise ValueError(f"missing required options: {', '.join(missing)}")

        up_deg = _as_finite_float(options["up_deg"], "up_deg")
        down_deg = _as_finite_float(options["down_deg"], "down_deg")
        minimum_px = _as_finite_float(options["minimum_px"], "minimum_px")
        jump_lift_px = _as_finite_float(options["jump_lift_px"], "jump_lift_px")

        if not (0.0 <= up_deg < 90.0):
            raise ValueError("up_deg must be in [0, 90)")
        if not (0.0 <= down_deg < 90.0):
            raise ValueError("down_deg must be in [0, 90)")
        if minimum_px < 0.0:
            raise ValueError("minimum_px must be >= 0")
        if jump_lift_px < 0.0:
            raise ValueError("jump_lift_px must be >= 0")

        up_tan = math.tan(math.radians(up_deg))
        down_tan = math.tan(math.radians(down_deg))
        if not math.isfinite(up_tan):
            raise ValueError("up_deg produces a non-finite tangent")
        if not math.isfinite(down_tan):
            raise ValueError("down_deg produces a non-finite tangent")

        self.max_rise_px = math.inf
        if "max_rise_px" in options:
            self.max_rise_px = _as_finite_float(options["max_rise_px"], "max_rise_px")
            if self.max_rise_px <= 0:
                raise ValueError("max_rise_px must be positive")
        self.up_deg = up_deg
        self.down_deg = down_deg
        self.minimum_px = minimum_px
        self.jump_lift_px = jump_lift_px
        self._up_tan = up_tan
        self._down_tan = down_tan

    def allows_floor(self, player_feet: float, target_feet: float) -> bool:
        """Jump lift changes the throw angle, never the reachable floor."""
        return player_feet - target_feet <= self.max_rise_px

    def contains(self, dx: float, dy: float, jumping: bool = False) -> bool:
        """Return True if screen dy (positive down) fits the cone envelope."""
        dx_val = _try_finite_float(dx)
        dy_val = _try_finite_float(dy)
        if dx_val is None or dy_val is None:
            return False

        span = abs(dx_val)
        up_limit = max(self.minimum_px, self._up_tan * span)
        down_limit = max(self.minimum_px, self._down_tan * span)
        if jumping:
            up_limit += self.jump_lift_px
        return -up_limit <= dy_val <= down_limit

    def targets(
        self,
        points: Iterable[Mapping[str, Any]],
        x: float,
        origin_y: float,
        deadzone: float,
        reach: float,
        jumping: bool = False,
    ) -> list[Mapping[str, Any]]:
        """Return observed, confirmed projection dicts inside the cone, nearest first."""
        origin_x = _as_finite_float(x, "x")
        origin_y_val = _as_finite_float(origin_y, "origin_y")
        deadzone_val = _as_finite_float(deadzone, "deadzone")
        reach_val = _as_finite_float(reach, "reach")
        if deadzone_val < 0.0:
            raise ValueError("deadzone must be >= 0")
        if reach_val < 0.0:
            raise ValueError("reach must be >= 0")

        max_dx = reach_val - deadzone_val
        if max_dx <= deadzone_val:
            return []

        jumping_flag = bool(jumping)
        ranked: list[tuple[float, float, Mapping[str, Any]]] = []
        for point in points:
            if not isinstance(point, Mapping):
                continue
            if point.get("observed") is not True or point.get("confirmed") is not True:
                continue

            target_x = _try_finite_float(point.get("x"))
            target_y = _try_finite_float(point.get("center_y"))
            if target_x is None or target_y is None:
                continue

            dx = target_x - origin_x
            abs_dx = abs(dx)
            if not (deadzone_val < abs_dx <= max_dx):
                continue

            dy = target_y - origin_y_val
            if not math.isfinite(dy):
                continue

            if not self.contains(dx, dy, jumping_flag):
                continue

            ranked.append((abs_dx, abs(dy), point))

        ranked.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in ranked]
