"""Character-local routes on a map generation, stored in immutable world coordinates."""
from dataclasses import asdict, replace
import hashlib
import math

from src.core.game_profiles import calibration_id
from src.decision.patrol_bounds import (Bounds, _validate_bounds_numbers, select_bounds,
                                        validate_bounds)


def translated(bounds, dx, dy):
    """Translate positions only. Tolerances, widths and pixel scale never move."""
    _validate_bounds_numbers(bounds)
    return replace(bounds, left=bounds.left + dx, right=bounds.right + dx, y=bounds.y + dy,
                   patrol_left=None if bounds.patrol_left is None else bounds.patrol_left + dx,
                   patrol_right=None if bounds.patrol_right is None else bounds.patrol_right + dx)


def translate_pair(data, dx, dy):
    if (not isinstance(data, dict) or data.keys() != {"upper", "lower", "rope_x"}
            or type(data["rope_x"]) not in (int, float) or not math.isfinite(data["rope_x"])):
        raise ValueError("双层路线数据无效，请重新标注。")
    return dict(upper=asdict(translated(Bounds(**data["upper"]), dx, dy)),
                lower=asdict(translated(Bounds(**data["lower"]), dx, dy)),
                rope_x=data["rope_x"] + dx)


class RouteMarks:
    """A frozen active canvas, with an optimistic revision per character and mode."""

    def __init__(self, binding, profile, character, options, mode):
        self.map = binding
        self.options = options
        self.mode = mode
        owner = hashlib.sha256((calibration_id(profile) + "\0" + character).encode("utf8")).hexdigest()
        self.key = binding.map_id, binding.canvas_id, owner, mode
        self.revision, self.data = binding.store.load_route(*self.key)
        self.dx, self.dy = map(int, binding.origin)

    def metadata(self):
        return dict(map_id=self.map.map_id, canvas_id=self.map.canvas_id,
                    origin=[self.dx, self.dy], revision=self.revision)

    def check_current(self):
        revision, _ = self.map.store.load_route(*self.key)
        if revision != self.revision:
            raise ValueError("标注已更改，请重新启动。")

    def _same(self):
        if not self.revision:
            return []
        if not isinstance(self.data, list):
            raise ValueError("单平台标注损坏。")
        try:
            return [translated(Bounds(**item), -self.dx, -self.dy) for item in self.data]
        except (TypeError, OverflowError) as exc:
            raise ValueError("单平台标注损坏。") from exc

    def load(self):
        if not self.revision:
            return None
        if self.mode == "same":
            return select_bounds(self.map.sample, self.options, self._same())
        try:
            return translate_pair(self.data, -self.dx, -self.dy)
        except (TypeError, OverflowError) as exc:
            raise ValueError("双层路线数据无效，请重新标注。") from exc

    def save(self, value, check):
        if self.mode == "same":
            validate_bounds(self.map.sample, value, self.options)
            px = self.map.sample.xy[0]
            tolerance = self.options["start_y_tolerance_px"]
            others = [item for item in self._same()
                      if not (abs(item.y - value.y) <= tolerance and item.left <= px <= item.right)]
            data = [asdict(translated(item, self.dx, self.dy)) for item in (value, *others)]
        else:
            # The paired setup verifies the rope, both floor bands and the current player.
            data = translate_pair(value, self.dx, self.dy)
        self.revision = self.map.store.save_route(*self.key, self.revision, data, check=check)
        self.data = data
