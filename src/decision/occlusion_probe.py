"""Bounded two-step horizontal probe decision while the player is occluded."""
from math import isfinite


class OcclusionProbe:
    """Suggest at most two bounded left/right probes from the last grounded span."""

    def __init__(self, cfg):
        self.delay_sec = float(cfg["delay_sec"])
        self.interval_sec = float(cfg["interval_sec"])
        self.pulse_px = float(cfg["pulse_px"])
        self.margin_px = float(cfg["margin_px"])
        self.max_age_sec = float(cfg["max_age_sec"])
        if (
            not all(isfinite(value) for value in vars(self).values())
            or self.delay_sec < 0
            or self.interval_sec < 0
            or self.pulse_px <= 0
            or self.margin_px < 0
            or self.max_age_sec <= 0
        ):
            raise ValueError("Invalid occlusion probe settings")
        self.reset()

    @property
    def anchor(self):
        return self._anchor

    def reset(self):
        self._anchor = None
        self._span = None
        self._seen_at = None
        self._last_probe_at = None
        self._first_side = None
        self._count = 0
        self._uncertainty = 0.0

    def remember(self, ref, offset, at):
        dx, dy = offset
        self._anchor = (ref["x"] - dx, ref["feet"] - dy)
        self._span = (ref["left"] - dx, ref["right"] - dx)
        self._seen_at = at
        self._last_probe_at = None
        self._first_side = None
        self._count = 0
        self._uncertainty = 0.0

    def next_side(self, at, offset, span):
        """Return 'left', 'right', or None. Caller owns safety gates and key presses."""
        if self._anchor is None or self._seen_at is None or span is None:
            return None
        if self._count >= 2:
            return None
        age = at - self._seen_at
        if not (self.delay_sec <= age <= self.max_age_sec):
            return None
        if self._last_probe_at is not None and at - self._last_probe_at < self.interval_sec:
            return None

        dx, _ = offset
        cur_left, cur_right = span[0] - dx, span[1] - dx
        if cur_right <= cur_left:
            return None
        left = max(self._span[0], cur_left)
        right = min(self._span[1], cur_right)
        if right <= left:
            return None

        x = self._anchor[0]
        low = x - self._uncertainty
        high = x + self._uncertainty
        if not (left <= low and high <= right):
            return None

        need = self.pulse_px + self.margin_px
        rooms = {"left": low - left, "right": right - high}
        if self._count == 0:
            side = "right" if rooms["right"] >= rooms["left"] else "left"
        else:
            side = "left" if self._first_side == "right" else "right"
        if rooms[side] < need:
            return None

        if self._first_side is None:
            self._first_side = side
        self._count += 1
        self._uncertainty += self.pulse_px
        self._last_probe_at = at
        return side
