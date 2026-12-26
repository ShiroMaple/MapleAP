"""Short return steps over ground actually traversed in one camera coordinate system."""


class WalkHistory:
    def __init__(self):
        self.last = None

    def observe(self, at, x, y, span, cfg):
        prev = self.last
        if (prev is None or not 0 < at-prev[0] <= cfg["max_age_sec"]
                or abs(x-prev[1]) > cfg["max_stride_px"]
                or abs(y-prev[2]) > cfg["max_rise_px"]
                or abs(y-prev[5]) > cfg["level_band_px"]):
            self.last = at, x, y, x, x, y
            return x, x
        _, px, py, lo, hi, level = prev
        # Only link consecutive foot placements on overlapping fresh ground.
        if not span[0] <= px < span[1]:
            lo = hi = x
        lo, hi = min(lo, x), max(hi, x)
        self.last = at, x, y, lo, hi, level
        return lo, hi
