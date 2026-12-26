"""Per-platform short-term minimap terrain memory verified by dot motion."""
from math import isfinite
from statistics import median


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v)


def _xy(v):
    ok = isinstance(v, (tuple, list)) and len(v) == 2 and _num(v[0]) and _num(v[1])
    return (float(v[0]), float(v[1])) if ok else None


def _y_at(seg, x):
    span = seg["x1"] - seg["x0"]
    return seg["y0"] if span <= 0 else seg["y0"] + (seg["y1"] - seg["y0"]) * (x - seg["x0"]) / span


def _ov(a, b):
    return min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])


class PlatformMemory:
    """In-memory, advisory-only terrain hints scoped to one manual platform annotation."""

    def __init__(self, *, ttl_sec=30.0, max_gap_sec=5.0, bin_px=2.0, min_dx=1.0, min_dy=1.0,
                 max_step_dx=12.0, max_step_dy=8.0, match_dx=2.0, height_tol_px=2.0, max_segments=64):
        nums = (ttl_sec, max_gap_sec, bin_px, min_dx, min_dy, max_step_dx, max_step_dy, match_dx, height_tol_px)
        if any(not _num(v) or v <= 0 for v in nums) or not isinstance(max_segments, int) or max_segments < 1:
            raise ValueError("Invalid platform memory settings")
        self.ttl_sec, self.max_gap_sec = float(ttl_sec), min(float(max_gap_sec), float(ttl_sec))
        self.bin_px, self.min_dx, self.min_dy = float(bin_px), float(min_dx), float(min_dy)
        self.max_step_dx, self.max_step_dy = float(max_step_dx), float(max_step_dy)
        self.match_dx, self.height_tol_px, self.max_segments = float(match_dx), float(height_tol_px), max_segments
        self._last_at = self._seed_at = self._anchor = None
        self._segs, self._seeds, self._hints = [], [], []

    def _compat(self, a, b):
        if a["kind"] != b["kind"] or (a["kind"] == "slope" and (a["y1"] - a["y0"]) * (b["y1"] - b["y0"]) <= 0):
            return False
        lo, hi = max(a["x0"], b["x0"]), min(a["x1"], b["x1"])
        xs = (lo, hi) if hi >= lo else ((lo + hi) / 2,)
        return all(abs(_y_at(a, x) - _y_at(b, x)) <= self.height_tol_px for x in xs)

    def _seg(self, p0, p1, at, seeded=False):
        (x0, y0), (x1, y1) = (p0, p1) if p0[0] <= p1[0] else (p1, p0)
        kind = "slope" if abs(y1 - y0) >= self.min_dy else "flat"
        return {"kind": kind, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "hits": 0 if seeded else 1,
                "visual": False, "seeded": seeded, "at": at, "verified": False}

    def _near(self, s, x, y):
        return s["x0"] - self.match_dx <= x <= s["x1"] + self.match_dx and abs(y - _y_at(s, x)) <= self.height_tol_px * 2

    def seed(self, samples):
        """Load prior map (x, y) coordinates strictly as unverified reference segments."""
        buckets = {}
        for item in samples or ():
            if (pt := _xy(item)) is not None:
                buckets.setdefault(round(pt[0] / self.bin_px), []).append(pt[1])
        pts = sorted((k * self.bin_px, float(median(ys))) for k, ys in buckets.items())
        segs = []
        for p0, p1 in zip(pts, pts[1:]):
            if self.min_dx <= p1[0] - p0[0] <= self.max_step_dx and abs(p1[1] - p0[1]) <= self.max_step_dy:
                cand = self._seg(p0, p1, None, seeded=True)
                if segs and segs[-1]["x1"] == cand["x0"] and self._compat(segs[-1], cand):
                    segs[-1]["x1"], segs[-1]["y1"] = cand["x1"], cand["y1"]
                else:
                    segs.append(cand)
        self._seeds, self._seed_at = segs[-self.max_segments:], self._last_at

    def _prune(self, at):
        if self._last_at is not None and at < self._last_at:
            self._segs, self._hints, self._anchor = [], [], None
            self._seed_at = at if self._seeds else None
        self._last_at = at
        if self._seeds and self._seed_at is None:
            self._seed_at = at
        elif self._seeds and at - self._seed_at > self.ttl_sec:
            self._seeds, self._seed_at = [], None
        self._segs = [s for s in self._segs if at - s["at"] <= self.ttl_sec]
        self._hints = [h for h in self._hints if at - h["at"] <= self.ttl_sec]

    def _record_move(self, cand, at):
        kept_seeds = []
        for s in self._seeds:
            if _ov(s, cand) >= 0.5:
                if not self._compat(s, cand):
                    continue
                cand["seeded"] = True
            kept_seeds.append(s)
        self._seeds = kept_seeds
        kept_hints = []
        for h in self._hints:
            if self._near(cand, h["x"], h["y"]):
                cand["visual"] = cand["visual"] or cand["kind"] == "slope"
            else:
                kept_hints.append(h)
        self._hints = kept_hints
        kept, merged = [], None
        for s in self._segs:
            ov = _ov(s, cand)
            if ov >= -self.min_dx and self._compat(s, cand):
                if merged is None:
                    if cand["x0"] < s["x0"]:
                        s["x0"], s["y0"] = cand["x0"], cand["y0"]
                    if cand["x1"] > s["x1"]:
                        s["x1"], s["y1"] = cand["x1"], cand["y1"]
                    s["hits"], s["at"] = s["hits"] + 1, at
                    s["visual"], s["seeded"] = s["visual"] or cand["visual"], s["seeded"] or cand["seeded"]
                    merged = s
                kept.append(s)
            elif ov < 0.5:
                kept.append(s)
        if merged is None:
            kept.append(cand)
            merged = cand
        merged["verified"] = merged["hits"] >= 2 or (merged["hits"] >= 1 and merged["kind"] == "slope" and (merged["visual"] or merged["seeded"]))
        self._segs = kept[-self.max_segments:]

    def _out(self, kind, verified, source, at, *, steep=False, blocked=False, span=None, dy=None, hits=0, seg_at=None):
        return {"kind": kind, "verified": bool(verified), "source": source, "authorized": False,
                "steep": bool(steep), "blocked": bool(blocked),
                "span": [round(span[0], 2), round(span[1], 2)] if span is not None else None,
                "dy": round(dy, 2) if dy is not None else None, "hits": int(hits),
                "age_sec": round(max(0.0, at - seg_at), 2) if seg_at is not None else None}

    def observe(self, at, xy, *, steep=False, blocked=False):
        """Update short-term memory from one observation and return a JSON-safe dict."""
        if not _num(at):
            self._anchor = None
            return self._out("unknown", False, "none", 0.0, steep=steep, blocked=blocked)
        at = float(at)
        self._prune(at)
        if (pt := _xy(xy)) is None:
            self._anchor = None
            return self._out("unknown", False, "none", at, steep=steep, blocked=blocked)
        x, y, moved_slope = pt[0], pt[1], False
        if self._anchor is None or at - self._anchor[0] > self.max_gap_sec or abs(x - self._anchor[1]) > self.max_step_dx or abs(y - self._anchor[2]) > self.max_step_dy:
            self._anchor = (at, x, y)
        elif abs(x - self._anchor[1]) >= self.min_dx:
            cand = self._seg((self._anchor[1], self._anchor[2]), pt, at)
            moved_slope = cand["kind"] == "slope"
            cand["visual"] = bool(steep and moved_slope)
            self._record_move(cand, at)
            self._anchor = (at, x, y)
        if steep and not moved_slope:
            self._hints = ([h for h in self._hints if abs(h["x"] - x) > self.match_dx] + [{"x": x, "y": y, "at": at}])[-self.max_segments:]
        if live := [s for s in self._segs if self._near(s, x, y)]:
            best = max(live, key=lambda s: (s["x0"] <= x <= s["x1"], s["verified"], s["kind"] == "slope", s["at"]))
            if not (steep and best["kind"] == "flat"):
                src = "mixed" if (best["visual"] or best["seeded"]) else "move"
                return self._out(best["kind"], best["verified"], src, at, steep=steep, blocked=blocked,
                                 span=(best["x0"], best["x1"]), dy=best["y1"] - best["y0"], hits=best["hits"], seg_at=best["at"])
        if hints := [h for h in self._hints if abs(h["x"] - x) <= self.match_dx and abs(y - h["y"]) <= self.height_tol_px * 2]:
            h = max(hints, key=lambda item: item["at"])
            return self._out("slope", False, "visual", at, steep=steep, blocked=blocked, span=(h["x"], h["x"]), seg_at=h["at"])
        if seeds := [s for s in self._seeds if self._near(s, x, y)]:
            s = max(seeds, key=lambda item: (item["x0"] <= x <= item["x1"], item["kind"] == "slope"))
            return self._out(s["kind"], False, "seed", at, steep=steep, blocked=blocked, span=(s["x0"], s["x1"]), dy=s["y1"] - s["y0"])
        if blocked:
            return self._out("blocked", False, "visual", at, steep=steep, blocked=True, span=(x, x), seg_at=at)
        return self._out("unknown", False, "none", at, steep=steep, blocked=blocked)
