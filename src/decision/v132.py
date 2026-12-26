"""Profile-specific ladder evidence alongside the original rope detector."""
from dataclasses import dataclass, replace

from src.core.paths import asset_path
import cv2
import numpy as np
import yaml

from src.core.image_io import read_image
from src.decision.rope_trip import Rope
from src.decision.v09 import ROOT
from src.decision.v10 import V10RopeVision


@dataclass(frozen=True)
class Ladder(Rope):
    step: int | None = None

    def shift(self, dx, dy):
        return replace(self, x=self.x + dx, top=self.top + dy, end=self.end + dy,
                       step=None if self.step is None else self.step + dy)


def passage_settings(profile):
    name = profile["profile_name"]
    path = ROOT / "config/profiles" / name / "v132.yaml"
    if not path.is_file():
        raise ValueError(f"Missing passage calibration for {name}")
    options = yaml.safe_load(path.read_text())
    c, drop = options["ladder"], options["drop"]
    if (options["profile"] != name or not c["tails"]
            or not all(0 < c[k] <= 1 for k in ("head_score", "tail_score", "step_score"))
            or not all(type(c[k]) is int and c[k] > 0 for k in
                       ("min_length", "axis_slop", "step_rise", "step_margin"))
            or type(drop["prefer_in_place"]) is not bool
            or type(drop["flank_slop_px"]) is not int
            or not 0 <= drop["flank_slop_px"] <= profile["vision"]["detection"]["motion"]["support"]["window"]):
        raise ValueError("Invalid passage calibration")
    return options


class PassageVision(V10RopeVision):
    def __init__(self, cfg, fallback):
        super().__init__(cfg, fallback)
        self.ladder = c = cfg["ladder"]
        root = asset_path("assets/templates/profiles", project_root=ROOT) / cfg["profile"] / "v132"

        def load(name):
            path = root / name
            patch = read_image(path, cv2.IMREAD_GRAYSCALE) if path.is_file() else None
            if patch is None or not patch.std():
                raise ValueError(f"Missing or invalid ladder sample: {path}")
            return patch

        self.head = load(c["head"])
        self.ends = [load(name) for name in c["tails"]]
        self.step_patch = load(c["step"])
        self.visible = []

    def _match(self, gray, patch, kind, x, low, high):
        c = self.ladder
        ax, ay = c[kind + "_anchor"]
        h, w = patch.shape
        pad = c["axis_slop"]
        if high < ay or x + pad < ax:
            return None
        l, t = max(0, x-ax-pad), max(0, low-ay)
        strip = gray[t:high-ay+h, l:x-ax+pad+w]
        if strip.shape[0] < h or strip.shape[1] < w:
            return None
        _, score, _, (_, v) = cv2.minMaxLoc(cv2.matchTemplate(strip, patch, cv2.TM_CCOEFF_NORMED))
        if score >= c[kind + "_score"]:
            return t + v + ay
        return None

    def _ladders(self, frame, support):
        c = self.ladder
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scores = cv2.matchTemplate(gray, self.head, cv2.TM_CCOEFF_NORMED)
        peaks = (scores >= c["head_score"]) & (scores == cv2.dilate(scores, None))
        ax, ay = c["head_anchor"]
        for v, u in zip(*np.nonzero(peaks)):
            x, top = int(u)+ax, int(v)+ay
            if not 0 <= x < gray.shape[1] or not support.span(frame, x, top):
                continue
            # Require two rails and multiple rungs at the same axis as the head.
            for patch in self.ends:
                end = self._match(gray, patch, "tail", x, top+c["min_length"], top+self.c["max_drop"])
                if end is not None:
                    break
            if end is None:
                continue
            step = self._match(gray, self.step_patch, "step", x, end, end+self.c["max_grab_gap"])
            if step is not None:
                span = support.span(frame, x, step)
                if not span or not span[0]+c["step_margin"] < x < span[1]-c["step_margin"]:
                    step = None
            yield Ladder(x, top, end, step)

    def find(self, image, support, hanging_at=None):
        self.visible = list(self._ladders(image, support))
        ropes = super().find(image, support, hanging_at)
        return self.visible + ropes

    def nearest(self, ropes, ref, margin):
        def reachable(r):
            if not isinstance(r, Ladder):
                return super(PassageVision, self).nearest([r], ref, margin)
            gap = ref["feet"] - r.end
            if 0 <= gap <= self.c["max_grab_gap"]:
                inset = (self.ladder["step_margin"] if r.step is not None
                         and abs(ref["feet"] - r.step) <= self.c["align"] else margin)
            elif (r.step is not None and 0 < ref["feet"]-r.step <= self.ladder["step_rise"]
                  and 0 <= r.step-r.end <= self.c["max_grab_gap"]):
                inset = margin
            else:
                return False
            return ref["left"]+inset < r.x < ref["right"]-inset
        return min(filter(reachable, ropes), key=lambda r: abs(r.x-ref["x"]), default=None)

    def tail_visible(self, frame, rope):
        if not isinstance(rope, Ladder):
            return super().tail_visible(frame, rope)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        pad = self.ladder["axis_slop"]
        return any(self._match(gray, p, "tail", rope.x, rope.end-pad, rope.end+pad)
                   is not None for p in self.ends)

    def obscured_tail(self, frame, support, rope, x, feet):
        if not isinstance(rope, Ladder):
            return super().obscured_tail(frame, support, rope, x, feet)
        pad = self.ladder["axis_slop"]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return (abs(x-rope.x) <= self.c["align"] and rope.top < feet <= rope.end
                and self._match(gray, self.head, "head", rope.x, rope.top-pad, rope.top+pad) is not None)


def lower_floor_hint(frame, options):
    """Read only this frame's minimap, without loading or writing any map cache."""
    from src.vision.minimap import MinimapTracker, config

    from src.core.game_profiles import calibration_id
    if calibration_id(config.get("active_profile")) != options["profile"]:
        return None
    tracker = MinimapTracker()
    rect = tracker.locate_minimap(frame)
    if not rect:
        return None
    x, y, w, h = rect
    crop = frame[y:y+h, x:x+w]
    player = tracker._track_player(crop)
    if player is None:
        return None
    bounds = tracker._detect_content_bounds(crop, player)
    l, t, width, height = bounds
    platforms = tracker._extract_map_platforms_and_slopes(crop[t:t+height, l:l+width], bounds)
    floors = [p["y_min"] for p in platforms if p["right_x"]-p["left_x"] >= options["min_span_px"]]
    if not floors:
        return None
    return bool(max(floors)-player[1] >= options["min_gap_px"])
