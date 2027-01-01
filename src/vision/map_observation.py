"""Profile-local minimap observations for the background atlas builder.

Use the patrol readers for the player and map identity. Other markers are
exclusion candidates for stitching only and never enter the control path.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import cv2
import numpy as np

from src.core.game_profiles import game_version


@dataclass(frozen=True)
class MapObservation:
    map_id: str
    image: np.ndarray     # detached native BGR terrain, before any masking
    mask: np.ndarray      # True means unknown (a marker or its halo)
    player: tuple[float, float]
    title: np.ndarray     # exact native BGR title region used for the signature


class _WidgetReader:
    """The two profile-specific corner templates enclose a variable-size widget."""

    def __init__(self, profile, mm):
        from src.decision.patrol_bounds import MinimapReader

        self.reader = MinimapReader(profile["profile_name"])
        self.cfg = mm["atlas"]
        insets = self.cfg["terrain_insets"]
        if len(insets) != 4 or any(type(v) is not int or v < 0 for v in insets):
            raise ValueError("Invalid terrain margins")
        self.title_limit = insets[1]

    def read(self, frame):
        sample = self.reader.read(frame)
        if sample is None:
            return None
        terrain = self.terrain(sample, self.cfg)
        if terrain is None:
            return None
        return sample.crop, sample.signature, *terrain

    @staticmethod
    def terrain(sample, cfg):
        left, top, right, bottom = cfg["terrain_insets"]
        h, w = sample.crop.shape[:2]
        if min(left, top, right, bottom) < 0 or top + bottom >= h or left + right >= w:
            return None
        terrain = sample.crop[top:h-bottom, left:w-right]
        px, py = sample.xy
        return terrain, (px-left, py-top)


class _ClientReader:
    """The native client reader already returns the bordered canvas interior."""

    def __init__(self, profile, mm):
        from src.decision.classic_patrol import ClassicRoute

        self.reader = ClassicRoute(profile)
        self.profile = profile
        self.title_limit = mm["canvas_detect"]["origin"][1]

    def read(self, frame):
        from src.vision.classic_hud import _normalize_client_frame

        sample = self.reader.read(frame)
        if sample is None:
            return None
        client = _normalize_client_frame(frame, self.profile)
        return client, sample.signature, *self.terrain(sample, None)

    @staticmethod
    def terrain(sample, cfg):
        return sample.crop, sample.xy


_READERS = {
    ("mscw", "widget"): _WidgetReader,
    ("classic_cn", "client_canvas"): _ClientReader,
}


def _has_rim(neutral, cx, cy, halo, clipped):
    """Require neutral bright pixels around a colored core, never color alone."""
    inner, outer = halo["radii"]
    margin = math.ceil(outer)
    x0, y0 = max(0, cx-margin), max(0, cy-margin)
    patch = neutral[y0:cy+margin+1, x0:cx+margin+1]
    rows, cols = np.nonzero(patch)
    dx, dy = cols+x0-cx, rows+y0-cy
    d2 = dx**2 + dy**2
    ring = (d2 >= inner**2) & (d2 <= outer**2)
    if np.count_nonzero(ring) < halo["edge_pixels" if clipped else "min_pixels"]:
        return False
    # A mushroom cap may have the color and size of a dot, but its pale
    # stem is only on one side. Require support in distinct radial sectors.
    dx, dy = dx[ring], dy[ring]
    horizontal = np.abs(dx) >= np.abs(dy)
    sides = (np.any(horizontal & (dx < 0)), np.any(horizontal & (dx > 0)),
             np.any(~horizontal & (dy < 0)), np.any(~horizontal & (dy > 0)))
    return sum(sides) >= halo["edge_sides" if clipped else "min_sides"]


def _mark_dots(mask, hsv, neutral, cfg, rule):
    lo, hi = rule["hue"]
    sat, val = rule["min_sv"]
    if lo <= hi:
        cores = cv2.inRange(hsv, (lo, sat, val), (hi, 255, 255))
    else:  # red straddles the OpenCV hue origin
        cores = cv2.inRange(hsv, (lo, sat, val), (179, 255, 255))
        cores |= cv2.inRange(hsv, (0, sat, val), (hi, 255, 255))

    small, large = rule["size"]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cores)
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if not small <= max(w, h) <= large or area < rule["min_fill"] * w * h:
            continue
        left, top = x == 0, y == 0
        right, bottom = x+w == mask.shape[1], y+h == mask.shape[0]
        clipped = left or top or right or bottom
        if not clipped and min(w, h) < small:
            continue
        # Reject hollow portal rings. A clipped core has its center closer
        # to the corresponding edge than the visible rectangle's midpoint.
        cx, cy = x+w//2, y+h//2
        center = labels[y+(h-1)//2:cy+1, x+(w-1)//2:cx+1]
        if not np.any(center == label):
            continue
        # A filled diamond is sparser than a disc. Both are rotationally
        # symmetric, unlike an aqua down arrow. Do not demand this when
        # a border has cut the symbol in half.
        if not clipped and rule["min_symmetry"]:
            core = labels[y:y+h, x:x+w] == label
            overlap = np.count_nonzero(core & core[::-1, ::-1])
            if overlap < area * rule["min_symmetry"]:
                continue
        if left or right:
            cx = max(0, x+w-h//2-1) if left else min(mask.shape[1]-1, x+h//2)
        if top or bottom:
            cy = max(0, y+h-w//2-1) if top else min(mask.shape[0]-1, y+w//2)
        if _has_rim(neutral, cx, cy, cfg["halo"], clipped):
            cv2.circle(mask, (cx, cy), cfg["marker_radius"], 1, -1)


def _mask_cursor(mask, image, rule):
    """Exclude one bright, sloping glove from terrain only, including clipped tips."""
    bright = cv2.inRange(image, tuple(rule["bgr_min"]), (255, 255, 255))
    if not cv2.countNonZero(bright):
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    height, width = mask.shape
    max_w, max_h = rule["size_max"]
    lo, hi = rule["fill"]
    for i in sorted(range(1, len(stats)), key=lambda j: -stats[j, cv2.CC_STAT_AREA]):
        x, y, w, h, area = stats[i].tolist()
        edge = x == 0 or y == 0 or x+w == width or y+h == height
        min_w, min_h = rule["edge_size_min" if edge else "size_min"]
        if not (min_w <= w <= max_w and min_h <= h <= max_h and lo*w*h <= area <= hi*w*h):
            continue
        core = labels[y:y+h, x:x+w] == i
        top = np.nonzero(core[:h//3])[1]
        bottom = np.nonzero(core[-(h//3):])[1]
        if bottom.mean() - top.mean() < rule["diagonal_min"]:
            continue
        left, up, right, down = rule["padding"]
        mask[max(0, y-up):y+h+down, max(0, x-left):x+w+right] = 1
        return


def marker_mask(image, player, cfg):
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    halo = cfg["halo"]
    neutral = (hsv[:, :, 1] <= halo["max_s"]) & (hsv[:, :, 2] >= halo["min_v"])
    for rule in cfg["markers"].values():
        _mark_dots(mask, hsv, neutral, cfg, rule)
    if cfg.get("cursor"):
        _mask_cursor(mask, image, cfg["cursor"])
    cv2.circle(mask, tuple(map(int, player)), cfg["player_radius"], 1, -1)
    return mask.astype(bool)


class MapObserver:
    """One independent reader per game version. Reject uncertain or missing HUD data."""

    def __init__(self, profile: dict):
        mm = profile["vision"]["minimap"]
        self.cfg = mm["atlas"]
        version = game_version(profile["profile_name"])
        factory = _READERS.get((version, self.cfg["strategy"]))
        if factory is None or profile.get("game_version") != version:
            raise ValueError("Unsupported minimap observation profile")
        self.reader = factory(profile, mm)
        self.title_box = mm["map_title"]["box"]
        self.brightness = mm["map_title"]["brightness_min"]

    @staticmethod
    def map_id(signature):
        return hashlib.sha256(np.ascontiguousarray(signature, dtype="<f4").tobytes()).hexdigest()

    @staticmethod
    def terrain_from_sample(profile, sample):
        """Project a native patrol observation without locating the widget twice."""
        cfg = profile["vision"]["minimap"]["atlas"]
        version = game_version(profile["profile_name"])
        factory = _READERS.get((version, cfg["strategy"]))
        if factory is None or profile.get("game_version") != version or sample is None:
            return None
        raw = factory.terrain(sample, cfg)
        if raw is None:
            return None
        terrain, player = raw
        h, w = terrain.shape[:2]
        if not (0 <= player[0] < w and 0 <= player[1] < h):
            return None
        return terrain, marker_mask(terrain, player, cfg), player

    def read(self, frame: np.ndarray) -> MapObservation | None:
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
                frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0):
            return None
        result = self.reader.read(frame)
        if result is None:
            return None
        source, signature, terrain, player = result
        h, w = terrain.shape[:2]
        if not (0 <= player[0] < w and 0 <= player[1] < h):
            return None
        # The MSCW title can be narrower than the configured box. Use the
        # actual signature extent, as trimmed by the native reader.
        x, y, max_width, height = self.title_box
        sh, sw = signature.shape
        if (min(x, y) < 0 or sh != height or sw > max_width or
                y+sh > self.reader.title_limit or x+sw > source.shape[1]):
            return None
        title = source[y:y+sh, x:x+sw].copy()
        # A locally overridden patrol reader must not cause unrelated pixels
        # to be archived as the title of a different calibration.
        ink = cv2.cvtColor(title, cv2.COLOR_BGR2GRAY) >= self.brightness
        if not np.array_equal(ink, signature > 0):
            return None
        digest = self.map_id(signature)
        return MapObservation(digest, terrain.copy(), marker_mask(terrain, player, self.cfg),
                              player, title)
