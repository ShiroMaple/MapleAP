"""Trace continuous rock contours using the profile rock_path settings."""
from collections import deque
from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np


_INT_FIELDS = (
    "search_up",
    "search_down",
    "seed_radius",
    "seed_tol",
    "min_seed_votes",
    "surface_rows",
    "edge_contrast",
    "sat_min",
    "val_min",
    "step_up",
    "step_down",
    "wall_height",
    "wall_confirm",
    "max_gap",
    "slope_window",
    "max_rise",
    "max_drop",
    "min_span",
    "lip_band",
    "lip_edge_step",
    "lip_body_drop",
    "lip_body_depth",
)
_FLOAT_FIELDS = (
    "chroma_dist",
    "shadow_scale",
    "max_slope",
    "lip_body_std",
    "lip_min_density",
    "fog_max_alpha",
    "wall_above_ratio",
    "wall_above_frac",
)
_BOOL_FIELDS = ("lip_extend",)


@dataclass(frozen=True)
class RockPathSettings:
    search_up: int
    search_down: int
    seed_radius: int
    seed_tol: int
    min_seed_votes: int
    surface_rows: int
    edge_contrast: int
    chroma_dist: float
    shadow_scale: float
    hue_min: Optional[int]
    hue_max: Optional[int]
    sat_min: int
    val_min: int
    step_up: int
    step_down: int
    wall_height: int
    wall_confirm: int
    max_gap: int
    slope_window: int
    max_slope: float
    max_rise: int
    max_drop: int
    min_span: int
    lip_extend: bool = False
    lip_band: int = 4
    lip_edge_step: int = 20
    lip_body_drop: int = 32
    lip_min_density: float = 0.65
    lip_body_std: float = 10.0
    lip_body_depth: int = 16
    fog_max_alpha: float = 0.80
    wall_above_ratio: float = 0.72
    wall_above_frac: float = 0.65

    def __post_init__(self):
        for name in _INT_FIELDS:
            if type(getattr(self, name)) is not int:
                raise ValueError(f"Invalid rock_path setting {name}")
        for name in _FLOAT_FIELDS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Invalid rock_path setting {name}")
        for name in _BOOL_FIELDS:
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"Invalid rock_path setting {name}")
        if (self.hue_min is None) != (self.hue_max is None):
            raise ValueError("hue_min and hue_max must both be set or both be None")
        if self.hue_min is not None:
            if (type(self.hue_min) is not int or type(self.hue_max) is not int
                    or not 0 <= self.hue_min <= 179 or not 0 <= self.hue_max <= 179):
                raise ValueError("Invalid rock_path hue range")
        if (self.search_up < 0 or self.search_down < 0 or self.seed_radius < 1
                or self.seed_tol < 0 or self.min_seed_votes < 1
                or self.surface_rows < 1 or not 1 <= self.edge_contrast <= 255
                or self.chroma_dist <= 0 or not 0 < self.shadow_scale <= 1.0
                or not 0 <= self.sat_min <= 255 or not 0 <= self.val_min <= 255
                or self.step_up < 1 or self.step_down < 1
                or self.wall_height < self.step_up or self.wall_confirm < 1
                or self.max_gap < 0 or self.slope_window < 1
                or not 0 < self.max_slope <= 2.0 or self.max_rise < 1
                or self.max_drop < 1 or self.min_span < 1
                or self.lip_band < 1 or not 1 <= self.lip_edge_step <= 255
                or not 1 <= self.lip_body_drop <= 255 or self.lip_body_std < 0
                or self.lip_body_depth < 4 or (self.lip_extend and self.lip_band > self.wall_height)
                or not 0 < self.lip_min_density <= 1
                or not 0.0 <= self.fog_max_alpha < 1.0
                or not 0.0 < self.wall_above_ratio <= 1.5
                or not 0.0 < self.wall_above_frac <= 1.0):
            raise ValueError("Invalid rock_path settings")


def _parse_settings(options):
    if isinstance(options, RockPathSettings):
        return options
    if not isinstance(options, dict):
        raise ValueError("rock_path options must be a dict or RockPathSettings")
    return RockPathSettings(**options)


def _normalize_ignore(ignore):
    if not ignore:
        return ()
    return tuple((int(l), int(t), int(r), int(b)) for l, t, r, b in ignore)


def _is_ignored(masks, cx, cy):
    for l, t, r, b in masks:
        if l <= cx < r and t <= cy < b:
            return True
    return False


def _hsv_prior_mask(bgr_strip, cfg):
    hsv = cv2.cvtColor(bgr_strip, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 1] >= cfg.sat_min) & (hsv[:, :, 2] >= cfg.val_min)
    if cfg.hue_min is not None:
        hue = hsv[:, :, 0]
        if cfg.hue_min <= cfg.hue_max:
            mask &= (hue >= cfg.hue_min) & (hue <= cfg.hue_max)
        else:
            mask &= (hue >= cfg.hue_min) | (hue <= cfg.hue_max)
    return mask


def _find_seed(image, x, y, masks, cfg):
    h, w = image.shape[:2]
    x0 = max(0, x - cfg.seed_radius)
    x1 = min(w, x + cfg.seed_radius + 1)
    y0 = max(1, y - cfg.search_up)
    y1 = min(h - cfg.surface_rows, y + cfg.search_down + 1)
    if x1 - x0 < cfg.min_seed_votes or y1 <= y0:
        return None

    # Include one extra row above for the top-edge contrast check.
    roi = image[y0 - 1:y1 + cfg.surface_rows - 1, x0:x1]
    prior = _hsv_prior_mask(roi[1:1 + (y1 - y0)], cfg)
    if cfg.surface_rows > 1:
        surface_ok = prior.copy()
        for dy in range(1, cfg.surface_rows):
            surface_ok &= _hsv_prior_mask(roi[1 + dy:1 + dy + (y1 - y0)], cfg)
        prior = surface_ok

    step = np.abs(roi[1:1 + (y1 - y0)].astype(np.int16) - roi[:y1 - y0].astype(np.int16)).max(axis=2)
    cand = prior & (step >= cfg.edge_contrast)

    # Mask out ignored pixels from seed voting.
    for l, t, r, b in masks:
        cl0, cl1 = max(l, x0) - x0, min(r, x1) - x0
        ct0, ct1 = max(t, y0) - y0, min(b, y1) - y0
        if cl0 < cl1 and ct0 < ct1:
            cand[ct0:ct1, cl0:cl1] = False

    if not cand.any():
        return None

    # For each row, count distinct columns with a candidate within +-seed_tol.
    col_hits = []
    n_rows = y1 - y0
    for row in range(n_rows):
        lo = max(0, row - cfg.seed_tol)
        hi = min(n_rows, row + cfg.seed_tol + 1)
        cols = np.flatnonzero(cand[lo:hi].any(axis=0))
        col_hits.append(cols)

    # Pick the height cluster with strong support, breaking close ties toward y.
    best_row = None
    best_score = None
    for row, cols in enumerate(col_hits):
        votes = len(cols)
        if votes < cfg.min_seed_votes:
            continue
        dist_y = abs((y0 + row) - y)
        score = (votes, -dist_y)
        if best_score is None or score > best_score:
            best_score = score
            best_row = row
    if best_row is None:
        return None

    lo = max(0, best_row - cfg.seed_tol)
    hi = min(n_rows, best_row + cfg.seed_tol + 1)
    band_ys, band_xs = np.nonzero(cand[lo:hi])
    if len(band_xs) < cfg.min_seed_votes:
        return None

    # Pick one best edge per column (closest to clustered height).
    order = np.lexsort((np.abs(band_ys + lo - best_row), band_xs))
    first = order[np.r_[True, np.diff(band_xs[order]) != 0]]
    sel_xs = band_xs[first]
    sel_ys = band_ys[first] + lo
    if len(sel_xs) < cfg.min_seed_votes:
        return None

    seed_y = int(round(float(np.median(sel_ys)) + y0))
    samples = []
    for dy in range(cfg.surface_rows):
        samples.append(image[sel_ys + y0 + dy, sel_xs + x0])
    ref_bgr = np.median(np.concatenate(samples, axis=0), axis=0).astype(np.float32)
    ref_norm2 = float(np.dot(ref_bgr, ref_bgr))
    if ref_norm2 <= 0.0:
        return None

    # Anchor at the valid seed column closest to x.
    abs_xs = sel_xs + x0
    seed_x = int(abs_xs[int(np.argmin(np.abs(abs_xs - x)))])
    if _is_ignored(masks, seed_x, seed_y):
        return None
    return seed_x, seed_y, ref_bgr, ref_norm2


def _build_material_mask(image, seed_y, ref_bgr, ref_norm2, cfg):
    h = image.shape[0]
    strip_top = max(0, seed_y - cfg.max_rise - cfg.wall_height - 2)
    strip_bot = min(h, seed_y + cfg.max_drop + cfg.surface_rows + 2)
    strip = image[strip_top:strip_bot]

    px = strip.astype(np.float32)
    # Shadow-tolerant ray projection keeps shaded rock while rejecting sky/fog/outlines.
    scale = np.clip((px @ ref_bgr) / ref_norm2, cfg.shadow_scale, 1.15)
    diff = px - scale[..., None] * ref_bgr
    np.square(diff, out=diff)
    perp2 = diff[..., 0] + diff[..., 1] + diff[..., 2]
    mask = perp2 <= cfg.chroma_dist * cfg.chroma_dist
    mask &= _hsv_prior_mask(strip, cfg)
    return strip_top, mask


def _find_run(col, cy, step_up, step_down):
    """Find the contiguous True run closest to cy within [cy - step_up, cy + step_down]."""
    n = len(col)
    lo = max(0, cy - step_up)
    hi = min(n, cy + step_down + 1)
    if lo >= hi:
        return None

    anchor = None
    if 0 <= cy < n and col[cy]:
        anchor = cy
    else:
        hits = col[lo:hi].nonzero()[0]
        if len(hits) == 0:
            return None
        ys = hits + lo
        anchor = int(ys[int(np.argmin(np.abs(ys - cy)))])

    top = anchor
    while top > 0 and col[top - 1]:
        top -= 1
    bot = anchor
    while bot + 1 < n and col[bot + 1]:
        bot += 1
    return top, bot


def _trace_side(mask, strip_top, seed_x, seed_y, side, masks, cfg):
    h_s, w = mask.shape
    min_y = max(strip_top, seed_y - cfg.max_rise)
    max_y = min(strip_top + h_s - 1, seed_y + cfg.max_drop)

    cur_y = float(seed_y)
    accepted_x = seed_x
    gap = 0
    wall_len = 0
    wall_edge = seed_x
    slope_hist = deque([(seed_x, float(seed_y))])

    cx = seed_x + side
    while 0 <= cx < w:
        iy = int(round(cur_y))
        if _is_ignored(masks, cx, iy):
            break

        run = _find_run(mask[:, cx], iy - strip_top, cfg.step_up, cfg.step_down)
        if run is None:
            wall_len = 0
            gap += 1
            if gap > cfg.max_gap:
                break
            cx += side
            continue

        top_y = strip_top + run[0]
        if top_y < min_y or cur_y - top_y > cfg.wall_height:
            # A raised rock step/wall rises contiguously well above the running surface.
            if wall_len == 0:
                wall_edge = accepted_x
            wall_len += 1
            if wall_len >= cfg.wall_confirm:
                return wall_edge
            cx += side
            continue

        if top_y > max_y:
            wall_len = 0
            gap += 1
            if gap > cfg.max_gap:
                break
            cx += side
            continue

        wall_len = 0
        # Reject an abrupt single-step vertical jump onto another layer after a gap.
        if gap > 0 and (top_y < cur_y - cfg.step_up or top_y > cur_y + cfg.step_down):
            gap += 1
            if gap > cfg.max_gap:
                break
            cx += side
            continue

        # Enforce gentle walkable grade over slope_window without 1px speck jitter.
        next_y = 0.5 * cur_y + 0.5 * top_y
        while len(slope_hist) > 1 and abs(cx - slope_hist[0][0]) > cfg.slope_window:
            slope_hist.popleft()
        hx, hy = slope_hist[0]
        dx = abs(cx - hx)
        if dx >= cfg.slope_window and abs(next_y - hy) > cfg.max_slope * dx:
            break

        gap = 0
        cur_y = next_y
        accepted_x = cx
        slope_hist.append((cx, cur_y))
        cx += side

    return accepted_x


def _flat_lip(image, y, ref, masks, cfg):
    """Look for a level bright rim with darker, textured rock directly underneath.

    Evaluate narrow rows in bulk. An isolated bright seam on a stair riser
    cannot bridge a missing stretch of level rim. Fog needs clear rock beyond.
    """
    a, b = y - cfg.lip_band, y + cfg.lip_band + 1
    if a < cfg.wall_height or b + cfg.lip_body_depth > image.shape[0]:
        return None
    strip = image[a:b + 1]
    px = strip.astype(np.float32)
    gray = image[a-cfg.wall_height:b+cfg.lip_body_depth].astype(np.float32).mean(axis=2)
    h = cfg.wall_height
    n = b - a
    ref_lum = ref.mean()
    white = 255.0 - ref
    alpha = np.clip(((px - ref) @ white) / max(float(white @ white), 1.), 0., 1.)
    residual = px - ref - alpha[..., None] * white
    near = (residual * residual).sum(axis=2) <= cfg.chroma_dist ** 2 * 2
    clear = _hsv_prior_mask(strip, cfg) & near
    near &= (alpha <= cfg.fog_max_alpha) | clear
    lip = (gray[h:h+n] + gray[h+1:h+n+1]) * .5
    above = np.minimum.reduce([gray[h-j:h+n-j] for j in range(1, cfg.lip_band+1)])
    body = gray[h+3:]
    count = cfg.lip_body_depth - 2
    avg = cv2.blur(body, (1, count), anchor=(0, 0))[:n]
    var = cv2.blur(body*body, (1, count), anchor=(0, 0))[:n] - avg*avg
    low = cv2.erode(body, np.ones((count,1), np.uint8), anchor=(0,0))[:n]
    fade = 1 - alpha[:-1] * .55
    valid = (near[:-1] & near[1:] & (lip - above >= cfg.lip_edge_step * fade)
             & (lip - low >= cfg.lip_body_drop * fade) & (var >= (cfg.lip_body_std * fade)**2))
    anchored = (valid & clear[:-1] & clear[1:]).any(axis=0)
    solid = (gray[:h] >= cfg.wall_above_ratio * ref_lum).mean(axis=0) >= cfg.wall_above_frac
    # Require a solid, similarly coloured wall, not bright mist.
    solid &= _hsv_prior_mask(image[a-h:a], cfg).mean(axis=0) >= cfg.wall_above_frac
    blocked = cv2.morphologyEx(
        solid.astype(np.uint8)[None], cv2.MORPH_OPEN,
        np.ones((1, 2*cfg.wall_confirm), np.uint8), anchor=(cfg.wall_confirm-1, 0),
    )[0].astype(bool)
    for l, t, r, bot in masks:
        if t < b and bot > a:
            blocked[max(0, l):max(0, r)] = True
    return valid.any(axis=0), anchored, blocked


def _extend_rim(data, start, side, cfg):
    valid, anchored, blocked = (arr[start::side] for arr in data)
    stop = np.flatnonzero(blocked)
    limit = int(stop[0]) if stop.size else len(valid)
    hits = np.r_[0, np.flatnonzero(valid[:limit])]
    gaps = np.flatnonzero(np.diff(hits) > cfg.max_gap + 1)
    if gaps.size:
        limit = hits[gaps[0]] + 1
    a = anchored[:limit]
    streak = np.flatnonzero(a[2:] & a[1:-1] & a[:-2])
    return start + side * int(streak[-1] + 2) if streak.size else start


def rock_span(image, x, y, ignore, options):
    """Return inclusive-left, exclusive-right (left, right) rock span or None."""
    cfg = _parse_settings(options)
    if image is None or getattr(image, "ndim", 0) != 3 or image.shape[2] != 3:
        return None
    h, w = image.shape[:2]
    if h < 4 or w < cfg.min_span:
        return None
    px, py = int(x), int(y)
    if not (0 <= px < w and 0 <= py < h):
        return None

    masks = _normalize_ignore(ignore)
    seed = _find_seed(image, px, py, masks, cfg)
    if seed is None:
        return None
    seed_x, seed_y, ref_bgr, ref_norm2 = seed
    if _is_ignored(masks, px, seed_y):
        return None

    strip_top, mask = _build_material_mask(image, seed_y, ref_bgr, ref_norm2, cfg)
    left = _trace_side(mask, strip_top, seed_x, seed_y, -1, masks, cfg)
    right = _trace_side(mask, strip_top, seed_x, seed_y, 1, masks, cfg) + 1
    if cfg.lip_extend:
        rim = _flat_lip(image, seed_y, ref_bgr, masks, cfg)
        if rim is not None:
            l = _extend_rim(rim, seed_x, -1, cfg)
            r = _extend_rim(rim, seed_x, 1, cfg) + 1
            # Require horizontal evidence across the combined span. A short
            # flat patch on a slope should not replace its longer contour.
            density = rim[0][min(l, left):max(r, right)].mean()
            if l <= px < r and r-l >= cfg.min_span and density >= cfg.lip_min_density:
                left, right = l, r
    if not (0 <= left <= px < right <= w) or right - left < cfg.min_span:
        return None
    return int(left), int(right)
