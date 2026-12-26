"""Extend a single platform span along a continuous gentle visual grade."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class GradeSettings:
    contrast: int
    window: int
    votes: int
    band: int
    step_y: int
    max_gap: int
    max_slope: float
    surface_rows: int
    surface_dist: float
    min_rise: int

    def __post_init__(self):
        int_fields = ("contrast", "window", "votes", "band", "step_y", "max_gap",
                      "surface_rows", "min_rise")
        for name in int_fields:
            if type(getattr(self, name)) is not int:
                raise ValueError(f"Invalid grade setting {name}")
        for name in ("max_slope", "surface_dist"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Invalid grade setting {name}")
        if (not 1 <= self.contrast <= 255 or self.window < 3
                or not 1 <= self.votes <= self.window or self.band < 1
                or self.step_y < 1 or not 0 <= self.max_gap < self.window
                or not 0 < self.max_slope <= 1.0 or self.surface_rows < 1
                or self.surface_dist <= 0 or self.min_rise < 1):
            raise ValueError("Invalid grade settings")


def _parse_settings(options):
    if isinstance(options, GradeSettings):
        return options
    if not isinstance(options, dict):
        raise ValueError("Grade options must be a mapping or GradeSettings")
    return GradeSettings(**options)


def _normalize_ignore(ignore):
    if not ignore:
        return ()
    return tuple((int(l), int(t), int(r), int(b)) for l, t, r, b in ignore)


def _is_masked(masks, cx, cy):
    return any(l <= cx < r and t <= cy < b for l, t, r, b in masks)


def _estimate_seed(image, y, x0, x1, side, masks, cfg):
    # The sky and a dark prop can trade places immediately above the ground.
    # Follow the material *below* a strong edge, independent of its polarity.
    lo = max(1, y-cfg.band)
    hi = min(len(image)-1-cfg.surface_rows, y+cfg.band)
    strip = image[lo-1:hi+2, x0:x1].astype(np.int16)
    strength = np.abs(strip[2:]-strip[:-2]).max(axis=2)
    ys, xs = np.nonzero(strength >= cfg.contrast)
    if len(xs) < cfg.votes:
        return None
    order = np.lexsort((-strength[ys, xs], np.abs(ys+lo-y), xs))
    first = order[np.r_[True, np.diff(xs[order]) != 0]]
    xs, ys = xs[first]+x0, ys[first]+lo
    for l, t, r, b in masks:
        if np.any((xs >= l) & (xs < r) & (ys < b) & (ys+cfg.surface_rows >= t)):
            return None
    below = image[ys[:, None]+np.arange(1, cfg.surface_rows+1), xs[:, None]]
    samples = np.median(below, axis=1)
    ref = np.median(samples, axis=0)
    keep = np.linalg.norm(samples-ref, axis=1) <= cfg.surface_dist
    xs, ys = xs[keep], ys[keep]
    if len(xs) < cfg.votes:
        return None
    if side < 0:
        xs, ys = xs[::-1], ys[::-1]
    edge = x1-1 if side > 0 else x0
    if abs(edge-xs[-1]) > cfg.max_gap:
        return None
    return round(float(np.median(ys[-cfg.max_gap-1:]))), ref


def _trace_side(image, y, bound_x, side, masks, cfg):
    h, w = image.shape[:2]
    x0, x1 = (bound_x - cfg.window, bound_x) if side > 0 else (bound_x, bound_x + cfg.window)
    seed = _estimate_seed(image, y, x0, x1, side, masks, cfg)
    if seed is None:
        return bound_x
    tip_y, ref_bgr = seed

    cur_y = tip_y
    seg_start_y = float(tip_y)
    seg_ys = [float(tip_y)]
    accepted = bound_x
    cx = bound_x if side > 0 else bound_x - 1
    gap = 0
    seg_len = 0
    seg_hits = []
    tip_span = cfg.max_gap + 1

    while 0 <= cx < w:
        if _is_masked(masks, cx, cur_y):
            break
        lo = max(1, cur_y - cfg.step_y)
        hi = min(h - 1 - cfg.surface_rows, cur_y + cfg.step_y)
        if lo > hi:
            break
        col = image[lo-1:hi+2, cx].astype(np.int16)
        proj = np.abs(col[2:]-col[:-2]).max(axis=1)
        best = None
        for i in range(len(proj)):
            val = float(proj[i])
            if val < cfg.contrast:
                continue
            yy = lo + i
            if _is_masked(masks, cx, yy):
                continue
            below = image[yy+1:yy+1+cfg.surface_rows, cx]
            if cfg.surface_rows == 3:
                below = np.sort(below, axis=0)[1]
            else:
                below = np.median(below, axis=0)
            delta = below - ref_bgr
            if delta @ delta > cfg.surface_dist**2:
                continue
            key = (abs(yy - cur_y), -val)
            if best is None or key < best[0]:
                best = (key, yy)

        seg_len += 1
        if best is not None:
            cur_y = best[1]
            gap = 0
            seg_hits.append((cx, cur_y))
        else:
            gap += 1
            if gap > cfg.max_gap:
                break

        if seg_len == cfg.window:
            if len(seg_hits) < cfg.votes:
                break
            tail = seg_hits[-min(tip_span, len(seg_hits)):]
            end_y = float(np.median([p[1] for p in tail]))
            if abs(end_y - seg_start_y) / seg_len > cfg.max_slope:
                break
            last_x = seg_hits[-1][0]
            accepted = last_x + 1 if side > 0 else last_x
            seg_ys.append(float(np.median([p[1] for p in seg_hits])))
            seg_start_y = end_y
            seg_len = 0
            seg_hits = []

        cx += side

    if accepted == bound_x or max(seg_ys) - min(seg_ys) < cfg.min_rise:
        return bound_x
    return accepted


def _grade_end(image, y, edge, side, masks, cfg):
    # A nameplate or foliage can spoil the seed just inside the span. Try
    # the adjacent window only if the top edge runs continuously through it.
    end = _trace_side(image, y, edge, side, masks, cfg)
    if abs(end-edge) >= cfg.window*2:
        return end
    outside = edge+side*(cfg.window+cfg.max_gap)
    if not 0 <= outside <= image.shape[1]:
        return edge
    lo, hi = sorted((outside, edge))
    step = cfg.step_y
    if y <= step or y+step+1 >= len(image):
        return edge
    strip = image[y-step-1:y+step+2, lo:hi].astype(np.int16)
    strength = np.abs(strip[2:]-strip[:-2]).max(axis=2)
    cols = (strength >= cfg.contrast).any(axis=0)
    if (cols.sum() < cfg.votes or np.diff(np.flatnonzero(np.r_[True, cols, True])).max() > cfg.max_gap+1
            or any(l < hi and r > lo and t <= y+step and b > y-step for l, t, r, b in masks)):
        return edge
    inner = image[y+1, edge-cfg.window:edge] if side > 0 else image[y+1, edge:edge+cfg.window]
    if np.linalg.norm(np.median(inner, axis=0)-np.median(image[y+1, lo:hi], axis=0)) > cfg.surface_dist:
        return edge
    for start in (edge+side*cfg.window, outside):
        extension = _trace_side(image, y, start, side, masks, cfg)
        if abs(extension-start) >= cfg.window*2:
            return extension
    return edge


def extend_grade(image, x, y, span, ignore, options):
    """Extend a single-platform span along a coherent gentle slope, or keep span."""
    cfg = _parse_settings(options)
    if (image is None or getattr(image, "ndim", 0) != 3 or image.shape[2] != 3
            or not span or len(span) != 2):
        return span
    h, w = image.shape[:2]
    left, right = int(span[0]), int(span[1])
    x, y = int(x), int(y)
    if (not 0 <= left <= x < right <= w
            or right - left < cfg.window
            or not 1 <= y < h - 1 - cfg.surface_rows):
        return span
    masks = _normalize_ignore(ignore)
    new_left = _grade_end(image, y, left, -1, masks, cfg)
    new_right = _grade_end(image, y, right, 1, masks, cfg)
    if new_left == left and new_right == right:
        return span
    return new_left, new_right
