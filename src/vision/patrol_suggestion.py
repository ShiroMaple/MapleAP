"""Read-only suggestions for the single-platform minimap editor.

The minimap and marker belong to the same sample. No screen-to-world estimate,
previous camera position, cached terrain, saved bounds or runtime input is used.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import cv2
import numpy as np

from src.decision.patrol_bounds import (
    Bounds, MiniSample, _validate_sample, resolve_bounds, validate_bounds,
)


@dataclass(frozen=True)
class Suggestion:
    reason: str
    bounds: Bounds | None = None
    # Lip pixels for a dashed preview. Bounds.y remains the *marker* height.
    path: tuple[tuple[float, float], ...] = ()


def _calibrated(profile_name, cfg):
    if (profile_name != "mscw_classic" or not isinstance(cfg, Mapping)
            or cfg.get("calibration") != profile_name or cfg.get("keyboard_layout") != "classic"):
        return False
    scalars = (
        "header_height", "border_width", "marker_radius", "core_radius",
        "ambiguous_below_px", "underside_max", "contrast_min", "strong_contrast",
        "max_weak_run", "max_vertical_step", "anchor_each_side", "inset_each_side", "min_span",
    )
    pairs = ("foot_offsets", "underside_rows", "lip_range")
    channels = ("core_bgr_min", "core_bgr_max")
    if any(not isinstance(cfg.get(k), (list, tuple)) or len(cfg[k]) != (3 if k in channels else 2)
           for k in pairs + channels):
        return False
    values = [cfg.get(k) for k in scalars] + [n for k in pairs + channels for n in cfg[k]]
    if any(type(n) is not int or not 0 <= n <= 255 for n in values):
        return False
    return (all(a <= b for a, b in zip(cfg["core_bgr_min"], cfg["core_bgr_max"]))
            and all(cfg[k][0] <= cfg[k][1] for k in pairs)
            and 0 < cfg["core_radius"] < cfg["marker_radius"] < cfg["foot_offsets"][0]
            and 0 < cfg["contrast_min"] <= cfg["strong_contrast"]
            and cfg["inset_each_side"] < cfg["anchor_each_side"]
            and cfg["underside_rows"][0] > 0)


def _marked(crop, x, y, cfg):
    """Require a unique intact core in addition to the caller's template match."""
    h, w = crop.shape[:2]
    radius, edge = cfg["marker_radius"], cfg["border_width"]
    if (x - radius < edge or x + radius >= w - edge
            or y - radius < cfg["header_height"] or y + radius >= h - edge):
        return False
    mask = cv2.inRange(crop, tuple(cfg["core_bgr_min"]), tuple(cfg["core_bgr_max"]))
    mask[:cfg["header_height"]] = 0
    r = cfg["core_radius"]
    cores = cv2.erode(mask, np.ones((2*r+1, 2*r+1), np.uint8))
    if not cores[y, x]:
        return False
    cores[y-r:y+r+1, x-r:x+r+1] = 0
    return not cv2.countNonZero(cores)


def _edges(crop, x, y, cfg):
    # Require a lip with dark rows below. A bright marker halo, translucent
    # scenery, or a pale map without this contrast cannot stand in for terrain.
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.int16)
    near, far = cfg["underside_rows"]
    size = len(gray) - far
    under = np.maximum(gray[near:near+size], gray[far:])
    lip = gray[:size]
    contrast = lip - under
    lo, hi = cfg["lip_range"]
    good = ((lip >= lo) & (lip <= hi) & (under <= cfg["underside_max"])
            & (contrast >= cfg["contrast_min"]))
    scores = np.where(good, contrast, 0)
    scores[:cfg["header_height"]] = 0
    scores[len(gray)-cfg["border_width"]:] = 0
    r = cfg["marker_radius"]
    scores[:y+cfg["foot_offsets"][0], x-r:x+r+1] = 0
    return scores


def _trace(scores, x, seed, step, rise, cfg, *, probe=False):
    """Never bridge a missing column. Bound a ramp by the existing Y tolerance."""
    edge = cfg["border_width"]
    stop = scores.shape[1] - edge if step > 0 else edge - 1
    slope = cfg["max_vertical_step"]
    path = []
    row = seed
    last_strong = 0
    for col in range(x + step, stop, step):
        top = max(0, seed - rise, row - slope)
        end = min(len(scores), seed + rise + 1, row + slope + 1)
        window = scores[top:end, col]
        best = int(window.argmax()) + top
        strength = scores[best, col]
        if not strength:
            break
        # A few weak but visible columns may occur on JPEG ramp edges. They
        # must lead to another strong pixel and can never extend an endpoint.
        row = best
        path.append((col, row))
        if strength >= cfg["strong_contrast"]:
            last_strong = len(path)
        if (len(path)-last_strong > cfg["max_weak_run"]
                or probe and last_strong >= cfg["anchor_each_side"]):
            break
    return path[:last_strong]


def suggest_patrol_bounds(
    profile_name: str, sample: MiniSample, settings: Mapping, config: Mapping | None,
) -> Suggestion:
    """Return an editor preview only. No fallback to the width of the map."""
    if not _calibrated(profile_name, config):
        return Suggestion("unsupported_profile")
    cfg = config
    try:
        h, _, px, py, _ = _validate_sample(sample)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return Suggestion("invalid_sample")
    x, y = int(px), int(py)
    if (sample.crop.dtype != np.uint8 or h <= cfg["underside_rows"][1]):
        return Suggestion("invalid_sample")
    if not _marked(sample.crop, x, y, cfg):
        return Suggestion("marker_uncertain")
    try:
        height, width = settings["same_layer_y_px"], settings["min_width_px"]
        if not all(type(n) in (int, float) and math.isfinite(n) and n > 0 for n in (height, width)):
            return Suggestion("bounds_invalid")
        limit = cfg.get("max_trace_rise_px", height)
        if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
            return Suggestion("bounds_invalid")
        rise = int(min(height, limit))
    except (KeyError, TypeError, OverflowError):
        return Suggestion("bounds_invalid")

    scores = _edges(sample.crop, x, y, cfg)
    low, high = cfg["foot_offsets"]
    seeds = scores[y+low:y+high+1, x]
    if not seeds.any():
        return Suggestion("no_support")
    seed = y + low + int(seeds.argmax())
    left = _trace(scores, x, seed, -1, rise, cfg)
    right = _trace(scores, x, seed, 1, rise, cfg)
    inset, anchor = cfg["inset_each_side"], cfg["anchor_each_side"]
    if (min(len(left), len(right)) < anchor
            or len(left) + len(right) - 2*inset < max(width, cfg["min_span"])):
        return Suggestion("too_narrow")

    # A second line close enough to be mistaken for the supporting surface
    # invalidates the suggestion. Adjacent pixels can be one thick lip.
    for alt in range(y + low, min(len(scores), y + high + cfg["ambiguous_below_px"] + 1)):
        if abs(alt - seed) <= 1 or not scores[alt, x]:
            continue
        if all(len(_trace(scores, x, alt, step, rise, cfg, probe=True)) >= anchor for step in (-1, 1)):
            return Suggestion("ambiguous_support")

    pixels = left[::-1] + [(x, seed)] + right
    path = tuple((col + 0.5, row + 0.5) for col, row in pixels[inset:len(pixels)-inset])
    try:
        bounds = resolve_bounds(Bounds(path[0][0], path[-1][0], py, settings["default_tolerance_px"]), settings)
        validate_bounds(sample, bounds, settings)
    except (KeyError, TypeError, ValueError, OverflowError):
        return Suggestion("bounds_invalid")
    return Suggestion("suggested", bounds, path)
