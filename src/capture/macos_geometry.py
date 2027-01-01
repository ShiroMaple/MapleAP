"""Verify the geometry of a slightly resampled MSCW window before reading it.

No platform APIs here so the exact capture transform can also run on saved frames.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.core.game_profiles import game_version


def _get(profile, path):
    # ConfigManager.get copies just this subtree. Offline readers use a profile dict.
    if not isinstance(profile, dict):
        return profile.get(path)
    for key in path.split("."):
        profile = profile[key]
    return profile


def _matches(frame, anchor, expected, cfg):
    x, y, w, h = anchor["box"]
    rows = anchor["rows"]
    radius = cfg["search_radius"]
    if (not 0 < w <= 32 or len(rows) != h or h <= 0 or radius <= 0
            or min(x, y) < radius or x + w + radius > frame.shape[1]
            or y + h + radius > frame.shape[0]
            or any(type(row) is not int or not 0 <= row < 1 << w for row in rows)):
        return False
    bits = np.arange(w - 1, -1, -1, dtype=np.uint32)
    mask = ((np.asarray(rows, np.uint32)[:, None] >> bits) & 1).astype(np.uint8) * 255
    if mask.max() == mask.min():
        return False
    patch = frame[y-radius:y+h+radius, x-radius:x+w+radius]
    scores = cv2.matchTemplate(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), mask, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (px, py) = cv2.minMaxLoc(scores)
    if (px - radius, py - radius) != expected or peak < cfg["min_score"]:
        return False
    scores[py, px] = -1
    return peak - float(scores.max()) >= cfg["min_margin"]


def _remove_hp_bleed(aligned, dw, profile):
    """Keep a resampled red edge from adding a column at the HP stop threshold.

    The calibrated bar is left of centre. A one-pixel width change mixes each
    source pixel with its left (+1) or right (-1) neighbour. Undo that fraction
    only where it *reduces* red excess; never paint in a new positive reading.
    """
    height, width = aligned.shape[:2]
    box = _get(profile, "vision.health_bar.hp_box")
    x, y, w, h = (int(v * dim) for v, dim in zip(box, (width, height, width, height), strict=True))
    if abs(dw) != 1 or not (0 < x < x+w < width / 2 and 0 <= y < y+h <= height):
        raise ValueError("Uncalibrated HP geometry")
    bar = aligned[y:y+h, x:x+w]
    neighbour = aligned[y:y+h, x-dw:x+w-dw]
    fraction = (np.arange(x, x+w, dtype=np.float32) + .5)[:, None] / (width + dw)
    estimate = ((bar - fraction * neighbour) / (1 - fraction)).round().clip(0, 255).astype(np.uint8)

    def red(pixels):
        return pixels[..., 2].astype(np.int16) - np.maximum(pixels[..., 0], pixels[..., 1])

    lower = red(estimate) < red(bar)
    bar[lower] = estimate[lower]


def normalize_frame(frame, profile):
    """Only undo confirmed full-window scaling. Leave unknown geometry to existing guards."""
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
            or frame.dtype != np.uint8):
        return frame
    try:
        if _get(profile, "game_version") != "mscw" or game_version(_get(profile, "profile_name")) != "mscw":
            return frame
        width, height = _get(profile, "vision.detection.mob_appearance.frame_size")
        dw, dh = frame.shape[1] - width, frame.shape[0] - height
        if not dw and not dh:
            return frame
        cfg = _get(profile, "vision.macos_geometry")
        max_x, max_y = cfg["max_delta"]
        if (abs(dw) > max_x or abs(dh) > max_y or not 0 < cfg["min_score"] <= 1
                or not 0 < cfg["min_margin"] <= 1):
            return frame
        # A padded edge, translated HUD or ambiguous match is not proof of scaling.
        # Neither the current HP nor MP colour is an alignment signal.
        offsets = {"top_left": (0, 0), "bottom_left": (0, dh), "bottom_right": (dw, dh)}
        if not all(_matches(frame, cfg[key], shift, cfg) for key, shift in offsets.items()):
            return frame
        # Do not blur the minimap signature, text or colour boundaries again.
        aligned = cv2.resize(frame, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
        if dw:
            _remove_hp_bleed(aligned, dw, profile)
        return aligned
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, cv2.error):
        return frame
