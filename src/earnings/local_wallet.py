"""A user-reviewed inventory label and number field, independent of built-in fonts.

Only masks for the selected label and individual digits survive calibration.
The reader never scans disk, reuses an old balance, or searches for similar
looking numbers. An absent, duplicate or obscured label invalidates this sample.
"""
from __future__ import annotations

from hashlib import sha256
import json

import cv2
import numpy as np

from .reader import _MissingInventory


def _identity(cfg):
    layout = {k: cfg[k] for k in ("calibration", "keyboard_layout", "frame_size", "local_wallet")}
    return sha256(json.dumps(layout, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _bounds(box, size, limits):
    if not isinstance(box, (tuple, list)) or len(box) != 4 or any(type(x) is not int for x in box):
        raise ValueError("inventory")
    x, y, w, h = box
    if (x < 0 or y < 0 or x+w > size[0] or y+h > size[1]
            or not limits[0] <= w <= limits[2] or not limits[1] <= h <= limits[3]):
        raise ValueError("inventory")
    return x, y, w, h


def _contrast(image, minimum):
    """Determine polarity from the paper surrounding the selection."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cut = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]
    dark = gray <= cut
    if not dark.any() or dark.all():
        raise ValueError("inventory")
    lo, hi = map(int, (np.median(gray[dark]), np.median(gray[~dark])))
    if hi-lo < minimum:
        raise ValueError("inventory")
    return [lo, hi] if dark.mean() < .5 else [hi, lo]


def _ink(gray, palette):
    pen, paper = palette
    cut = (pen+paper)//2
    return gray <= cut if pen < paper else gray > cut


def _encode(mask):
    return np.packbits(mask).tobytes().hex()


def _decode(token, h, w):
    if type(token) is not str or len(token) != 2*((h*w+7)//8):
        raise ValueError("storage")
    mask = np.unpackbits(np.frombuffer(bytes.fromhex(token), np.uint8))[:h*w].reshape(h, w)
    if _encode(mask) != token or not mask.any() or w > 1 and mask.all():
        raise ValueError("storage")
    return mask


def _parts(mask, limits):
    """Split at blank columns, accepting a short separator only at a thousands boundary."""
    if mask[[0, -1]].any() or mask[:, [0, -1]].any():
        raise ValueError("digit_shape")
    edges = np.flatnonzero(np.diff(mask.any(axis=0).astype(np.int8))) + 1
    if not 2 <= len(edges) <= 32:
        raise ValueError("digit_shape")
    parts, commas, height = [], [], None
    for start, end in edges.reshape(-1, 2):
        cell = mask[:, start:end]
        rows = np.flatnonzero(cell.any(axis=1))
        top, bottom = int(rows[0]), int(rows[-1])+1
        if bottom-top < limits["min_digit_height"] and height and top >= height[0]+(height[1]-height[0])//2:
            commas.append(len(parts))
            continue
        height = height or (top, bottom)
        if (height != (top, bottom) or not limits["min_digit_height"] <= bottom-top <= limits["max_digit_height"]
                or end-start > limits["max_digit_height"] or end-start < 1):
            raise ValueError("digit_shape")
        parts.append((int(end-start), _encode(cell[top:bottom])))
    if not parts or len(parts) > 12 or commas and commas != sorted(range(len(parts)-3, 0, -3)):
        raise ValueError("digit_shape")
    return height[1]-height[0], tuple(parts)


class LocalWallet:
    def __init__(self, cfg, data, *, draft=False):
        self.limits = cfg["local_wallet"]
        if (not isinstance(data, dict)
                or set(data) != {"version", "profile", "calibration", "anchor", "balance", "digits", "height"}
                or type(data["version"]) is not int or data["version"] != 2 or data["profile"] != cfg["calibration"]
                or data["calibration"] != _identity(cfg)):
            raise ValueError("storage")
        self.data = data
        if not isinstance(data["anchor"], list) or not isinstance(data["balance"], list):
            raise ValueError("storage")
        title, self.colors, label = data["anchor"]
        field, self.palette = data["balance"]
        self.anchor = _bounds(title, cfg["frame_size"], self.limits["anchor_size"])
        self.field = _bounds(field, cfg["frame_size"], self.limits["balance_size"])
        x, y, w, h = self.anchor
        bx, by, bw, bh = self.field
        if x < bx+bw and x+w > bx and y < by+bh and y+h > by:
            raise ValueError("inventory")
        self.shape = (bh, bw, 3)
        self.offset = (bx-x, by-y)
        for palette in (self.colors, self.palette):
            if (not isinstance(palette, list) or len(palette) != 2
                    or any(type(v) is not int or not 0 <= v <= 255 for v in palette)
                    or abs(palette[0]-palette[1]) < self.limits["min_contrast"]):
                raise ValueError("storage")
        self.mask = _decode(label, h, w)
        if self.mask.sum() < self.limits["min_anchor_pixels"]:
            raise ValueError("inventory")
        self.row = int(np.argmax(np.count_nonzero(np.diff(self.mask, axis=1), axis=1)))
        bits = self.mask[self.row]
        self.probes = [np.packbits(bits[i:]).tobytes()[:(w-i)//8] for i in range(8)]
        self.height = data["height"]
        digits = data["digits"]
        if (type(self.height) is not int or not self.limits["min_digit_height"] <= self.height <= self.limits["max_digit_height"]
                or not isinstance(digits, dict) or not digits and not draft):
            raise ValueError("storage")
        self.digits = {}
        for name, (width, token) in digits.items():
            if (name not in tuple("0123456789") or type(width) is not int
                    or not 1 <= width <= self.limits["max_digit_height"] or (width, token) in self.digits):
                raise ValueError("storage")
            mask = _decode(token, self.height, width)
            if not mask.any(axis=0).all() or not mask.any(axis=1).all():
                raise ValueError("storage")
            self.digits[width, token] = name

    @classmethod
    def from_review(cls, cfg, data):
        try:
            return cls(cfg, data)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError, IndexError):
            return None

    @classmethod
    def select(cls, cfg, frame, regions):
        limits = cfg["local_wallet"]
        parts = []
        for region, name in zip(regions, ("anchor_size", "balance_size"), strict=True):
            x, y, w, h = _bounds(region, cfg["frame_size"], limits[name])
            crop = frame[y:y+h, x:x+w]
            palette = _contrast(crop, limits["min_contrast"])
            mask = _ink(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), palette)
            parts.append((list(region), palette, mask))
        box, colors, label = parts[0]
        field, palette, number = parts[1]
        height, _ = _parts(number, limits)
        data = dict(version=2, profile=cfg["calibration"], calibration=_identity(cfg),
                    anchor=[box, colors, _encode(label)], balance=[field, palette], height=height, digits={})
        return cls(cfg, data, draft=True)

    def prepare(self, frame):
        """Search a packed row at each pixel alignment, then verify the entire label."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ink = _ink(gray, self.colors)
        packed = np.packbits(ink, axis=1)
        raw = packed.tobytes()
        w, h = self.mask.shape[1], self.mask.shape[0]
        bh, bw, _ = self.shape
        chosen = None
        attempts = 0
        invalid = np.zeros(self.shape, np.uint8)
        for offset, probe in enumerate(self.probes):
            pos = 0
            while (hit := raw.find(probe, pos)) >= 0:
                pos = hit + 1
                attempts += 1
                if attempts > 128:
                    return invalid
                y, x = divmod(hit, packed.shape[1])
                x, y = x*8-offset, y-self.row
                if x < 0 or y < 0 or not np.array_equal(ink[y:y+h, x:x+w], self.mask):
                    continue
                x, y = x+self.offset[0], y+self.offset[1]
                if chosen is not None or x < 0 or y < 0 or x+bw > frame.shape[1] or y+bh > frame.shape[0]:
                    return invalid
                chosen = frame[y:y+bh, x:x+bw]
        return invalid if chosen is None else chosen.copy()

    def cells(self, crop):
        if not crop.any():
            raise _MissingInventory("inventory")
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        mask = _ink(gray, self.palette)
        if np.max(np.abs(gray[~mask].astype(np.int16)-self.palette[1]), initial=0) > self.limits["max_background_error"]:
            raise ValueError("digit_shape")
        h, cells = _parts(mask, self.limits)
        if h != self.height:
            raise ValueError("digit_shape")
        return cells

    def read(self, crop):
        text = "".join(self.digits[c] for c in self.cells(crop))
        value = int(text)
        if str(value) != text:
            raise ValueError("digit_shape")
        return value
