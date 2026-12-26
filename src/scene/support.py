"""Infer a visible horizontal support at the player's feet, without a map."""
from collections import deque
from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np

from src.scene.aggregate import Platform


@dataclass(frozen=True)
class SupportSettings:
    plate_offset: int
    contrast: int
    window: int
    votes: int
    bridge: int
    min_span: int
    settle_frames: int
    history: int

    def __post_init__(self):
        if (any(type(v) is not int or v < 1 for v in vars(self).values())
                or self.votes > self.window or self.contrast > 255
                or self.settle_frames > self.history or self.window > self.min_span
                or self.bridge >= self.min_span):
            raise ValueError("Invalid horizontal support settings")


class Support:
    def __init__(self, settings, ignore):
        self.cfg = SupportSettings(**settings)
        self.ignore = ignore
        self.bounds = deque(maxlen=self.cfg.history)
        self.level = None
        self.abrupt = False

    def span(self, image, x, y):
        cfg = self.cfg
        if not 2 <= y < image.shape[0]-2 or image.shape[1] < cfg.min_span:
            return None
        # A narrow band accommodates antialiasing. Require a coherent horizontal
        # step too, so high-frequency noise cannot vote itself into a floor.
        band = image[y-2:y+3].astype(np.int16)
        step = band[2:]-band[:-2]
        contrast = np.abs(step).max(axis=(0, 2)) > cfg.contrast
        valid = np.ones_like(contrast)
        for l, t, r, b in self.ignore:
            if t <= y < b:
                valid[max(0, l):r] = False
        count = np.convolve(contrast & valid, np.ones(cfg.window), 'same')
        mask = (count >= cfg.votes).astype(np.uint8)
        mask = cv2.morphologyEx(mask[None], cv2.MORPH_CLOSE,
                                np.ones((1, cfg.bridge), np.uint8))[0].astype(bool) & valid
        if not mask[x]:
            return None
        gaps = np.flatnonzero(~np.r_[False, mask, False])
        index = np.searchsorted(gaps, x+1)
        left, right = int(gaps[index-1]), int(gaps[index]-1)
        if right-left < cfg.min_span:
            return None
        # A sustained change in one direction distinguishes a ledge from noise.
        signed = step[:, left:right].mean(axis=2)
        smooth = cv2.blur(signed, (cfg.window, 1))
        if np.max((np.abs(smooth) > cfg.contrast).sum(axis=1)) < cfg.votes:
            return None
        return left, right

    def _surface(self, image, x, y, offset):
        return self.span(image, x, y), y-offset[1]

    def update(self, image, player, offset):
        # Collect fresh visual support during the impulse cooldown, but never
        # publish it until both the motion and floor checks have settled.
        abrupt = player["state"] == "abrupt"
        if abrupt and not self.abrupt:
            self.bounds.clear()
        self.abrupt = abrupt
        if not player["screen"]:
            self.bounds.clear()
            return None
        x, y = player["screen"]
        y -= self.cfg.plate_offset
        dx, dy = offset
        span, level = self._surface(image, x, y, offset)
        if level != self.level:
            self.bounds.clear()
            self.level = level
        if not span:
            self.bounds.clear()
            return None
        left, right = span
        if self.bounds and not self.bounds[-1][0] <= x-dx < self.bounds[-1][1]:
            self.bounds.clear()
        self.bounds.append((left-dx, right-dx))
        if abrupt or len(self.bounds) < self.cfg.settle_frames:
            return None
        l, r = (round(median(values))+dx for values in zip(*self.bounds))
        l, r = max(l, 0), min(r, image.shape[1])
        if l < x < r and r-l >= self.cfg.min_span:
            return Platform(l, r, x, y)
        return None


class TexturedSupport(Support):
    """Bound a repeated floor texture by observed tiles, never by extrapolation."""

    def __init__(self, original, options, tile):
        super().__init__(vars(original.cfg), original.ignore)
        self.options, self.tile = options, tile

    def span(self, image, x, y):
        c = self.options
        top = y - c["offset"]
        h, w = self.tile.shape
        a, b = c["shadow"]
        if not 0 <= x < image.shape[1] or image.shape[1] < w:
            return None
        if top < 0 or y+b > len(image) or top+h > len(image):
            return super().span(image, x, y)
        depth = min(c.get("search_down", 0), len(image)-max(top+h, y+b))
        strip = cv2.cvtColor(image[top:top+h+depth], cv2.COLOR_BGR2GRAY)
        matches = cv2.matchTemplate(strip, self.tile, cv2.TM_CCOEFF_NORMED)
        # Vote for one common tile baseline; never merge peaks from different levels.
        shift = int(np.argmax((matches >= c["score"]).sum(axis=1)))
        scores = matches[shift]
        peaks = np.flatnonzero((scores >= c["score"]) &
                               (scores == cv2.dilate(scores[None], np.ones((1, w), np.uint8))[0]))
        if len(peaks) < 2:
            return super().span(image, x, y)
        shadow = cv2.cvtColor(image[y+shift+a:y+shift+b], cv2.COLOR_BGR2GRAY)
        dark = (shadow <= c["max_gray"]).mean(axis=0) >= c["min_dark_fraction"]
        for l, t, r, bottom in self.ignore:
            if t <= y < bottom:
                dark[l:r] = False
        if not dark[x]:
            return super().span(image, x, y)
        gaps = np.flatnonzero(~np.r_[False, dark, False])
        i = np.searchsorted(gaps, x+1)
        lo, hi = gaps[i-1], gaps[i]-1
        peaks = peaks[(peaks >= lo) & (peaks+w <= hi)]
        steps = np.diff(peaks)
        breaks = np.flatnonzero((steps % c["pitch"] != 0) |
                                (steps > c["pitch"] * c["max_tiles"])) + 1
        for group in np.split(peaks, breaks):
            if len(group) >= 2 and group[0] <= x < group[-1]+w:
                return int(group[0]), int(group[-1]+w)
        return None


class RampSupport(Support):
    """Join two observed flats only at a matching incline under the player."""

    def __init__(self, original, options, tile):
        super().__init__(vars(original.cfg), original.ignore)
        self.original, self.options = original, options
        if "settle_frames" in options:
            self.cfg = SupportSettings(**{**vars(original.cfg), "settle_frames": options["settle_frames"]})
        self.surface = None
        self.levels = None
        start, end = options["run"]
        a, b = options["anchors"]
        if not (a < start < end < b and 0 < options["score"] <= 1 and options["detail_gain"] > 0
                and 0 <= options["tolerance"] < options["rise"]):
            raise ValueError("Invalid ramp calibration")
        self.tile = self._detail(tile)

    def _detail(self, gray):
        # Suppress broad changes in cave lighting and foreground occlusion.
        gain = self.options["detail_gain"]
        return cv2.addWeighted(gray, gain, cv2.GaussianBlur(gray, (5, 5), 0), -gain, 128)

    def span(self, image, x, y):
        # Rope and landing probes must continue to see individual flat spans.
        return self.original.span(image, x, y)

    def ramp_span(self, image, x, y, offset=(0, 0)):
        """Read-only current-frame ramp span; never mutates state or flat span()."""
        ramp = self._ramp(image, x, y, offset)
        if ramp is None:
            return None
        return ramp[0], ramp[1]

    def update(self, image, player, offset):
        self.levels = self.surface = None
        return super().update(image, player, offset)

    def _surface(self, image, x, y, offset):
        ramp = self._ramp(image, x, y, offset)
        if ramp is None:
            return super()._surface(image, x, y, offset)
        left, right, origin, top = ramp
        dx, dy = offset
        self.levels = top-dy, top-dy+self.options["rise"]
        start, end = self.options["run"]
        self.surface = (left-dx, right-dx, origin+start-dx, origin+end-dx,
                        top-dy, self.options["rise"])
        # Settle on the same world feature while preserving actual combat height.
        return (left, right), (origin-dx, top-dy)

    def _ramp(self, image, x, y, offset=(0, 0)):
        c = self.options
        rise, pad = c["rise"], c["tolerance"]
        height, width = self.tile.shape
        lo = max(0, y-rise-c["top"]-pad)
        hi = min(len(image), y-c["top"]+height+pad)
        if hi-lo < height or image.shape[1] < width:
            return None
        gray = cv2.cvtColor(image[lo:hi], cv2.COLOR_BGR2GRAY)
        scores = cv2.matchTemplate(self._detail(gray), self.tile, cv2.TM_CCOEFF_NORMED)
        _, score, _, (origin, row) = cv2.minMaxLoc(scores)
        top = lo+row+c["top"]
        # A partly occluded tile must match the previous world anchor exactly.
        continuing = self.bounds and self.level == (origin-offset[0], top-offset[1])
        cutoff = c.get("occluded_score", c["score"]) if continuing else c["score"]
        if score < cutoff:
            return None
        start, end = c["run"]
        expected = top+rise*min(1, max(0, (x-origin-start)/(end-start)))
        if abs(y-expected) > pad:
            return None
        a, b = (origin+v for v in c["anchors"])
        if not 0 <= a < b < image.shape[1]:
            return None
        left = self.span(image, a, top)
        right = self.span(image, b, top+rise)
        if (not left or not right or left[1] < origin+start-pad or right[0] > origin+end+pad
                or not left[0] < x < right[1]):
            return None
        lo, hi = left[0], right[1]
        for l, t, r, bottom in (*self.ignore, *c.get("occlusions", [])):
            if t > top+rise or bottom <= top:
                continue
            if r <= a:
                lo = max(lo, r)
            elif l >= b:
                hi = min(hi, l)
            else:
                return None
        if lo < x < hi:
            return lo, hi, origin, top
        return None


class TileRunSupport(Support):
    """Extend a clipped edge only along adjacent visible tiles in the same row."""

    def __init__(self, original, options, tile):
        super().__init__(vars(original.cfg), original.ignore)
        self.original, self.options = original, options
        self.tiles = tile if isinstance(tile, list) else [tile]
        if (not self.tiles or len({t.shape for t in self.tiles}) != 1
                or options["min_tiles"] < 2 or not 0 < options["score"] <= 1):
            raise ValueError("Invalid floor tile calibration")

    def span(self, image, x, y):
        base = self.original.span(image, x, y)
        run = self.tile_span(image, x, y)
        if run and (not base or run[1]-run[0] > base[1]-base[0]):
            return run
        return base

    def tile_span(self, image, x, y):
        c = self.options
        h, w = self.tiles[0].shape
        lo = y+c["offset"]-c["slop"]
        hi = lo+h+2*c["slop"]
        if lo < 0 or hi > len(image) or image.shape[1] < w*c["min_tiles"]:
            return None
        band = cv2.cvtColor(image[lo:hi], cv2.COLOR_BGR2GRAY)
        scores = np.maximum.reduce([cv2.matchTemplate(band, t, cv2.TM_CCOEFF_NORMED)
                                    for t in self.tiles])
        for l, t, r, b in self.ignore:
            if t < hi and b > lo:
                scores[:, max(0, l-w+1):r] = 0
        # A partly occluded tile can shift its local peak. Check the exact
        # pitch from a strong anchor instead of moving the entire grid.
        best = None
        for row in scores:
            for start in np.flatnonzero(row >= c.get("anchor_score", c["score"])):
                left, right = start, start+w
                while left >= w and row[left-w] >= c["score"]:
                    left -= w
                while right < len(row) and row[right] >= c["score"]:
                    right += w
                if left <= x < right and right-left >= c["min_tiles"]*w:
                    if not best or right-left > best[1]-best[0]:
                        best = int(left), int(right)
        return best
