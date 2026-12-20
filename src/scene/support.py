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
        if y-dy != self.level:
            self.bounds.clear()
            self.level = y-dy
        span = self.span(image, x, y)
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
