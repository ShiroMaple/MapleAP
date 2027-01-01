"""Fixed-scale camera translation and independent nameplate motion, in source pixels."""
from dataclasses import dataclass
from math import hypot, isfinite

import cv2
import numpy as np


@dataclass(frozen=True)
class MotionSettings:
    ignore_rects: list
    max_step_px: float
    inlier_px: float
    consensus: float
    plate_size: list
    plate_score: float
    plate_margin: float
    search_px: int
    walk_px_sec: float
    impulse_px_sec: float
    rise_px_sec: float
    settle_sec: float
    support: dict | None = None

    def __post_init__(self):
        if (len(self.plate_size) != 2 or any(type(v) is not int or v <= 0 for v in self.plate_size)
                or not all(isfinite(v) and v > 0 for v in (self.max_step_px, self.inlier_px,
                         self.search_px, self.walk_px_sec, self.impulse_px_sec, self.rise_px_sec, self.settle_sec))
                or not .5 < self.consensus <= 1 or not 0 < self.plate_score <= 1
                or not 0 < self.plate_margin < 1 or self.walk_px_sec >= self.impulse_px_sec):
            raise ValueError("Invalid motion settings")


class Camera:
    """One vote per spatial cell. The winning translation must span both axes."""

    def __init__(self, cfg, studio):
        self.cfg = cfg
        self.area = studio["area"]
        self.ignore = studio.get("ignore_rects", []) + cfg.ignore_rects
        self.previous = None

    def inspect(self, gray, boxes=(), reset=False):
        h, w = gray.shape
        mask = np.zeros_like(gray)
        x, y, r, b = self.area
        mask[y:b, x:r] = 255
        for l, t, r, b in [*self.ignore, *boxes]:
            mask[max(t, 0):max(b, 0), max(l, 0):max(r, 0)] = 0
        previous = self.previous
        self.previous = gray, mask
        if reset or previous is None:
            return "reference", (0, 0), 0.
        old, valid = previous
        points = cv2.goodFeaturesToTrack(old, 320, .01, 10, mask=valid)
        unknown = "uncertain", (0, 0), 0.
        if points is None or len(points) < 12:
            return unknown
        moved, found, err = cv2.calcOpticalFlowPyrLK(old, gray, points, None)
        back, returned, _ = cv2.calcOpticalFlowPyrLK(gray, old, moved, None)
        start, end = points[:, 0], moved[:, 0]
        ok = (found[:, 0] & returned[:, 0]).astype(bool) & (err[:, 0] < 25)
        ok &= np.linalg.norm(back[:, 0]-start, axis=1) <= self.cfg.inlier_px
        xx, yy = np.rint(end).astype(int).T
        ok &= (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        ok &= mask[yy.clip(0, h-1), xx.clip(0, w-1)] != 0
        if ok.sum() < max(12, len(points)*.25):
            return unknown
        cells = (start[ok] * [6/w, 4/h]).astype(int)
        delta = (end-start)[ok]
        votes, keys = [], []
        for key in np.unique(cells, axis=0):
            samples = delta[(cells == key).all(axis=1)]
            if len(samples) >= 2:
                votes.append(np.median(samples, axis=0))
                keys.append(key)
        if len(votes) < 4:
            return unknown
        votes = np.array(votes)
        center = np.median(votes, axis=0)
        agree = np.linalg.norm(votes-center, axis=1) <= self.cfg.inlier_px
        confidence = float(agree.mean())
        if confidence < self.cfg.consensus or agree.sum() < 4 or np.min(np.ptp(np.array(keys)[agree], axis=0)) < 1:
            return unknown
        shift = np.median(votes[agree], axis=0)
        if np.linalg.norm(shift) > self.cfg.max_step_px:
            return unknown
        dx, dy = map(round, map(float, shift))
        return ("shift" if dx or dy else "stable"), (dx, dy), round(confidence, 3)


class Nameplate:
    """Lock a manually indicated glyph patch. Never learn a replacement from a prediction."""

    def __init__(self, gray, center, cfg, glyph_min, *, calibrated=None):
        self.cfg, self.glyph_min = cfg, glyph_min
        self.center = tuple(map(round, center))
        self.size = cfg.plate_size
        if calibrated is None:
            l, t, r, b = self.box()
            if l < 0 or t < 0 or r > gray.shape[1] or b > gray.shape[0]:
                raise ValueError("Nameplate outside recording")
            self.template = self.glyphs(gray[t:b, l:r])
        else:
            # A stationary session already verified this exact character at startup.
            # Never learn a clipped name, a pet label or portal pixels at reseed.
            if calibrated.shape[::-1] != tuple(self.size) or calibrated.dtype != np.uint8:
                raise ValueError("Nameplate calibration mismatch")
            self.template = calibrated
        if not np.std(self.template):
            raise ValueError("No nameplate contrast")

    def box(self):
        w, h = self.size
        l, t = self.center[0]-w//2, self.center[1]-h//2
        return [l, t, l+w, t+h]

    def glyphs(self, gray):
        return cv2.inRange(gray, self.glyph_min, 255)

    def locate(self, gray, delta):
        l, t, r, b = self.box()
        radius = self.cfg.search_px
        dx, dy = delta
        x, y = max(0, l+dx-radius), max(0, t+dy-radius)
        roi = gray[y:max(0, b+dy+radius), x:max(0, r+dx+radius)]
        w, h = self.size
        if roi.shape[1] < w or roi.shape[0] < h:
            return None, 0.
        scores = cv2.matchTemplate(self.glyphs(roi), self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        scores[max(0,v-h//2):v+h//2+1, max(0,u-w//2):u+w//2+1] = -1
        if score < self.cfg.plate_score or score-scores.max() < self.cfg.plate_margin:
            return None, round(score, 3)
        self.center = x+u+w//2, y+v+h//2
        return self.center, round(score, 3)


class PlayerMotion:
    """Report measured displacement. Without input telemetry a hit is only a hypothesis."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.last = None
        self.until = 0.
        self.history = []

    def step(self, at, position, offset):
        if position is None:
            self.last = None
            self.history.clear()
            self.until = 0.
            return dict(state="lost", velocity=None, world=None)
        now = tuple(a-b for a,b in zip(position, offset))
        if self.last is None:
            self.last = at, now
            self.history = [self.last]
            return dict(state="acquired", velocity=None, world=now)
        prev, old = self.last
        dt = at-prev
        vx, vy = ((x-y)/dt for x,y in zip(now, old))
        # A hit opposing a walk can cancel horizontal speed. Treat fast ascent
        # as unstable too, without assigning a cause (jump or knockback).
        if hypot(vx, vy) >= self.cfg.impulse_px_sec or -vy >= self.cfg.rise_px_sec:
            self.until = at+self.cfg.settle_sec
            self.history.clear()
        self.last = at, now
        self.history.append(self.last)
        self.history = [(t, p) for t, p in self.history if at-t <= self.cfg.settle_sec]
        t, origin = self.history[0]
        if t != at:
            vx, vy = ((x-y)/(at-t) for x,y in zip(now, origin))
        state = "abrupt" if at < self.until else "moving" if hypot(vx, vy) >= self.cfg.walk_px_sec else "still"
        return dict(state=state, velocity=[round(vx, 2), round(vy, 2)], world=now)
