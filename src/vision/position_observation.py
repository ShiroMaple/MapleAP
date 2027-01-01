"""Local motion and avatar verification for short occlusions. No OCR or extra captures."""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

from src.scene.motion import Camera


class PositionVision:
    def __init__(self, camera, box, score, margin, scale):
        self.camera = camera
        self.box, self.score, self.margin = box, score, margin
        self.radius = round(2 * scale)

    @classmethod
    def mscw(cls, profile):
        vision = profile["vision"]
        det = vision["detection"]
        motion = SimpleNamespace(**det["motion"])
        cal = vision["player_identity"]["local_calibration"]
        return cls(Camera(motion, det["sample_studio"]), cal["pose_boxes"]["left"],
                   motion.plate_score, motion.plate_margin, vision["camera"]["pixels_per_minimap_px"])

    @classmethod
    def classic(cls, profile):
        vision = profile["vision"]
        x, y, w, h = profile["classic_combat"]["playfield"]
        camera = Camera(SimpleNamespace(ignore_rects=[], **vision["fusion_motion"]),
                        dict(area=(x, y, x+w, y+h)))
        cal = vision["classic_player"]["local_calibration"]
        return cls(camera, cal["pose_box"], cal["similarity"], cal["separation"],
                   profile["classic_patrol"]["pixels_per_minimap_px"])

    def displacement(self, old, frame):
        if old.shape != frame.shape:
            return None
        try:
            self.camera.inspect(cv2.cvtColor(old, cv2.COLOR_BGR2GRAY), reset=True)
            status, delta, _ = self.camera.inspect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            return delta if status in ("stable", "shift") else None
        finally:
            self.camera.previous = None

    def match(self, old, frame, origin, estimate):
        """Verify a unique current appearance near the projection. Never match the name itself."""
        if old.shape != frame.shape:
            return None
        height, width = frame.shape[:2]
        x, y = map(round, origin)
        px, py = map(round, estimate)
        l, t, r, b = self.box
        if not (0 <= x+l < x+r <= width and 0 <= y+t < y+b <= height):
            return None
        a, c = max(0, px+l-self.radius), max(0, py+t-self.radius)
        right, bottom = min(width, px+r+self.radius), min(height, py+b+self.radius)
        if right-a < r-l or bottom-c < b-t:
            return None
        sample = cv2.cvtColor(old[y+t:y+b, x+l:x+r], cv2.COLOR_BGR2GRAY)
        if not np.std(sample):
            return None
        patch = cv2.cvtColor(frame[c:bottom, a:right], cv2.COLOR_BGR2GRAY)
        scores = cv2.matchTemplate(patch, sample, cv2.TM_CCOEFF_NORMED)
        _, best, _, (u, v) = cv2.minMaxLoc(scores)
        h, w = sample.shape
        scores[max(0,v-h//2):v+h//2+1, max(0,u-w//2):u+w//2+1] = -1
        if best < self.score or best - float(scores.max()) < self.margin:
            return None
        return a + u - l, c + v - t
