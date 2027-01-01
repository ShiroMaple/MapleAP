"""Recover a stationary player's calibrated glyphs in locally bright scenery."""
from __future__ import annotations

import cv2
import numpy as np

from src.decision.recovery_v132 import RecoveringPlate, _match_unique, _unique_peak


class StationaryPlate(RecoveringPlate):
    """Keep the normal full/partial confirmation rules and add a local contrast pass."""

    def __init__(self, plate, settings, calibration):
        super().__init__(plate, settings)
        self.window = calibration["contrast_window"]
        self.min_score = calibration["min_score"]
        self.visible = calibration["min_visible"]
        self.brightness = calibration["min_mean_gray"]
        if not (type(self.window) is int and 1 < self.window <= min(plate.size)
                and self.window % 2 and settings.full_score <= self.min_score <= 1
                and 0.5 < self.visible <= 1 and 0 < self.brightness <= 255):
            raise ValueError("Invalid stationary glyph calibration")
        x, y, w, h = cv2.boundingRect(self._template)
        self.text = self._template[y:y+h, x:x+w]
        self.blend = calibration["horizontal_blend"]
        weight = self.blend["weight"]
        if not (0 < weight < .5 and 0 < self.blend["min_contrast"] < self.min_score
                < self.blend["min_score"] <= 1):
            raise ValueError("Invalid horizontal glyph blend")
        kernel = np.array([[weight, 1 - weight]], dtype=np.float32)
        self.blended = tuple(cv2.filter2D(self.text, -1, k, anchor=(a, 0), borderType=cv2.BORDER_CONSTANT)
                             for k, a in ((kernel, 1), (kernel[:, ::-1], 0)))
        self.center_offset = plate.size[0] // 2 - x, plate.size[1] // 2 - y
        self.required = max(settings.partial_min_glyph_px, self.visible * cv2.countNonZero(self.text))
        self.contrast = False

    def locate(self, gray, delta):
        self.contrast = False
        return super().locate(gray, delta)

    def _search_partial(self, gray, anchor):
        # A bright portal changes the backdrop and floating text can darken
        # individual strokes. Keep the calibrated stroke pattern, not the border.
        point, score, ambiguous = self._contrast_match(gray, anchor)
        if point is not None or ambiguous:
            self.contrast = True
            return point, score, ambiguous
        return super()._search_partial(gray, anchor)

    def _contrast_match(self, gray, anchor):
        height, width = gray.shape
        h, w = self.text.shape
        dx, dy = self.center_offset
        x, y = anchor[0] - dx, anchor[1] - dy
        radius = self.settings.partial_search_px
        left, top, right, bottom = self._clip_rect(
            width, height, (x - radius, y - radius, x + w + radius, y + h + radius))
        # Pad only at physical window edges. Masked UI pixels cannot count
        # as a clipped name, and the old position only limits the search.
        pad = int((1 - self.visible) * w)
        before, after = pad if left == 0 else 0, pad if right == width else 0
        if bottom - top < h or right - left + before + after < w:
            return None, 0., False
        region = gray[top:bottom, left:right]
        bright = cv2.subtract(region, cv2.blur(region, (self.window, self.window)))
        if before or after:
            bright = cv2.copyMakeBorder(bright, 0, 0, before, after, cv2.BORDER_CONSTANT)
        # A weak contrast candidate alone never suffices. Require a second
        # independent peak in the raw intensities at the exact same pixel.
        margin = self.settings.partial_margin
        minimum = self.min_score if before or after else self.blend["min_contrast"]
        hit, score, ambiguous = _match_unique(bright, self.text, minimum, margin, w, h)
        if hit is None:
            return None, score, ambiguous
        if score < self.min_score:
            planes = [cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED) for template in self.blended]
            raw, score, ambiguous = _unique_peak(np.maximum(*planes), self.blend["min_score"], margin, w, h)
            if raw != hit:
                return None, score, ambiguous or raw is not None
        x, y = left + hit[0] - before, top + hit[1]
        if any(x < r and x + w > l and y < b and y + h > t
               for l, t, r, b in self.settings.ignore_rects):
            return None, score, False
        l, r = max(x, 0), min(x + w, width)
        visible = self.text[:, l-x:r-x]
        if (cv2.countNonZero(visible) < self.required
                or cv2.mean(gray[y:y+h, l:r], mask=visible)[0] < self.brightness):
            return None, score, False
        return (x + dx, y + dy), score, False
