"""Read a monster's visible name under an occluding spell effect."""
import math

import cv2

from src.core.image_io import read_image


class MobLabel:
    def __init__(self, path, cfg):
        if not path.is_file():
            raise FileNotFoundError(f"Missing monster label: {path}")
        self.template = read_image(path, cv2.IMREAD_GRAYSCALE)
        if self.template is None or not self.template.std():
            raise ValueError(f"Invalid monster label: {path}")
        self.offset_x, self.offset_y = cfg["offset"]
        self.slop = cfg["slop"]

    def score(self, image, x, feet):
        if image is None or not image.size:
            return 0.
        h, w = self.template.shape
        left, top = round(x + self.offset_x), round(feet + self.offset_y)
        x0, y0 = max(0, left-self.slop), max(0, top-self.slop)
        x1 = min(image.shape[1], left+w+self.slop)
        y1 = min(image.shape[0], top+h+self.slop)
        if x1-x0 < w or y1-y0 < h:
            return 0.
        gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        result = cv2.matchTemplate(gray, self.template, cv2.TM_CCOEFF_NORMED)
        maximum = cv2.minMaxLoc(result)[1]
        return maximum if math.isfinite(maximum) else 0.
