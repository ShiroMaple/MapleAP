"""Profile-local top strip of the stealth buff, above the overlapping quest panel."""
from pathlib import Path

from src.core.paths import asset_path
import cv2

from src.core.image_io import read_image


class HideBuff:
    def __init__(self, config):
        self.cfg = config
        path = asset_path(config["template"])
        self.template = read_image(path)
        if self.template is None:
            raise ValueError(f"缺少隐身图标模板 {path}")
        self.verify_sec = config["verify_sec"]
        self.potion_wait = config["potion_wait_sec"]

    def active(self, frame):
        c = self.cfg
        if frame is None or tuple(c["frame_size"]) != frame.shape[1::-1]:
            return None
        h, w = self.template.shape[:2]
        y = c["top"]
        scores = []
        for i in range(c["slots"]):
            end = frame.shape[1] - c["right"] - i * c["stride"]
            slot = frame[y:y+h, end-w:end, :3]
            if slot.shape != self.template.shape:
                return None
            scores.append(cv2.matchTemplate(slot, self.template, cv2.TM_CCOEFF_NORMED)[0, 0])
        best = max(scores)
        return True if best >= c["score"] else False if best < c["uncertain"] else None
