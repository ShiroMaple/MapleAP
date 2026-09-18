"""
Fast pixel-based HP/MP/EXP bar percentage analyzer.
"""

from __future__ import annotations
import logging
from typing import Dict, Tuple
import cv2
import numpy as np

from src.core.config import config
from src.core.context import context
from src.core.event_bus import event_bus, HealthChangedEvent

logger = logging.getLogger("MaplePilot.Vision.Health")


class HealthBarReader:
    """Reads HP, MP, and EXP percentage bars from screen frame using color mask analysis."""

    def __init__(self) -> None:
        self.last_hp: float = 100.0
        self.last_mp: float = 100.0
        self.last_exp: float = 0.0

    def analyze(self, frame: np.ndarray) -> Tuple[float, float, float]:
        """
        Analyze current frame and return (hp_pct, mp_pct, exp_pct).
        Assumes normalized coordinates [x_ratio, y_ratio, w_ratio, h_ratio] relative to game window.
        """
        if frame is None or frame.size == 0:
            return 100.0, 100.0, 0.0

        h, w, _ = frame.shape

        hp_box = config.get("vision.health_bar.hp_box", [0.38, 0.95, 0.12, 0.02])
        mp_box = config.get("vision.health_bar.mp_box", [0.51, 0.95, 0.12, 0.02])
        exp_box = config.get("vision.health_bar.exp_box", [0.05, 0.98, 0.90, 0.01])

        hp_pct = self._calculate_bar_percent(frame, hp_box, color="red")
        mp_pct = self._calculate_bar_percent(frame, mp_box, color="blue")
        exp_pct = self._calculate_bar_percent(frame, exp_box, color="yellow")

        # Update context
        context.set_health(hp_pct, mp_pct, exp_pct)

        # Fire event if significant change
        if abs(hp_pct - self.last_hp) > 2.0 or abs(mp_pct - self.last_mp) > 2.0:
            self.last_hp = hp_pct
            self.last_mp = mp_pct
            self.last_exp = exp_pct
            event_bus.publish(HealthChangedEvent(hp=hp_pct, mp=mp_pct, exp=exp_pct))

        return hp_pct, mp_pct, exp_pct

    def _calculate_bar_percent(self, frame: np.ndarray, box_ratio: list[float], color: str) -> float:
        """Crop region and count horizontal filled bar width ratio."""
        h, w, _ = frame.shape
        x = int(box_ratio[0] * w)
        y = int(box_ratio[1] * h)
        bw = int(box_ratio[2] * w)
        bh = int(box_ratio[3] * h)

        if bw <= 0 or bh <= 0 or x + bw > w or y + bh > h:
            return 100.0

        crop = frame[y : y + bh, x : x + bw]
        if crop.size == 0:
            return 100.0

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        if color == "red":
            # Red spans lower and upper ends of H space in HSV
            mask1 = cv2.inRange(hsv, (0, 70, 70), (10, 255, 255))
            mask2 = cv2.inRange(hsv, (170, 70, 70), (180, 255, 255))
            mask = cv2.bitwise_or(mask1, mask2)
        elif color == "blue":
            mask = cv2.inRange(hsv, (90, 70, 70), (135, 255, 255))
        elif color == "yellow":
            mask = cv2.inRange(hsv, (20, 70, 70), (40, 255, 255))
        else:
            return 100.0

        # Collapse vertically by taking column-wise max (whether each x column has active pixels)
        col_presence = np.max(mask > 0, axis=0)
        filled_count = np.count_nonzero(col_presence)
        total_cols = len(col_presence)

        if total_cols == 0:
            return 100.0

        pct = (filled_count / total_cols) * 100.0
        return round(pct, 1)
