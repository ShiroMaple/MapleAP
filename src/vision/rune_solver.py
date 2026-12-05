"""
Rune puzzle mini-game solver combining HSV/Canny preprocessing with arrow template matching.
"""

from __future__ import annotations
import glob
import logging
import os
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from src.core.config import config
from src.core.context import context
from src.core.event_bus import event_bus, RuneStateEvent
from src.core.paths import resolve_resource_dirs
from src.input.base import BaseInput

logger = logging.getLogger("MSAP.Vision.RuneSolver")


class RuneSolver:
    """Detects and solves the in-game 4-directional arrow rune puzzle."""

    def __init__(self, input_controller: Optional[BaseInput] = None) -> None:
        self.input_ctrl = input_controller
        self.arrow_templates: Dict[str, List[np.ndarray]] = {
            "left": [],
            "right": [],
            "up": [],
            "down": [],
        }
        self.is_solving: bool = False
        self._load_templates()

    def _load_templates(self) -> None:
        from src.core.config import config
        templates_dir = config.get("vision.templates_dir", "")
        profile_rune_dirs = resolve_resource_dirs(os.path.join(templates_dir, "rune")) if templates_dir else []
        legacy_rune_dirs = resolve_resource_dirs("assets/templates/legacy/rune")

        template_dir = ""
        if profile_rune_dirs:
            template_dir = profile_rune_dirs[0]
        elif legacy_rune_dirs:
            template_dir = legacy_rune_dirs[0]
            logger.warning(f"Profile rune templates not found, using legacy fallback from: {template_dir}")

        if not template_dir:
            return

        for direction in ["left", "right", "up", "down"]:
            pattern = os.path.join(template_dir, f"arrow_{direction}_*.png")
            files = sorted(glob.glob(pattern))
            for f in files:
                img = cv2.imread(f, cv2.IMREAD_COLOR)
                if img is not None:
                    self.arrow_templates[direction].append(img)
            logger.debug(f"Loaded {len(self.arrow_templates[direction])} templates for '{direction}'")

    def is_puzzle_visible(self, frame: np.ndarray) -> bool:
        """Check if the rune arrow sequence interface is open in the center of the screen."""
        if frame is None or frame.size == 0:
            return False

        h, w = frame.shape[:2]
        # Crop center region where arrows typically appear
        cx, cy = w // 2, int(h * 0.35)
        crop_w, crop_h = int(w * 0.4), int(h * 0.2)
        x1 = max(0, cx - crop_w // 2)
        y1 = max(0, cy - crop_h // 2)
        x2 = min(w, x1 + crop_w)
        y2 = min(h, y1 + crop_h)

        center_crop = frame[y1:y2, x1:x2]
        if center_crop.size == 0:
            return False

        # Rune arrows are highlighted with vibrant yellow/green/orange HSV
        hsv = cv2.cvtColor(center_crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (15, 120, 120), (75, 255, 255))

        # Check for circular/clustered highlights
        non_zero = np.count_nonzero(mask)
        return non_zero > 300

    def solve(self, frame: np.ndarray) -> Optional[List[str]]:
        """
        Extract the 4 directional arrows and return solution list, e.g. ['up', 'right', 'left', 'down'].
        """
        if frame is None or not self.arrow_templates["up"]:
            return None

        h, w = frame.shape[:2]
        cx, cy = w // 2, int(h * 0.35)
        crop_w, crop_h = int(w * 0.38), int(h * 0.16)
        x1 = max(0, cx - crop_w // 2)
        y1 = max(0, cy - crop_h // 2)
        center_crop = frame[y1 : y1 + crop_h, x1 : x1 + crop_w]

        # Divide into 4 horizontal slots
        slot_w = crop_w // 4
        solution = []

        for i in range(4):
            sx = i * slot_w
            slot = center_crop[:, sx : sx + slot_w]
            direction = self._classify_arrow(slot)
            if direction:
                solution.append(direction)

        if len(solution) == 4:
            logger.info(f"Rune puzzle solution recognized: {solution}")
            event_bus.publish(RuneStateEvent(state="solving", solution=solution))
            return solution

        return None

    def _classify_arrow(self, slot: np.ndarray) -> Optional[str]:
        """Classify single arrow direction using multi-template matching."""
        if slot.size == 0:
            return None

        best_score = -1.0
        best_direction = None

        for direction, templates in self.arrow_templates.items():
            for tpl in templates:
                if tpl.shape[0] > slot.shape[0] or tpl.shape[1] > slot.shape[1]:
                    # Resize template if larger than slot
                    r = min(slot.shape[0] / tpl.shape[0], slot.shape[1] / tpl.shape[1]) * 0.8
                    nw, nh = max(1, int(tpl.shape[1] * r)), max(1, int(tpl.shape[0] * r))
                    tpl_resized = cv2.resize(tpl, (nw, nh))
                else:
                    tpl_resized = tpl

                res = cv2.matchTemplate(slot, tpl_resized, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(res)

                if max_val > best_score:
                    best_score = max_val
                    best_direction = direction

        if best_score > 0.45:
            return best_direction
        return None

    def execute_solution(self, solution: List[str]) -> bool:
        """Simulate keystrokes to solve rune."""
        if not self.input_ctrl or not solution:
            return False

        logger.info(f"Typing rune sequence: {solution}")
        use_movement_keys = bool(config.get("safety.rune_solver.use_movement_keybindings", False))
        time.sleep(0.3)
        for arrow in solution:
            key = str(config.get(f"keybindings.{arrow}", arrow)) if use_movement_keys else arrow
            self.input_ctrl.press(key, down_time=0.1)
            time.sleep(0.18)

        time.sleep(0.5)
        context.rune_active = False
        event_bus.publish(RuneStateEvent(state="solved", solution=solution))
        return True
