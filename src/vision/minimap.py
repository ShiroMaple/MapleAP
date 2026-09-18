"""
Minimap detection, player localization, and entity tracking.
"""

from __future__ import annotations
import logging
import os
from typing import List, Optional, Tuple
import cv2
import numpy as np

from src.core.config import config
from src.core.context import context
from src.core.event_bus import event_bus, PlayerMovedEvent, StrangerDetectedEvent, RuneStateEvent

logger = logging.getLogger("MSAP.Vision.Minimap")


class MinimapTracker:
    """Detects minimap bounds, tracks player position, and scans for runes and other players."""

    def __init__(self) -> None:
        self.minimap_rect: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)
        self.calibrated: bool = False

        # Load templates with profile directory priority
        self.reload_templates()

    def reload_templates(self) -> None:
        """Load templates respecting the current active profile's template directory."""
        templates_dir = config.get("vision.templates_dir", "assets/templates/profiles/classic_cn")

        def resolve_path(filename: str, legacy_subfolder: str = "minimap") -> str:
            # 1. Profile-specific template
            specific = os.path.join(templates_dir, filename)
            if os.path.exists(specific):
                return specific

            # 2. Legacy fallback
            legacy = os.path.join("assets/templates/legacy", legacy_subfolder, filename)
            if os.path.exists(legacy):
                logger.warning(f"Profile '{config.get('active_profile')}' lacks '{filename}', falling back to legacy: {legacy}")
                return legacy

            return specific

        self.tl_template = self._load_template(resolve_path("minimap_tl_template.png", "minimap"))
        self.br_template = self._load_template(resolve_path("minimap_br_template.png", "minimap"))
        self.player_template = self._load_template(resolve_path("player_template.png", "minimap"))
        self.rune_template = self._load_template(resolve_path("rune_template.png", "rune"))
        self.other_template = self._load_template(resolve_path("other_template.png", "minimap"))

    def _load_template(self, path: str) -> Optional[np.ndarray]:
        if os.path.exists(path):
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            return img
        return None

    def locate_minimap(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Automatically find the minimap bounding box via corner template matching."""
        if not config.get("vision.minimap.auto_detect", True) or self.tl_template is None or self.br_template is None:
            # Return manual fallback
            bounds = config.get("vision.minimap.manual_bounds", [10, 35, 200, 150])
            self.minimap_rect = tuple(bounds)
            self.calibrated = True
            return self.minimap_rect

        # Search top-left quadrant of the screen for efficiency
        h, w, _ = frame.shape
        search_region = frame[0 : int(h * 0.5), 0 : int(w * 0.5)]

        res_tl = cv2.matchTemplate(search_region, self.tl_template, cv2.TM_CCOEFF_NORMED)
        _, max_val_tl, _, max_loc_tl = cv2.minMaxLoc(res_tl)

        if max_val_tl < 0.75:
            bounds = config.get("vision.minimap.manual_bounds", [10, 35, 200, 150])
            self.minimap_rect = tuple(bounds)
            return self.minimap_rect

        tl_x, tl_y = max_loc_tl

        # Search bottom-right corner relative to top-left
        sub_search = search_region[tl_y:, tl_x:]
        res_br = cv2.matchTemplate(sub_search, self.br_template, cv2.TM_CCOEFF_NORMED)
        _, max_val_br, _, max_loc_br = cv2.minMaxLoc(res_br)

        if max_val_br < 0.75:
            bounds = config.get("vision.minimap.manual_bounds", [10, 35, 200, 150])
            self.minimap_rect = tuple(bounds)
            return self.minimap_rect

        br_x = tl_x + max_loc_br[0] + self.br_template.shape[1]
        br_y = tl_y + max_loc_br[1] + self.br_template.shape[0]

        rect = (tl_x, tl_y, br_x - tl_x, br_y - tl_y)
        self.minimap_rect = rect
        self.calibrated = True
        context.minimap_rect = rect
        return rect

    def update(self, frame: np.ndarray) -> Tuple[Optional[Tuple[float, float]], List[Tuple[int, int]]]:
        """
        Process the game frame:
        Returns:
            ((player_x, player_y), [list of other players])
        """
        if frame is None or frame.size == 0:
            return None, []

        if not self.calibrated or self.minimap_rect is None:
            self.locate_minimap(frame)
            if self.minimap_rect is None:
                return None, []

        x, y, w, h = self.minimap_rect
        if x + w > frame.shape[1] or y + h > frame.shape[0]:
            return None, []

        minimap = frame[y : y + h, x : x + w]
        context.minimap_crop = minimap

        # 1. Track Player Position
        player_pos = self._track_player(minimap)
        if player_pos is not None:
            context.set_player_pos(player_pos[0], player_pos[1])
            event_bus.publish(PlayerMovedEvent(x=player_pos[0], y=player_pos[1]))

        # 2. Track Strangers (Other Players)
        strangers = self._detect_strangers(minimap)
        context.detected_strangers = strangers
        if strangers:
            event_bus.publish(StrangerDetectedEvent(stranger_count=len(strangers), positions=strangers))

        # 3. Track Runes on Minimap
        rune_pos = self._detect_rune(minimap)
        if rune_pos is not None:
            if not context.rune_active:
                context.rune_active = True
                context.rune_pos = rune_pos
                event_bus.publish(RuneStateEvent(state="detected", location=(int(rune_pos[0]), int(rune_pos[1]))))
        elif context.rune_active and not self._is_near_rune(player_pos, context.rune_pos):
            # Rune was cleared
            context.rune_active = False

        return player_pos, strangers

    def _track_player(self, minimap: np.ndarray) -> Optional[Tuple[float, float]]:
        """Match player marker (yellow dot or template) on the minimap."""
        if self.player_template is not None:
            res = cv2.matchTemplate(minimap, self.player_template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > 0.65:
                cx = max_loc[0] + self.player_template.shape[1] / 2.0
                cy = max_loc[1] + self.player_template.shape[0] / 2.0
                return cx, cy

        # Fallback: Color-based detection of player dot (typically bright yellow dot in MapleStory)
        hsv = cv2.cvtColor(minimap, cv2.COLOR_BGR2HSV)
        h_min = config.get("vision.minimap.player_hsv.h_min", 20)
        h_max = config.get("vision.minimap.player_hsv.h_max", 38)
        s_min = config.get("vision.minimap.player_hsv.s_min", 160)
        s_max = config.get("vision.minimap.player_hsv.s_max", 255)
        v_min = config.get("vision.minimap.player_hsv.v_min", 180)
        v_max = config.get("vision.minimap.player_hsv.v_max", 255)
        mask = cv2.inRange(hsv, (h_min, s_min, v_min), (h_max, s_max, v_max))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 3 <= area <= 65:
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    cx = M["m10"] / M["m00"]
                    cy = M["m01"] / M["m00"]
                    return cx, cy

        return None

    def _detect_strangers(self, minimap: np.ndarray) -> List[Tuple[int, int]]:
        """Detect red dots representing other players on the minimap."""
        hsv = cv2.cvtColor(minimap, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, (0, 180, 150), (8, 255, 255))
        mask2 = cv2.inRange(hsv, (172, 180, 150), (180, 255, 255))
        mask = cv2.bitwise_or(mask1, mask2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        strangers = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 4 <= area <= 40:
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    strangers.append((cx, cy))
        return strangers

    def _detect_rune(self, minimap: np.ndarray) -> Optional[Tuple[float, float]]:
        """Detect rune icon on minimap."""
        if self.rune_template is not None:
            res = cv2.matchTemplate(minimap, self.rune_template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > 0.70:
                cx = max_loc[0] + self.rune_template.shape[1] / 2.0
                cy = max_loc[1] + self.rune_template.shape[0] / 2.0
                return cx, cy
        return None

    def _is_near_rune(self, player_pos: Optional[Tuple[float, float]], rune_pos: Tuple[float, float]) -> bool:
        if player_pos is None or rune_pos is None:
            return False
        dist = ((player_pos[0] - rune_pos[0]) ** 2 + (player_pos[1] - rune_pos[1]) ** 2) ** 0.5
        return dist < config.get("navigation.move_tolerance", 3.5)
