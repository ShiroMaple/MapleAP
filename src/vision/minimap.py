"""
Minimap detection, player localization, and entity tracking.
"""

from __future__ import annotations
import hashlib
import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from src.core.image_io import read_image
from src.core.config import config
from src.core.context import context
from src.core.event_bus import event_bus, PlayerMovedEvent, StrangerDetectedEvent, RuneStateEvent
from src.core.paths import resolve_resource_dirs, resolve_resource_path, resolve_writable_path

logger = logging.getLogger("MSAP.Vision.Minimap")


class MinimapTracker:
    """Detects minimap bounds, tracks player position, and scans for runes and other players."""

    _TEMPLATE_THRESHOLD: float = 0.75
    _CACHED_CORNER_THRESHOLD: float = 0.72
    _HEADER_DIFF_THRESHOLD: float = 14.0

    def __init__(self, *, profile_config=None, runtime_context=None) -> None:
        # Offline readers may use another profile without rebinding module globals.
        self._config = config if profile_config is None else profile_config
        self._context = context if runtime_context is None else runtime_context
        self.minimap_rect: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)
        self.calibrated: bool = False
        self._last_template_rect: Optional[Tuple[int, int, int, int]] = None
        self._last_redetect_check: float = 0.0
        self._last_frame_shape: Optional[Tuple[int, int]] = None
        self._last_header_sig: Optional[np.ndarray] = None
        self._last_content_bounds: Optional[Tuple[int, int, int, int]] = None
        self._last_vis_offset: Tuple[float, float] = (0.0, 0.0)
        self._last_vis_time: float = 0.0
        self._last_vis_raw_cam: Optional[Tuple[float, float]] = None
        self._static_minimap_bg: Optional[np.ndarray] = None
        self._static_bg_visited: Optional[np.ndarray] = None
        self._current_platform_bounds: Optional[Tuple[float, float, float]] = None

        # Cached map topology state (populated once per visited map, persisted per profile)
        self._current_map_id: str = ""
        self._current_is_safe_zone: bool = False
        self._current_map_platforms: List[Dict[str, Any]] = []
        self._current_map_scan_status: str = "idle"
        self._current_map_shape: Optional[Tuple[int, int]] = None
        self._current_hdr_sig: Optional[np.ndarray] = None
        self._current_inner_sig: Optional[np.ndarray] = None
        self._pending_map_frames: List[np.ndarray] = []
        self._pending_hdr_sig: Optional[np.ndarray] = None
        self._pending_inner_sig: Optional[np.ndarray] = None
        self._pending_map_shape: Optional[Tuple[int, int]] = None
        self._pending_content_bounds: Optional[Tuple[int, int, int, int]] = None
        self._force_rescan_pending: bool = False
        self._map_index_cache: Optional[List[Dict[str, Any]]] = None
        self._map_index_profile: str = ""
        self._map_index_root: str = ""
        self._map_scan_count: int = 0

        # Load templates with profile directory priority
        self.reload_templates()

    def reload_templates(self) -> None:
        """Load templates respecting the current active profile's template directory."""
        self.calibrated = False
        self._last_template_rect = None
        self._map_index_cache = None
        self._map_index_profile = ""
        self._map_index_root = ""
        self._reset_active_map_state()
        self._last_redetect_check = 0.0
        self._last_header_sig = None
        self._last_content_bounds = None
        self.reset_visual_anchor()
        self._require_profile_templates = bool(self._config.get("vision.minimap.require_profile_templates", False))
        self._map_title = self._config.get("vision.minimap.map_title")
        templates_dir = self._config.get("vision.templates_dir", "assets/templates/profiles/classic_cn")

        def resolve_path(filename: str, legacy_subfolder: str = "minimap") -> str:
            # 1. Profile-specific template (portable runtime override -> bundled fallback)
            specific = resolve_resource_path(os.path.join(templates_dir, filename))
            if os.path.exists(specific) or self._require_profile_templates:
                return specific

            # 2. Legacy fallback (portable runtime override -> bundled fallback)
            legacy = resolve_resource_path(os.path.join("assets/templates/legacy", legacy_subfolder, filename))
            if os.path.exists(legacy):
                logger.warning(f"Profile '{self._config.get('active_profile')}' lacks '{filename}', falling back to legacy: {legacy}")
                return legacy

            return specific

        self.tl_template = self._load_template(resolve_path("minimap_tl_template.png", "minimap"))
        self.br_template = self._load_template(resolve_path("minimap_br_template.png", "minimap"))
        self.player_template = self._load_template(resolve_path("player_template.png", "minimap"))
        self.rune_template = self._load_template(resolve_path("rune_template.png", "rune"))
        self.other_template = self._load_template(resolve_path("other_template.png", "minimap"))
        if self._require_profile_templates and any(
            template is None for template in (self.tl_template, self.br_template, self.player_template)
        ):
            logger.warning("Minimap tracking unavailable: the active Profile lacks calibrated corner or player templates.")

    def _load_template(self, path: str) -> Optional[np.ndarray]:
        if os.path.exists(path):
            img = read_image(path, cv2.IMREAD_COLOR)
            return img
        return None

    def _manual_fallback_bounds(self) -> Tuple[int, int, int, int]:
        bounds = self._config.get("vision.minimap.manual_bounds", [10, 35, 200, 150])
        return (int(bounds[0]), int(bounds[1]), int(bounds[2]), int(bounds[3]))

    @staticmethod
    def _compute_header_sig(frame: np.ndarray, rect: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """Compute a tiny grayscale signature of the minimap title header to detect map switches."""
        fh, fw = frame.shape[:2]
        x, y, w, h = rect
        hy1 = max(0, y + 3)
        hy2 = min(fh, y + max(18, min(40, h // 2)))
        hx1 = max(0, x + 4)
        hx2 = min(fw, x + max(32, min(150, w - 4)))
        if hy2 - hy1 < 6 or hx2 - hx1 < 12:
            return None
        crop = cv2.cvtColor(frame[hy1:hy2, hx1:hx2], cv2.COLOR_BGR2GRAY)
        return cv2.resize(crop, (32, 8), interpolation=cv2.INTER_AREA).astype(np.float32)

    def _locate_via_templates(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Locate minimap top-left and bottom-right corner templates in the upper-left viewport."""
        if self.tl_template is None or self.br_template is None:
            return None
        h, w = frame.shape[:2]
        tl_h, tl_w = self.tl_template.shape[:2]
        br_h, br_w = self.br_template.shape[:2]

        sr_h = min(h, max(tl_h + 20, int(h * 0.55)))
        sr_w = min(w, max(tl_w + 20, int(w * 0.55)))
        search_region = frame[0:sr_h, 0:sr_w]
        if search_region.shape[0] < tl_h or search_region.shape[1] < tl_w:
            return None

        res_tl = cv2.matchTemplate(search_region, self.tl_template, cv2.TM_CCOEFF_NORMED)
        _, max_val_tl, _, max_loc_tl = cv2.minMaxLoc(res_tl)
        if max_val_tl < self._TEMPLATE_THRESHOLD:
            return None

        tl_x, tl_y = int(max_loc_tl[0]), int(max_loc_tl[1])
        sub_y2 = min(h, max(sr_h, tl_y + 420))
        sub_x2 = min(w, max(sr_w, tl_x + 420))
        sub_search = frame[tl_y:sub_y2, tl_x:sub_x2]
        if sub_search.shape[0] < br_h or sub_search.shape[1] < br_w:
            return None

        res_br = cv2.matchTemplate(sub_search, self.br_template, cv2.TM_CCOEFF_NORMED)
        _, max_val_br, _, max_loc_br = cv2.minMaxLoc(res_br)
        if max_val_br < self._TEMPLATE_THRESHOLD:
            return None

        br_x = tl_x + int(max_loc_br[0]) + br_w
        br_y = tl_y + int(max_loc_br[1]) + br_h
        mw, mh = br_x - tl_x, br_y - tl_y
        if mw < 40 or mh < 40:
            return None
        return (tl_x, tl_y, mw, mh)

    def _verify_cached_corners(self, frame: np.ndarray, rect: Tuple[int, int, int, int]) -> bool:
        """Fast check confirming both cached TL and BR corner templates still match this frame."""
        if self.tl_template is None or self.br_template is None:
            return False
        fh, fw = frame.shape[:2]
        x, y, mw, mh = rect
        if x < 0 or y < 0 or x + mw > fw or y + mh > fh:
            return False

        tl_h, tl_w = self.tl_template.shape[:2]
        br_h, br_w = self.br_template.shape[:2]
        pad = 0 if self._require_profile_templates else 6

        tl_crop = frame[max(0, y - pad) : min(fh, y + tl_h + pad), max(0, x - pad) : min(fw, x + tl_w + pad)]
        if tl_crop.shape[0] < tl_h or tl_crop.shape[1] < tl_w:
            return False
        _, tl_score, _, _ = cv2.minMaxLoc(cv2.matchTemplate(tl_crop, self.tl_template, cv2.TM_CCOEFF_NORMED))
        if tl_score < self._CACHED_CORNER_THRESHOLD:
            return False

        br_x1 = x + mw - br_w - pad
        br_y1 = y + mh - br_h - pad
        br_crop = frame[max(0, br_y1) : min(fh, y + mh + pad), max(0, br_x1) : min(fw, x + mw + pad)]
        if br_crop.shape[0] < br_h or br_crop.shape[1] < br_w:
            return False
        _, br_score, _, _ = cv2.minMaxLoc(cv2.matchTemplate(br_crop, self.br_template, cv2.TM_CCOEFF_NORMED))
        return br_score >= self._CACHED_CORNER_THRESHOLD

    def locate_minimap(
        self,
        frame: np.ndarray,
        preserve_on_miss: bool = False,
    ) -> Optional[Tuple[int, int, int, int]]:
        """Automatically find the minimap bounding box via corner template matching."""
        if frame is None or frame.size == 0:
            return self.minimap_rect

        fh, fw = frame.shape[:2]
        self._last_frame_shape = (fh, fw)

        if not self._require_profile_templates and not self._config.get("vision.minimap.auto_detect", True):
            self.minimap_rect = self._manual_fallback_bounds()
            self.calibrated = True
            self._context.minimap_rect = self.minimap_rect
            return self.minimap_rect

        rect = self._locate_via_templates(frame)
        if rect is not None:
            prev_rect = self.minimap_rect
            self.minimap_rect = rect
            self._last_template_rect = rect
            self._last_header_sig = self._compute_header_sig(frame, rect)
            self.calibrated = True
            self._context.minimap_rect = rect
            if prev_rect is not None and prev_rect != rect:
                self.reset_visual_anchor()
                logger.info(f"Minimap re-detected after map/layout change: {prev_rect} -> {rect}")
            return rect

        if self._require_profile_templates:
            self.minimap_rect = None
            self.calibrated = False
            self._context.minimap_rect = None
            self._reset_active_map_state()
            return None

        if preserve_on_miss and self._last_template_rect is not None:
            lx, ly, lw, lh = self._last_template_rect
            if lx >= 0 and ly >= 0 and lx + lw <= fw and ly + lh <= fh:
                self.minimap_rect = self._last_template_rect
                self._context.minimap_rect = self._last_template_rect
                return self.minimap_rect

        self.minimap_rect = self._manual_fallback_bounds()
        self.calibrated = True
        self._context.minimap_rect = self.minimap_rect
        return self.minimap_rect

    def update(self, frame: np.ndarray) -> Tuple[Optional[Tuple[float, float]], List[Tuple[int, int]]]:
        """
        Process the game frame (dynamically re-detecting minimap bounds on map transitions):
        Returns:
            ((player_x, player_y), [list of other players])
        """
        if frame is None or frame.size == 0:
            return None, []

        fh, fw = frame.shape[:2]
        frame_resized = self._last_frame_shape is not None and self._last_frame_shape != (fh, fw)
        auto_enabled = self._require_profile_templates or bool(self._config.get("vision.minimap.auto_detect", True))
        has_templates = self.tl_template is not None and self.br_template is not None
        now = time.monotonic()
        interval = max(0.0, float(self._config.get("vision.minimap.redetect_interval_sec", 0.45)))

        if not self.calibrated or self.minimap_rect is None or frame_resized:
            if self._require_profile_templates and not frame_resized:
                if self._last_redetect_check > 0 and now - self._last_redetect_check < interval:
                    return None, []
            self._last_redetect_check = now
            self.locate_minimap(frame)
            if self.minimap_rect is None:
                return None, []
        elif auto_enabled and has_templates:
            rx, ry, rw, rh = self.minimap_rect
            out_of_bounds = rx < 0 or ry < 0 or rx + rw > fw or ry + rh > fh
            if self._require_profile_templates or out_of_bounds or (now - self._last_redetect_check >= interval):
                self._last_redetect_check = now
                corners_ok = (not out_of_bounds) and self._verify_cached_corners(frame, self.minimap_rect)
                cur_sig = None if out_of_bounds else self._compute_header_sig(frame, self.minimap_rect)
                header_changed = (
                    self._last_header_sig is not None
                    and cur_sig is not None
                    and self._last_header_sig.shape == cur_sig.shape
                    and float(np.mean(np.abs(cur_sig - self._last_header_sig))) > self._HEADER_DIFF_THRESHOLD
                )
                if not corners_ok or header_changed:
                    if header_changed:
                        self.reset_visual_anchor()
                    self.locate_minimap(frame, preserve_on_miss=True)
                elif self._last_header_sig is None and cur_sig is not None:
                    self._last_header_sig = cur_sig

        if self.minimap_rect is None:
            return None, []

        x, y, w, h = self.minimap_rect
        if x < 0 or y < 0 or x + w > fw or y + h > fh:
            return None, []

        minimap = frame[y : y + h, x : x + w]
        self._context.minimap_crop = minimap

        # 1. Track Player Position & Strangers, Resolve Cached Map Platforms
        player_pos = self._track_player(minimap)
        content_bounds = self._detect_content_bounds(minimap, player_pos=player_pos)
        self._last_content_bounds = content_bounds
        self._context.minimap_content_bounds = content_bounds
        strangers = self._detect_strangers(minimap)
        self._context.detected_strangers = strangers
        if strangers:
            event_bus.publish(StrangerDetectedEvent(stranger_count=len(strangers), positions=strangers))

        self._update_map_topology_state(
            minimap,
            content_bounds,
            player_pos=player_pos,
            strangers=strangers,
        )

        if player_pos is not None:
            self._context.set_player_pos(player_pos[0], player_pos[1])
            plat_bounds = self._lookup_platform_for_player(player_pos)
            self._current_platform_bounds = plat_bounds
            self._context.set_current_platform_bounds(plat_bounds)
            sx, sy = self.estimate_player_screen_pos(
                frame.shape[1],
                frame.shape[0],
                player_pos,
                content_bounds,
                apply_visual_offset=True,
            )
            self._context.set_player_screen_pos(sx, sy)
            event_bus.publish(PlayerMovedEvent(x=player_pos[0], y=player_pos[1]))
        else:
            self._context.set_current_platform_bounds(None)

        # 2. Track Runes on Minimap
        rune_pos = self._detect_rune(minimap)
        if rune_pos is not None:
            if not self._context.rune_active:
                self._context.rune_active = True
                self._context.rune_pos = rune_pos
                event_bus.publish(RuneStateEvent(state="detected", location=(int(rune_pos[0]), int(rune_pos[1]))))
        elif self._context.rune_active and not self._is_near_rune(player_pos, self._context.rune_pos):
            # Rune was cleared
            self._context.rune_active = False

        return player_pos, strangers

    def _track_player(self, minimap: np.ndarray) -> Optional[Tuple[float, float]]:
        """Match player marker (template + sub-pixel HSV centroid) on the minimap."""
        if self.player_template is not None:
            res = cv2.matchTemplate(minimap, self.player_template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > float(self._config.get("vision.minimap.player_template_min_similarity", 0.65)):
                tw, th = self.player_template.shape[1], self.player_template.shape[0]
                cx = max_loc[0] + tw / 2.0
                cy = max_loc[1] + th / 2.0
                if self._require_profile_templates:
                    return cx, cy
                # Refine with sub-pixel intensity centroid inside matched yellow dot patch
                patch = minimap[max_loc[1] : max_loc[1] + th, max_loc[0] : max_loc[0] + tw]
                if patch.size > 0:
                    p_hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                    p_mask = cv2.inRange(p_hsv, (18, 120, 160), (42, 255, 255))
                    m = cv2.moments(p_mask)
                    if m["m00"] > 0:
                        cx = max_loc[0] + (m["m10"] / m["m00"])
                        cy = max_loc[1] + (m["m01"] / m["m00"])
                return cx, cy

        if self._require_profile_templates:
            return self._track_player_at_edge(minimap)

        # Fallback: Color-based detection of player dot (typically bright yellow dot in MapleStory)
        hsv = cv2.cvtColor(minimap, cv2.COLOR_BGR2HSV)
        h_min = self._config.get("vision.minimap.player_hsv.h_min", 20)
        h_max = self._config.get("vision.minimap.player_hsv.h_max", 38)
        s_min = self._config.get("vision.minimap.player_hsv.s_min", 160)
        s_max = self._config.get("vision.minimap.player_hsv.s_max", 255)
        v_min = self._config.get("vision.minimap.player_hsv.v_min", 180)
        v_max = self._config.get("vision.minimap.player_hsv.v_max", 255)
        mask = cv2.inRange(hsv, (h_min, s_min, v_min), (h_max, s_max, v_max))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 3 <= area <= 150:
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    cx = M["m10"] / M["m00"]
                    cy = M["m01"] / M["m00"]
                    return cx, cy

        return None

    def _track_player_at_edge(self, minimap: np.ndarray) -> Optional[Tuple[float, float]]:
        """Match the visible part of a calibrated player marker at a map border."""
        if self.player_template is None:
            return None
        edges = [(side, self._config.get(f"vision.minimap.player_{side}_edge")) for side in ("left", "right")]
        if not any(isinstance(settings, dict) for _, settings in edges):
            return None
        template_height, template_width = self.player_template.shape[:2]
        _, top, _, height = self._detect_content_bounds(minimap)
        matches = []
        for side, settings in edges:
            if not isinstance(settings, dict):
                continue
            clipped = settings.get("clipped_columns")
            search_width = settings.get("search_width")
            min_similarity = settings.get("min_similarity")
            if type(clipped) is not int or type(search_width) is not int or not isinstance(min_similarity, (int, float)):
                continue
            if not 0 < clipped < template_width or not 0 < min_similarity <= 1:
                continue
            if not template_width - clipped <= search_width <= minimap.shape[1] or height < template_height:
                continue
            if side == "left":
                origin = 0
                pattern = self.player_template[:, clipped:]
                center_x = template_width / 2 - clipped
            else:
                origin = minimap.shape[1] - search_width
                pattern = self.player_template[:, :-clipped]
                center_x = template_width / 2
            search = minimap[top:top + height, origin:origin + search_width]
            scores = cv2.matchTemplate(search, pattern, cv2.TM_CCOEFF_NORMED)
            _, similarity, _, (x, y) = cv2.minMaxLoc(scores)
            if similarity >= min_similarity:
                matches.append((origin + x + center_x, top + y + template_height / 2))
        return matches[0] if len(matches) == 1 else None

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
        return dist < self._config.get("navigation.move_tolerance", 3.5)

    @staticmethod
    def _scan_border_thickness(strips) -> int:
        """Count outer window hairline + uniform light UI frame/margins + up to 2px dark inner bevel."""
        trimmed = 0
        outer_dark = 0
        dark_bevel = 0
        entered_light = False
        for strip in strips:
            mean_val = float(strip.mean())
            std_val = float(strip.std())
            if not entered_light:
                if mean_val > 135.0 and std_val < 42.0:
                    entered_light = True
                    trimmed += 1
                elif outer_dark < 3 and std_val < 45.0:
                    trimmed += 1
                    outer_dark += 1
                else:
                    break
            elif mean_val > 135.0 and std_val < 42.0:
                trimmed += 1
                dark_bevel = 0
            elif mean_val < 115.0 and std_val < 42.0 and dark_bevel < 2:
                trimmed += 1
                dark_bevel += 1
            else:
                break
        return trimmed if entered_light else 0

    def _detect_content_bounds(
        self,
        minimap: np.ndarray,
        player_pos: Optional[Tuple[float, float]] = None,
    ) -> Tuple[int, int, int, int]:
        """Locate inner playable map rectangle (cx, cy, cw, ch) inside the minimap widget crop."""
        mh, mw = minimap.shape[:2]
        if mw < 16 or mh < 16:
            return (0, 0, mw, mh)

        manual_bounds = self._config.get("vision.camera.minimap_content_bounds", None)
        if isinstance(manual_bounds, (list, tuple)) and len(manual_bounds) == 4:
            bx = max(0, min(int(manual_bounds[0]), mw - 1))
            by = max(0, min(int(manual_bounds[1]), mh - 1))
            bw = max(1, min(int(manual_bounds[2]), mw - bx))
            bh = max(1, min(int(manual_bounds[3]), mh - by))
            return (bx, by, bw, bh)

        gray = cv2.cvtColor(minimap, cv2.COLOR_BGR2GRAY)
        x0, x1 = max(2, int(mw * 0.12)), min(mw - 2, int(mw * 0.88))
        interior = gray[:, x0:x1]

        # 1. Detect header/canvas horizontal divider (bright UI chrome above sharp rule line)
        top = 0
        y_start = max(4, int(mh * 0.12))
        y_limit = int(mh * 0.65)
        if player_pos is not None and player_pos[1] > y_start + 3:
            y_limit = min(y_limit, int(player_pos[1]) - 1)

        if y_limit > y_start:
            row_mean = interior.mean(axis=1)
            row_span = np.percentile(interior, 88, axis=1) - np.percentile(interior, 12, axis=1)
            for ry in range(y_limit - 1, y_start - 1, -1):
                if row_span[ry] >= 32.0:
                    continue
                above_mean = float(row_mean[max(0, ry - 10):ry].mean()) if ry > 0 else 0.0
                if above_mean < 115.0:
                    continue
                below_y = min(mh - 1, ry + 3)
                prev_y = max(0, ry - 2)
                if abs(float(row_mean[below_y]) - float(row_mean[prev_y])) > 18.0 or abs(
                    float(row_mean[ry]) - float(row_mean[below_y])
                ) > 18.0:
                    top = ry + 1
                    break

        # 2. Trim thin outer window frame borders from bottom/left/right
        max_trim_y = max(2, int(mh * 0.15))
        min_bot = max(top + 8, mh - max_trim_y)
        bottom = mh - self._scan_border_thickness(interior[ry] for ry in range(mh - 1, min_bot - 1, -1))

        y_band_top = min(bottom - 2, top + 4)
        y_band_bot = max(y_band_top + 2, bottom - 4)
        max_trim_x = max(2, int(mw * 0.14))
        left = self._scan_border_thickness(gray[y_band_top:y_band_bot, rx] for rx in range(0, min(mw // 3, max_trim_x)))
        min_right = max(mw - mw // 3, mw - max_trim_x)
        right = mw - self._scan_border_thickness(gray[y_band_top:y_band_bot, rx] for rx in range(mw - 1, min_right - 1, -1))

        if player_pos is not None:
            px, py = player_pos
            if px < left:
                left = 0
            if px > right:
                right = mw
            if py < top:
                top = 0
            if py > bottom:
                bottom = mh

        cw = right - left
        ch = bottom - top
        if cw < max(16, int(mw * 0.5)) or ch < max(16, int(mh * 0.35)):
            return (0, 0, mw, mh)
        return (left, top, cw, ch)

    @staticmethod
    def _clamp_axis_camera(world_pos: float, world_span: float, view_span: float, anchor_ratio: float) -> float:
        """Compute camera-relative screen coordinate along one axis using viewport boundary clamping."""
        if view_span <= 0.0:
            return 0.0
        if world_span <= view_span:
            cam = (world_span - view_span) * 0.5
        else:
            ideal_cam = world_pos - view_span * anchor_ratio
            cam = min(max(ideal_cam, 0.0), world_span - view_span)
        screen_pos = world_pos - cam
        return float(min(max(screen_pos, 0.0), view_span))

    def reset_visual_anchor(self) -> None:
        """Clear cached online visual camera-offset residual and static terrain buffer (on map switch)."""
        self._last_vis_offset = (0.0, 0.0)
        self._last_vis_time = 0.0
        self._last_vis_raw_cam = None
        self._static_minimap_bg = None
        self._static_bg_visited = None
        self._current_platform_bounds = None
        self._reset_active_map_state()
        self._context.set_current_platform_bounds(None)

    def _update_static_minimap_bg(
        self,
        minimap: np.ndarray,
        player_pos: Tuple[float, float],
    ) -> np.ndarray:
        """Maintain a moving-dot-free minimap terrain buffer by updating only pixels away from player dot."""
        mh, mw = minimap.shape[:2]
        if (
            self._static_minimap_bg is None
            or self._static_bg_visited is None
            or self._static_minimap_bg.shape[:2] != (mh, mw)
        ):
            self._static_minimap_bg = minimap.astype(np.float32)
            self._static_bg_visited = np.ones((mh, mw), dtype=bool)
            px_i, py_i = int(round(player_pos[0])), int(round(player_pos[1]))
            yy, xx = np.ogrid[:mh, :mw]
            dot_mask = ((xx - px_i) ** 2 + (yy - py_i) ** 2) <= 25  # radius 5px around initial yellow dot
            self._static_bg_visited[dot_mask] = False
            return minimap

        px_i, py_i = int(round(player_pos[0])), int(round(player_pos[1]))
        yy, xx = np.ogrid[:mh, :mw]
        valid = ((xx - px_i) ** 2 + (yy - py_i) ** 2) > 25

        # Exclude bright yellow/red/purple marker pixels so moving avatars don't stain static terrain
        hsv = cv2.cvtColor(minimap, cv2.COLOR_BGR2HSV)
        bright_dot = (hsv[:, :, 1] >= 165) & (hsv[:, :, 2] >= 185) & ((hsv[:, :, 0] <= 42) | (hsv[:, :, 0] >= 135))
        valid &= ~bright_dot

        fresh = valid & (~self._static_bg_visited)
        if np.any(fresh):
            self._static_minimap_bg[fresh] = minimap[fresh].astype(np.float32)
            self._static_bg_visited[fresh] = True

        steady = valid & self._static_bg_visited
        if np.any(steady):
            self._static_minimap_bg[steady] = (
                0.80 * self._static_minimap_bg[steady] + 0.20 * minimap[steady].astype(np.float32)
            )
        return np.clip(self._static_minimap_bg, 0, 255).astype(np.uint8)

    def estimate_current_platform_bounds(
        self,
        minimap: np.ndarray,
        player_pos: Tuple[float, float],
        content_bounds: Tuple[int, int, int, int],
    ) -> Tuple[float, float, float]:
        """
        Estimate walkable `[left_x, right_x]` platform boundaries around `player_pos` from minimap terrain tiles.
        Falls back safely to `content_bounds` when standing on the bottom ground or on low-contrast maps.
        """
        mh, mw = minimap.shape[:2]
        cx, cy, cw, ch = content_bounds
        x_min = max(0, int(cx))
        x_max = min(mw - 1, int(cx + cw - 1))
        y_min = max(0, int(cy))
        y_max = min(mh - 1, int(cy + ch - 1))
        if x_max - x_min < 12 or y_max - y_min < 12:
            return (float(x_min), float(x_max), float(player_pos[1]))

        clean = self._update_static_minimap_bg(minimap, player_pos)
        px = float(min(max(player_pos[0], float(x_min)), float(x_max)))
        py = float(min(max(player_pos[1], float(y_min)), float(y_max)))

        # Bottom floor spans full playable map bounds cleanly
        if py >= y_max - 7:
            return (float(x_min), float(x_max), py)

        slope_tol = max(1, min(6, int(self._config.get("navigation.generic_patrol.slope_tolerance_px", 3))))
        bg_f = clean.astype(np.float32)
        gray_f = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Estimate sky/air background colors cleanly from non-edge rows above/around player
        air_y1 = max(y_min, int(round(py)) - 10)
        air_y2 = max(air_y1 + 1, int(round(py)) - 3)
        band_x1 = max(x_min, int(round(px)) - 16)
        band_x2 = min(x_max + 1, int(round(px)) + 17)
        air_patch = bg_f[air_y1:air_y2, band_x1:band_x2].reshape(-1, 3)
        if len(air_patch) == 0:
            return (float(x_min), float(x_max), py)
        air_median = np.median(air_patch, axis=0)

        # Locate the horizontal platform lip row within `[py, py + 5]` using columns just outside yellow dot
        cand_rows = list(range(max(y_min + 2, int(round(py))), min(y_max - 1, int(round(py)) + 6) + 1))
        if not cand_rows:
            return (float(x_min), float(x_max), py)

        probe_cols = [
            col for col in range(max(x_min, int(round(px)) - 10), min(x_max + 1, int(round(px)) + 11))
            if abs(col - px) >= 3 or (self._static_bg_visited is not None and self._static_bg_visited[cand_rows[0], col])
        ]
        if not probe_cols:
            probe_cols = [int(round(px))]

        best_foot_y = int(round(py + 2))
        best_row_score = -1.0
        for r in cand_rows:
            row_vals = bg_f[r, probe_cols]
            above_vals = bg_f[max(y_min, r - 2), probe_cols]
            below_vals = bg_f[min(y_max, r + 3), probe_cols]
            diff_air = np.linalg.norm(row_vals - air_median, axis=1)
            grad_above = np.linalg.norm(row_vals - above_vals, axis=1)
            grad_below = np.linalg.norm(row_vals - below_vals, axis=1)
            # Prefer a sharp horizontal strip contrasting with sky above & void below
            score = float(np.median(diff_air * 0.65 + np.maximum(grad_above, grad_below) * 0.75))
            if score > best_row_score:
                best_row_score = score
                best_foot_y = r

        # If local floor shows almost zero contrast against surrounding air, fall back cleanly
        if best_row_score < 22.0:
            return (float(x_min), float(x_max), float(best_foot_y))

        # Learn reference terrain swatch from high-contrast floor columns near player
        row_px = bg_f[best_foot_y, probe_cols]
        diff_from_air = np.linalg.norm(row_px - air_median, axis=1)
        solid_mask = diff_from_air >= max(16.0, float(np.percentile(diff_from_air, 45)))
        foot_ref_bgr = np.median(row_px[solid_mask], axis=0) if np.any(solid_mask) else np.median(row_px, axis=0)

        # Estimate contrast gap between platform surface and sky/air
        surface_vs_air = float(np.linalg.norm(foot_ref_bgr - air_median))
        if surface_vs_air < 18.0:
            return (float(x_min), float(x_max), float(best_foot_y))

        def _is_platform_col(col: int, y_center: int) -> Optional[int]:
            # Within the player's own obscured yellow dot radius before clean bg arrives, assume standing on floor
            if (
                abs(col - px) <= 4.0
                and self._static_bg_visited is not None
                and not bool(self._static_bg_visited[min(mh - 1, max(0, y_center)), min(mw - 1, max(0, col))])
            ):
                return y_center

            best_y: Optional[int] = None
            best_c = -1.0
            for y_try in range(max(y_min + 1, y_center - slope_tol), min(y_max - 1, y_center + slope_tol) + 1):
                pix = bg_f[y_try, col]
                d_air = float(np.linalg.norm(pix - air_median))
                d_ref = float(np.linalg.norm(pix - foot_ref_bgr))
                above = bg_f[max(y_min, y_try - 2), col]
                below = bg_f[min(y_max, y_try + 3), col]
                v_grad = max(float(np.linalg.norm(pix - above)), float(np.linalg.norm(pix - below)))
                edge_g = abs(float(gray_f[y_try, col]) - float(gray_f[max(y_min, y_try - 2), col]))
                # Reject uniform vertical UI margins (`v_grad < 12`) even if color differs from sky
                closer_to_terrain = (
                    v_grad >= 12.0
                    and d_ref <= d_air * 1.15
                    and d_air >= min(22.0, surface_vs_air * 0.42)
                )
                strong_ledge = v_grad >= max(24.0, surface_vs_air * 0.55) and d_air >= 16.0
                if closer_to_terrain or strong_ledge:
                    sc = v_grad + d_air - d_ref * 0.4 + edge_g * 0.25 - abs(y_try - y_center) * 2.5
                    if sc > best_c:
                        best_c = sc
                        best_y = y_try
            return best_y

        def _scan_dir(step: int) -> int:
            col = int(round(px))
            last_good = col
            y_cur = best_foot_y
            missed = 0
            limit = x_max if step > 0 else x_min
            while (col <= limit) if step > 0 else (col >= limit):
                y_hit = _is_platform_col(col, y_cur)
                if y_hit is not None:
                    last_good = col
                    y_cur = y_hit
                    missed = 0
                else:
                    missed += 1
                    if missed >= 2:
                        break
                col += step
            return last_good

        left_x = _scan_dir(-1)
        right_x = _scan_dir(1)
        left_x = max(x_min, min(int(round(px)), left_x))
        right_x = min(x_max, max(int(round(px)), right_x))
        return (float(left_x), float(right_x), float(best_foot_y))

    def record_visual_anchor(
        self,
        frame_w: int,
        frame_h: int,
        player_pos: Optional[Tuple[float, float]],
        vis_screen_pos: Tuple[float, float],
        content_bounds: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        """Calibrate screen camera residual between visual character tracking and minimap projection."""
        if frame_w <= 0 or frame_h <= 0:
            return
        cb = content_bounds or self._last_content_bounds or self._context.minimap_content_bounds
        if player_pos is not None:
            raw_sx, raw_sy = self.estimate_player_screen_pos(
                frame_w, frame_h, player_pos, cb, apply_visual_offset=False
            )
        elif self._last_vis_raw_cam is not None:
            raw_sx, raw_sy = self._last_vis_raw_cam
        else:
            return

        ox = max(-frame_w * 0.65, min(frame_w * 0.65, float(vis_screen_pos[0]) - raw_sx))
        oy = max(-frame_h * 0.65, min(frame_h * 0.65, float(vis_screen_pos[1]) - raw_sy))
        self._last_vis_offset = (ox, oy)
        self._last_vis_time = time.monotonic()
        self._last_vis_raw_cam = (raw_sx, raw_sy)

    def _get_decayed_visual_offset(self, now: Optional[float] = None) -> Tuple[float, float]:
        """
        Keep the calibrated single-map visual camera offset persistent during occlusions instead of
        drifting back to uncalibrated map priors; cleared only on map transition via `reset_visual_anchor()`.
        """
        if self._last_vis_time <= 0.0:
            return (0.0, 0.0)
        return self._last_vis_offset

    def estimate_player_screen_pos(
        self,
        frame_w: int,
        frame_h: int,
        player_pos: Tuple[float, float],
        content_bounds: Tuple[int, int, int, int],
        apply_visual_offset: bool = False,
    ) -> Tuple[float, float]:
        """Project player minimap coordinates to screen coordinates via 2D camera viewport clamping."""
        cx, cy, cw, ch = content_bounds
        if cw <= 0 or ch <= 0 or frame_w <= 0 or frame_h <= 0:
            y_ratio = float(self._config.get("vision.camera.player_screen_y_ratio", 0.54))
            sx, sy = (frame_w * 0.5, frame_h * y_ratio)
        else:
            scale = max(1.0, float(self._config.get("vision.camera.pixels_per_minimap_px", 16.0)))
            y_ratio = min(max(float(self._config.get("vision.camera.player_screen_y_ratio", 0.54)), 0.1), 0.9)

            world_w = cw * scale
            world_h = ch * scale
            wx = min(max((player_pos[0] - cx) * scale, 0.0), world_w)
            wy = min(max((player_pos[1] - cy) * scale, 0.0), world_h)

            sx = self._clamp_axis_camera(wx, world_w, float(frame_w), 0.5)
            sy = self._clamp_axis_camera(wy, world_h, float(frame_h), y_ratio)

        if apply_visual_offset and frame_w > 0 and frame_h > 0:
            ox, oy = self._get_decayed_visual_offset()
            sx = min(max(sx + ox, 0.0), float(frame_w))
            sy = min(max(sy + oy, 0.0), float(frame_h))
        return (sx, sy)

    # ------------------------------------------------------------------ #
    # One-Shot Full-Minimap Flat/Slope Scan & Profile-Scoped Map Cache    #
    # ------------------------------------------------------------------ #

    def _reset_active_map_state(self) -> None:
        """Clear active cached map state without wiping persisted disk files."""
        self._current_map_id = ""
        self._current_is_safe_zone = False
        self._current_map_platforms = []
        self._current_map_scan_status = "idle"
        self._current_map_shape = None
        self._current_hdr_sig = None
        self._current_inner_sig = None
        self._pending_map_frames = []
        self._pending_hdr_sig = None
        self._pending_inner_sig = None
        self._pending_map_shape = None
        self._pending_content_bounds = None
        self._force_rescan_pending = False
        self._context.set_minimap_map_state("", [], False, "idle")

    @staticmethod
    def _safe_profile_slug(raw: str) -> str:
        from src.core.game_profiles import calibration_id
        cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", calibration_id(str(raw or "default").strip())).strip("._")
        return cleaned or "default"

    def _get_map_cache_dir(self) -> str:
        root = str(self._config.get("vision.minimap.map_cache_dir", "config/maps") or "config/maps")
        profile = self._safe_profile_slug(str(self._config.get("active_profile", "default") or "default"))
        return resolve_writable_path(os.path.join(root, profile))

    def _get_map_cache_read_dirs(self) -> List[str]:
        root = str(self._config.get("vision.minimap.map_cache_dir", "config/maps") or "config/maps")
        profile = self._safe_profile_slug(str(self._config.get("active_profile", "default") or "default"))
        return resolve_resource_dirs(os.path.join(root, profile))

    def _ensure_map_index_loaded(self) -> List[Dict[str, Any]]:
        root = str(self._config.get("vision.minimap.map_cache_dir", "config/maps") or "config/maps")
        profile = self._safe_profile_slug(str(self._config.get("active_profile", "default") or "default"))
        if (
            self._map_index_cache is not None
            and self._map_index_profile == profile
            and self._map_index_root == root
        ):
            return self._map_index_cache

        merged: Dict[str, Dict[str, Any]] = {}
        # Read bundled fallback first so portable external overrides take precedence on matching map_id
        for cache_dir in reversed(self._get_map_cache_read_dirs()):
            index_path = os.path.join(cache_dir, "index.json")
            if not os.path.exists(index_path):
                continue
            try:
                with open(index_path, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                if isinstance(raw, dict) and isinstance(raw.get("maps"), list):
                    for item in raw["maps"]:
                        if isinstance(item, dict) and item.get("map_id"):
                            merged[str(item["map_id"])] = dict(item)
            except Exception as exc:
                logger.warning(f"Failed to read minimap cache index {index_path}: {exc}")

        entries = list(merged.values())
        self._map_index_cache = entries
        self._map_index_profile = profile
        self._map_index_root = root
        return entries

    def _persist_map_entry(
        self,
        map_id: str,
        minimap_shape: Tuple[int, int],
        content_bounds: Tuple[int, int, int, int],
        hdr_sig: np.ndarray,
        inner_sig: np.ndarray,
        platforms: List[Dict[str, Any]],
        is_safe_zone: bool,
    ) -> None:
        cache_dir = self._get_map_cache_dir()
        os.makedirs(cache_dir, exist_ok=True)
        hdr_list = [round(float(v), 2) for v in hdr_sig.flatten().tolist()]
        inner_list = [round(float(v), 2) for v in inner_sig.flatten().tolist()]
        payload = {
            "version": 1,
            "profile": self._safe_profile_slug(str(self._config.get("active_profile", "default") or "default")),
            "map_id": map_id,
            "minimap_size": [int(minimap_shape[0]), int(minimap_shape[1])],
            "content_bounds": [int(v) for v in content_bounds],
            "header_sig": hdr_list,
            "inner_sig": inner_list,
            "is_safe_zone": bool(is_safe_zone),
            "updated_at": time.time(),
            "platforms": platforms,
        }
        map_path = os.path.join(cache_dir, f"{map_id}.json")
        tmp_path = f"{map_path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_path, map_path)

        entries = self._ensure_map_index_loaded()
        summary = {
            "map_id": map_id,
            "minimap_size": [int(minimap_shape[0]), int(minimap_shape[1])],
            "content_bounds": [int(v) for v in content_bounds],
            "header_sig": hdr_list,
            "inner_sig": inner_list,
            "is_safe_zone": bool(is_safe_zone),
        }
        updated = [e for e in entries if e.get("map_id") != map_id]
        updated.append(summary)
        self._map_index_cache = updated

        idx_path = os.path.join(cache_dir, "index.json")
        idx_tmp = f"{idx_path}.tmp"
        with open(idx_tmp, "w", encoding="utf-8") as fh:
            json.dump({"version": 1, "maps": updated}, fh, ensure_ascii=False, indent=2)
        os.replace(idx_tmp, idx_path)

    def _load_map_file(self, map_id: str) -> Optional[Dict[str, Any]]:
        root = str(self._config.get("vision.minimap.map_cache_dir", "config/maps") or "config/maps")
        profile = self._safe_profile_slug(str(self._config.get("active_profile", "default") or "default"))
        map_path = resolve_resource_path(os.path.join(root, profile, f"{map_id}.json"))
        if not os.path.exists(map_path):
            return None
        try:
            with open(map_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and isinstance(data.get("platforms"), list):
                return data
        except Exception as exc:
            logger.warning(f"Failed to load cached map {map_path}: {exc}")
        return None

    @staticmethod
    def _compute_widget_header_sig(
        minimap: np.ndarray,
        content_bounds: Tuple[int, int, int, int],
    ) -> np.ndarray:
        """Extract normalized coarse `(6, 24)` header signature above `content_bounds`."""
        mh, mw = minimap.shape[:2]
        _, cy, _, _ = content_bounds
        header_h = min(mh, cy) if cy >= 8 else 0
        if header_h < 8 or mw < 24:
            return np.zeros((6, 24), dtype=np.float32)
        x0 = min(mw - 8, max(0, int(mw * 0.12)))
        roi = minimap[2 : header_h - 1, x0 : max(x0 + 8, mw - 6)]
        if roi.size == 0:
            return np.zeros((6, 24), dtype=np.float32)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (24, 6), interpolation=cv2.INTER_AREA).astype(np.float32)

    def _map_header_signature(self, minimap: np.ndarray, bounds: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        if self._map_title is None:
            return self._compute_widget_header_sig(minimap, bounds)
        try:
            x, y, width, height = self._map_title["box"]
            brightness = int(self._map_title["brightness_min"])
            max_difference = float(self._map_title["max_difference"])
            right_inset = self._map_title.get("right_inset")
        except (TypeError, KeyError, ValueError, OverflowError):
            return None
        if not all(type(value) is int for value in (x, y, width, height)):
            return None
        if not 0 <= brightness <= 255 or not 0 <= max_difference < 100:
            return None
        mh, mw = minimap.shape[:2]
        right = x + width
        if right_inset is not None:
            if type(right_inset) is not int or right_inset < 0:
                return None
            right = min(right, mw - right_inset)
        if min(x, y) < 0 or min(width, height) <= 0 or not x < right <= mw or y + height > mh:
            return None
        gray = cv2.cvtColor(minimap[y:y + height, x:right], cv2.COLOR_BGR2GRAY)
        ink = gray >= brightness
        if not 0.01 < ink.mean() < 0.5:
            return None
        return ink.astype(np.float32) * 100.0

    @staticmethod
    def _build_clean_inner(
        minimap: np.ndarray,
        content_bounds: Tuple[int, int, int, int],
        player_pos: Optional[Tuple[float, float]] = None,
        strangers: Optional[List[Tuple[int, int]]] = None,
    ) -> np.ndarray:
        """Crop inner playable minimap canvas and softly inpaint moving entity marker dots."""
        cx, cy, cw, ch = content_bounds
        mh, mw = minimap.shape[:2]
        x1 = max(0, min(mw - 1, int(cx)))
        y1 = max(0, min(mh - 1, int(cy)))
        x2 = max(x1 + 1, min(mw, x1 + int(cw)))
        y2 = max(y1 + 1, min(mh, y1 + int(ch)))
        inner = minimap[y1:y2, x1:x2].copy()
        ih, iw = inner.shape[:2]
        if ih < 8 or iw < 8:
            return inner

        mask = np.zeros((ih, iw), dtype=np.uint8)
        markers: List[Tuple[float, float]] = []
        if player_pos is not None:
            markers.append(player_pos)
        if strangers:
            markers.extend((float(sx), float(sy)) for sx, sy in strangers)

        if markers:
            hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
            sat_hi = hsv[:, :, 1] >= 110
            val_hi = hsv[:, :, 2] >= 135
            vivid = sat_hi & val_hi
            for mx, my in markers:
                lx = int(round(mx - x1))
                ly = int(round(my - y1))
                if 0 <= lx < iw and 0 <= ly < ih:
                    local_mask = np.zeros((ih, iw), dtype=np.uint8)
                    cv2.circle(local_mask, (lx, ly), 4, 255, -1)
                    # Restrict mask to saturated bright marker pixels if present, else compact radius 2
                    dot_pixels = (local_mask > 0) & vivid
                    if int(dot_pixels.sum()) >= 3:
                        mask[dot_pixels] = 255
                    else:
                        cv2.circle(mask, (lx, ly), 2, 255, -1)
        if np.any(mask > 0):
            inner = cv2.inpaint(inner, mask, 3, cv2.INPAINT_TELEA)
        return inner

    @staticmethod
    def _sig_diff(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
        if a is None or b is None or a.shape != b.shape or a.size == 0:
            return 999.0
        return float(np.mean(np.abs(a - b)))

    def _matches_header(self, a: Optional[np.ndarray], b: Optional[np.ndarray], legacy_limit: float) -> bool:
        limit = legacy_limit if self._map_title is None else float(self._map_title["max_difference"])
        return self._sig_diff(a, b) <= limit

    def _find_cached_map(
        self,
        mw: int,
        mh: int,
        hdr_sig: np.ndarray,
        inner_sig: np.ndarray,
    ) -> Optional[Dict[str, Any]]:
        entries = self._ensure_map_index_loaded()
        best_entry: Optional[Dict[str, Any]] = None
        best_score = 999.0
        for entry in entries:
            sz = entry.get("minimap_size") or [0, 0]
            if len(sz) != 2 or abs(int(sz[0]) - mw) > 4 or abs(int(sz[1]) - mh) > 4:
                continue
            ehdr = np.asarray(entry.get("header_sig") or [], dtype=np.float32).reshape(hdr_sig.shape) if len(entry.get("header_sig") or []) == hdr_sig.size else None
            einn = np.asarray(entry.get("inner_sig") or [], dtype=np.float32).reshape(inner_sig.shape) if len(entry.get("inner_sig") or []) == inner_sig.size else None
            hd = self._sig_diff(hdr_sig, ehdr)
            ind = self._sig_diff(inner_sig, einn)
            if self._matches_header(hdr_sig, ehdr, 8.5) and (self._map_title is not None or ind <= 8.5):
                score = hd if self._map_title is not None else hd + ind
                if score < best_score:
                    best_score = score
                    best_entry = entry
        return best_entry

    @staticmethod
    def _simplify_polyline(pts: List[Tuple[int, int]], eps: float = 0.8) -> List[List[float]]:
        if len(pts) <= 2:
            return [[float(x), float(y)] for x, y in pts]
        arr = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        approx = cv2.approxPolyDP(arr, eps, False).reshape(-1, 2)
        out = [[float(round(p[0], 1)), float(round(p[1], 1))] for p in approx]
        if out[0][0] != float(pts[0][0]) or out[0][1] != float(pts[0][1]):
            out.insert(0, [float(pts[0][0]), float(pts[0][1])])
        if out[-1][0] != float(pts[-1][0]) or out[-1][1] != float(pts[-1][1]):
            out.append([float(pts[-1][0]), float(pts[-1][1])])
        # Guarantee monotonic X ordering for fast piecewise-linear interpolation
        dedup: List[List[float]] = []
        for p in sorted(out, key=lambda item: item[0]):
            if not dedup or p[0] > dedup[-1][0]:
                dedup.append(p)
        return dedup

    def _extract_map_platforms_and_slopes(
        self,
        clean_inner: np.ndarray,
        content_bounds: Tuple[int, int, int, int],
    ) -> List[Dict[str, Any]]:
        """
        One-shot full-minimap extractor detecting both horizontal flat platforms (`kind="flat"`)
        and sloped / stepped terrain polylines (`kind="slope"`) inside `content_bounds`.
        """
        cx, cy, _, _ = content_bounds
        ih, iw = clean_inner.shape[:2]
        if ih < 12 or iw < 12:
            return []

        img_f = clean_inner.astype(np.float32)
        bg_bgr = np.median(img_f.reshape(-1, 3), axis=0)
        diff_bg = np.linalg.norm(img_f - bg_bgr[None, None, :], axis=2)

        above1 = np.vstack([img_f[0:1], img_f[:-1]])
        above2 = np.vstack([img_f[0:2], img_f[:-2]])
        below1 = np.vstack([img_f[1:], img_f[-1:]])
        diff_bg_above2 = np.vstack([diff_bg[0:2], diff_bg[:-2]])

        step1 = np.linalg.norm(img_f - above1, axis=2)
        step2 = np.linalg.norm(img_f - above2, axis=2)
        step_down = np.linalg.norm(below1 - img_f, axis=2)
        below_vs_above2 = np.linalg.norm(below1 - above2, axis=2)

        top_jump = (step2 >= 20.0) & (step1 >= np.maximum(14.0, step2 * 0.45))
        sky_above = (diff_bg_above2 < 26.0) | ((step2 >= 30.0) & (step_down < step2 * 0.8))
        not_speckle = (diff_bg >= 18.0) & ((below_vs_above2 >= 18.0) | (step2 >= 36.0))
        lip = top_jump & sky_above & not_speckle
        lip[:2, :] = False
        lip[-1:, :] = False

        # Suppress vertical duplicates where both row y and y+1 triggered
        lip[1:, :] &= ~lip[:-1, :]

        active: List[Dict[str, Any]] = []
        completed: List[List[Tuple[int, int]]] = []

        for x in range(iw):
            ys = np.flatnonzero(lip[:, x]).tolist()
            used_ys = set()
            active.sort(key=lambda ch: -len(ch["pts"]))
            next_active: List[Dict[str, Any]] = []

            for chain in active:
                dx = x - int(chain["last_x"])
                if dx > 2:
                    completed.append(chain["pts"])
                    continue
                pred_y = float(chain["last_y"]) + float(chain["slope"]) * dx
                max_dy = 2 * dx
                best_y: Optional[int] = None
                best_err = 999.0
                for y in ys:
                    if y in used_ys:
                        continue
                    if abs(y - int(chain["last_y"])) <= max_dy:
                        err = abs(y - pred_y)
                        if err < best_err:
                            best_err = err
                            best_y = int(y)
                if best_y is not None:
                    used_ys.add(best_y)
                    step_slope = (best_y - int(chain["last_y"])) / float(dx)
                    chain["slope"] = 0.6 * float(chain["slope"]) + 0.4 * step_slope
                    chain["last_x"] = x
                    chain["last_y"] = best_y
                    chain["pts"].append((x, best_y))
                next_active.append(chain)

            for y in ys:
                if y not in used_ys:
                    next_active.append(
                        {"last_x": x, "last_y": int(y), "slope": 0.0, "pts": [(x, int(y))]}
                    )
            active = next_active

        for chain in active:
            completed.append(chain["pts"])

        min_len = max(8, min(12, iw // 10))
        raw_segments: List[List[Tuple[int, int]]] = []
        for pts in completed:
            span_x = pts[-1][0] - pts[0][0] + 1
            if span_x < min_len:
                continue
            ys_only = [p[1] for p in pts]
            span_y = max(ys_only) - min(ys_only)
            # Reject narrow steep vertical border/wall strokes
            if span_y > span_x * 1.6 and span_x < 18:
                continue
            raw_segments.append(pts)

        # Bridge short gaps (<= 5px) caused by a rope or stationary player dot splitting a colinear segment
        raw_segments.sort(key=lambda pts: (pts[0][0], pts[0][1]))
        merged: List[List[Tuple[int, int]]] = []
        for seg in raw_segments:
            attached = False
            for m in merged:
                gap_x = seg[0][0] - m[-1][0]
                if 1 <= gap_x <= 5 and abs(seg[0][1] - m[-1][1]) <= 2:
                    m.extend(seg)
                    attached = True
                    break
            if not attached:
                merged.append(list(seg))

        platforms: List[Dict[str, Any]] = []
        for pts in merged:
            ys_only = [p[1] for p in pts]
            y_min_local = float(min(ys_only))
            y_max_local = float(max(ys_only))
            left_x = float(cx + pts[0][0])
            right_x = float(cx + pts[-1][0])

            if (y_max_local - y_min_local) <= 2.0:
                foot_y = float(round(cy + float(np.median(ys_only)), 1))
                platforms.append(
                    {
                        "id": "",
                        "kind": "flat",
                        "left_x": left_x,
                        "right_x": right_x,
                        "y_min": foot_y,
                        "y_max": foot_y,
                        "points": [[left_x, foot_y], [right_x, foot_y]],
                    }
                )
            else:
                abs_pts = [(cx + px, cy + py) for px, py in pts]
                poly = self._simplify_polyline(abs_pts, eps=0.9)
                poly_ys = [pt[1] for pt in poly]
                platforms.append(
                    {
                        "id": "",
                        "kind": "slope",
                        "left_x": float(poly[0][0]),
                        "right_x": float(poly[-1][0]),
                        "y_min": float(min(poly_ys)),
                        "y_max": float(max(poly_ys)),
                        "points": poly,
                    }
                )

        platforms.sort(key=lambda p: (0.5 * (p["y_min"] + p["y_max"]), p["left_x"]))
        for idx, plat in enumerate(platforms):
            plat["id"] = f"plat_{idx}"
        return platforms

    @staticmethod
    def interpolate_platform_y(plat: Dict[str, Any], px: float) -> float:
        """Compute surface elevation Y at horizontal coordinate `px` along flat or sloped polyline."""
        pts = plat.get("points") or []
        if not pts:
            return float(plat.get("y_min", 0.0))
        if len(pts) == 1 or px <= float(pts[0][0]):
            return float(pts[0][1])
        if px >= float(pts[-1][0]):
            return float(pts[-1][1])
        for i in range(len(pts) - 1):
            x0, y0 = float(pts[i][0]), float(pts[i][1])
            x1, y1 = float(pts[i + 1][0]), float(pts[i + 1][1])
            if x0 <= px <= x1:
                if abs(x1 - x0) < 1e-6:
                    return 0.5 * (y0 + y1)
                t = (px - x0) / (x1 - x0)
                return y0 + t * (y1 - y0)
        return float(pts[-1][1])

    def _lookup_platform_for_player(
        self,
        player_pos: Optional[Tuple[float, float]],
    ) -> Optional[Tuple[float, float, float]]:
        """Look up player's active flat/sloped platform bounds without running frame-by-frame CV."""
        if player_pos is None or self._current_is_safe_zone or not self._current_map_platforms:
            return None

        px, py = float(player_pos[0]), float(player_pos[1])
        best = None
        for plat in self._current_map_platforms:
            lx = float(plat.get("left_x", 0.0))
            rx = float(plat.get("right_x", 0.0))
            if (lx - 2.5) <= px <= (rx + 2.5):
                surf_y = self.interpolate_platform_y(plat, px)
                dy = surf_y - py
                if -3.5 <= dy <= 8.5:
                    # Player center usually hovers 1..2px above walkable ridge surface
                    err = abs(dy - 1.5)
                    # An adjacent stair can have a closer Y while still being beyond
                    # the player. Use the edge tolerance only if no floor contains X.
                    score = (not lx <= px <= rx, err)
                    if best is None or score < best[0]:
                        best = (score, lx, rx, float(round(surf_y, 2)))

        if best is None:
            return None
        return (best[1], best[2], best[3])

    def _update_map_topology_state(
        self,
        minimap: np.ndarray,
        content_bounds: Tuple[int, int, int, int],
        player_pos: Optional[Tuple[float, float]] = None,
        strangers: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        """Maintain map identity, load local profile map cache, or run settled one-shot scan."""
        mh, mw = minimap.shape[:2]
        if mw < 16 or mh < 16:
            return

        hdr_sig = self._map_header_signature(minimap, content_bounds)
        if hdr_sig is None:
            self._pending_map_frames = []
            self._current_map_scan_status = "settling"
            self._context.set_minimap_map_state("", [], False, "settling")
            return
        clean_inner = self._build_clean_inner(
            minimap,
            content_bounds,
            player_pos=player_pos,
            strangers=strangers,
        )
        if clean_inner.size == 0:
            return
        inner_gray = cv2.cvtColor(clean_inner, cv2.COLOR_BGR2GRAY)
        inner_sig = cv2.resize(inner_gray, (16, 12), interpolation=cv2.INTER_AREA).astype(np.float32)

        # Fast path: remain on already-resolved map unless header/inner fingerprint drifted significantly
        if (
            not self._force_rescan_pending
            and self._current_map_id
            and self._current_map_shape == (mw, mh)
            and self._matches_header(hdr_sig, self._current_hdr_sig, 9.0)
            and (self._map_title is not None or self._sig_diff(inner_sig, self._current_inner_sig) <= 8.5)
        ):
            self._pending_map_frames = []
            if self._current_map_scan_status == "settling":
                status = "safe_zone" if self._current_is_safe_zone else "cached"
                self._current_map_scan_status = status
                self._context.set_minimap_map_state(self._current_map_id, self._current_map_platforms, self._current_is_safe_zone, status)
            return

        # Cache lookup path (skipped during explicit user rescan so fresh extraction runs cleanly)
        if not self._force_rescan_pending:
            cached = self._find_cached_map(mw, mh, hdr_sig, inner_sig)
            if cached is not None:
                data = self._load_map_file(str(cached["map_id"]))
                if data is not None:
                    map_id = str(data["map_id"])
                    is_safe = bool(data.get("is_safe_zone", False))
                    platforms = list(data.get("platforms") or [])
                    status = "safe_zone" if is_safe else "cached"
                    self._current_map_id = map_id
                    self._current_is_safe_zone = is_safe
                    self._current_map_platforms = platforms
                    self._current_map_scan_status = status
                    self._current_map_shape = (mw, mh)
                    self._current_hdr_sig = hdr_sig
                    self._current_inner_sig = inner_sig
                    self._pending_map_frames = []
                    self._context.set_minimap_map_state(map_id, platforms, is_safe, status)
                    logger.info(
                        f"Loaded cached minimap '{map_id}' ({len(platforms)} platforms/slopes, safe_zone={is_safe})."
                    )
                    return

        # New/rescanned map settling path (accumulate N consistent clean frames before one-shot scan)
        settle_needed = max(1, int(self._config.get("vision.minimap.map_scan_settle_frames", 2)))
        pending_ok = (
            bool(self._pending_map_frames)
            and self._pending_map_shape == (mw, mh)
            and self._matches_header(hdr_sig, self._pending_hdr_sig, 8.5)
            and (self._map_title is not None or self._sig_diff(inner_sig, self._pending_inner_sig) <= 8.5)
        )
        if pending_ok:
            self._pending_map_frames.append(clean_inner)
        else:
            self._pending_map_frames = [clean_inner]
            self._pending_map_shape = (mw, mh)
        self._pending_hdr_sig = hdr_sig
        self._pending_inner_sig = inner_sig
        self._pending_content_bounds = content_bounds

        if len(self._pending_map_frames) < settle_needed:
            self._current_map_scan_status = "settling"
            self._context.set_minimap_map_state(self._current_map_id, self._current_map_platforms, self._current_is_safe_zone, "settling")
            return

        # Fuse clean frames and run one-shot full-map extraction
        target_shape = self._pending_map_frames[-1].shape
        aligned_frames = [
            f if f.shape == target_shape else cv2.resize(f, (target_shape[1], target_shape[0]))
            for f in self._pending_map_frames
        ]
        if len(aligned_frames) > 1:
            fused = np.median(np.stack(aligned_frames, axis=0), axis=0).astype(np.uint8)
        else:
            fused = aligned_frames[0]

        platforms = self._extract_map_platforms_and_slopes(fused, content_bounds)
        self._map_scan_count += 1

        identity = hdr_sig if self._map_title is not None else np.concatenate([hdr_sig.flatten(), inner_sig.flatten()])
        digest_bytes = identity.tobytes()
        digest = hashlib.sha1(digest_bytes).hexdigest()[:8]
        rescanning_current = (
            self._force_rescan_pending and self._current_map_id
            and (self._map_title is None or self._matches_header(hdr_sig, self._current_hdr_sig, 8.5))
        )
        map_id = self._current_map_id if rescanning_current else f"map_{mw}x{mh}_{digest}"
        is_safe = bool(self._current_is_safe_zone) if rescanning_current else False

        self._persist_map_entry(
            map_id=map_id,
            minimap_shape=(mw, mh),
            content_bounds=content_bounds,
            hdr_sig=hdr_sig,
            inner_sig=inner_sig,
            platforms=platforms,
            is_safe_zone=is_safe,
        )
        status = "safe_zone" if is_safe else "scanned"
        self._current_map_id = map_id
        self._current_is_safe_zone = is_safe
        self._current_map_platforms = platforms
        self._current_map_scan_status = status
        self._current_map_shape = (mw, mh)
        self._current_hdr_sig = hdr_sig
        self._current_inner_sig = inner_sig
        self._pending_map_frames = []
        self._force_rescan_pending = False
        self._context.set_minimap_map_state(map_id, platforms, is_safe, status)
        logger.info(
            f"Scanned & cached minimap '{map_id}': {len(platforms)} platforms/slopes extracted (settle={len(aligned_frames)})."
        )

    def toggle_current_map_safe_zone(self, is_safe: Optional[bool] = None) -> bool:
        """Mark or unmark current minimap as a non-combat safe zone and persist to profile cache."""
        if not self._current_map_id:
            return False
        new_safe = (not self._current_is_safe_zone) if is_safe is None else bool(is_safe)
        self._current_is_safe_zone = new_safe
        self._current_map_scan_status = "safe_zone" if new_safe else "cached"
        if (
            self._current_map_shape is not None
            and self._current_hdr_sig is not None
            and self._current_inner_sig is not None
        ):
            self._persist_map_entry(
                map_id=self._current_map_id,
                minimap_shape=self._current_map_shape,
                content_bounds=self._last_content_bounds or (0, 0, self._current_map_shape[0], self._current_map_shape[1]),
                hdr_sig=self._current_hdr_sig,
                inner_sig=self._current_inner_sig,
                platforms=self._current_map_platforms,
                is_safe_zone=new_safe,
            )
        self._context.set_minimap_map_state(
            self._current_map_id,
            self._current_map_platforms,
            new_safe,
            self._current_map_scan_status,
        )
        if new_safe:
            self._current_platform_bounds = None
            self._context.set_current_platform_bounds(None)
        elif self._context.player_pos != (0.0, 0.0):
            bounds = self._lookup_platform_for_player(self._context.player_pos)
            self._current_platform_bounds = bounds
            self._context.set_current_platform_bounds(bounds)
        logger.info(f"Updated minimap '{self._current_map_id}' safe_zone={new_safe}")
        return True

    def rescan_current_map(self) -> None:
        """Clear cached scan readiness for the active minimap and queue a fresh one-shot full scan."""
        self._pending_map_frames = []
        self._force_rescan_pending = True
        self._current_map_scan_status = "settling"
        self._context.set_minimap_map_state(
            self._current_map_id,
            self._current_map_platforms,
            self._current_is_safe_zone,
            "settling",
        )
        logger.info(f"Queued full platform/slope rescan for minimap '{self._current_map_id or 'pending'}'.")
