"""
Shared runtime context holding dynamic state across perception, navigation, safety, and UI.
"""

from __future__ import annotations
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    import numpy as np


@dataclass
class DetectionBox:
    """Represents a detected game entity (e.g. mob, item, rune, player)."""
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) relative to game window
    center: Tuple[int, int]          # (cx, cy)
    distance_to_player: float = 0.0
    status: str = "detected"         # "detected" | "tracked" | "ghost" | "hp_bar_locked" | "below_threshold"
    track_id: int = 0
    hp_ratio: Optional[float] = None
    is_moving_x: bool = False


class AppContext:
    """Central singleton holding thread-safe runtime state."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

        # Engine Lifecycle
        self.is_capturing: bool = False
        self.is_running: bool = False
        self.is_paused: bool = False
        self.focus_input_blocked: bool = False
        self.buff_focus_blocked: bool = False
        self.buff_focus_reason: str = "ready"
        self.buff_focus_remaining_sec: float = 0.0
        self.start_time: float = 0.0

        # Window & Capture
        self.window_handle: int = 0
        self.window_rect: dict[str, int] = {"left": 0, "top": 0, "width": 1280, "height": 720}
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_perception_frame: Optional[np.ndarray] = None
        self.latest_frame_time: float = 0.0
        self.latest_frame_monotonic: float | None = None
        self.latest_frame_seq: int = 0
        self._frame_recorder = None
        self.perception_seq: int = 0
        self.yolo_scan_seq: int = -1
        self.fps: float = 0.0

        # Player & Minimap
        self.player_pos: Tuple[float, float] = (0.0, 0.0)
        self.player_screen_pos: Tuple[float, float] = (0.0, 0.0)
        self.player_tracking_mode: str = "camera"  # "visual" | "camera"
        self.player_name_detected: str = ""
        self.player_name_source: str = "unscanned"  # "unscanned"|"pending"|"auto"|"hud_only"|"manual"|"config"|"failed"
        self.player_nameplate_locked: bool = False
        self.player_nameplate_score: float = 0.0
        self.player_nameplate_preview: Optional[np.ndarray] = None
        self.facing_direction: Optional[str] = None  # "left" | "right" | "climbing" | None
        self.facing_source: str = "none"             # "none" | "input" | "velocity" | "visual"
        self.facing_confidence: float = 0.0
        self.player_pose: str = "stand"              # "stand" | "prone" | "climbing"
        self.minimap_rect: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, w, h)
        self.minimap_content_bounds: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (cx, cy, cw, ch) inside minimap crop
        self.current_platform_bounds: Optional[Tuple[float, float, float]] = None  # (left_x, right_x, foot_y) in minimap coords
        self.minimap_platforms: List[Dict[str, Any]] = []
        self.minimap_map_id: str = ""
        self.minimap_is_safe_zone: bool = False
        self.minimap_scan_status: str = "idle"       # "idle" | "settling" | "scanned" | "cached" | "safe_zone"
        self.minimap_crop: Optional[np.ndarray] = None

        # Health & Resources
        self.hp_percent: float = 100.0
        self.mp_percent: float = 100.0
        self.exp_percent: float = 0.0
        self.hp_current: Optional[int] = None
        self.hp_max: Optional[int] = None
        self.mp_current: Optional[int] = None
        self.mp_max: Optional[int] = None
        self.exp_value: Optional[int] = None
        self.exp_ocr_pct: Optional[float] = None
        self.hud_numbers_updated_at: float = 0.0
        self.health_sample_seq: int = 0
        self.health_updated_at: float = 0.0
        self.hud_valid: bool = True
        self.last_potion_time: float = 0.0

        # Entities & Combat
        self.detected_mobs: List[DetectionBox] = []
        self.detected_items: List[DetectionBox] = []
        self.raw_yolo_detections: List[DetectionBox] = []
        self.yolo_infer_ms: float = 0.0
        self.detected_strangers: List[Tuple[int, int]] = []
        self.decision_analysis: Dict[str, Any] = {}
        self.active_job: str = "beginner"
        self.active_buff_speed_bonus: float = 0.0
        self.active_buff_jump_bonus: float = 0.0
        self.active_buff_names: List[str] = []
        self.manual_buff_overrides: Dict[str, bool] = {}
        self.reach_drag_edit_enabled: bool = False

        # Rune & Lie Detector Safeguards
        self.rune_active: bool = False
        self.rune_pos: Tuple[float, float] = (0.0, 0.0)
        self.rune_closest_point: Tuple[float, float] = (0.0, 0.0)
        self.rune_attempts: int = 0
        self.lie_detector_active: bool = False

        # Navigation & Routine
        self.routine: Any = None
        self.layout: Any = None
        self.ropes: List[Any] = []
        self.current_step_index: int = 0
        self.stage_fright: bool = False  # Mimic human mistakes if strangers are near
        self.is_stuck: bool = False
        self.last_move_time: float = time.time()

        # Input & Controller
        self.input_controller: Any = None

    def attach_recorder(self, recorder) -> None:
        with self._lock:
            if self._frame_recorder is not None:
                raise RuntimeError("A frame recorder is already active")
            self._frame_recorder = recorder

    def detach_recorder(self, recorder) -> None:
        with self._lock:
            if self._frame_recorder is recorder:
                self._frame_recorder = None

    def update_frame(
        self, frame: np.ndarray, rect: dict[str, int], *, window_handle: int | None = None
    ) -> None:
        """Update the latest captured game frame and window geometry."""
        with self._lock:
            now = time.time()
            if self.latest_frame_time > 0:
                dt = now - self.latest_frame_time
                if dt > 0:
                    current_fps = 1.0 / dt
                    self.fps = 0.9 * self.fps + 0.1 * current_fps
            self.latest_frame = frame
            self.latest_frame_time = now
            self.latest_frame_monotonic = time.monotonic()
            self.latest_frame_seq += 1
            self.window_rect = rect
            if window_handle is not None:
                self.window_handle = window_handle
            recorder = self._frame_recorder
            if recorder is not None:
                seq, at, window = self.latest_frame_seq, self.latest_frame_monotonic, self.window_handle
        if recorder is not None:
            recorder.offer(frame, seq, at, window)

    def clear_captured_frame(self) -> None:
        with self._lock:
            self.latest_frame = None
            self.latest_frame_monotonic = None
            self.latest_frame_time = 0.0
            self.window_handle = 0
            self.fps = 0.0

    def capture_time(self, frame: np.ndarray, sequence: int) -> float | None:
        """Return the monotonic timestamp for an exact published frame."""
        identity = self.capture_identity(frame, sequence)
        return identity[0] if identity else None

    def capture_identity(self, frame: np.ndarray, sequence: int) -> tuple[float, int] | None:
        with self._lock:
            if self.latest_frame is frame and self.latest_frame_seq == sequence and self.latest_frame_monotonic is not None:
                return self.latest_frame_monotonic, self.window_handle
        return None

    def set_player_pos(self, x: float, y: float) -> None:
        """Update player minimap coordinates and reset stuck timer if position changed."""
        with self._lock:
            dx = abs(self.player_pos[0] - x)
            dy = abs(self.player_pos[1] - y)
            if dx > 0.5 or dy > 0.5:
                self.last_move_time = time.time()
                self.is_stuck = False
            self.player_pos = (x, y)

    def set_player_screen_pos(self, x: float, y: float) -> None:
        """Store camera-estimated player coordinates in game frame space."""
        with self._lock:
            self.player_screen_pos = (x, y)

    def set_focus_input_blocked(self, blocked: bool) -> None:
        """Record whether foreground focus loss is currently blocking outgoing key emission."""
        with self._lock:
            self.focus_input_blocked = bool(blocked)

    def set_buff_focus_state(
        self,
        blocked: bool,
        reason: str = "ready",
        remaining_sec: float = 0.0,
    ) -> None:
        """Record continuous-focus settle state guarding timed buff keystrokes."""
        with self._lock:
            self.buff_focus_blocked = bool(blocked)
            self.buff_focus_reason = str(reason or ("unfocused" if blocked else "ready"))
            self.buff_focus_remaining_sec = max(0.0, float(remaining_sec or 0.0))

    def set_player_pose(self, pose: str) -> None:
        """Store normalized character body pose ('stand', 'prone', 'climbing')."""
        with self._lock:
            norm = str(pose or "stand").strip().lower()
            if norm in ("stand", "prone", "climbing"):
                self.player_pose = norm

    def set_facing(
        self,
        direction: Optional[str],
        source: str = "input",
        confidence: float = 1.0,
    ) -> None:
        """Record latest character facing/pose ('left', 'right', 'climbing', or None) with provenance."""
        with self._lock:
            if direction in ("left", "right", "climbing", None):
                src = str(source or "input")
                if (
                    direction is not None
                    and direction == self.facing_direction
                    and self.facing_source == "visual"
                    and src == "input"
                ):
                    return
                self.facing_direction = direction
                self.facing_source = "none" if direction is None else src
                self.facing_confidence = 0.0 if direction is None else max(0.0, min(1.0, float(confidence)))
                if direction == "climbing":
                    self.player_pose = "climbing"
                elif direction is None:
                    self.player_pose = "stand"

    def set_ropes(self, ropes: List[Any]) -> None:
        """Update active routine rope/ladder segments thread-safely."""
        with self._lock:
            self.ropes = list(ropes)

    def set_current_platform_bounds(self, bounds: Optional[Tuple[float, float, float]]) -> None:
        """Update estimated current walkable platform horizontal bounds (left_x, right_x, foot_y) in minimap px."""
        with self._lock:
            self.current_platform_bounds = bounds

    def set_minimap_map_state(
        self,
        map_id: str = "",
        platforms: Optional[List[Dict[str, Any]]] = None,
        is_safe_zone: bool = False,
        scan_status: str = "idle",
    ) -> None:
        """Update cached minimap topology, safe-zone flag, and scan status thread-safely."""
        with self._lock:
            self.minimap_map_id = str(map_id or "")
            self.minimap_platforms = [dict(p) for p in (platforms or [])]
            self.minimap_is_safe_zone = bool(is_safe_zone)
            self.minimap_scan_status = str(scan_status or "idle")

    def set_health(self, hp: float, mp: float, exp: float = 0.0, valid: bool = True) -> None:
        """Update player health, mana, and exp percentages with HUD validity check."""
        with self._lock:
            self.hp_percent = max(0.0, min(100.0, hp))
            self.mp_percent = max(0.0, min(100.0, mp))
            self.exp_percent = max(0.0, min(100.0, exp))
            self.hud_valid = valid
            if valid:
                self.health_sample_seq += 1
                self.health_updated_at = time.time()

    def set_health_numbers(
        self,
        hp_current: Optional[int] = None,
        hp_max: Optional[int] = None,
        mp_current: Optional[int] = None,
        mp_max: Optional[int] = None,
        exp_value: Optional[int] = None,
        exp_ocr_pct: Optional[float] = None,
    ) -> None:
        """Update OCR-parsed exact numeric HP/MP/EXP HUD values thread-safely."""
        with self._lock:
            if hp_current is not None and hp_max is not None and hp_max > 0:
                self.hp_current = int(hp_current)
                self.hp_max = int(hp_max)
            if mp_current is not None and mp_max is not None and mp_max > 0:
                self.mp_current = int(mp_current)
                self.mp_max = int(mp_max)
            if exp_value is not None:
                self.exp_value = int(exp_value)
            if exp_ocr_pct is not None:
                self.exp_ocr_pct = float(exp_ocr_pct)
            self.hud_numbers_updated_at = time.time()

    def clear_health_numbers(self) -> None:
        """Reset cached exact numeric HUD readings (e.g. when capture stops)."""
        with self._lock:
            self.hp_current = None
            self.hp_max = None
            self.mp_current = None
            self.mp_max = None
            self.exp_value = None
            self.exp_ocr_pct = None
            self.hud_numbers_updated_at = 0.0

    def set_nameplate_state(
        self,
        name: str,
        source: str,
        locked: bool,
        score: float = 0.0,
        preview_bgr: Optional[np.ndarray] = None,
    ) -> None:
        """Publish recognized character name and nameplate lock status for UI display."""
        with self._lock:
            self.player_name_detected = name
            self.player_name_source = source
            self.player_nameplate_locked = locked
            self.player_nameplate_score = float(score)
            self.player_nameplate_preview = preview_bgr.copy() if preview_bgr is not None and preview_bgr.size > 0 else None

    def set_decision_analysis(self, analysis: Dict[str, Any]) -> None:
        """Store latest decision-layer evaluation snapshot for Debug Mode."""
        with self._lock:
            self.decision_analysis = dict(analysis)

    def get_decision_analysis(self) -> Dict[str, Any]:
        """Return a thread-safe shallow copy of the latest decision-layer snapshot."""
        with self._lock:
            return dict(self.decision_analysis)

    def set_active_buff_bonuses(
        self,
        speed_bonus: float,
        jump_bonus: float,
        active_names: Optional[List[str]] = None,
    ) -> None:
        """Update dynamic in-combat buff stat bonuses."""
        with self._lock:
            self.active_buff_speed_bonus = float(speed_bonus)
            self.active_buff_jump_bonus = float(jump_bonus)
            self.active_buff_names = list(active_names or [])

    def set_manual_buff_active(self, buff_key: str, active: bool) -> None:
        """Toggle manual/preview buff activation state for a specific buff key."""
        with self._lock:
            self.manual_buff_overrides[buff_key] = bool(active)

    def clear_manual_buffs(self) -> None:
        """Reset manual buff overrides (e.g. when switching jobs)."""
        with self._lock:
            self.manual_buff_overrides.clear()
            self.active_buff_speed_bonus = 0.0
            self.active_buff_jump_bonus = 0.0
            self.active_buff_names = []

    def get_effective_stats(self) -> Tuple[float, float]:
        """Return clamped effective (speed_pct, jump_pct) combining unbuffed base stats and active buffs."""
        from src.core.config import config

        base_speed = float(config.get("combat.character_stats.base_speed_pct", 100.0))
        base_jump = float(config.get("combat.character_stats.base_jump_pct", 100.0))
        max_speed = float(config.get("combat.character_stats.max_speed_pct", 140.0))
        max_jump = float(config.get("combat.character_stats.max_jump_pct", 123.0))
        with self._lock:
            eff_speed = max(50.0, min(max_speed, base_speed + self.active_buff_speed_bonus))
            eff_jump = max(50.0, min(max_jump, base_jump + self.active_buff_jump_bonus))
            return eff_speed, eff_jump


# Global singleton
context = AppContext()
