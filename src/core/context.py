"""
Shared runtime context holding dynamic state across perception, navigation, safety, and UI.
"""

from __future__ import annotations
import threading
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple
import numpy as np


@dataclass
class DetectionBox:
    """Represents a detected game entity (e.g. mob, item, rune, player)."""
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) relative to game window
    center: Tuple[int, int]          # (cx, cy)
    distance_to_player: float = 0.0


class AppContext:
    """Central singleton holding thread-safe runtime state."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

        # Engine Lifecycle
        self.is_running: bool = False
        self.is_paused: bool = False
        self.start_time: float = 0.0

        # Window & Capture
        self.window_handle: int = 0
        self.window_rect: dict[str, int] = {"left": 0, "top": 0, "width": 1280, "height": 720}
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_frame_time: float = 0.0
        self.fps: float = 0.0

        # Player & Minimap
        self.player_pos: Tuple[float, float] = (0.0, 0.0)
        self.minimap_rect: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, w, h)
        self.minimap_crop: Optional[np.ndarray] = None

        # Health & Resources
        self.hp_percent: float = 100.0
        self.mp_percent: float = 100.0
        self.exp_percent: float = 0.0
        self.last_potion_time: float = 0.0

        # Entities & Combat
        self.detected_mobs: List[DetectionBox] = []
        self.detected_items: List[DetectionBox] = []
        self.detected_strangers: List[Tuple[int, int]] = []

        # Rune Puzzle
        self.rune_active: bool = False
        self.rune_pos: Tuple[float, float] = (0.0, 0.0)
        self.rune_closest_point: Tuple[float, float] = (0.0, 0.0)
        self.rune_attempts: int = 0

        # Navigation & Routine
        self.routine: Any = None
        self.layout: Any = None
        self.current_step_index: int = 0
        self.stage_fright: bool = False  # Mimic human mistakes if strangers are near
        self.is_stuck: bool = False
        self.last_move_time: float = time.time()

        # Input & Controller
        self.input_controller: Any = None

    def update_frame(self, frame: np.ndarray, rect: dict[str, int]) -> None:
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
            self.window_rect = rect

    def set_player_pos(self, x: float, y: float) -> None:
        """Update player minimap coordinates and reset stuck timer if position changed."""
        with self._lock:
            dx = abs(self.player_pos[0] - x)
            dy = abs(self.player_pos[1] - y)
            if dx > 0.5 or dy > 0.5:
                self.last_move_time = time.time()
                self.is_stuck = False
            self.player_pos = (x, y)

    def set_health(self, hp: float, mp: float, exp: float = 0.0) -> None:
        """Update player health, mana, and exp percentages."""
        with self._lock:
            self.hp_percent = max(0.0, min(100.0, hp))
            self.mp_percent = max(0.0, min(100.0, mp))
            self.exp_percent = max(0.0, min(100.0, exp))


# Global singleton
context = AppContext()
