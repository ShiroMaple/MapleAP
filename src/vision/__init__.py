"""
Vision perception package containing minimap tracking, health analysis, YOLO detection, and rune solving.
"""

from src.vision.minimap import MinimapTracker
from src.vision.health import HealthBarReader
from src.vision.detector import OnnxYoloDetector
from src.vision.rune_solver import RuneSolver
from src.vision.stat_checker import CharacterStatChecker, StatCheckResult, parse_stat_panel_boxes
from src.vision.player_tracker import (
    NameplateCandidate,
    PlayerScreenTracker,
    detect_nameplate_pills,
    name_similarity,
    parse_hud_character_name,
)

__all__ = [
    "MinimapTracker",
    "HealthBarReader",
    "OnnxYoloDetector",
    "RuneSolver",
    "CharacterStatChecker",
    "StatCheckResult",
    "parse_stat_panel_boxes",
]
