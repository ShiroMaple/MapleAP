"""
Unit tests for Vision Perception module.
"""

import numpy as np
import pytest
from src.vision.health import HealthBarReader
from src.vision.minimap import MinimapTracker
from src.vision.detector import OnnxYoloDetector
from src.vision.rune_solver import RuneSolver


def test_health_bar_reader():
    reader = HealthBarReader()
    # Synthetic black frame
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    hp, mp, exp = reader.analyze(frame)
    assert hp == 0.0 or hp == 100.0


def test_minimap_tracker_manual_fallback():
    tracker = MinimapTracker()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rect = tracker.locate_minimap(frame)
    assert rect is not None
    assert len(rect) == 4


def test_onnx_yolo_detector():
    detector = OnnxYoloDetector()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    boxes = detector.detect(frame)
    assert isinstance(boxes, list)


def test_rune_solver_init():
    solver = RuneSolver()
    assert solver is not None
    assert "up" in solver.arrow_templates
