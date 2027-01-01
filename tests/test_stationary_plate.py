"""MSCW offline stationary glyph recovery, including actual clipped frame boundaries."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.decision.recovery_v132 import recovery_settings
from tests.test_stationary import _make_stationary


def _render(pipe, frame, point, gray=204):
    plate = pipe.calibrated_plate
    h, w = plate.shape
    x, y = point[0] - w // 2, point[1] - h // 2
    left, right = max(0, x), min(frame.shape[1], x+w)
    frame[y:y+h, left:right] = np.where(plate[:, left-x:right-x, None], gray, 0)


@pytest.mark.parametrize("edge", ["left", "right", "middle"])
def test_dim_glyphs_require_two_frames_and_no_coasting(edge):
    pipe, _, _, _ = _make_stationary()
    frame = np.zeros((*pipe.size[::-1], 3), dtype=np.uint8)
    w = pipe.calibrated_plate.shape[1]
    x = {"left": int(w*.43), "right": pipe.size[0]-int(w*.43), "middle": pipe.center[0]}[edge]
    point = (x, pipe.center[1])
    pipe.scene.last, pipe.center = 1., point
    _render(pipe, frame, point)
    assert pipe._locate_plate(frame) is None
    assert pipe.scene.plate.observation.kind == "partial_pending"
    assert pipe._locate_plate(frame.copy()) == point
    assert pipe.scene.plate.contrast
    assert pipe._locate_plate(np.zeros_like(frame)) is None
    assert pipe._locate_plate(frame.copy()) is None


@pytest.mark.parametrize("direction", (0, 1))
def test_resampled_columns_require_a_unique_second_match_and_a_fresh_frame(direction):
    pipe, _, _, _ = _make_stationary()
    x, y = pipe.center
    kernel = np.array([[.45, .55]], dtype=np.float32)

    def blended(row, duplicate=False):
        image = np.zeros((*pipe.size[::-1], 3), dtype=np.uint8)
        _render(pipe, image, (x, row), 255)
        if duplicate:
            _render(pipe, image, (x, row+40), 255)
        image = np.maximum(image, 45)
        return cv2.filter2D(image, -1, kernel if direction else kernel[:, ::-1], anchor=(direction, 0))

    assert pipe._locate_plate(blended(y)) is None
    assert pipe.scene.plate.observation.kind == "partial_pending"
    assert pipe._locate_plate(blended(y+25)) == (x, y+25)
    assert pipe.scene.plate.contrast
    assert pipe._locate_plate(blended(y+25, duplicate=True)) is None
    assert pipe.scene.plate.observation.kind == "ambiguous"


def test_dark_or_duplicate_names_do_not_authorize_stationary_position():
    pipe, _, _, _ = _make_stationary()
    frame = np.zeros((*pipe.size[::-1], 3), dtype=np.uint8)
    _render(pipe, frame, pipe.center, gray=100)
    for _ in range(2):
        assert pipe._locate_plate(frame.copy()) is None
    x, y = pipe.center
    _render(pipe, frame, (x, y))
    _render(pipe, frame, (x, y+40))
    for _ in range(2):
        assert pipe._locate_plate(frame.copy()) is None
        assert pipe.scene.plate.observation.kind == "ambiguous"


def test_ignored_hud_glyphs_cannot_recover_position():
    pipe, _, _, _ = _make_stationary()
    frame = np.zeros((*pipe.size[::-1], 3), dtype=np.uint8)
    x, y = pipe.center
    w, h = pipe.motion.plate_size
    pipe.recovery = replace(pipe.recovery, ignore_rects=((x-w, y-h, x+w, y+h),))
    _render(pipe, frame, pipe.center)
    for _ in range(2):
        assert pipe._locate_plate(frame.copy()) is None


def test_stationary_waits_six_seconds_with_no_movement_then_stops(monkeypatch):
    pipe, _, _, profile = _make_stationary()
    assert pipe.recovery.timeout_s == 6. and recovery_settings(profile).timeout_s == 3.
    frame = np.zeros((*pipe.size[::-1], 3), dtype=np.uint8)
    monkeypatch.setattr(pipe, "read_vitals", lambda _f: (90., 90.))
    monkeypatch.setattr(pipe.stock_monitor, "observe", lambda *a, **kw: None)
    for i in range(31):
        at = 1. + i/5
        row = pipe.step(frame, at, clock=lambda: at+.01)
        assert row["action"] == "pause"
        assert row["reason"] == ("position_recovery" if i < 30 else "position_lost")
    assert pipe.stop_reason == "position_lost"
