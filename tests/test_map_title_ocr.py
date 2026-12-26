"""Tests for lightweight macOS Vision minimap title OCR."""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import yaml

from src.vision import map_title_ocr

_ROOT = Path(__file__).resolve().parents[1]
_PROFILE_PATH = _ROOT / "config" / "profiles" / "mscw.yaml"
_RECORD_FRAME = _ROOT / "tests" / "fixtures" / "recordings_assassin" / "record_20261224_094503" / "1.jpg"


def _load_map_title_cfg() -> dict:
    with _PROFILE_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)["vision"]["minimap"]["map_title"]


def _synthetic_crop(width: int = 200, height: int = 120) -> np.ndarray:
    img = np.full((height, width, 3), 150, dtype=np.uint8)
    # Paint bright glyph-like strokes inside default box [48, 26, 142, 34].
    img[32:44, 60:110:4] = 250
    img[48:56, 60:130:5] = 250
    return img


def test_read_title_rejects_invalid_crop_and_cfg():
    cfg = _load_map_title_cfg()
    crop = _synthetic_crop()
    assert map_title_ocr.read_title(None, cfg) is None  # type: ignore[arg-type]
    assert map_title_ocr.read_title(np.zeros((100, 200), dtype=np.uint8), cfg) is None
    assert map_title_ocr.read_title(np.zeros((100, 200, 4), dtype=np.uint8), cfg) is None
    assert map_title_ocr.read_title(crop.astype(np.float32), cfg) is None
    assert map_title_ocr.read_title(crop[:40, :100], cfg) is None
    assert map_title_ocr.read_title(crop, None) is None  # type: ignore[arg-type]
    assert map_title_ocr.read_title(crop, {"box": [48, 26, 142, 34], "brightness_min": True}) is None
    assert map_title_ocr.read_title(crop, {"box": [True, 26, 142, 34], "brightness_min": 240}) is None
    assert map_title_ocr.read_title(crop, {"box": [48, 26, 142, 34], "right_inset": -1, "brightness_min": 240}) is None
    assert map_title_ocr.read_title(crop, {"box": [48, 26, 142, 34], "brightness_min": 256}) is None


def test_read_title_skips_ocr_on_blank_or_saturated_region():
    cfg = _load_map_title_cfg()
    dark = np.full((120, 200, 3), 100, dtype=np.uint8)
    bright = np.full((120, 200, 3), 255, dtype=np.uint8)
    with patch.object(map_title_ocr, "_run_vision_ocr") as mock_ocr:
        assert map_title_ocr.read_title(dark, cfg) is None
        assert map_title_ocr.read_title(bright, cfg) is None
        mock_ocr.assert_not_called()


def test_read_title_applies_right_inset_and_preserves_roman_numerals():
    cfg = {"box": [48, 26, 142, 34], "right_inset": 4, "brightness_min": 240}
    crop = _synthetic_crop(width=155, height=120)
    captured = {}

    def fake_ocr(img):
        captured["shape"] = img.shape
        return [
            ("Primeval Forest II", 0.99, 0.05, 0.25, 0.25),
            ("Shallow Passage", 1.0, 0.05, 0.65, 0.25),
        ]

    with patch.object(map_title_ocr, "_run_vision_ocr", side_effect=fake_ocr):
        assert map_title_ocr.read_title(crop, cfg) == "Shallow Passage Primeval Forest II"
    # width = (155 - 4 - 48) * 4 + 2 * 20 = 452, height = 34 * 4 + 2 * 20 = 176
    assert captured["shape"] == (176, 452, 3)


def test_read_title_orders_same_line_and_rejects_uncertain_results():
    cfg = _load_map_title_cfg()
    crop = _synthetic_crop()
    with patch.object(
        map_title_ocr,
        "_run_vision_ocr",
        return_value=[
            ("III", 0.98, 0.72, 0.30, 0.24),
            ("Excavation Site", 0.99, 0.05, 0.28, 0.24),
            ("Victoria Road", 1.0, 0.05, 0.72, 0.24),
        ],
    ):
        assert map_title_ocr.read_title(crop, cfg) == "Victoria Road Excavation Site III"

    for bad in (
        [],
        [("Deep Passage", 0.5, 0.05, 0.7, 0.24)],
        [("Deep Passage", 1.0, 0.05, 0.7, 0.24), ("Decayed Tunnel !", 1.0, 0.05, 0.3, 0.24)],
        [("12345", 1.0, 0.05, 0.5, 0.24)],
        None,
    ):
        with patch.object(map_title_ocr, "_run_vision_ocr", return_value=bad):
            assert map_title_ocr.read_title(crop, cfg) is None


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Vision OCR requires Darwin")
@pytest.mark.skipif(not _RECORD_FRAME.exists(), reason="offline sample frame missing")
def test_read_title_offline_decayed_tunnel():
    from src.decision.patrol_bounds import MinimapReader

    frame = cv2.imread(str(_RECORD_FRAME))
    assert frame is not None
    sample = MinimapReader("mscw_classic").read(frame)
    assert sample is not None and sample.crop is not None
    title = map_title_ocr.read_title(sample.crop, _load_map_title_cfg())
    assert title in {"Deep Passage Decayed Tunnel I", "Decayed Tunnel I"}


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Vision OCR requires Darwin")
@pytest.mark.parametrize(
    ("fixture_name", "expected"),
    [
        ("mscw_classic_screen_capture_kit.png", "Victoria Road The Hill East of Henesys"),
        ("mscw_classic_sunset_sky.png", "Victoria Road Sunset Sky"),
    ],
)
def test_read_title_offline_fixtures(fixture_name: str, expected: str):
    fixture = _ROOT / "tests" / "fixtures" / "minimap" / fixture_name
    crop = cv2.imread(str(fixture))
    assert crop is not None
    assert map_title_ocr.read_title(crop, _load_map_title_cfg()) == expected
