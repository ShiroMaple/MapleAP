import cv2
import numpy as np
import pytest

from src.scene.surface import Surface
from src.vision.floor_drops import FloorDrops


def _make_sprite(h: int = 12, w: int = 10) -> np.ndarray:
    tpl = np.full((h, w), 30, dtype=np.uint8)
    tpl[2:-2, 2:-2] = 220
    tpl[4:-4, 4:-4] = 90
    tpl[0, w // 2] = 250
    tpl[-1, :] = 160
    return tpl


def _paste(frame: np.ndarray, gray_tpl: np.ndarray, x: int, bottom: int) -> None:
    h, w = gray_tpl.shape
    y = bottom - h
    frame[y : y + h, x : x + w] = cv2.cvtColor(gray_tpl, cv2.COLOR_GRAY2BGR)


def _options(**overrides) -> dict:
    base = {"score": 0.85, "bottom_slop_px": 4, "merge_px": 8}
    base.update(overrides)
    return base


def test_detects_sorted_drops_on_floor_and_filters_vertical_and_bounds():
    sprite = _make_sprite()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    floor = Surface(left=40, right=280, start=40, end=280, top=180, rise=0)

    _paste(frame, sprite, 210, 180)  # valid right
    _paste(frame, sprite, 90, 183)  # valid left (within slop)
    _paste(frame, sprite, 150, 160)  # floating above floor
    _paste(frame, sprite, 150, 200)  # below floor
    _paste(frame, sprite, 20, 180)  # outside floor.left
    _paste(frame, sprite, 290, 180)  # outside floor.right

    detector = FloorDrops(_options(), [sprite])
    assert detector.detect(frame, floor) == [95.0, 215.0]


def test_detects_on_ramp_and_scans_only_near_floor(monkeypatch):
    sprite = _make_sprite()
    frame = np.zeros((300, 320, 3), dtype=np.uint8)
    floor = Surface(left=20, right=300, start=100, end=200, top=180, rise=40)

    _paste(frame, sprite, 235, 220)  # on lower segment (y=220)
    ramp_x = 145
    ramp_cx = ramp_x + sprite.shape[1] / 2.0
    _paste(frame, sprite, ramp_x, round(floor.height(ramp_cx)))  # on ramp (y=200)
    _paste(frame, sprite, 235, 180)  # matches upper height, floating over lower segment

    shapes = []
    real_match = cv2.matchTemplate

    def spy_match(image, templ, method):
        shapes.append(image.shape)
        return real_match(image, templ, method)

    monkeypatch.setattr(cv2, "matchTemplate", spy_match)

    detector = FloorDrops(_options(bottom_slop_px=3), [sprite])
    assert detector.detect(frame, floor) == [150.0, 240.0]
    assert shapes
    assert all(h < frame.shape[0] // 2 for h, _ in shapes)


def test_merges_nearby_duplicates_keeping_stronger_peak():
    sprite = _make_sprite()
    perturbed = sprite.copy()
    perturbed[2:4, 2:5] = 40
    score = cv2.minMaxLoc(cv2.matchTemplate(perturbed, sprite, cv2.TM_CCOEFF_NORMED))[1]
    assert 0.7 <= score < 1.0

    frame = np.zeros((200, 260, 3), dtype=np.uint8)
    floor = Surface(left=0, right=260, start=0, end=260, top=150, rise=0)

    _paste(frame, perturbed, 100, 150)  # weaker match on left (cx=105.0)
    _paste(frame, sprite, 112, 150)  # stronger match on right (cx=117.0, within merge_px=15)
    _paste(frame, sprite, 145, 150)  # distinct drop (cx=150.0)

    detector = FloorDrops(_options(score=0.7, merge_px=15), [sprite])
    assert detector.detect(frame, floor) == [117.0, 150.0]


def test_multi_template_same_item_merges_to_single_center():
    sprite = _make_sprite()
    shifted = np.roll(sprite, 1, axis=1)
    frame = np.zeros((200, 260, 3), dtype=np.uint8)
    floor = Surface(left=0, right=260, start=0, end=260, top=150, rise=0)
    _paste(frame, sprite, 120, 150)

    detector = FloorDrops(_options(score=0.6, merge_px=6), [shifted, sprite])
    assert detector.detect(frame, floor) == [125.0]


def test_degenerate_templates_and_empty_inputs_are_safe():
    sprite = _make_sprite()
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    floor = Surface(left=0, right=160, start=0, end=160, top=80, rise=0)
    _paste(frame, sprite, 60, 80)

    degenerate = [
        None,
        np.empty((0, 0), dtype=np.uint8),
        np.full((10, 10), 128, dtype=np.uint8),
        np.array([[200]], dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.uint8),
        np.array([[0.0, np.nan], [1.0, 2.0]], dtype=np.float32),
        np.arange(16, dtype=np.int32).reshape(4, 4),
    ]

    assert FloorDrops(_options(), degenerate).detect(frame, floor) == []
    assert FloorDrops(_options(), []).detect(frame, floor) == []
    assert FloorDrops(_options(score=0.0), [sprite]).detect(
        np.zeros((120, 160, 3), dtype=np.uint8), floor
    ) == []

    detector = FloorDrops(_options(), [*degenerate, sprite])
    assert detector.detect(frame, floor) == [65.0]
    assert detector.detect(None, floor) == []
    assert detector.detect(np.empty((0, 0, 3), dtype=np.uint8), floor) == []
    assert detector.detect(np.zeros((120, 160), dtype=np.uint8), floor) == []
    assert detector.detect(frame, None) == []
    assert detector.detect(frame, Surface(100, 50, 50, 100, 80, 0)) == []
    assert detector.detect(frame, Surface(0, 160, 0, 160, float("nan"), 0)) == []


def test_image_edge_and_out_of_frame_floors_do_not_crash():
    sprite = _make_sprite(h=14, w=12)
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    _paste(frame, sprite, 0, 100)  # flush with left and bottom edges

    assert FloorDrops(_options(), [sprite]).detect(
        frame, Surface(0, 120, 0, 120, 100, 0)
    ) == [6.0]
    # Floor too close to top edge for full template height
    assert FloorDrops(_options(), [sprite]).detect(
        frame, Surface(0, 120, 0, 120, 5, 0)
    ) == []
    # Floor outside frame horizontally and vertically
    assert FloorDrops(_options(), [sprite]).detect(
        frame, Surface(200, 300, 200, 300, 50, 0)
    ) == []
    assert FloorDrops(_options(), [sprite]).detect(
        frame, Surface(0, 120, 0, 120, 200, 0)
    ) == []


@pytest.mark.parametrize(
    "bad_options",
    [
        {"bottom_slop_px": 4, "merge_px": 8},
        {"score": -0.1, "bottom_slop_px": 4, "merge_px": 8},
        {"score": 1.1, "bottom_slop_px": 4, "merge_px": 8},
        {"score": float("nan"), "bottom_slop_px": 4, "merge_px": 8},
        {"score": True, "bottom_slop_px": 4, "merge_px": 8},
        {"score": 0.8, "bottom_slop_px": 0, "merge_px": 8},
        {"score": 0.8, "bottom_slop_px": 2.5, "merge_px": 8},
        {"score": 0.8, "bottom_slop_px": True, "merge_px": 8},
        {"score": 0.8, "bottom_slop_px": 4, "merge_px": 0},
        {"score": 0.8, "bottom_slop_px": 4, "merge_px": -2},
        {"score": 0.8, "bottom_slop_px": 4, "merge_px": 3.0},
    ],
)
def test_invalid_options_raise(bad_options):
    with pytest.raises(ValueError):
        FloorDrops(bad_options, [])
