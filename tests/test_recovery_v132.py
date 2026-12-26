import inspect
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.decision.recovery_v132 import (
    RecoveringPlate,
    RecoverySettings,
    recovery_settings,
    validate_recovery_settings,
)
from src.scene.motion import MotionSettings, Nameplate

ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = ROOT / "config/profiles/mscw.yaml"
TRIAL_DIR = ROOT / "tests/fixtures/recordings/v131_003625"


def _make_motion_cfg(**overrides):
    data = dict(
        ignore_rects=[],
        max_step_px=64.0,
        inlier_px=1.6,
        consensus=0.62,
        plate_size=[24, 12],
        plate_score=0.72,
        plate_margin=0.09,
        search_px=20,
        walk_px_sec=22.0,
        impulse_px_sec=285.0,
        rise_px_sec=135.0,
        settle_sec=0.16,
    )
    data.update(overrides)
    return MotionSettings(**data)


def _make_glyph_patch():
    # Asymmetric 24x12 pattern so upper half alone is distinctive and non-repeating.
    rows = [
        "........................",
        "..###..#...#..####..#...",
        "..#....#...#..#..#..##..",
        "..###..#####..####..#.#.",
        "....#..#...#..#.#...#..#",
        "..###..#...#..#..#..#...",
        "........................",
        ".####..#...#..###...#...",
        ".#..#..##.##..#..#..#...",
        ".####..#.#.#..#..#..####",
        ".#..#..#...#..###...#...",
        "........................",
    ]
    patch = np.zeros((12, 24), dtype=np.uint8)
    for y, line in enumerate(rows):
        for x, ch in enumerate(line):
            if ch == "#":
                patch[y, x] = 240
    return patch


def _draw_patch(canvas, patch, center, occlude_rows=None):
    h, w = patch.shape
    cx, cy = center
    l, t = cx - w // 2, cy - h // 2
    canvas[t : t + h, l : l + w] = patch
    if occlude_rows is not None:
        # Simulate an opaque quickslot bar covering the lower part of the nameplate.
        canvas[t + occlude_rows : t + h, l : l + w] = 0
        if t + occlude_rows + 2 < t + h:
            canvas[t + occlude_rows + 2, l : l + w] = 250


def _make_settings(**overrides):
    data = dict(
        timeout_s=3.0,
        partial_top_ratio=0.5,
        partial_min_rows=4,
        partial_min_glyph_px=12,
        partial_score=0.60,
        partial_margin=0.15,
        partial_search_px=30,
        partial_confirm_frames=2,
        full_score=0.72,
        full_margin=0.09,
        full_confirm_frames=2,
        confirm_step_px=16.0,
        ignore_rects=(),
        area=None,
    )
    data.update(overrides)
    return RecoverySettings(**data)


def _make_plate(center=(100, 80)):
    cfg = _make_motion_cfg()
    patch = _make_glyph_patch()
    seed = np.zeros((200, 320), dtype=np.uint8)
    _draw_patch(seed, patch, center)
    return Nameplate(seed, center, cfg, 220), patch


def test_recovery_settings_loads_mscw_profile():
    profile = yaml.safe_load(PROFILE_PATH.read_text())
    settings = recovery_settings(profile)
    assert settings.timeout_s > 0
    assert settings.partial_confirm_frames >= 2
    assert settings.full_confirm_frames >= 2
    assert (283, 729, 1081, 796) in settings.ignore_rects
    assert (0, 29, 197, 220) in settings.ignore_rects
    assert settings.area == (0, 29, 1366, 796)


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("timeout_s", 0),
        ("timeout_s", -1.0),
        ("timeout_s", True),
        ("timeout_s", float("nan")),
        ("partial_confirm_frames", 1),
        ("full_confirm_frames", 1),
        ("partial_top_ratio", 1.0),
        ("partial_score", 0.0),
        ("partial_margin", 1.0),
        ("partial_search_px", 0),
        ("confirm_step_px", 0.0),
    ],
)
def test_recovery_settings_validation_rejects_bad_values(field, bad_value):
    path = ROOT / "config/profiles/mscw_classic/recovery_v132.yaml"
    options = yaml.safe_load(path.read_text())
    options[field] = bad_value
    with pytest.raises(ValueError):
        validate_recovery_settings(options, "mscw_classic")


def test_recovery_settings_missing_profile_raises():
    with pytest.raises(ValueError):
        recovery_settings({"profile_name": "nonexistent_profile_xyz"})


def test_wrapper_passthrough_and_signature():
    plate, _ = _make_plate((100, 80))
    wrapped = RecoveringPlate(plate, _make_settings())
    assert list(inspect.signature(wrapped.locate).parameters) == list(
        inspect.signature(plate.locate).parameters
    )
    assert wrapped.cfg is plate.cfg
    assert wrapped.glyph_min == plate.glyph_min
    assert wrapped.size == plate.size
    assert wrapped.center == plate.center
    assert wrapped.box() == plate.box()
    assert np.array_equal(wrapped.template, plate.template)
    assert np.array_equal(wrapped.glyphs(np.array([[230]], dtype=np.uint8)), np.array([[255]], dtype=np.uint8))

    wrapped.center = (120, 85)
    assert plate.center == (120, 85)
    assert wrapped.box() == plate.box()


def test_normal_tracking_unchanged_and_template_immutable():
    plate, patch = _make_plate((100, 80))
    ref_plate, _ = _make_plate((100, 80))
    original = plate.template.copy()
    wrapped = RecoveringPlate(plate, _make_settings())

    for center in ((100, 80), (106, 80), (112, 81), (108, 79)):
        frame = np.zeros((200, 320), dtype=np.uint8)
        _draw_patch(frame, patch, center)
        assert wrapped.locate(frame, (0, 0)) == ref_plate.locate(frame, (0, 0))
    assert np.array_equal(plate.template, original)


def test_partial_recovery_requires_confirmation_and_tracks_without_prediction():
    plate, patch = _make_plate((100, 80))
    original = plate.template.copy()
    wrapped = RecoveringPlate(plate, _make_settings(partial_confirm_frames=2))

    # First occluded frame: must NOT return position or mutate plate.center.
    f1 = np.zeros((200, 320), dtype=np.uint8)
    _draw_patch(f1, patch, (105, 80), occlude_rows=6)
    pos, score = wrapped.locate(f1, (0, 0))
    assert pos is None
    assert score >= 0.60
    assert plate.center == (100, 80)

    # Second consistent occluded frame: confirms and starts tracking.
    f2 = np.zeros((200, 320), dtype=np.uint8)
    _draw_patch(f2, patch, (110, 80), occlude_rows=6)
    pos, _ = wrapped.locate(f2, (0, 0))
    assert pos == (110, 80)
    assert plate.center == (110, 80)

    # Subsequent occluded frame tracks smoothly.
    f3 = np.zeros((200, 320), dtype=np.uint8)
    _draw_patch(f3, patch, (114, 80), occlude_rows=6)
    pos, _ = wrapped.locate(f3, (0, 0))
    assert pos == (114, 80)

    # Blank frame must drop immediately (no prediction authorization).
    blank = np.zeros((200, 320), dtype=np.uint8)
    pos, _ = wrapped.locate(blank, (0, 0))
    assert pos is None
    assert plate.center == (114, 80)

    # After total loss, partial match must confirm over multiple frames again.
    pos, _ = wrapped.locate(f3, (0, 0))
    assert pos is None
    pos, _ = wrapped.locate(f3, (0, 0))
    assert pos == (114, 80)

    # Uncovering returns immediately to full tracking with original template intact.
    full = np.zeros((200, 320), dtype=np.uint8)
    _draw_patch(full, patch, (118, 80))
    pos, fscore = wrapped.locate(full, (0, 0))
    assert pos == (118, 80)
    assert fscore == 1.0
    assert np.array_equal(plate.template, original)


def test_long_distance_full_recovery_requires_confirmation_and_delta_compensation():
    plate, patch = _make_plate((60, 80))
    wrapped = RecoveringPlate(plate, _make_settings(full_confirm_frames=2, confirm_step_px=12.0))

    far1 = np.zeros((200, 320), dtype=np.uint8)
    _draw_patch(far1, patch, (240, 120))
    pos, score = wrapped.locate(far1, (0, 0))
    assert pos is None
    assert score == 1.0
    assert plate.center == (60, 80)

    # Jump to an unrelated far spot resets streak instead of confirming.
    far_jump = np.zeros((200, 320), dtype=np.uint8)
    _draw_patch(far_jump, patch, (180, 50))
    pos, _ = wrapped.locate(far_jump, (0, 0))
    assert pos is None
    assert plate.center == (60, 80)

    # Consistent shift matching camera delta confirms on second frame.
    far_shifted = np.zeros((200, 320), dtype=np.uint8)
    _draw_patch(far_shifted, patch, (170, 54))
    pos, _ = wrapped.locate(far_shifted, (-10, 4))
    assert pos == (170, 54)
    assert plate.center == (170, 54)


def test_ambiguous_full_and_partial_matches_are_rejected():
    plate, patch = _make_plate((60, 80))
    wrapped = RecoveringPlate(plate, _make_settings(full_confirm_frames=2, partial_confirm_frames=2))

    # Two identical full nameplates far from initial center: never confirm.
    dup_full = np.zeros((200, 320), dtype=np.uint8)
    _draw_patch(dup_full, patch, (180, 80))
    _draw_patch(dup_full, patch, (260, 80))
    for _ in range(3):
        pos, _ = wrapped.locate(dup_full, (0, 0))
        assert pos is None
    assert plate.center == (60, 80)

    # Two identical partial upper halves inside local search ROI: never confirm.
    dup_partial = np.zeros((200, 320), dtype=np.uint8)
    _draw_patch(dup_partial, patch, (60, 80), occlude_rows=6)
    _draw_patch(dup_partial, patch, (60, 100), occlude_rows=6)
    for _ in range(3):
        pos, _ = wrapped.locate(dup_partial, (0, 0))
        assert pos is None
    assert plate.center == (60, 80)

    # Masking out the duplicate copy via ignore_rects allows recovery of the real one.
    masked_settings = _make_settings(
        full_confirm_frames=2,
        ignore_rects=((240, 65, 280, 95),),
    )
    wrapped_masked = RecoveringPlate(plate, masked_settings)
    assert wrapped_masked.locate(dup_full, (0, 0))[0] is None
    assert wrapped_masked.locate(dup_full, (0, 0))[0] == (180, 80)


def test_partial_disabled_when_upper_template_lacks_glyphs():
    cfg = _make_motion_cfg()
    seed = np.zeros((100, 100), dtype=np.uint8)
    # Glyphs only in bottom rows; upper 6 rows are completely blank.
    seed[50:54, 42:58] = 240
    plate = Nameplate(seed, (50, 48), cfg, 220)
    wrapped = RecoveringPlate(plate, _make_settings(partial_min_glyph_px=5))
    assert wrapped.locate(np.zeros((100, 100), dtype=np.uint8), (0, 0)) == (None, 0.0)


@pytest.mark.skipif(not (TRIAL_DIR / "trial.json").is_file(), reason="manual trial recording absent")
def test_real_trial_quickbar_occlusion_recovers_fast_and_ignores_hud():
    profile = yaml.safe_load(PROFILE_PATH.read_text())
    trial = json.loads((TRIAL_DIR / "trial.json").read_text())
    motion_cfg = MotionSettings(**profile["vision"]["detection"]["motion"])
    glyph_min = profile["vision"]["player_tracker"]["glyph_min_gray"]
    settings = recovery_settings(profile)

    frame1 = cv2.imread(str(TRIAL_DIR / "1.jpg"), cv2.IMREAD_GRAYSCALE)
    plate = Nameplate(frame1, trial["plate"], motion_cfg, glyph_min)
    ref_plate = Nameplate(frame1, trial["plate"], motion_cfg, glyph_min)
    original_template = plate.template.copy()
    wrapped = RecoveringPlate(plate, settings)

    rows = trial["rows"]
    recovered_at = None
    lost_during_occlusion = 0
    for row in rows:
        fnum = row["frame"]
        img_path = TRIAL_DIR / f"{fnum}.jpg"
        if not img_path.is_file():
            continue
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        delta = tuple(row["camera"].get("delta", (0, 0)))
        pos, _ = wrapped.locate(gray, delta)
        if fnum < 60:
            ref_pos, _ = ref_plate.locate(gray, delta)
            assert pos == ref_pos
        else:
            if pos is not None:
                # Never jump onto the bottom status-bar copy of the player name around (390, 785).
                assert pos[1] < 729
                if recovered_at is None:
                    recovered_at = fnum
            elif recovered_at is not None and fnum <= 1284:
                lost_during_occlusion += 1

    assert recovered_at == 61
    assert lost_during_occlusion == 0
    assert wrapped.center == (847, 616)
    assert np.array_equal(plate.template, original_template)


@pytest.mark.skipif(not (TRIAL_DIR / "1300.jpg").is_file(), reason="manual trial recording absent")
def test_real_trial_distant_full_recovery_ignores_hud_and_confirms():
    profile = yaml.safe_load(PROFILE_PATH.read_text())
    trial = json.loads((TRIAL_DIR / "trial.json").read_text())
    motion_cfg = MotionSettings(**profile["vision"]["detection"]["motion"])
    glyph_min = profile["vision"]["player_tracker"]["glyph_min_gray"]
    settings = recovery_settings(profile)

    frame1 = cv2.imread(str(TRIAL_DIR / "1.jpg"), cv2.IMREAD_GRAYSCALE)
    frame1300 = cv2.imread(str(TRIAL_DIR / "1300.jpg"), cv2.IMREAD_GRAYSCALE)
    plate = Nameplate(frame1, trial["plate"], motion_cfg, glyph_min)
    original_template = plate.template.copy()
    wrapped = RecoveringPlate(plate, settings)

    # Frame 1300 has the real nameplate at (887, 616) and a HUD copy at (390, 785).
    assert wrapped.locate(frame1300, (0, 0))[0] is None
    pos, score = wrapped.locate(frame1300, (0, 0))
    assert pos == (887, 616)
    assert score >= 0.95
    assert np.array_equal(plate.template, original_template)


def test_visible_side_requires_unique_repeated_evidence():
    plate, glyph = _make_plate()
    cfg = _make_settings(plate_side=dict(width=8, min_score=.9, min_pixels=12))
    tracker = RecoveringPlate(plate, cfg)
    gray = np.zeros((200, 320), np.uint8)
    gray[74:86, 88:96] = glyph[:, :8]
    gray[74:86, 110:118] = glyph[:, :8]
    for _ in range(3):
        assert tracker.locate(gray, (0, 0))[0] is None
    gray[:, 110:] = 0
    assert tracker.locate(gray, (0, 0))[0] is None
    assert tracker.locate(gray, (0, 0))[0] == (100, 80)
    gray[:] = 0
    assert tracker.locate(gray, (0, 0))[0] is None


def test_head_requires_unique_fresh_hits_and_restores_original_plate():
    plate, glyph = _make_plate()
    tracker = RecoveringPlate(plate, _make_settings())
    patch = np.random.default_rng(2).integers(0, 210, (12, 16), dtype=np.uint8)
    tracker.configure_head(dict(crop=[0, 0, 16, 12], origin=[-8, -30], score=.93, margin=.12),
                           dict(left=patch, right=patch[:, ::-1]))
    image = np.zeros((200, 320), np.uint8)
    image[50:62, 92:108] = patch
    image[50:62, 117:133] = patch
    for _ in range(3):
        assert tracker.locate(image, (0, 0))[0] is None
    image[:, 117:] = 0
    assert tracker.locate(image, (0, 0))[0] is None
    assert tracker.locate(image, (0, 0))[0] == (100, 80)
    assert tracker.head_only
    image[:] = 0
    assert tracker.locate(image, (0, 0))[0] is None
    _draw_patch(image, glyph, (101, 80))
    assert tracker.locate(image, (0, 0))[0] == (101, 80)
    assert not tracker.head_only
