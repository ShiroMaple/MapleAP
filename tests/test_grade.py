"""Offline tests for generic gentle-grade platform span extension."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.scene.grade import GradeSettings, extend_grade

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "tests" / "fixtures" / "recordings_assassin" / "record_20261222_104740" / "2020.jpg"
OPTS_PATH = ROOT / "config/profiles/mscw_classic/v09.yaml"


def _opts():
    return yaml.safe_load(OPTS_PATH.read_text(encoding="utf-8"))["grade"]


def _draw_surface(width, height, profile, bg=(30, 30, 30), fg=(150, 200, 230), thickness=None):
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:] = bg
    for col, top_y in profile.items():
        if not 0 <= col < width:
            continue
        end = height if thickness is None else min(height, top_y + thickness)
        img[max(0, top_y):end, col] = fg
    return img


@pytest.mark.parametrize("rows", [1, 2, 3, 4])
def test_grade_block_matches_individual_pixel_checks(rows):
    from src.scene.grade import _grade_scores
    cfg = GradeSettings(**dict(_opts(), surface_rows=rows))
    image = np.random.default_rng(rows).integers(0, 256, (54, 63, 3), dtype=np.uint8)
    masks = ((7, 9, 18, 14), (50, 41, 70, 60), (-1, -2, 5, 5))
    ref = np.array([122., 108.5, 132.])
    l, r, top, bot = 3, 59, 1, len(image) - rows
    scores = _grade_scores(image, l, r, top, bot, masks, ref, cfg)
    for x in range(l, r):
        for y in range(top, bot):
            edge = int(np.abs(image[y+1, x].astype(int) - image[y-1, x]).max())
            below = np.median(image[y+1:y+1+rows, x], axis=0)
            if any(a <= x < c and b <= y < d for a, b, c, d in masks):
                edge = -1
            elif edge < cfg.contrast or (below-ref) @ (below-ref) > cfg.surface_dist**2:
                edge = 0
            assert scores[x-l][y-top] == edge


def test_real_frame_2020_extends_right_grade_past_850():
    if not SAMPLE_PATH.exists():
        pytest.skip("Local excavation recording absent")
    opts = _opts()
    image = cv2.imread(str(SAMPLE_PATH))
    assert image is not None

    left, right = extend_grade(image, 640, 574, (493, 693), [], opts)
    assert left == 493
    assert 850 <= right <= 1100

    # An ignore mask blocking the right slope stops extension before the mask.
    ml, mr = extend_grade(image, 640, 574, (493, 693), [(760, 540, 820, 585)], opts)
    assert ml == 493
    assert 693 <= mr <= 760

    # A mask well below the surface does not block the slope.
    bl, br = extend_grade(image, 640, 574, (493, 693), [(760, 595, 820, 680)], opts)
    assert bl == 493
    assert br == right


def test_uphill_and_downhill_slopes_both_sides_and_inverted_polarity():
    opts = _opts()
    # Right uphill (dark above, bright below).
    profile = {x: 150 for x in range(80, 220)}
    for x in range(220, 420):
        profile[x] = 150 - (x - 220) // 6
    img = _draw_surface(500, 260, profile)
    l, r = extend_grade(img, 150, 150, (80, 232), [], opts)
    assert l == 80
    assert 400 <= r <= 420

    # Right downhill with inverted polarity (bright sky above, dark ground below).
    profile_dn = {x: 120 for x in range(80, 220)}
    for x in range(220, 420):
        profile_dn[x] = 120 + (x - 220) // 6
    img_dn = _draw_surface(500, 260, profile_dn, bg=(220, 230, 240), fg=(45, 55, 70))
    l, r = extend_grade(img_dn, 150, 120, (80, 232), [], opts)
    assert l == 80
    assert 400 <= r <= 420

    # Left uphill + right downhill in one platform, equiluminant chroma edge.
    profile_both = {x: 140 for x in range(200, 320)}
    for x in range(60, 200):
        profile_both[x] = 140 - (200 - x) // 7
    for x in range(320, 460):
        profile_both[x] = 140 + (x - 320) // 7
    img_both = _draw_surface(520, 260, profile_both, bg=(0, 140, 0), fg=(0, 0, 140))
    l, r = extend_grade(img_both, 260, 140, (186, 334), [], opts)
    assert 60 <= l <= 80
    assert 440 <= r <= 460


def test_undulating_gentle_bump_extends_without_losing_track():
    opts = _opts()
    profile = {x: 150 for x in range(80, 220)}
    for x in range(220, 360):
        offset = round(8 * np.sin(np.pi * (x - 220) / 140))
        profile[x] = 150 - offset
    img = _draw_surface(440, 240, profile)
    l, r = extend_grade(img, 150, 150, (80, 232), [], opts)
    assert l == 80
    assert 340 <= r <= 360


def test_flat_platform_with_no_tilt_evidence_keeps_original_span():
    opts = _opts()
    profile = {x: 150 for x in range(60, 460)}
    img = _draw_surface(500, 240, profile)
    span = (100, 260)
    assert extend_grade(img, 180, 150, span, [], opts) == span


def test_stops_at_gap_cliff_steep_slope_and_ignore_mask():
    opts = _opts()
    # Real gap mid-slope stops before the gap.
    profile_gap = {x: 150 for x in range(80, 220)}
    for x in range(220, 310):
        profile_gap[x] = 150 - (x - 220) // 6
    for x in range(320, 420):
        profile_gap[x] = 135 - (x - 320) // 6
    img_gap = _draw_surface(460, 240, profile_gap)
    l, r = extend_grade(img_gap, 150, 150, (80, 232), [], opts)
    assert l == 80
    assert 232 < r <= 310

    # Vertical cliff / step (> step_y) stops immediately.
    profile_cliff = {x: 150 for x in range(80, 220)}
    for x in range(220, 280):
        profile_cliff[x] = 150 - (x - 220) // 6
    for x in range(280, 400):
        profile_cliff[x] = 128
    img_cliff = _draw_surface(440, 240, profile_cliff)
    l, r = extend_grade(img_cliff, 150, 150, (80, 232), [], opts)
    assert l == 80
    assert 232 < r <= 280

    # Overly steep slope (> max_slope) stops before extending up it.
    profile_steep = {x: 180 for x in range(80, 220)}
    for x in range(220, 340):
        profile_steep[x] = 180 - (x - 220) // 2
    img_steep = _draw_surface(400, 260, profile_steep)
    assert extend_grade(img_steep, 150, 180, (80, 220), [], opts) == (80, 220)

    # Ignore mask stops right extension strictly before mask left edge.
    profile_mask = {x: 150 for x in range(80, 220)}
    for x in range(220, 420):
        profile_mask[x] = 150 - (x - 220) // 6
    img_mask = _draw_surface(460, 240, profile_mask)
    l, r = extend_grade(img_mask, 150, 150, (80, 232), [(300, 120, 330, 180)], opts)
    assert l == 80
    assert 232 < r <= 300


def test_rejects_noise_different_surface_and_floating_background_edge():
    opts = _opts()
    rng = np.random.default_rng(11)
    # Random noise beyond the platform must not extend span.
    profile = {x: 150 for x in range(80, 240)}
    img_noise = _draw_surface(420, 240, profile)
    img_noise[:, 240:] = rng.integers(0, 256, (240, 180, 3), dtype=np.uint8)
    assert extend_grade(img_noise, 160, 150, (80, 240), [], opts) == (80, 240)

    # Different surface color beyond span must stop extension.
    img_color = _draw_surface(420, 240, profile, fg=(150, 200, 230))
    for x in range(240, 400):
        img_color[150 - (x - 240) // 6:, x] = (40, 80, 200)
    assert extend_grade(img_color, 160, 150, (80, 240), [], opts) == (80, 240)

    # Floating background ledge well above the real floor must not be jumped to.
    img_float = _draw_surface(420, 240, profile)
    for x in range(240, 400):
        img_float[125 - (x - 240) // 6:132 - (x - 240) // 6, x] = (150, 200, 230)
    assert extend_grade(img_float, 160, 150, (80, 240), [], opts) == (80, 240)

    # Stronger unrelated edge near y-band inside the seed must not hijack the floor edge.
    img_decoy = _draw_surface(420, 240, {**profile, **{x: 150 - (x - 220) // 6 for x in range(220, 400)}})
    img_decoy[140:142, 180:232] = (255, 255, 255)
    l, r = extend_grade(img_decoy, 160, 150, (80, 232), [], opts)
    assert l == 80
    assert 380 <= r <= 400


def test_invalid_inputs_and_options_validation():
    opts = _opts()
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    assert extend_grade(None, 50, 50, (20, 100), [], opts) == (20, 100)
    assert extend_grade(img, 50, 50, None, [], opts) is None
    assert extend_grade(img, 10, 50, (20, 100), [], opts) == (20, 100)
    assert extend_grade(img, 50, 0, (20, 100), [], opts) == (20, 100)
    assert extend_grade(img, 50, 50, (40, 50), [], opts) == (40, 50)
    with pytest.raises(ValueError):
        GradeSettings(**{**opts, "votes": opts["window"] + 1})
    with pytest.raises(ValueError):
        extend_grade(img, 50, 50, (20, 100), [], {**opts, "max_slope": 1.5})


def test_grade_requires_current_and_previous_view_and_preserves_combat_span():
    from tests.test_v14 import make_pipe
    pipe = make_pipe("same")
    pipe.route.home = 150
    pipe.scene.camera.metrics = {"view": "stable"}
    pipe.scene.support.bounds.append((80, 232))
    profile = {x: 150 for x in range(80, 220)}
    for x in range(220, 420):
        profile[x] = 150 - (x - 220) // 6
    frame = _draw_surface(500, 260, profile)
    ref = dict(left=80, right=232, x=150, feet=150)

    def observe(at, image):
        row = dict(platform=ref, position=[150, 160])
        pipe.route._follow_grade(pipe, row, image, at)
        return row

    assert observe(1, frame)["grade"] == "observed"
    confirmed = observe(1.1, frame)
    assert confirmed["grade"] == "confirmed" and confirmed["platform"]["right"] >= 400
    assert ref["right"] == 232
    assert observe(1.2, np.zeros_like(frame))["platform"] == ref
    assert observe(1.3, frame)["grade"] == "observed"
    pipe.scene.camera.metrics["view"] = "uncertain"
    assert "grade" not in observe(1.4, frame)
