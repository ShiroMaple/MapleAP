"""Tests for continuous flat-lip rock_path extension across background seams and fog."""
import json
from pathlib import Path
import unittest

import cv2
import numpy as np
import yaml

from src.scene.rock_path import RockPathSettings, rock_span


ROOT = Path(__file__).resolve().parents[1]
BASE_CFG = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
V09_CFG = yaml.safe_load((ROOT / "config/profiles/mscw_classic/v09.yaml").read_text())
DEFAULT_OPTIONS = V09_CFG["rock_path"]
REAL_MASKS = (
    *BASE_CFG["vision"]["detection"]["motion"]["ignore_rects"],
    *V09_CFG["ramp_support"]["occlusions"],
)

REC_BLV = ROOT / "tests/fixtures/recordings_assassin/record_20261222_230303"
BLV_FRAMES = (759, 912, 963, 1142, 1381, 1434)
IMG_1397 = ROOT / "tests/fixtures/recordings_assassin/record_20261222_143342/1397.jpg"
IMG_1866 = ROOT / "tests/fixtures/recordings_assassin/record_20261222_143050/1866.jpg"
IMG_222044_FINAL = ROOT / "tests/fixtures/recordings_assassin/norecord_20261222_222044/final.jpg"
IMG_222142_35 = ROOT / "tests/fixtures/recordings_assassin/record_20261222_222142/35.jpg"
IMG_222142_36 = ROOT / "tests/fixtures/recordings_assassin/record_20261222_222142/36.jpg"


def _make_canvas(h=300, w=900, bg=(25, 30, 38)):
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[:, :] = bg
    return img


def _draw_textured_rock(
    img,
    x0,
    x1,
    top_y,
    thickness=40,
    lip=(150, 203, 248),
    body=(95, 135, 175),
    crack=(35, 50, 75),
    seam=(30, 42, 60),
):
    h, w = img.shape[:2]
    x0, x1 = max(0, x0), min(w, x1)
    y_bot = min(h, top_y + thickness)
    if top_y >= 2:
        img[top_y - 2:top_y, x0:x1] = seam
    img[top_y:min(h, top_y + 4), x0:x1] = lip
    img[min(h, top_y + 4):y_bot, x0:x1] = body
    for x in range(x0, x1, 12):
        img[min(h, top_y + 4):y_bot, x:min(x1, x + 2)] = crack
    for y in range(top_y + 8, y_bot, 7):
        img[y:min(y_bot, y + 2), x0:x1] = crack


def _blend_white_fog(img, x0, x1, y0, y1, alpha):
    patch = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = np.clip((1.0 - alpha) * patch + alpha * 255.0, 0, 255).astype(np.uint8)


class RockLipRealFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        trial_path = REC_BLV / "trial.json"
        if trial_path.exists():
            data = json.loads(trial_path.read_text())
            cls.blv_rows = {r["frame"]: r for r in data["rows"]}
        else:
            cls.blv_rows = None

    def test_blv_continuous_bottom_floor_extends_across_seams_and_fog(self):
        if self.blv_rows is None:
            self.skipTest("record_20261222_230303 unavailable")
        for fid in BLV_FRAMES:
            img_path = REC_BLV / f"{fid}.jpg"
            if not img_path.exists():
                self.skipTest(f"{img_path.name} unavailable")
            img = cv2.imread(str(img_path))
            ref = self.blv_rows[fid]["platform"]
            px, py = ref["x"], ref["feet"]
            span = rock_span(img, px, py, REAL_MASKS, DEFAULT_OPTIONS)
            self.assertIsNotNone(span, f"frame={fid}")
            left, right = span
            self.assertLessEqual(left, 50, f"frame={fid} span={span}")
            self.assertGreaterEqual(right, 1200, f"frame={fid} span={span}")
            self.assertGreaterEqual(right - left, 1150, f"frame={fid} span={span}")

    def test_bottom_rim_stops_at_visible_riser(self):
        if not self.blv_rows:
            self.skipTest("local recording unavailable")
        job = yaml.safe_load((ROOT / "config/profiles/mscw_classic/jobs/assassin.yaml").read_text())
        tolerance = job["ledge_move"]["max_edge_gap_px"]
        for fid in (323, 325, 431, 436, 490, 546):
            path = REC_BLV / f"{fid}.jpg"
            if not path.exists():
                self.skipTest("frame unavailable")
            row = self.blv_rows[fid]
            ref = row["platform"]
            span = rock_span(cv2.imread(str(path)), ref["x"], ref["feet"], REAL_MASKS, DEFAULT_OPTIONS)
            self.assertIsNotNone(span)
            self.assertLessEqual(abs(span[1] - row["ledge_candidate"]["step_x"]), tolerance, fid)

    def test_existing_real_cliffs_and_steps_are_not_crossed(self):
        legacy_masks = ((283, 729, 1081, 796), (935, 652, 1081, 729))
        if IMG_1397.exists():
            span = rock_span(cv2.imread(str(IMG_1397)), 508, 574, legacy_masks, DEFAULT_OPTIONS)
            self.assertIsNotNone(span)
            self.assertGreaterEqual(span[0], 256)
            self.assertGreaterEqual(span[1], 900)
            self.assertLess(span[1], 1045)
        if IMG_1866.exists():
            span = rock_span(cv2.imread(str(IMG_1866)), 663, 574, legacy_masks, DEFAULT_OPTIONS)
            self.assertIsNotNone(span)
            self.assertLessEqual(span[0], 350)
            self.assertLessEqual(span[1], 725)
        if IMG_222044_FINAL.exists():
            span = rock_span(cv2.imread(str(IMG_222044_FINAL)), 738, 616, REAL_MASKS, DEFAULT_OPTIONS)
            self.assertIsNotNone(span)
            self.assertLessEqual(span[0], 50)
            self.assertLessEqual(span[1], 830)
        for path in (IMG_222142_35, IMG_222142_36):
            if path.exists():
                span = rock_span(cv2.imread(str(path)), 711, 616, REAL_MASKS, DEFAULT_OPTIONS)
                self.assertIsNotNone(span, path.name)
                self.assertLessEqual(span[0], 50, path.name)
                self.assertLessEqual(span[1], 770, path.name)


class RockLipSyntheticTests(unittest.TestCase):
    def test_extends_across_darker_background_rock_pillar(self):
        img = _make_canvas()
        # Darker same-hue background cliff behind the continuous foreground floor lip.
        img[90:160, 260:300] = (90, 122, 148)
        img[90:160, 620:660] = (90, 122, 148)
        _draw_textured_rock(img, 40, 860, 160)
        span = rock_span(img, 450, 162, (), DEFAULT_OPTIONS)
        self.assertIsNotNone(span)
        self.assertLessEqual(span[0], 45)
        self.assertGreaterEqual(span[1], 855)

    def test_bridges_translucent_fog_and_reanchors_to_clear_rock(self):
        img = _make_canvas()
        _draw_textured_rock(img, 40, 860, 160)
        # Wide translucent fog band (alpha=0.65) over the right side, with clear rock beyond.
        _blend_white_fog(img, 540, 720, 120, 210, alpha=0.65)
        span = rock_span(img, 360, 162, (), DEFAULT_OPTIONS)
        self.assertIsNotNone(span)
        self.assertLessEqual(span[0], 45)
        self.assertGreaterEqual(span[1], 855)

    def test_generic_no_hue_green_ledge_extends_with_pillar_and_fog(self):
        img = _make_canvas()
        img[100:160, 280:315] = (54, 115, 48)
        _draw_textured_rock(
            img,
            60,
            840,
            160,
            lip=(90, 195, 80),
            body=(52, 125, 48),
            crack=(20, 50, 18),
            seam=(18, 36, 16),
        )
        _blend_white_fog(img, 560, 690, 125, 205, alpha=0.60)
        opts = {**DEFAULT_OPTIONS, "hue_min": None, "hue_max": None}
        span = rock_span(img, 420, 162, (), opts)
        self.assertIsNotNone(span)
        self.assertLessEqual(span[0], 65)
        self.assertGreaterEqual(span[1], 835)

    def test_does_not_cross_raised_step_even_with_horizontal_seam(self):
        img = _make_canvas()
        _draw_textured_rock(img, 80, 560, 160)
        # Raised foreground step wall of matching bright rock with a horizontal seam at y=160.
        _draw_textured_rock(img, 560, 840, 110, thickness=90, body=(135, 185, 228))
        img[158:160, 560:840] = (30, 42, 60)
        img[160:163, 560:840] = (150, 203, 248)
        span = rock_span(img, 300, 162, (), DEFAULT_OPTIONS)
        self.assertIsNotNone(span)
        self.assertLessEqual(span[1], 562)

    def test_does_not_cross_gap_or_downward_cliff_on_textured_rock(self):
        gap_img = _make_canvas()
        _draw_textured_rock(gap_img, 80, 480, 160)
        _draw_textured_rock(gap_img, 520, 820, 160)
        span_gap = rock_span(gap_img, 280, 162, (), DEFAULT_OPTIONS)
        self.assertIsNotNone(span_gap)
        self.assertLessEqual(span_gap[1], 482)

        drop_img = _make_canvas()
        _draw_textured_rock(drop_img, 80, 480, 160)
        _draw_textured_rock(drop_img, 480, 820, 188)
        span_drop = rock_span(drop_img, 280, 162, (), DEFAULT_OPTIONS)
        self.assertIsNotNone(span_drop)
        self.assertLessEqual(span_drop[1], 482)

    def test_does_not_commit_trailing_fog_without_clear_reanchor(self):
        img = _make_canvas()
        _draw_textured_rock(img, 80, 720, 160)
        # Translucent fog covering the right end (no clear rock beyond).
        _blend_white_fog(img, 520, 720, 120, 210, alpha=0.65)
        span = rock_span(img, 300, 162, (), DEFAULT_OPTIONS)
        self.assertIsNotNone(span)
        self.assertLessEqual(span[1], 525)

    def test_does_not_cross_opaque_fog_over_ground(self):
        img = _make_canvas()
        _draw_textured_rock(img, 80, 820, 160)
        _blend_white_fog(img, 520, 660, 120, 210, alpha=0.92)
        span = rock_span(img, 300, 162, (), DEFAULT_OPTIONS)
        self.assertIsNotNone(span)
        self.assertLessEqual(span[1], 525)

    def test_ignore_rect_stops_lip_extension(self):
        img = _make_canvas()
        img[90:160, 260:300] = (90, 122, 148)
        _draw_textured_rock(img, 40, 860, 160)
        span = rock_span(img, 450, 162, ((600, 140, 640, 210),), DEFAULT_OPTIONS)
        self.assertIsNotNone(span)
        self.assertLessEqual(span[1], 600)

    def test_settings_defaults_and_validation(self):
        old_keys = {
            k: v for k, v in DEFAULT_OPTIONS.items()
            if k not in {
                "lip_extend", "lip_band", "lip_edge_step", "lip_body_drop",
                "lip_body_std", "lip_body_depth", "lip_min_density", "fog_max_alpha",
                "wall_above_ratio", "wall_above_frac",
            }
        }
        parsed = RockPathSettings(**old_keys)
        self.assertFalse(parsed.lip_extend)
        with self.assertRaises(ValueError):
            RockPathSettings(**{**DEFAULT_OPTIONS, "lip_extend": 1})
        with self.assertRaises(ValueError):
            RockPathSettings(**{**DEFAULT_OPTIONS, "fog_max_alpha": 1.0})
        with self.assertRaises(ValueError):
            RockPathSettings(**{**DEFAULT_OPTIONS, "wall_above_frac": 0.0})


if __name__ == "__main__":
    unittest.main()
