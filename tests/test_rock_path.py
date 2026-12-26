import yaml
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.scene.rock_path import RockPathSettings, rock_span


ROOT = Path(__file__).resolve().parents[1]
IMG_1397 = ROOT / "tests/fixtures/recordings_assassin/record_20261222_143342/1397.jpg"
IMG_1866 = ROOT / "tests/fixtures/recordings_assassin/record_20261222_143050/1866.jpg"

DEFAULT_OPTIONS = yaml.safe_load(
    (ROOT / "config/profiles/mscw_classic/v09.yaml").read_text()
)["rock_path"]


def _make_canvas(h=300, w=800, sky=(235, 238, 240)):
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[:, :] = sky
    return img


def _draw_rock_curve(img, x0, x1, ys, color=(140, 200, 246), thickness=36):
    for i, x in enumerate(range(x0, x1)):
        y = int(round(ys[i]))
        img[max(0, y):min(img.shape[0], y + thickness), x] = color


class RockPathRealFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if IMG_1397.exists():
            cls.img_1397 = cv2.imread(str(IMG_1397))
        else:
            cls.img_1397 = None
        if IMG_1866.exists():
            cls.img_1866 = cv2.imread(str(IMG_1866))
        else:
            cls.img_1866 = None

    def test_1397_extends_to_900_and_stops_before_cliff_and_step(self):
        if self.img_1397 is None:
            self.skipTest("1397.jpg fixture missing")
        ignore = ((283, 729, 1081, 796), (935, 652, 1081, 729))
        span = rock_span(self.img_1397, 508, 574, ignore, DEFAULT_OPTIONS)
        self.assertIsNotNone(span)
        left, right = span
        self.assertLessEqual(left, 508)
        self.assertGreater(right, 508)
        # Do not cross left cliff (~x=256) or right raised step (~x=1045..1070).
        self.assertGreaterEqual(left, 256)
        self.assertGreaterEqual(right, 900)
        self.assertLess(right, 1045)

    def test_1397_multi_height_seed_search(self):
        if self.img_1397 is None:
            self.skipTest("1397.jpg fixture missing")
        for probe_y in (564, 574, 580):
            span = rock_span(self.img_1397, 508, probe_y, (), DEFAULT_OPTIONS)
            self.assertIsNotNone(span, f"probe_y={probe_y}")
            left, right = span
            self.assertGreaterEqual(left, 256)
            self.assertGreaterEqual(right, 900)
            self.assertLess(right, 1045)

    def test_1866_detected_extends_left_and_stops_before_right_step(self):
        if self.img_1866 is None:
            self.skipTest("1866.jpg fixture missing")
        ignore = ((283, 729, 1081, 796), (935, 652, 1081, 729))
        span = rock_span(self.img_1866, 663, 574, ignore, DEFAULT_OPTIONS)
        self.assertIsNotNone(span)
        left, right = span
        self.assertLessEqual(left, 350)
        self.assertGreater(right, 663)
        # Right raised step rises sharply around x=713..735.
        self.assertLessEqual(right, 725)


class RockPathSyntheticTests(unittest.TestCase):
    def test_follows_undulating_rock_wave_without_flat_span(self):
        img = _make_canvas(300, 800)
        xs = np.arange(150, 650)
        ys = 160.0 + 18.0 * np.sin((xs - 150) / 70.0)
        _draw_rock_curve(img, 150, 650, ys)
        span = rock_span(img, 400, int(round(ys[250])), (), DEFAULT_OPTIONS)
        self.assertIsNotNone(span)
        left, right = span
        self.assertLessEqual(left, 155)
        self.assertGreaterEqual(right, 645)

    def test_stops_at_true_gap_between_same_height_platforms(self):
        img = _make_canvas(300, 800)
        _draw_rock_curve(img, 100, 320, np.full(220, 160))
        _draw_rock_curve(img, 360, 650, np.full(290, 160))
        span = rock_span(img, 200, 160, (), DEFAULT_OPTIONS)
        self.assertIsNotNone(span)
        left, right = span
        self.assertGreaterEqual(left, 98)
        self.assertLessEqual(left, 105)
        self.assertLessEqual(right, 322)

    def test_stops_at_same_color_raised_step_wall(self):
        img = _make_canvas(300, 800)
        _draw_rock_curve(img, 120, 420, np.full(300, 170), thickness=60)
        # Raised plateau (+30px) of the exact same rock color.
        _draw_rock_curve(img, 420, 680, np.full(260, 140), thickness=90)
        span = rock_span(img, 260, 170, (), DEFAULT_OPTIONS)
        self.assertIsNotNone(span)
        left, right = span
        self.assertLessEqual(left, 125)
        self.assertLessEqual(right, 422)

    def test_stops_at_same_color_downward_cliff_drop(self):
        img = _make_canvas(300, 800)
        _draw_rock_curve(img, 120, 420, np.full(300, 150), thickness=60)
        # Lower plateau (-25px down) of the exact same rock color.
        _draw_rock_curve(img, 420, 680, np.full(260, 175), thickness=60)
        span = rock_span(img, 260, 150, (), DEFAULT_OPTIONS)
        self.assertIsNotNone(span)
        left, right = span
        self.assertLessEqual(left, 125)
        self.assertLessEqual(right, 422)

    def test_bridges_narrow_occlusion_and_shadow(self):
        img = _make_canvas(300, 800)
        _draw_rock_curve(img, 150, 600, np.full(450, 160))
        # Narrow dark foreground prop covering 8px (<= max_gap=14).
        img[140:190, 300:308] = (20, 20, 20)
        # Shadowed rock band (0.65x brightness).
        img[160:196, 450:510] = (91, 130, 160)
        span = rock_span(img, 380, 160, (), DEFAULT_OPTIONS)
        self.assertIsNotNone(span)
        left, right = span
        self.assertLessEqual(left, 155)
        self.assertGreaterEqual(right, 595)

    def test_generic_no_hue_filter_works_on_green_ledge(self):
        img = _make_canvas(300, 800)
        _draw_rock_curve(img, 150, 550, np.full(400, 160), color=(90, 190, 80))
        opts = {**DEFAULT_OPTIONS, "hue_min": None, "hue_max": None}
        span = rock_span(img, 350, 160, (), opts)
        self.assertIsNotNone(span)
        left, right = span
        self.assertLessEqual(left, 155)
        self.assertGreaterEqual(right, 545)

    def test_ignore_box_clips_span_and_blocks_player_inside_ignore(self):
        img = _make_canvas(300, 800)
        _draw_rock_curve(img, 120, 620, np.full(500, 160))
        span = rock_span(img, 350, 160, ((500, 140, 540, 200),), DEFAULT_OPTIONS)
        self.assertIsNotNone(span)
        self.assertLessEqual(span[1], 500)
        self.assertIsNone(rock_span(img, 350, 160, ((330, 140, 370, 200),), DEFAULT_OPTIONS))

    def test_returns_none_on_sky_or_invalid_inputs_and_validates_options(self):
        img = _make_canvas(300, 800)
        self.assertIsNone(rock_span(img, 400, 160, (), DEFAULT_OPTIONS))
        self.assertIsNone(rock_span(None, 400, 160, (), DEFAULT_OPTIONS))
        self.assertIsNone(rock_span(img, -1, 160, (), DEFAULT_OPTIONS))
        self.assertIsNone(rock_span(img, 400, 999, (), DEFAULT_OPTIONS))
        # Narrow ledge (< min_span=76) returns None.
        _draw_rock_curve(img, 380, 430, np.full(50, 160))
        self.assertIsNone(rock_span(img, 400, 160, (), DEFAULT_OPTIONS))
        with self.assertRaises(ValueError):
            RockPathSettings(**{**DEFAULT_OPTIONS, "hue_min": 8, "hue_max": None})
        with self.assertRaises(ValueError):
            rock_span(img, 400, 160, (), "bad")


if __name__ == "__main__":
    unittest.main()
