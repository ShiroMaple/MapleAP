"""Offline tests for generic continuous steep-slope detection."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.scene.steep_grade import SteepGradeSettings, detect_steep_grade

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "config/profiles/mscw_classic/v09.yaml"
REC_DEEP = ROOT / "tests/fixtures/recordings_assassin/record_20261224_084831"
REC_EXC3 = ROOT / "tests/fixtures/recordings_assassin/record_20261223_032132"
REC_EXC2 = ROOT / "tests/fixtures/recordings_assassin/record_20261222_104740"
REC_CLIFF = ROOT / "tests/fixtures/recordings_assassin/record_20261223_020549"


def _load_cfg():
    data = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    return data["steep_grade"], data["ramp_support"]["occlusions"]


def _draw_profile(width, height, profile, bg=(25, 25, 30), fg=(140, 190, 225), rim=None):
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:] = bg
    for col, top_y in profile.items():
        if not 0 <= col < width:
            continue
        yt = max(0, min(height - 1, int(top_y)))
        img[yt:, col] = fg
        if rim is not None:
            img[yt:min(height, yt + 3), col] = rim
    return img


def _steep_profile(width, flat_l_end, slope_run, lower_y, rise, *, downhill=False):
    profile = {}
    if not downhill:
        upper_y = lower_y - rise
        for x in range(width):
            if x < flat_l_end:
                profile[x] = lower_y
            elif x < flat_l_end + slope_run:
                t = (x - flat_l_end) / float(slope_run)
                profile[x] = round(lower_y - rise * t)
            else:
                profile[x] = upper_y
    else:
        upper_y = lower_y - rise
        for x in range(width):
            if x < flat_l_end:
                profile[x] = upper_y
            elif x < flat_l_end + slope_run:
                t = (x - flat_l_end) / float(slope_run)
                profile[x] = round(upper_y + rise * t)
            else:
                profile[x] = lower_y
    return profile


def test_real_core_frame_1785_and_stances_and_mirror():
    img_path = REC_DEEP / "1785.jpg"
    if not img_path.exists():
        pytest.skip("Local deep-passage recording absent")
    cfg, occs = _load_cfg()
    img = cv2.imread(str(img_path))
    assert img is not None
    w = img.shape[1]

    # Core sample: lower flat with player/ladder around x=816, feet=606.
    res = detect_steep_grade(img, 816, 606, occs, cfg)
    assert res is not None
    left, right, lower_y, upper_y = res
    assert left <= 200
    assert right - 816 > 189
    assert right >= 1200
    assert 598 <= lower_y <= 608
    assert 538 <= upper_y <= 552
    assert 50 <= lower_y - upper_y <= 70

    # Hotbar occlusion strictly below the surface must not shorten the span.
    assert detect_steep_grade(img, 816, 606, [], cfg) == res

    # Mid-slope and upper-flat stances detect the same connected slope.
    for x, feet in ((955, 586), (975, 570), (1000, 553), (1150, 543)):
        r = detect_steep_grade(img, x, feet, [], cfg)
        assert r is not None, f"missed stance x={x} feet={feet}"
        assert r[0] <= 200 and r[1] >= 1200
        assert 598 <= r[2] <= 608 and 538 <= r[3] <= 552

    # Horizontally mirrored (downhill left-to-right) works from all three zones.
    mir = cv2.flip(img, 1)
    for x, feet in ((816, 606), (975, 570), (1150, 543)):
        mx = w - 1 - x
        r = detect_steep_grade(mir, mx, feet, [], cfg)
        assert r is not None, f"missed mirrored stance x={mx} feet={feet}"
        assert r[0] <= 200 and r[1] >= 1200
        assert 598 <= r[2] <= 608 and 538 <= r[3] <= 552

    # Ignore masks respect slope, character, and flat boundaries.
    assert detect_steep_grade(img, 816, 606, [(955, 560, 995, 610)], cfg) is None
    assert detect_steep_grade(img, 816, 606, [(800, 580, 830, 620)], cfg) is None
    assert detect_steep_grade(img, 816, 606, [(1040, 520, 1070, 560)], cfg) is None
    ml = detect_steep_grade(img, 816, 606, [(100, 580, 200, 620)], cfg)
    assert ml is not None and ml[0] >= 200 and ml[1] == right
    mr = detect_steep_grade(img, 816, 606, [(1200, 520, 1250, 560)], cfg)
    assert mr is not None and mr[0] == left and mr[1] <= 1200


def test_real_recording_batch_1776_to_1796_and_keyframes():
    trial_path = REC_DEEP / "trial.json"
    if not trial_path.exists():
        pytest.skip("Local deep-passage recording absent")
    cfg, occs = _load_cfg()
    rows = {r["frame"]: r for r in json.loads(trial_path.read_text(encoding="utf-8"))["rows"]}

    # Unobstructed frames: continuous slope must be detected past the toe and crest.
    checked = 0
    for fn in sorted(set(range(1776, 1797)) | {1438, 2270, 3607, 4477, 5143}):
        row = rows.get(fn)
        img_path = REC_DEEP / f"{fn}.jpg"
        if not row or not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        x, feet = row["platform"]["x"], row["platform"]["feet"]
        res = detect_steep_grade(img, x, feet, occs, cfg)
        assert res is not None, f"frame {fn} x={x} feet={feet} returned None"
        left, right, lower_y, upper_y = res
        assert left <= x < right
        assert right - x > 189, f"frame {fn}: right ext {right - x}"
        assert x - left >= 200, f"frame {fn}: left ext {x - left}"
        assert 598 <= lower_y <= 608
        assert 538 <= upper_y <= 552
        checked += 1
    assert checked >= 20

    # Frame 6694 has an Evil Eye obscuring ~10px right across the slope toe;
    # conservative max_gap avoids guessing across a wider missing-rim gap.
    if (REC_DEEP / "6694.jpg").exists() and 6694 in rows:
        row = rows[6694]
        img = cv2.imread(str(REC_DEEP / "6694.jpg"))
        res = detect_steep_grade(img, row["platform"]["x"], row["platform"]["feet"], occs, cfg)
        assert res is None


def test_real_negative_frames_return_none():
    cfg, _ = _load_cfg()
    cases = [
        (REC_EXC3, (926, 1769, 1777, 1781)),
        (REC_EXC2, (2020,)),
        (REC_CLIFF, (1621,)),
    ]
    ran = 0
    for rec_dir, frames in cases:
        trial_path = rec_dir / "trial.json"
        if not trial_path.exists():
            continue
        rows = {r["frame"]: r for r in json.loads(trial_path.read_text(encoding="utf-8"))["rows"]}
        for fn in frames:
            img_path = rec_dir / f"{fn}.jpg"
            if fn not in rows or not img_path.exists():
                continue
            row = rows[fn]
            img = cv2.imread(str(img_path))
            res = detect_steep_grade(img, row["platform"]["x"], row["platform"]["feet"], [], cfg)
            assert res is None, f"{rec_dir.name}/{fn} falsely matched {res}"
            ran += 1
    if ran == 0:
        pytest.skip("No local negative recordings present")


def test_synthetic_bidirectional_polarity_chroma_and_lip_over_dark():
    cfg, _ = _load_cfg()

    # Uphill to right, tested from left flat, mid-slope, and right flat.
    prof_up = _steep_profile(460, 180, 80, 180, 60, downhill=False)
    img_up = _draw_profile(460, 260, prof_up)
    for x, feet in ((100, 180), (220, 150), (360, 120)):
        assert detect_steep_grade(img_up, x, feet, [], cfg) == (0, 460, 180, 120)

    # Downhill to right, inverted polarity (bright sky above dark surface).
    prof_dn = _steep_profile(460, 180, 80, 180, 60, downhill=True)
    img_dn = _draw_profile(460, 260, prof_dn, bg=(220, 230, 240), fg=(45, 55, 70))
    for x, feet in ((100, 120), (220, 150), (360, 180)):
        r = detect_steep_grade(img_dn, x, feet, [], cfg)
        assert r is not None and r[0] == 0 and r[1] == 460
        assert abs(r[2] - 180) <= 1 and abs(r[3] - 120) <= 1

    # Equiluminant chroma edge (green sky vs red ground).
    img_ch = _draw_profile(460, 260, prof_up, bg=(0, 140, 0), fg=(0, 0, 140))
    assert detect_steep_grade(img_ch, 100, 180, [], cfg) == (0, 460, 180, 120)

    # Bright lip over dark body with 2px tile cracks along flat and slope.
    img_lip = _draw_profile(460, 260, prof_up, bg=(12, 16, 40), fg=(22, 12, 34), rim=(140, 170, 210))
    img_lip[:, 140:142] = (12, 16, 40)
    img_lip[:, 215:217] = (12, 16, 40)
    res = detect_steep_grade(img_lip, 100, 180, [], cfg)
    assert res is not None and res[0] == 0 and res[1] == 460
    assert abs(res[2] - 180) <= 1 and abs(res[3] - 120) <= 1


def test_rejects_cliff_wall_stairs_gentle_flat_bump_material_and_short_flats():
    cfg, _ = _load_cfg()

    # Flat platform.
    img_flat = _draw_profile(420, 240, {x: 150 for x in range(420)})
    assert detect_steep_grade(img_flat, 150, 150, [], cfg) is None

    # Gentle slope (0.20 < min_slope 0.35).
    img_gentle = _draw_profile(500, 240, _steep_profile(500, 120, 250, 180, 50))
    assert detect_steep_grade(img_gentle, 80, 180, [], cfg) is None

    # Vertical cliff / 10px chasm mid-slope.
    prof_gap = _steep_profile(460, 180, 80, 180, 60)
    for x in range(215, 225):
        del prof_gap[x]
    img_gap = _draw_profile(460, 260, prof_gap)
    assert detect_steep_grade(img_gap, 100, 180, [], cfg) is None

    # Cliff drop straight down after left flat.
    prof_cliff = {x: 140 for x in range(220)}
    for x in range(220, 420):
        prof_cliff[x] = 200
    assert detect_steep_grade(_draw_profile(420, 260, prof_cliff), 120, 140, [], cfg) is None

    # Vertical wall rising steeply (slope 3.0 > max_slope 1.25).
    img_wall = _draw_profile(420, 260, _steep_profile(420, 180, 20, 180, 60))
    assert detect_steep_grade(img_wall, 100, 180, [], cfg) is None

    # Staircase (3 risers of 15px over 20px treads, overall slope 0.75).
    prof_stair = {}
    for x in range(420):
        if x < 160:
            prof_stair[x] = 180
        elif x < 180:
            prof_stair[x] = 165
        elif x < 200:
            prof_stair[x] = 150
        elif x < 220:
            prof_stair[x] = 135
        else:
            prof_stair[x] = 120
    assert detect_steep_grade(_draw_profile(420, 260, prof_stair), 100, 180, [], cfg) is None

    # Undulating hump (not monotonic).
    prof_bump = {x: 170 - round(35 * np.sin(np.pi * (x - 160) / 120)) if 160 <= x <= 280 else 170 for x in range(440)}
    assert detect_steep_grade(_draw_profile(440, 240, prof_bump), 100, 170, [], cfg) is None

    # Material change on the slope/upper side.
    prof_up = _steep_profile(460, 180, 80, 180, 60)
    img_mat = _draw_profile(460, 260, prof_up)
    for x in range(180, 460):
        img_mat[prof_up[x]:, x] = (50, 90, 210)
    assert detect_steep_grade(img_mat, 100, 180, [], cfg) is None

    # Insufficient flat extension on left or right side.
    assert detect_steep_grade(_draw_profile(300, 260, _steep_profile(300, 20, 80, 180, 60)), 10, 180, [], cfg) is None
    assert detect_steep_grade(_draw_profile(280, 260, _steep_profile(280, 180, 80, 180, 60)), 100, 180, [], cfg) is None

    # Ignore mask blocking the slope stops traversal before crossing it.
    img_up = _draw_profile(460, 260, prof_up)
    assert detect_steep_grade(img_up, 100, 180, [(210, 100, 230, 200)], cfg) is None
    # Mask far below the floor does not interfere.
    assert detect_steep_grade(img_up, 100, 180, [(150, 210, 300, 250)], cfg) == (0, 460, 180, 120)


def test_invalid_inputs_and_independent_config():
    data = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    assert "grade" in data and "steep_grade" in data
    cfg = data["steep_grade"]
    parsed = SteepGradeSettings(**cfg)
    assert parsed.min_slope == data["grade"]["max_slope"]

    blank = np.zeros((200, 300, 3), dtype=np.uint8)
    assert detect_steep_grade(None, 100, 100, [], cfg) is None
    assert detect_steep_grade(np.zeros((200, 300), dtype=np.uint8), 100, 100, [], cfg) is None
    assert detect_steep_grade(blank, -1, 100, [], cfg) is None
    assert detect_steep_grade(blank, 100, 200, [], cfg) is None
    assert detect_steep_grade(blank, 100, 100, [], cfg) is None

    with pytest.raises(ValueError):
        SteepGradeSettings(**{**cfg, "flat_slope": cfg["min_slope"]})
    with pytest.raises(ValueError):
        SteepGradeSettings(**{**cfg, "min_rise": True})
    with pytest.raises(ValueError):
        detect_steep_grade(blank, 100, 100, [], "bad")
