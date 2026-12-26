"""Lightweight offline tests for tools/cloud_match.py and cloud_review.yaml."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.vision.mob_templates import (
    TemplateProbe,
    pose_directory,
    with_candidate_templates,
)
from tools.cloud_match import apply_veil, cloud_matches

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "profiles" / "mscw_classic" / "cloud_review.yaml"
PROFILE_PATH = ROOT / "config" / "profiles" / "mscw.yaml"


def _iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-6)


def _paste(canvas, sprite, key, x, y, *, flip=False):
    sprite = cv2.flip(sprite, 1) if flip else sprite
    h, w = sprite.shape[:2]
    mask = (sprite[:, :, 3] > 0) & np.any(sprite[:, :, :3] != key, axis=2)
    canvas[y : y + h, x : x + w][mask] = sprite[:, :, :3][mask]
    return [x, y, x + w, y + h]


def _make_synth(*, bgr_samples: bool, flip: bool = False, constant_blue: bool = False):
    tw, th = 36, 32
    vals = 30 + ((np.arange(tw)[None, :] * 13 + np.arange(th)[:, None] * 29) % 190)
    chs = (
        [np.full_like(vals, 100), vals, 255 - vals]
        if constant_blue
        else [vals, (vals + 35) % 256, (255 - vals) % 256]
    )
    sprite = np.stack(chs, axis=2).astype(np.uint8)
    raw_anc = (
        [((100, 230, 20), 10, 10), ((100, 230, 20), 24, 10), ((100, 20, 240), 10, 22), ((100, 20, 240), 24, 22)]
        if constant_blue
        else [
            ((230, 60, 20), 10, 10),
            ((230, 60, 20), 24, 10),
            ((20, 120, 240), 10, 22),
            ((20, 120, 240), 24, 22),
        ]
    )
    for c, ax, ay in raw_anc:
        sprite[ay, ax] = c
    sprite = cv2.flip(sprite, 1) if flip else sprite
    anc = [(c, tw - 1 - ax if flip else ax, ay) for c, ax, ay in raw_anc]
    ys, xs = np.mgrid[2 : th - 2, 2 : tw - 2]
    dx, dy = xs.ravel(), ys.ravel()
    bgr = sprite[dy, dx].astype(np.int16)
    samples = (
        bgr
        if bgr_samples
        else cv2.cvtColor(bgr.astype(np.uint8)[:, None, :], cv2.COLOR_BGR2GRAY).astype(np.int16)
    )
    canvas, ox, oy = np.full((120, 140, 3), 125, dtype=np.uint8), 48, 42
    canvas[oy : oy + th, ox : ox + tw] = sprite
    return (
        canvas,
        sprite,
        ("synth", "synth_1.png", flip, tw, th, anc, dx, dy, samples),
        (ox, oy, ox + tw, oy + th),
    )


@pytest.fixture(scope="module")
def review_config():
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf8"))


@pytest.fixture(scope="module")
def real_env():
    det = with_candidate_templates(yaml.safe_load(PROFILE_PATH.read_text(encoding="utf8")))["vision"][
        "detection"
    ]
    return (
        TemplateProbe.for_live(det),
        det["template_benchmark"]["background_bgr"],
        pose_directory(det["sample_studio"]["directory"]),
        pose_directory(det["candidate_directory"]),
    )


@pytest.mark.parametrize("bgr_samples", [False, True])
@pytest.mark.parametrize("flip", [False, True])
def test_synthetic_veils_mask_crop_and_min_bottom(review_config, bgr_samples, flip):
    assert review_config["species_overrides"]["stone_mask"]["sample_box"] == [7, 9, 52, 50]
    assert "orange_mushroom" not in review_config["species_overrides"]
    assert set(review_config["scenarios"]) >= {"light_cloud", "dense_cloud", "tinted_haze", "dark_haze"}
    canvas, _, pose, box = _make_synth(bgr_samples=bgr_samples, flip=flip)
    for name, sc in review_config["scenarios"].items():
        hits = cloud_matches(apply_veil(canvas, sc["color_bgr"], sc["alpha"]), pose, review_config)
        assert any(
            x == box[0] and y == box[1] and s >= review_config["defaults"]["min_match_ratio"]
            for x, y, s in hits
        ), name
    corrupted = canvas.copy()
    corrupted[box[1] : box[3], (box[2] - 6 if flip else box[0]) : (box[2] if flip else box[0] + 6)] = 255
    veiled = apply_veil(corrupted, [235, 235, 235], 0.50)
    cropped = {
        **review_config,
        "defaults": {**review_config["defaults"], "sample_box": [8, 4, pose[3] - 2, pose[4] - 2]},
    }
    assert any(x == box[0] and y == box[1] for x, y, _ in cloud_matches(veiled, pose, cropped))
    assert cloud_matches(veiled, pose, cropped, min_bottom=box[3] + 10) == []


def test_bgr_samples_use_luminance_not_single_blue_channel(review_config):
    canvas, _, pose, box = _make_synth(bgr_samples=True, constant_blue=True)
    assert pose[8].shape[1] == 3 and int(np.ptp(pose[8][:, 0])) == 0
    assert any(
        x == box[0] and y == box[1]
        for x, y, _ in cloud_matches(apply_veil(canvas, [235, 235, 235], 0.50), pose, review_config)
    )


def test_synthetic_negatives_and_edge_cases(review_config):
    canvas, sprite, pose, box = _make_synth(bgr_samples=True)
    sp, fn, fl, tw, th, anc, dx, dy, col = pose
    for c in [(128, 128, 128), (20, 110, 240), (235, 235, 235)]:
        assert cloud_matches(np.full_like(canvas, c), pose, review_config) == []
    desat = cv2.cvtColor(cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert cloud_matches(apply_veil(desat, [235, 235, 235], 0.50), pose, review_config) == []
    assert cloud_matches(apply_veil(desat, [185, 215, 235], 0.50), pose, review_config) == []
    wrong = sprite.copy()
    wrong[10, 10] = wrong[10, 24] = (20, 108, 6)
    wrong[22, 10] = wrong[22, 24] = (240, 198, 3)
    wc = canvas.copy()
    wc[box[1] : box[3], box[0] : box[2]] = wrong
    assert cloud_matches(apply_veil(wc, [235, 235, 235], 0.50), pose, review_config) == []
    assert (
        cloud_matches(apply_veil(canvas[:, :, ::-1].copy(), [235, 235, 235], 0.50), pose, review_config) == []
    )
    veiled = apply_veil(canvas, [235, 235, 235], 0.50)
    assert cloud_matches(np.empty((0, 0, 3), dtype=np.uint8), pose, review_config) == []
    assert cloud_matches(np.full((10, 10, 3), 120, dtype=np.uint8), pose, review_config) == []
    for bad in [
        (anc, dx[:0], dy[:0], col[:0]),
        (anc[:1], dx, dy, col),
        (anc, dx[:3], dy[:3], col[:3]),
        (anc, dx, dy, np.full_like(col, 120)),
    ]:
        assert cloud_matches(veiled, (sp, fn, fl, tw, th, *bad), review_config) == []
    flat_cfg = {**review_config, "defaults": {**review_config["defaults"], "gain_min": 0.0, "offset_min": 0.0}}
    assert cloud_matches(np.full_like(veiled, 120), pose, flat_cfg) == []
    nan_col = np.full_like(col, np.nan, dtype=np.float32)
    nan_anc = [((np.nan, 0.0, 0.0), ax, ay) for _, ax, ay in anc]
    for bad in [
        (anc, dx, dy, nan_col),
        (nan_anc, dx, dy, col),
        (anc, np.full(len(dx), np.nan, dtype=np.float32), dy, col),
    ]:
        assert cloud_matches(veiled, (sp, fn, fl, tw, th, *bad), review_config) == []
    with pytest.raises(ValueError, match="uint8"):
        cloud_matches(veiled.astype(np.float32), pose, review_config)
    with pytest.raises(ValueError, match="shape"):
        cloud_matches(
            veiled, (sp, fn, fl, tw, th, anc, dx, dy, np.zeros((len(dx), 2), dtype=np.int16)), review_config
        )
    with pytest.raises(ValueError, match="Non-finite"):
        cloud_matches(
            veiled, pose, {**review_config, "defaults": {**review_config["defaults"], "min_corr": float("nan")}}
        )


def test_real_poses_multi_species_benchmark_and_negatives(review_config, real_env):
    probe, key, verified_root, cand_root = real_env
    specs = [
        ("stone_mask", cand_root, False, 1),
        ("fire_boar", cand_root, True, 1),
        ("orange_mushroom", verified_root, False, 3),
        ("blue_snail", verified_root, True, 3),
    ]
    poses, sprites = [], []
    for sp, root, flip, ch in specs:
        pose = next(p for p in probe.poses if p[0] == sp and p[2] is flip)
        assert pose[8].ndim == 2 and pose[8].shape[1] == ch
        sprite = cv2.imread(str(root / sp / pose[1]), cv2.IMREAD_UNCHANGED)
        assert sprite is not None
        poses.append(pose)
        sprites.append(sprite)
    canvas = np.full(
        (max(s.shape[0] for s in sprites) + 80, sum(s.shape[1] + 40 for s in sprites) + 40, 3),
        120,
        dtype=np.uint8,
    )
    expected, x_cur = [], 24
    for (_, _, flip, _), sprite in zip(specs, sprites):
        expected.append(_paste(canvas, sprite, key, x_cur, 40, flip=flip))
        x_cur += sprite.shape[1] + 40
    negatives = {
        "solid_gray": np.full_like(canvas, 128),
        "solid_orange": np.full_like(canvas, (15, 110, 240)),
        "desaturated": cv2.cvtColor(cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR),
        "wrong_color_swap": canvas[:, :, ::-1].copy(),
    }
    for sc_name, sc in review_config["scenarios"].items():
        pos = apply_veil(canvas, sc["color_bgr"], sc["alpha"])
        for pose, exp in zip(poses, expected):
            hits = cloud_matches(pos, pose, review_config)
            assert hits and all(_iou([x, y, x + pose[3], y + pose[4]], exp) >= 0.45 for x, y, _ in hits), (
                sc_name,
                pose[0],
                hits,
            )
        for neg_name, neg in negatives.items():
            veiled = apply_veil(neg, sc["color_bgr"], sc["alpha"])
            assert all(cloud_matches(veiled, p, review_config) == [] for p in poses), (sc_name, neg_name)
    assert all(cloud_matches(np.full_like(canvas, (20, 180, 220)), p, review_config) == [] for p in poses)
