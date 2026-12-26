"""Exactness and speed tests for TemplateProbe pruning and dark stump matching."""
from pathlib import Path
import time

import cv2
import numpy as np
import pytest
import yaml

from src.vision.mob_templates import (
    TemplateProbe,
    _channel_cdf,
    _exact_max_misses,
    _prune_positions,
    with_candidate_templates,
)

ROOT = Path(__file__).resolve().parents[1]
RECORD_DIR = ROOT / "tests" / "fixtures" / "recordings_assassin" / "record_20261222_221035"
SAMPLE_FRAMES = ("1066.jpg", "1227.jpg", "1378.jpg")


def _reference_match_poses(probe, image, poses, minimum, *, min_bottom=0):
    """Unpruned reference equivalent to the original TemplateProbe.match_poses."""
    if not poses:
        return [], []
    h, w = image.shape[:2]
    cache, predictions, boxes, scores = {}, [], [], []
    gray = None
    tol = probe.settings["anchor_tolerance"]
    pixel_tol = probe.settings["pixel_tolerance"]
    threshold = probe.settings["min_fraction"]
    depths = {}
    if min_bottom:
        for _, _, _, _, th, anchors, *_ in poses:
            for color, _, ay in anchors:
                depths[color] = max(depths.get(color, 0), th - ay)
    for species, name, flip, tw, th, anchors, dx, dy, colors in poses:
        if tw > w or th > h:
            continue
        proposals = []
        gate = probe.luma.get(species)
        contrast = probe.settings.get("contrast_templates", {}).get(species)
        if (gate or contrast) and gray is None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if contrast and ("poses" not in contrast or name in contrast["poses"]):
            pose = species, name, flip, tw, th, anchors, dx, dy, colors
            for l, t, score in probe._contrast_hits(image, gray, pose, contrast, cache, min_bottom):
                if score < max(minimum, probe.settings["candidate_min_fraction"]):
                    continue
                boxes.append([l, t, tw, th])
                scores.append(score)
                predictions.append(dict(box=[l, t, l + tw, t + th], score=score, source="external",
                                        species=species, pose=name, mirrored=flip))
        for color, ax, ay in anchors:
            top = max(0, min_bottom - th) if gate else max(0, min_bottom - depths.get(color, 0))
            key = (species, top) if gate else color
            if key not in cache:
                if gate:
                    low, high = tuple(gate["lower_bgr"]), tuple(gate["upper_bgr"])
                else:
                    low = tuple(max(0, v - tol) for v in color)
                    high = tuple(min(255, v + tol) for v in color)
                points = cv2.findNonZero(cv2.inRange(image[top:], low, high))
                if points is not None:
                    points.reshape(-1, 2)[:, 1] += top
                cache[key] = None if points is None else points.reshape(-1, 2).T
            if cache[key] is None:
                continue
            xs, ys = cache[key]
            x, y = xs - ax, ys - ay
            valid = (x >= 0) & (y >= max(0, min_bottom - th)) & (x + tw <= w) & (y + th <= h)
            if gate:
                x, y = x[valid], y[valid]
                valid = np.ones(len(x), dtype=bool)
                landmark_tol = gate.get("landmark_tolerance", pixel_tol)
                for j in (colors.argmax(), colors.argmin()):
                    valid &= np.abs(gray[y + dy[j], x + dx[j]] - colors[j, 0]) <= landmark_tol
            proposals.append(y[valid] * w + x[valid])
        if len(proposals) < 2:
            continue
        ids, counts = np.unique(np.concatenate(proposals), return_counts=True)
        positions = ids[counts >= 2]
        for start in range(0, len(positions), 512):
            yy, xx = np.divmod(positions[start:start + 512], w)
            source = gray[:, :, None] if gate else image
            sampled = source[yy[:, None] + dy, xx[:, None] + dx]
            ratio = (np.abs(sampled - colors).max(axis=2) <= pixel_tol).mean(axis=1)
            cutoff = (max(threshold, probe.settings["candidate_min_fraction"])
                      if species in probe.candidate_species else minimum)
            for i in np.flatnonzero(ratio >= cutoff):
                l, t, score = int(xx[i]), int(yy[i]), float(ratio[i])
                boxes.append([l, t, tw, th])
                scores.append(score)
                predictions.append(dict(box=[l, t, l + tw, t + th], score=score, source="external",
                                        species=species, pose=name, mirrored=flip))
    keep = cv2.dnn.NMSBoxes(boxes, scores, 0.0, probe.iou) if boxes else []
    strong, weak = [], []
    for i in np.asarray(keep).reshape(-1):
        (strong if scores[i] >= threshold else weak).append(predictions[i])
    return strong, weak


def _paste(canvas, sprite, key, x, y, *, flip=False):
    if flip:
        sprite = cv2.flip(sprite, 1)
    h, w = sprite.shape[:2]
    mask = (sprite[:, :, 3] > 0) & np.any(sprite[:, :, :3] != key, axis=2)
    canvas[y:y + h, x:x + w][mask] = sprite[:, :, :3][mask]


@pytest.mark.parametrize(
    "sample_count,cutoff",
    [
        (192, 0.82),
        (192, 0.55),
        (192, 0.40),
        (192, 1.0),
        (100, 0.82),
        (10, 0.3),
        (7, 0.5),
    ],
)
def test_exact_max_misses_boundary(sample_count, cutoff):
    max_miss = _exact_max_misses(sample_count, cutoff)
    min_match = sample_count - max_miss
    assert min_match / sample_count >= cutoff
    if min_match > 0:
        assert (min_match - 1) / sample_count < cutoff


@pytest.mark.parametrize("pixel_tol,min_fraction", [(0, 1.0), (24, 0.82), (24, 0.55), (255, 0.55)])
def test_pruning_matches_reference_with_many_decoys_and_uint8_edges(tmp_path, pixel_tol, min_fraction):
    folder = tmp_path / "edge"
    folder.mkdir()
    key = [0, 255, 0]
    sprite = np.zeros((20, 20, 4), dtype=np.uint8)
    sprite[:, :, :3] = key
    sprite[:, :, 3] = 255
    # Include 0, 1, 254, 255 boundary values to exercise uint8 wraparound arithmetic.
    sprite[2:18, 2:18, :3] = (0, 255, 1)
    sprite[4:16, 4:16, :3] = (254, 0, 255)
    sprite[6:10, 6:10, :3] = (0, 0, 0)
    sprite[10:14, 10:14, :3] = (255, 255, 255)
    # High-chroma anchor pixels that we flood onto the canvas to create >4096 positions.
    sprite[2, 2, :3] = (0, 10, 250)
    sprite[2, 17, :3] = (0, 10, 250)
    cv2.imwrite(str(folder / "edge.png"), sprite)

    settings = {
        "folders": {"edge": "edge"},
        "background_bgr": key,
        "anchor_tolerance": 8,
        "pixel_tolerance": pixel_tol,
        "min_fraction": min_fraction,
        "candidate_min_fraction": 0.82,
        "candidate_batch": 40,
        "candidate_hold_frames": 5,
    }
    probe = TemplateProbe(tmp_path, settings, 0.45)

    canvas = np.full((180, 240, 3), (0, 10, 250), dtype=np.uint8)
    _paste(canvas, sprite, key, 20, 30, flip=False)
    _paste(canvas, sprite, key, 140, 90, flip=True)
    # Partial copy near the boundary to check threshold exactness.
    partial_x, partial_y = 80, 120
    _paste(canvas, sprite, key, partial_x, partial_y, flip=False)
    canvas[partial_y:partial_y + 6, partial_x:partial_x + 20] = (120, 120, 120)

    got = probe.match_poses(canvas, probe.poses, min(0.40, min_fraction))
    ref = _reference_match_poses(probe, canvas, probe.poses, min(0.40, min_fraction))
    assert got == ref

    # Non-contiguous horizontally mirrored view must behave identically.
    flipped = canvas[:, ::-1]
    assert probe.match_poses(flipped, probe.poses, min(0.40, min_fraction)) == _reference_match_poses(
        probe, flipped, probe.poses, min(0.40, min_fraction)
    )


def test_luma_pruning_and_exact_miss_survival(tmp_path):
    folder = tmp_path / "luma_mob"
    folder.mkdir()
    key = [0, 255, 0]
    sprite = np.zeros((20, 20, 4), dtype=np.uint8)
    sprite[:, :, :3] = key
    sprite[:, :, 3] = 255
    sprite[2:18, 2:18, :3] = (10, 120, 230)
    sprite[5:15, 5:15, :3] = (0, 0, 0)
    sprite[6:9, 6:9, :3] = (255, 255, 255)
    cv2.imwrite(str(folder / "luma.png"), sprite)

    settings = {
        "folders": {"luma_mob": "luma_mob"},
        "background_bgr": key,
        "luma_templates": {
            "luma_mob": {
                "lower_bgr": [0, 80, 170],
                "upper_bgr": [100, 180, 255],
                "anchor_samples": 3,
                "landmark_tolerance": 40,
            }
        },
        "anchor_tolerance": 8,
        "pixel_tolerance": 24,
        "min_fraction": 0.55,
        "candidate_min_fraction": 0.82,
        "candidate_batch": 40,
        "candidate_hold_frames": 5,
    }
    probe = TemplateProbe(tmp_path, settings, 0.45)

    canvas = np.full((120, 160, 3), (10, 120, 230), dtype=np.uint8)
    _paste(canvas, sprite, key, 15, 20, flip=False)
    _paste(canvas, sprite, key, 95, 65, flip=True)
    # Keep dark/bright landmarks valid while adding lots of competing locations.
    canvas[25:29, 40:140] = (0, 0, 0)
    canvas[26:29, 41:141] = (255, 255, 255)

    assert probe.match_poses(canvas, probe.poses, 0.40) == _reference_match_poses(probe, canvas, probe.poses, 0.40)
    assert probe.match_poses(canvas, probe.poses, 0.40, min_bottom=65) == _reference_match_poses(
        probe, canvas, probe.poses, 0.40, min_bottom=65
    )


def test_prune_positions_negative_tolerance_and_tiny_image():
    tiny = np.zeros((4, 5), dtype=np.uint8)
    cdf = _channel_cdf(tiny)
    assert cdf.shape == (257,) and cdf[-1] == 1

    positions = np.arange(80, dtype=np.int32)
    dx = np.zeros(10, dtype=np.int32)
    dy = np.zeros(10, dtype=np.int32)
    colors = np.zeros((10, 1), dtype=np.int16)
    empty = _prune_positions(positions, (tiny.ravel(),), (cdf,), dx, dy, colors, 5, -1, 0.5)
    assert len(empty) == 0


def test_dark_stumps_221035_exact_and_under_30ms():
    paths = [RECORD_DIR / name for name in SAMPLE_FRAMES]
    if not all(path.exists() for path in paths):
        pytest.skip("221035 sample frames not available")

    profile = yaml.safe_load((ROOT / "config" / "profiles" / "mscw.yaml").read_text(encoding="utf8"))
    probe = TemplateProbe.for_live(with_candidate_templates(profile)["vision"]["detection"])
    dark_poses = [p for p in probe.poses if p[0] in ("dark_axe_stump", "dark_stump")]
    assert len(dark_poses) == 20

    for idx, path in enumerate(paths):
        image = cv2.imread(str(path))
        assert image is not None
        got = probe.match_poses(image, dark_poses, 0.55)
        ref = _reference_match_poses(probe, image, dark_poses, 0.55)
        assert got == ref, f"Mismatch on {path.name}"
        assert got[0], f"Expected detections on {path.name}"

        if idx == 0:
            # Spot-check the full library once for cross-species exactness.
            assert probe.match_poses(image, probe.poses, 0.40) == _reference_match_poses(
                probe, image, probe.poses, 0.40
            )

        # Warm up once, then verify median combined time across both dark stumps < 30ms.
        probe.match_poses(image, dark_poses, 0.55)
        elapsed_ms = []
        for _ in range(3):
            t0 = time.perf_counter()
            probe.match_poses(image, dark_poses, 0.55)
            elapsed_ms.append((time.perf_counter() - t0) * 1000.0)
        assert float(np.median(elapsed_ms)) < 30.0, f"{path.name} too slow: {elapsed_ms}"
