"""Cloud-veiled stone mask detection checks."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.vision.mob_templates import TemplateProbe, pose_directory

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def detection():
    profile = yaml.safe_load(
        (ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf8")
    )
    return profile["vision"]["detection"]


@pytest.fixture
def stone_mask_cloud(detection):
    root = pose_directory(detection["sample_studio"]["directory"]).parent
    probe = TemplateProbe.for_live(
        dict(detection, candidate_directory=str(root / "candidates"))
    )
    poses = [p for p in probe.poses if p[0] == "stone_mask"]
    assert len(poses) == 4 and "stone_mask" in probe.candidate_species

    sprite = cv2.imread(
        str(root / "candidates" / "stone_mask" / "walk_800.png"),
        cv2.IMREAD_UNCHANGED,
    )
    assert sprite is not None
    bgr = sprite[:, :, :3]
    key = detection["template_benchmark"]["background_bgr"]
    fg = (sprite[:, :, 3] > 0) & np.any(bgr != key, axis=2)
    cloud = np.where(
        fg[:, :, None],
        np.round(bgr * 0.55 + 255 * 0.45).astype(np.uint8),
        0,
    )
    pair = np.hstack([cloud, cloud[:, ::-1]])
    minimum = detection["template_benchmark"]["min_fraction"]
    return probe, poses, pair, minimum


def test_stone_mask_cloud_overlay_detects_both_directions(stone_mask_cloud):
    probe, poses, pair, minimum = stone_mask_cloud
    hits, weak = probe.match_poses(pair, poses, minimum)
    assert len(hits) == 2 and {h["mirrored"] for h in hits} == {True, False}
    assert all(h["species"] == "stone_mask" for h in hits)
    assert not weak


def test_stone_mask_cloud_rejects_grayscale_and_white(stone_mask_cloud):
    probe, poses, pair, minimum = stone_mask_cloud
    gray = cv2.cvtColor(pair, cv2.COLOR_BGR2GRAY)
    assert probe.match_poses(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), poses, minimum) == ([], [])
    white = np.full_like(pair, 255)
    assert probe.match_poses(white, poses, minimum) == ([], [])


def test_stone_mask_cloud_respects_min_bottom(stone_mask_cloud):
    probe, poses, pair, minimum = stone_mask_cloud
    assert probe.match_poses(pair, poses, minimum, min_bottom=len(pair) + 1) == ([], [])


def test_cloudy_wood_and_stone_keep_distinct_labels(detection):
    root = pose_directory(detection["sample_studio"]["directory"]).parent
    candidates = root / "candidates"
    probe = TemplateProbe.for_live(dict(detection, candidate_directory=str(candidates)))
    poses = [p for p in probe.poses if p[0] in ("wooden_mask", "stone_mask")]
    canvas = np.zeros((120, 260, 3), np.uint8)
    for x, path in [(12, "wooden_mask/wooden_mask_1.png"), (142, "stone_mask/walk_800.png")]:
        rgba = cv2.imread(str(candidates / path), cv2.IMREAD_UNCHANGED)
        h, w = rgba.shape[:2]
        canvas[12:12+h, x:x+w] = np.where(rgba[:, :, 3:] > 0, rgba[:, :, :3], 0)
    fog = cv2.addWeighted(canvas, .62, np.full_like(canvas, 255), .38, 0)
    for frame in (canvas, fog):
        hits, _ = probe.match_poses(frame, poses, .55)
        assert sorted((h["box"][0], h["species"]) for h in hits) == [
            (12, "wooden_mask"), (142, "stone_mask")]


def test_perfect_mask_scores_are_valid_tracker_observations(detection):
    from src.scene.tracker import Observation

    root = pose_directory(detection["sample_studio"]["directory"]).parent / "candidates"
    probe = TemplateProbe.for_live(dict(detection, candidate_directory=str(root)))
    for species, cfg in detection["template_benchmark"]["contrast_templates"].items():
        poses = [p for p in probe.poses if p[0] == species]
        for name in cfg.get("poses", sorted({p[1] for p in poses})):
            sprite = cv2.imread(str(root / species / name))
            for image in (sprite, sprite[:, ::-1]):
                hits, _ = probe.match_poses(image, poses, .55)
                assert hits
                for hit in hits:
                    Observation(tuple(hit["box"]), hit["score"], hit["species"])
