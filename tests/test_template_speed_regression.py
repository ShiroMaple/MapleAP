"""Offline functional regression tests for TemplateProbe before speed changes."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.vision.mob_templates import TemplateProbe, pose_directory

ROOT = Path(__file__).resolve().parents[1]
BG = (210, 40, 210)
CANVAS_SIZE = (796, 1366, 3)


def _paste(canvas, sprite, key, x, y, *, flip=False):
    if flip:
        sprite = cv2.flip(sprite, 1)
    h, w = sprite.shape[:2]
    mask = (sprite[:, :, 3] > 0) & np.any(sprite[:, :, :3] != key, axis=2)
    canvas[y:y + h, x:x + w][mask] = sprite[:, :, :3][mask]
    return [x, y, x + w, y + h]


@pytest.fixture(scope="module")
def setup():
    profile = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf8"))
    detection = profile["vision"]["detection"]
    root = pose_directory(detection["sample_studio"]["directory"])
    return detection, root, TemplateProbe.for_live(detection)


def test_blank_canvas_has_no_hits(setup):
    _, _, probe = setup
    canvas = np.full(CANVAS_SIZE, BG, dtype=np.uint8)
    assert probe.detect_with_support(canvas, 0.40) == ([], [])


def test_real_templates_positions_and_flip(setup):
    detection, root, probe = setup
    key = detection["template_benchmark"]["background_bgr"]
    canvas = np.full(CANVAS_SIZE, BG, dtype=np.uint8)
    orange = cv2.imread(str(root / "orange_mushroom" / "orange_mushroom_1.png"), cv2.IMREAD_UNCHANGED)
    placements = [
        ("stump", "stump_1.png", 0, 0, False),
        ("red_snail", "red_snail_1.png", 640, 320, True),
        ("slime", "slime_1.png", 260, 580, True),
        ("orange_mushroom", "orange_mushroom_1.png",
         CANVAS_SIZE[1] - orange.shape[1], CANVAS_SIZE[0] - orange.shape[0], False),
    ]
    expected = []
    for species, name, x, y, flip in placements:
        sprite = cv2.imread(str(root / species / name), cv2.IMREAD_UNCHANGED)
        box = _paste(canvas, sprite, key, x, y, flip=flip)
        expected.append((box, species, name, flip))

    strong, weak = probe.detect_with_support(canvas, 0.40)
    assert weak == []
    assert sorted((h["box"], h["species"], h["pose"], h["mirrored"]) for h in strong) == sorted(expected)
    assert all(h["score"] == 1.0 for h in strong)


def test_adjacent_same_color_anchors_do_not_duplicate(tmp_path, setup):
    detection, _, _ = setup
    base = detection["template_benchmark"]
    species, folder_name = next(iter(base["folders"].items()))
    settings = dict(base, folders={species: folder_name})
    key = settings["background_bgr"]
    folder = tmp_path / folder_name
    folder.mkdir()

    # Unique grayscale foreground pixels (count 1, chroma 0) ensure the two
    # adjacent red pixels (count 2, chroma 255) become same-color anchors.
    sprite = np.zeros((16, 16, 4), dtype=np.uint8)
    sprite[:, :, :3] = key
    sprite[:, :, 3] = 255
    grays = np.random.default_rng(7).permutation(np.arange(40, 40 + 144, dtype=np.uint8)).reshape(12, 12)
    sprite[2:14, 2:14, :3] = grays[:, :, None]
    sprite[2, 2, :3] = (0, 0, 255)
    sprite[2, 3, :3] = (0, 0, 255)
    cv2.imwrite(str(folder / "adj.png"), sprite)

    probe = TemplateProbe(tmp_path, settings, detection["iou_threshold"])
    canvas = np.full((240, 320, 3), BG, dtype=np.uint8)
    box = _paste(canvas, sprite, key, 120, 90)
    canvas[92, 121] = (0, 0, 255)  # Adjacent border pixel competing at x=119.
    canvas[150:153, 240:243] = (0, 0, 255)

    strong, weak = probe.detect_with_support(canvas, 0.40)
    assert weak == []
    assert len(strong) == 1
    assert strong[0]["box"] == box
    assert strong[0]["species"] == species
    assert strong[0]["mirrored"] is False
    assert strong[0]["score"] == 1.0


def test_weak_match_threshold(setup):
    detection, root, probe = setup
    settings = detection["template_benchmark"]
    key = settings["background_bgr"]
    min_fraction = settings["min_fraction"]
    sprite = cv2.imread(str(root / "stump" / "stump_1.png"), cv2.IMREAD_UNCHANGED)
    canvas = np.full((240, 320, 3), BG, dtype=np.uint8)
    box = _paste(canvas, sprite, key, 80, 70)
    canvas[70 + 26:box[3], box[0]:box[2]] = BG

    strong, weak = probe.detect_with_support(canvas, 0.40)
    assert strong == []
    assert len(weak) == 1
    hit = weak[0]
    assert hit["box"] == box
    assert hit["species"] == "stump"
    assert hit["pose"] == "stump_1.png"
    assert hit["mirrored"] is False
    assert 0.40 <= hit["score"] < min_fraction

    assert probe.detect_with_support(canvas, hit["score"] + 0.001) == ([], [])
    assert probe.detect_with_support(canvas, min_fraction) == ([], [])
    with pytest.raises(ValueError):
        probe.detect_with_support(canvas, 0.0)
    with pytest.raises(ValueError):
        probe.detect_with_support(canvas, min_fraction + 0.01)


def test_floor_limit_preserves_full_pose_and_leaves_other_scans_alone(setup):
    detection, root, probe = setup
    canvas = np.full(CANVAS_SIZE, BG, dtype=np.uint8)
    key = detection["template_benchmark"]["background_bgr"]
    sprite = cv2.imread(str(root / "stump" / "stump_1.png"), cv2.IMREAD_UNCHANGED)
    upper = _paste(canvas, sprite, key, 100, 50)
    lower = _paste(canvas, sprite, key, 400, 480, flip=True)
    strong, _ = probe.detect_with_support(canvas, 0.4, min_bottom=lower[3])
    assert [hit["box"] for hit in strong] == [lower]
    assert sorted(hit["box"] for hit in probe.detect(canvas)) == [upper, lower]


def test_recorded_pose_tolerates_chroma_shift_only_with_color_evidence(tmp_path, setup):
    detection, _, _ = setup
    folder = tmp_path / "recorded"
    folder.mkdir()
    gate = dict(lower_bgr=[0, 80, 170], upper_bgr=[100, 180, 255])
    settings = dict(detection["template_benchmark"], folders={"recorded": "recorded"},
                    luma_templates={"recorded": gate})
    sprite = np.zeros((20, 20, 4), np.uint8)
    sprite[:, :, :3] = settings["background_bgr"]
    sprite[2:18, 2:18] = (0, 130, 220, 255)
    sprite[4:16, 5:15] = (0, 0, 0, 255)
    sprite[5:9, 6:10] = (255, 255, 255, 255)
    cv2.imwrite(str(folder / "sample.png"), sprite)
    probe = TemplateProbe(tmp_path, settings, detection["iou_threshold"])
    frame = sprite[:, :, :3].copy()
    frame[frame[:, :, 2] == 220] = (60, 118, 220)
    assert probe.detect(frame)[0]["species"] == "recorded"
    frame[frame[:, :, 2] == 220] = (142, 142, 142)
    assert not probe.detect(frame)
