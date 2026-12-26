"""Offline unit and CLI tests for tools/evaluate_occlusions.py."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
import yaml

from src.vision.mob_templates import pose_directory, with_candidate_templates
from tools.evaluate_occlusions import (
    evaluate_dataset,
    filter_baseline_detection,
    load_labels,
    match_same_species,
    summarize_rows,
)

ROOT = Path(__file__).resolve().parents[1]


def _paste_sprite(canvas: np.ndarray, sprite: np.ndarray, key: list[int], x: int, y: int) -> list[int]:
    h, w = sprite.shape[:2]
    mask = (sprite[:, :, 3] > 0) & np.any(sprite[:, :, :3] != key, axis=2)
    canvas[y:y + h, x:x + w][mask] = sprite[:, :, :3][mask]
    return [x, y, x + w, y + h]


def _load_fire_boar_sprite() -> tuple[np.ndarray, list[int]]:
    profile = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf-8"))
    det = with_candidate_templates(profile)["vision"]["detection"]
    key = det["template_benchmark"]["background_bgr"]
    cand_root = pose_directory(det["candidate_directory"])
    sprite = cv2.imread(str(cand_root / "fire_boar" / "fire_boar_1.png"), cv2.IMREAD_UNCHANGED)
    assert sprite is not None
    return sprite, key


def test_match_same_species_one_to_one_and_iou_boundary():
    objects = [
        {"species": "fire_boar", "box": [0, 0, 100, 100]},
        {"species": "slime", "box": [200, 0, 300, 100]},
    ]
    preds = [
        # Wrong species overlapping slime at IoU 1.0 must not match.
        {"species": "fire_boar", "box": [200, 0, 300, 100], "score": 0.99},
        # Highest-score fire_boar matches truth 0 exactly.
        {"species": "fire_boar", "box": [0, 0, 100, 100], "score": 0.95},
        # Duplicate lower-score prediction over truth 0 becomes FP.
        {"species": "fire_boar", "box": [0, 0, 100, 100], "score": 0.80},
    ]
    pairs = match_same_species(objects, preds, 0.4)
    assert pairs == [{"prediction": 1, "truth": 0, "species": "fire_boar", "iou": 1.0}]

    # Exact IoU = 0.4 matches (intersection 40x100=4000, union 10000+4000-4000=10000).
    exact = match_same_species(
        [{"species": "fire_boar", "box": [0, 0, 100, 100]}],
        [{"species": "fire_boar", "box": [0, 0, 40, 100], "score": 0.9}],
        0.4,
    )
    assert len(exact) == 1 and exact[0]["iou"] == pytest.approx(0.4)

    # Just below IoU 0.4 does not match.
    below = match_same_species(
        [{"species": "fire_boar", "box": [0, 0, 100, 100]}],
        [{"species": "fire_boar", "box": [0, 0, 39, 100], "score": 0.9}],
        0.4,
    )
    assert below == []


def test_filter_baseline_detection_preserves_head_and_strips_new_fields():
    profile = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf-8"))
    det = with_candidate_templates(profile)["vision"]["detection"]
    det["extra_top"] = True
    det["sample_studio"]["extra_studio"] = 1
    det["template_benchmark"]["occlusion_fallback"] = {"enabled": True}
    det["template_benchmark"]["luma_templates"]["fire_boar"]["partial_boxes"] = [[0, 0, 10, 10]]
    det["template_benchmark"]["contrast_templates"]["stone_mask"]["extra_contrast"] = 2
    snapshot = copy.deepcopy(det)

    filtered, stripped = filter_baseline_detection(det)
    assert det == snapshot  # no mutation
    expected_stripped = {
        "detection.extra_top",
        "detection.sample_studio.extra_studio",
        "detection.template_benchmark.contrast_templates.stone_mask.extra_contrast",
        "detection.template_benchmark.luma_templates.fire_boar.partial_boxes",
        "detection.template_benchmark.occlusion_fallback",
    }
    assert expected_stripped.issubset(stripped)
    assert set(filtered) == {"sample_studio", "template_benchmark", "iou_threshold", "candidate_directory"}
    assert set(filtered["sample_studio"]) == {"directory"}
    assert "luma_templates" in filtered["template_benchmark"]
    assert "contrast_templates" in filtered["template_benchmark"]
    priority = snapshot["template_benchmark"]["priority_candidates"]
    assert {"echopus", "fire_boar", "rafflesia", "duskmander"} <= set(priority)
    assert filtered["template_benchmark"]["priority_candidates"] == priority
    assert filtered["candidate_directory"] == det["candidate_directory"]
    assert "partial_boxes" not in filtered["template_benchmark"]["luma_templates"]["fire_boar"]
    assert "extra_contrast" not in filtered["template_benchmark"]["contrast_templates"]["stone_mask"]
    assert "occlusion_fallback" not in filtered["template_benchmark"]


def test_summarize_tracks_delays_streaks_undiscovered_and_no_bridging():
    rows = [
        # Clip c1, group occ: t1 missed at 1.0, missed at 1.2, hit at 1.4 -> delay 0.4, recovered 0.4s (2 frames).
        # t2 never hit in occ -> undiscovered, must not pollute first_discovery_delay_sec.
        {"index": 0, "clip": "c1", "time": 1.0, "group": "occ", "ms": 10.0,
         "objects": [{"species": "fire_boar", "box": [0, 0, 10, 10], "track": "t1"},
                     {"species": "fire_boar", "box": [20, 0, 30, 10], "track": "t2"}],
         "predictions": [], "matches": [], "tp": 0, "fp": 0, "fn": 2,
         "strong_tp": 0, "strong_fp": 0, "strong_fn": 2, "count_error": -2, "abs_count_error": 2},
        {"index": 1, "clip": "c1", "time": 1.2, "group": "occ", "ms": 20.0,
         "objects": [{"species": "fire_boar", "box": [0, 0, 10, 10], "track": "t1"},
                     {"species": "fire_boar", "box": [20, 0, 30, 10], "track": "t2"}],
         "predictions": [], "matches": [], "tp": 0, "fp": 0, "fn": 2,
         "strong_tp": 0, "strong_fp": 0, "strong_fn": 2, "count_error": -2, "abs_count_error": 2},
        {"index": 2, "clip": "c1", "time": 1.4, "group": "occ", "ms": 30.0,
         "objects": [{"species": "fire_boar", "box": [0, 0, 10, 10], "track": "t1"}],
         "predictions": [{"box": [0, 0, 10, 10]}],
         "matches": [{"prediction": 0, "truth": 0, "species": "fire_boar", "iou": 1.0}],
         "tp": 1, "fp": 0, "fn": 0, "strong_tp": 1, "strong_fp": 0, "strong_fn": 0,
         "count_error": 0, "abs_count_error": 0},
        # Gap frame in clear group with no t1 breaks continuity between index 2 and index 4.
        {"index": 3, "clip": "c1", "time": 1.6, "group": "clear", "ms": 40.0,
         "objects": [], "predictions": [], "matches": [], "tp": 0, "fp": 0, "fn": 0,
         "strong_tp": 0, "strong_fp": 0, "strong_fn": 0, "count_error": 0, "abs_count_error": 0},
        # t1 missed at 1.8 (censored at clip end) and t3 only appears in clear and is missed -> no precision/recall denominator.
        {"index": 4, "clip": "c1", "time": 1.8, "group": "occ", "ms": 50.0,
         "objects": [{"species": "fire_boar", "box": [0, 0, 10, 10], "track": "t1"}],
         "predictions": [], "matches": [], "tp": 0, "fp": 0, "fn": 1,
         "strong_tp": 0, "strong_fp": 0, "strong_fn": 1, "count_error": -1, "abs_count_error": 1},
    ]

    occ = summarize_rows(rows, group="occ")
    assert occ["tp"] == 1 and occ["fp"] == 0 and occ["fn"] == 5
    assert occ["precision"] == 1.0
    assert occ["recall"] == pytest.approx(1 / 6, abs=1e-6)
    assert occ["count_error"] == {"mae": 1.25, "mean_signed": -1.25, "exact_frames": 1, "total_pred": 1, "total_truth": 6}
    assert occ["latency_ms"]["median"] == 25.0
    assert occ["latency_ms"]["p95"] == pytest.approx(47.0)

    tr = occ["tracks"]
    assert tr["track_count"] == 2 and tr["discovered_count"] == 1 and tr["undiscovered_count"] == 1
    assert tr["first_discovery_delay_sec"] == {"median": 0.4, "p95": 0.4, "max": 0.4}
    assert tr["consecutive_miss_sec"]["recovered_streaks"] == 1
    assert tr["consecutive_miss_sec"]["censored_streaks"] == 1
    assert tr["consecutive_miss_sec"]["recovered_max_sec"] == 0.4
    assert tr["consecutive_miss_sec"]["censored_max_sec"] == 0.0
    assert tr["consecutive_miss_sec"]["max_missed_frames"] == 2
    assert tr["undiscovered"] == [{
        "clip": "c1", "track": "t2", "species": "fire_boar",
        "frames": 2, "first_time": 1.0, "last_time": 1.2, "observed_span_sec": 0.2,
    }]

    # Group with no detections and no truths must report null precision/recall, not 0 or 1.
    clear = summarize_rows(rows, group="clear")
    assert clear["precision"] is None and clear["recall"] is None
    assert clear["tracks"]["first_discovery_delay_sec"] == {"median": None, "p95": None, "max": None}
    assert clear["tracks"]["consecutive_miss_sec"]["max_sec"] is None


def test_evaluate_dataset_full_frame_and_weak_tier(tmp_path):
    image = np.full((240, 360, 3), 128, dtype=np.uint8)
    img_path = tmp_path / "frame.png"
    cv2.imwrite(str(img_path), image)

    class SpyProbe:
        def __init__(self):
            self.calls = []

        def match_poses(self, img, poses, minimum):
            self.calls.append((img.shape, poses, minimum))
            strong = [
                {"box": [20, 20, 100, 100], "score": 0.9, "species": "fire_boar", "pose": "p1.png", "mirrored": False},
                {"box": [200, 20, 280, 100], "score": 0.9, "species": "fire_boar", "pose": "p1.png", "mirrored": False},
            ]
            weak = [
                {"box": [10, 110, 90, 190], "score": 0.45, "species": "fire_boar", "pose": "p2.png", "mirrored": True},
            ]
            return strong, weak

    labels = {
        "profile": "mscw_classic",
        "species": ["fire_boar"],
        "frames": [{
            "image": "frame.png",
            "clip": "c1",
            "time": 0.0,
            "group": "partial",
            "roi": [0, 0, 150, 220],
            "objects": [
                {"species": "fire_boar", "box": [20, 20, 100, 100], "track": "a"},
                {"species": "fire_boar", "box": [10, 110, 90, 190], "track": "b"},
            ],
        }],
    }
    spy = SpyProbe()
    report = evaluate_dataset(labels, spy, [("fire_boar",)], cwd=tmp_path)
    assert len(spy.calls) == 1
    assert spy.calls[0][0] == (240, 360, 3)
    assert spy.calls[0][2] == 0.4
    row = report["frames"][0]
    assert row["filtered_out_of_roi"] == 1
    assert row["strong_in_roi"] == 1 and row["weak_in_roi"] == 1
    assert row["tp"] == 2 and row["fp"] == 0 and row["fn"] == 0
    assert report["overall"]["strong_only"]["tp"] == 1
    assert report["overall"]["strong_only"]["fn"] == 1


def test_cli_end_to_end_real_template_probe_and_cwd_resolution(tmp_path):
    sprite, key = _load_fire_boar_sprite()
    canvas = np.full((240, 360, 3), (175, 190, 200), dtype=np.uint8)
    box_inside = _paste_sprite(canvas, sprite, key, 20, 60)
    _paste_sprite(canvas, sprite, key, 220, 60)  # outside ROI, must not count as FP

    run_cwd = tmp_path / "workdir"
    labels_dir = tmp_path / "labels"
    run_cwd.mkdir()
    labels_dir.mkdir()
    img_rel = "clips/001.png"
    (run_cwd / "clips").mkdir()
    cv2.imwrite(str(run_cwd / img_rel), canvas)

    labels_file = labels_dir / "annotations.json"
    labels_file.write_text(json.dumps({
        "profile": "mscw_classic",
        "species": ["fire_boar"],
        "frames": [{
            "image": img_rel,
            "clip": "clip_a",
            "time": 1.2,
            "group": "clear",
            "roi": [0, 0, 180, 240],
            "objects": [{"species": "fire_boar", "box": box_inside, "track": "boar_1"}],
        }],
    }), encoding="utf-8")

    env = dict(os.environ, PYTHONPATH=str(ROOT))
    out_path = tmp_path / "out" / "report.json"
    proc = subprocess.run(
        [sys.executable, "-m", "tools.evaluate_occlusions", "--labels", str(labels_file), "--output", str(out_path)],
        cwd=str(run_cwd),
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert out_path.is_file()
    assert "[current]" in proc.stdout
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["baseline"] is False
    assert report["overall"]["tp"] == 1
    assert report["overall"]["fp"] == 0
    assert report["overall"]["fn"] == 0
    assert report["frames"][0]["filtered_out_of_roi"] == 1
    assert report["by_group"]["clear"]["tracks"]["first_discovery_delay_sec"]["median"] == 0.0

    # Baseline stdout mode (no --output).
    base_proc = subprocess.run(
        [sys.executable, "-m", "tools.evaluate_occlusions", "--labels", str(labels_file), "--baseline"],
        cwd=str(run_cwd),
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    base_report = json.loads(base_proc.stdout)
    assert base_report["baseline"] is True
    assert base_report["overall"]["tp"] == 1
    assert base_report["frames"][0]["filtered_out_of_roi"] == 1


def test_load_labels_validation_errors(tmp_path):
    bad = tmp_path / "bad.json"

    cases = [
        {"profile": "mscw_classic", "species": [], "frames": []},
        {"profile": "mscw_classic", "species": ["fire_boar"], "frames": [
            {"image": "a.jpg", "clip": "c", "time": True, "group": "g", "roi": [0, 0, 10, 10], "objects": []}
        ]},
        {"profile": "mscw_classic", "species": ["fire_boar"], "frames": [
            {"image": "a.jpg", "clip": "c", "time": 1.0, "group": "g", "roi": [10, 0, 10, 10], "objects": []}
        ]},
        {"profile": "mscw_classic", "species": ["fire_boar"], "frames": [
            {"image": "a.jpg", "clip": "c", "time": 1.0, "group": "g", "roi": [0, 0, 10, 10],
             "objects": [{"species": "slime", "box": [0, 0, 5, 5]}]}
        ]},
        {"profile": "mscw_classic", "species": ["fire_boar"], "frames": [
            {"image": "a.jpg", "clip": "c", "time": 1.0, "group": "g", "roi": [0, 0, 10, 10],
             "objects": [{"species": "fire_boar", "box": [0, 0, 5, 5], "track": "t1"},
                         {"species": "fire_boar", "box": [2, 2, 7, 7], "track": "t1"}]}
        ]},
        {"profile": "mscw_classic", "species": ["fire_boar", "slime"], "frames": [
            {"image": "a.jpg", "clip": "c", "time": 1.0, "group": "g", "roi": [0, 0, 10, 10],
             "objects": [{"species": "fire_boar", "box": [0, 0, 5, 5], "track": "t1"}]},
            {"image": "b.jpg", "clip": "c", "time": 1.2, "group": "g", "roi": [0, 0, 10, 10],
             "objects": [{"species": "slime", "box": [0, 0, 5, 5], "track": "t1"}]},
        ]},
    ]
    for payload in cases:
        bad.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            load_labels(bad)
