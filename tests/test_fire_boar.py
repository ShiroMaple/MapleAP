"""Offline regression tests for fire_boar detection and priority candidate batching."""
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import cv2
import numpy as np
import pytest
import yaml

from src.vision.map_species import MapSpeciesProbe
from src.vision.mob_templates import TemplateProbe, pose_directory, with_candidate_templates

ROOT = Path(__file__).resolve().parents[1]
BG = (210, 40, 210)
LOCAL_SAMPLES = {
    "record_20261222_215055": "1.jpg",
    "record_20261222_215036": "1.jpg",
    "record_20261222_211957": "1.jpg",
    "record_20261222_201804": "270.jpg",
    "record_20261222_201529": "101.jpg",
    "record_20261222_200941": "1.jpg",
    "norecord_20261222_214843": "final.jpg",
}


def _paste(canvas, sprite, key, x, y, *, flip=False):
    if flip:
        sprite = cv2.flip(sprite, 1)
    h, w = sprite.shape[:2]
    mask = (sprite[:, :, 3] > 0) & np.any(sprite[:, :, :3] != key, axis=2)
    canvas[y:y + h, x:x + w][mask] = sprite[:, :, :3][mask]
    return [x, y, x + w, y + h]


def _jpeg_roundtrip(image, quality=95):
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert decoded is not None
    return decoded


@pytest.fixture(scope="module")
def env():
    profile = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf8"))
    probe_cfg = yaml.safe_load((ROOT / "config/profiles/mscw_classic/v10.yaml").read_text(encoding="utf8"))["probe"]
    base_detection = profile["vision"]["detection"]
    cand_detection = with_candidate_templates(profile)["vision"]["detection"]
    baseline_probe = TemplateProbe.for_live(base_detection)
    cand_probe = TemplateProbe.for_live(cand_detection)
    fb_poses = [p for p in cand_probe.poses if p[0] == "fire_boar"]
    return {
        "profile": profile,
        "probe_cfg": probe_cfg,
        "base_detection": base_detection,
        "cand_detection": cand_detection,
        "baseline_probe": baseline_probe,
        "cand_probe": cand_probe,
        "fb_poses": fb_poses,
        "key": base_detection["template_benchmark"]["background_bgr"],
        "min_fraction": base_detection["template_benchmark"]["min_fraction"],
        "cand_root": pose_directory(cand_detection["candidate_directory"]),
    }


def test_global_thresholds_unchanged_and_candidate_gated(env):
    settings = env["base_detection"]["template_benchmark"]
    assert settings["anchor_tolerance"] == 8
    assert settings["pixel_tolerance"] == 24
    assert settings["min_fraction"] == 0.55
    assert settings["candidate_min_fraction"] == 0.82
    assert "fire_boar" not in env["baseline_probe"].candidate_species
    assert "fire_boar" not in {p[0] for p in env["baseline_probe"].poses}
    assert "fire_boar" in env["cand_probe"].candidate_species
    assert len(env["fb_poses"]) == 20


def test_baseline_without_candidates_never_detects_fire_boar(env):
    sprite = cv2.imread(str(env["cand_root"] / "fire_boar" / "fire_boar_1.png"), cv2.IMREAD_UNCHANGED)
    canvas = np.full((160, 220, 3), BG, dtype=np.uint8)
    _paste(canvas, sprite, env["key"], 40, 40)
    assert env["baseline_probe"].detect(canvas) == []


def test_all_unique_poses_match_lossless_and_jpeg(env):
    probe = env["cand_probe"]
    fb_poses = env["fb_poses"]
    key = env["key"]
    minimum = env["min_fraction"]
    seen_names = sorted({p[1] for p in fb_poses})
    assert len(seen_names) == 10
    for name in seen_names:
        sprite = cv2.imread(str(env["cand_root"] / "fire_boar" / name), cv2.IMREAD_UNCHANGED)
        assert sprite is not None
        for flip in (False, True):
            canvas = np.full((160, 220, 3), (175, 190, 200), dtype=np.uint8)
            box = _paste(canvas, sprite, key, 50, 45, flip=flip)
            hits, weak = probe.match_poses(canvas, fb_poses, minimum)
            assert weak == []
            assert any(h["species"] == "fire_boar" and h["box"] == box and h["mirrored"] is flip and h["score"] == 1.0 for h in hits)

            for quality in (80, 95):
                jpg = _jpeg_roundtrip(canvas, quality)
                jpg_hits, _ = probe.match_poses(jpg, fb_poses, minimum)
                assert any(h["species"] == "fire_boar" and h["box"] == box
                           and h["mirrored"] is flip for h in jpg_hits), (name, flip, quality)


def test_rejects_grayscale_solid_orange_and_other_species(env):
    probe = env["cand_probe"]
    fb_poses = env["fb_poses"]
    minimum = env["min_fraction"]
    sprite = cv2.imread(str(env["cand_root"] / "fire_boar" / "fire_boar_3.png"), cv2.IMREAD_UNCHANGED)
    canvas = np.full((160, 220, 3), (175, 190, 200), dtype=np.uint8)
    _paste(canvas, sprite, env["key"], 50, 45)
    gray = cv2.cvtColor(cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert probe.match_poses(gray, fb_poses, minimum) == ([], [])

    solid_orange = np.full((160, 220, 3), (10, 110, 240), dtype=np.uint8)
    assert probe.match_poses(solid_orange, fb_poses, minimum) == ([], [])

    for other in ("pig", "wild_boar", "lupin", "dark_axe_stump"):
        for path in sorted((env["cand_root"] / other).glob("*.png")):
            rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            bgr = rgba[:, :, :3]
            assert probe.match_poses(bgr, fb_poses, minimum) == ([], [])
            assert probe.match_poses(bgr[:, ::-1], fb_poses, minimum) == ([], [])


def test_luma_mask_cache_reused_and_min_bottom_respected(env, monkeypatch):
    probe = env["cand_probe"]
    fb_poses = env["fb_poses"]
    minimum = env["min_fraction"]
    sprite = cv2.imread(str(env["cand_root"] / "fire_boar" / "fire_boar_4.png"), cv2.IMREAD_UNCHANGED)
    canvas = np.full((240, 320, 3), (175, 190, 200), dtype=np.uint8)
    upper = _paste(canvas, sprite, env["key"], 20, 10)
    lower = _paste(canvas, sprite, env["key"], 180, 140, flip=True)

    calls = 0
    real_in_range = cv2.inRange

    def counted_in_range(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_in_range(*args, **kwargs)

    monkeypatch.setattr(cv2, "inRange", counted_in_range)
    hits, _ = probe.match_poses(canvas, fb_poses, minimum)
    assert calls == 1
    assert sorted((h["box"], h["mirrored"]) for h in hits) == sorted([(upper, False), (lower, True)])

    lower_hits, _ = probe.match_poses(canvas, fb_poses, minimum, min_bottom=lower[3])
    assert [h["box"] for h in lower_hits] == [lower]
    assert probe.match_poses(canvas, fb_poses, minimum, min_bottom=canvas.shape[0] + 1) == ([], [])


def test_priority_candidates_first_batch_generic_and_preserves_cycle(env):
    det = dict(env["cand_detection"])
    tb = dict(det["template_benchmark"], priority_candidates=["stone_mask"])
    det["template_benchmark"] = tb
    probe = TemplateProbe.for_live(det)
    batch = probe.settings["candidate_batch"]
    first_batch = probe._scan_poses()
    assert {p[0] for p in first_batch if p[0] == "stone_mask"} == {"stone_mask"}
    assert sum(1 for p in first_batch if p[0] == "stone_mask") == 4

    # Full candidate rotation visits every pose in a cycle and preserves self.poses order.
    probe.candidate_tick = 0
    cycle = (len(probe.candidates) + batch - 1) // batch
    visited_candidates = {
        id(p)
        for _ in range(cycle)
        for p in probe._scan_poses()
        if p[0] in probe.candidate_species
    }
    assert visited_candidates == {id(p) for p in probe.candidates}
    assert [p[0] for p in probe.poses] == [p[0] for p in env["cand_probe"].poses]

    # MapSpeciesProbe places priority candidates in batch 0 with exact same non-overlapping coverage.
    msp = MapSpeciesProbe(probe, env["probe_cfg"])
    assert len(msp._batches) == cycle
    assert sum(len(b) for b in msp._batches) == len(probe.candidates)
    assert {id(p) for b in msp._batches for p in b} == {id(p) for p in probe.candidates}
    assert sum(1 for p in msp._batches[0] if p[0] == "stone_mask") == 4

    # Invalid priority_candidates config is rejected.
    bad_det = dict(det, template_benchmark=dict(tb, priority_candidates="stone_mask"))
    with pytest.raises(ValueError, match="priority_candidates"):
        TemplateProbe.for_live(bad_det)


def test_fire_boar_discovered_in_first_candidate_batch_without_rescanning(env):
    probe = env["cand_probe"]
    msp = MapSpeciesProbe(probe, env["probe_cfg"])
    assert sum(1 for p in msp._batches[0] if p[0] == "fire_boar") == 20

    sprite = cv2.imread(str(env["cand_root"] / "fire_boar" / "fire_boar_10.png"), cv2.IMREAD_UNCHANGED)
    frame = np.full((160, 220, 3), (175, 190, 200), dtype=np.uint8)
    _paste(frame, sprite, env["key"], 50, 45)
    frame = _jpeg_roundtrip(frame)

    stopped = Event()
    thread = Thread(target=msp.worker, args=(stopped,), daemon=True)
    thread.start()
    try:
        start = monotonic()
        deadline = start + 2.0
        while monotonic() < deadline:
            msp.begin_frame(frame, monotonic())
            if "fire_boar" in msp.stats()["active_species"]:
                break
            sleep(0.02)
        else:
            pytest.fail(f"fire_boar not discovered quickly: {msp.stats()}")
    finally:
        stopped.set()
        thread.join(timeout=5.0)
        assert not thread.is_alive()

    stats = msp.stats()
    assert stats["candidate_batches"] == 1
    assert stats["first_discovery_sec"] is not None and stats["first_discovery_sec"] < 1.0
    assert env["baseline_probe"].detect(frame) == []


def test_local_recordings_detect_fire_boar_without_hud_false_positives(env):
    probe = env["cand_probe"]
    fb_poses = env["fb_poses"]
    minimum = env["min_fraction"]
    checked = 0
    for folder, filename in LOCAL_SAMPLES.items():
        path = ROOT / "tests" / "fixtures" / "recordings_assassin" / folder / filename
        if not path.exists():
            continue
        image = cv2.imread(str(path))
        assert image is not None
        assert env["baseline_probe"].detect(image) == []
        hits, _ = probe.match_poses(image, fb_poses, minimum)
        assert hits, f"Expected fire_boar hit in {folder}/{filename}"
        for hit in hits:
            x1, y1, x2, y2 = hit["box"]
            assert not (x1 < 197 and y1 < 220)
            assert not (x1 > 908 and y1 < 170)
            assert not (x2 > 283 and x1 < 1081 and y2 > 640)
            assert not (x2 > 930 and y2 > 650)
        checked += 1
    if not checked:
        pytest.skip("Local assassin recording samples not present")
