"""Offline unit tests for the src.vision.map_species.MapSpeciesProbe."""
from pathlib import Path
from threading import Event, Thread, get_ident
from time import monotonic, sleep

import cv2
import numpy as np
import pytest
import yaml

from src.vision.map_species import MapSpeciesProbe
from src.vision.mob_templates import TemplateProbe, pose_directory, with_candidate_templates

ROOT = Path(__file__).resolve().parents[1]
BG = (210, 40, 210)
CANVAS_SIZE = (240, 320, 3)


def _blank():
    return np.full(CANVAS_SIZE, BG, dtype=np.uint8)


def _paste(canvas, sprite, key, x, y, *, flip=False):
    if flip:
        sprite = cv2.flip(sprite, 1)
    h, w = sprite.shape[:2]
    mask = (sprite[:, :, 3] > 0) & np.any(sprite[:, :, :3] != key, axis=2)
    canvas[y:y + h, x:x + w][mask] = sprite[:, :, :3][mask]
    return [x, y, x + w, y + h]


def _wait_for_species(msp, frame, expected, *, timeout=15.0):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        msp.begin_frame(frame, monotonic())
        if expected.issubset(msp.stats()["active_species"]):
            return
        sleep(0.02)
    raise AssertionError(
        f"Timed out waiting for {sorted(expected)}, got {msp.stats()['active_species']}"
    )


def _stop_worker(stopped, thread, release=None):
    stopped.set()
    if release is not None:
        release.set()
    thread.join(timeout=5.0)
    assert not thread.is_alive()


@pytest.fixture(scope="module")
def assets():
    profile = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf8"))
    probe_cfg = yaml.safe_load((ROOT / "config/profiles/mscw_classic/v10.yaml").read_text(encoding="utf8"))["probe"]
    detection = profile["vision"]["detection"]
    verified_root = pose_directory(detection["sample_studio"]["directory"])
    cand_detection = with_candidate_templates(profile)["vision"]["detection"]
    cand_root = pose_directory(cand_detection["candidate_directory"])
    key = detection["template_benchmark"]["background_bgr"]
    return {
        "detection": detection,
        "cand_detection": cand_detection,
        "probe_cfg": probe_cfg,
        "key": key,
        "orange_mushroom": cv2.imread(str(verified_root / "orange_mushroom" / "orange_mushroom_1.png"), cv2.IMREAD_UNCHANGED),
        "stump": cv2.imread(str(verified_root / "stump" / "stump_1.png"), cv2.IMREAD_UNCHANGED),
        "blue_mushroom": cv2.imread(str(cand_root / "blue_mushroom" / "blue_mushroom_1.png"), cv2.IMREAD_UNCHANGED),
    }


def test_empty_active_species_does_not_full_scan_on_foreground(assets):
    probe = TemplateProbe.for_live(assets["detection"])
    msp = MapSpeciesProbe(probe, assets["probe_cfg"])
    frame = _blank()
    _paste(frame, assets["orange_mushroom"], assets["key"], 40, 80)

    msp.begin_frame(frame, monotonic())
    assert not msp.stats()["active_species"]
    assert msp.detect(frame) == []
    assert msp.detect_with_support(frame, 0.40) == ([], [])
    assert not msp.stats()["active_species"]


def test_real_verified_mushroom_discovered_and_matched_only_on_current_frame(assets):
    probe = TemplateProbe.for_live(assets["detection"])
    msp = MapSpeciesProbe(probe, assets["probe_cfg"])
    stopped = Event()
    thread = Thread(target=msp.worker, args=(stopped,), daemon=True)

    frame_a = _blank()
    _paste(frame_a, assets["orange_mushroom"], assets["key"], 40, 80)

    frame_b = _blank()
    upper_box = _paste(frame_b, assets["orange_mushroom"], assets["key"], 20, 10)
    _paste(frame_b, assets["stump"], assets["key"], 115, 150)
    lower_box = _paste(frame_b, assets["orange_mushroom"], assets["key"], 210, 140, flip=True)
    blank = _blank()

    thread.start()
    try:
        _wait_for_species(msp, frame_a, {"orange_mushroom"})
    finally:
        _stop_worker(stopped, thread)

    msp.begin_frame(frame_b, monotonic())
    assert set(msp.stats()["active_species"]) == {"orange_mushroom"}

    hits = msp.detect(frame_b)
    assert sorted((h["species"], h["box"], h["mirrored"]) for h in hits) == sorted([
        ("orange_mushroom", upper_box, False),
        ("orange_mushroom", lower_box, True),
    ])

    strong, weak = msp.detect_with_support(frame_b, 0.40, min_bottom=lower_box[3])
    assert weak == []
    assert [(h["species"], h["box"], h["mirrored"]) for h in strong] == [
        ("orange_mushroom", lower_box, True)
    ]

    msp.begin_frame(blank, monotonic())
    assert msp.detect(blank) == []
    assert msp.detect_with_support(blank, 0.40) == ([], [])
    msp.begin_frame(blank, monotonic() + msp.ttl + 1)
    assert not msp.stats()["active_species"]


def test_real_candidate_discovered_and_matched_only_on_current_frame(assets):
    probe = TemplateProbe.for_live(assets["cand_detection"])
    msp = MapSpeciesProbe(probe, assets["probe_cfg"])
    stopped = Event()
    thread = Thread(target=msp.worker, args=(stopped,), daemon=True)

    frame_a = _blank()
    _paste(frame_a, assets["blue_mushroom"], assets["key"], 40, 80)

    frame_b = _blank()
    _paste(frame_b, assets["orange_mushroom"], assets["key"], 20, 20)
    moved_box = _paste(frame_b, assets["blue_mushroom"], assets["key"], 200, 110, flip=True)
    blank = _blank()

    thread.start()
    try:
        _wait_for_species(msp, frame_a, {"blue_mushroom"})
    finally:
        _stop_worker(stopped, thread)

    msp.begin_frame(frame_b, monotonic())
    assert set(msp.stats()["active_species"]) == {"blue_mushroom"}

    hits = msp.detect(frame_b)
    assert [(h["species"], h["box"], h["mirrored"]) for h in hits] == [
        ("blue_mushroom", moved_box, True)
    ]

    strong, weak = msp.detect_with_support(frame_b, 0.40)
    assert weak == []
    assert [(h["species"], h["box"], h["mirrored"]) for h in strong] == [
        ("blue_mushroom", moved_box, True)
    ]

    msp.begin_frame(blank, monotonic())
    assert msp.detect(blank) == []
    assert msp.detect_with_support(blank, 0.40) == ([], [])


def test_foreground_is_nonblocking_and_worker_exits_on_stop(assets):
    started = Event()
    release = Event()
    stopped = Event()
    main_ident = get_ident()
    foreground_calls = []
    probe = TemplateProbe.for_live(assets["detection"])

    def blocked_match(image, poses, minimum, **kwargs):
        if get_ident() == main_ident:
            foreground_calls.append(poses)
        else:
            started.set()
            release.wait(timeout=5.0)
        return [], []

    probe.match_poses = blocked_match
    msp = MapSpeciesProbe(probe, assets["probe_cfg"])
    thread = Thread(target=msp.worker, args=(stopped,), daemon=True)
    frame_1 = _blank()
    frame_2 = np.full(CANVAS_SIZE, (10, 20, 30), dtype=np.uint8)

    thread.start()
    try:
        msp.begin_frame(frame_1, monotonic())
        assert started.wait(timeout=5.0)

        t0 = monotonic()
        msp.begin_frame(frame_2, t0)
        assert msp.detect(frame_2) == []
        assert msp.detect_with_support(frame_2, 0.40) == ([], [])
        assert monotonic() - t0 < 2.0
        assert not release.is_set()
        assert not msp.stats()["active_species"]
        assert foreground_calls == []
    finally:
        _stop_worker(stopped, thread, release)
