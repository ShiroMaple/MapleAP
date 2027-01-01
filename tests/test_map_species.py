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


@pytest.mark.parametrize("change", ["none", "geometry", "poses", "image", "minimum", "bottom"])
def test_speculative_pixels_do_not_publish_or_cross_input_changes(change):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from src.core import frame_work
    from tools.trial_v113 import EdgePlatform

    calls = []

    def match(crop, poses, minimum, **bounds):
        calls.append((crop, poses, minimum, bounds))
        # The worker only emits raw candidates, including the padded part.
        return [dict(box=[4, 1, 5, 2], species=poses[0][0])], []

    pose = ("sample", "pose", False, 3, 3)
    probe = object.__new__(MapSpeciesProbe)
    probe._probe = SimpleNamespace(match_poses=match)
    probe.active_poses = probe.poses = (pose,)
    probe.has_candidates = True
    probe._seen, probe.calls, probe._at = {}, 0, 1.
    pipe = SimpleNamespace(probe=probe, discovery=probe, center=(4, 15), radius=10, above=10, below=10,
                           minimum=.5, motion=SimpleNamespace(search_px=2))
    frame = _blank()
    timing = {}
    with ThreadPoolExecutor(1) as pool, frame_work.FrameWork(frame, timing, pool):
        EdgePlatform.prepare_pixels(pipe, frame)
        pool.submit(lambda: None).result(timeout=2)
        assert len(calls) == 1 and not probe.calls and not probe._seen
        if change == "geometry":
            pipe.center = (5, 15)
        elif change == "poses":
            probe.active_poses = (("replacement", *pose[1:]),)
        elif change == "image":
            frame = frame.copy()
        elif change == "minimum":
            pipe.minimum = .7
        elif change == "bottom":
            probe.has_candidates = False
        result = EdgePlatform.detect(pipe, frame)
        species = probe.active_poses[0][0]
        assert len(calls) == (1 if change == "none" else 2)
        assert result["direct"] == [dict(box=[1, 11, 2, 12], species=species)]
        assert probe.calls == 1 and probe._seen == {species: 1.}
        assert timing["pose_match_ms"] >= 0


def test_color_index_matches_separate_range_tests_with_overlaps_and_bottom_limits():
    from src.vision.mob_templates import _index_colors
    rng = np.random.default_rng(22)
    image = rng.integers(0, 256, (78, 145, 3), np.uint8)[:, ::2]
    colors = [(0, 0, 0), (5, 3, 7), (255, 254, 253)] + [
        tuple(map(int, p)) for p in image[50, :10]]
    image[55, :2] = [3, 4, 5], [255, 255, 255]
    depths = {c: 4 + i for i, c in enumerate(colors)}
    cache = {}
    _index_colors(image, colors, 12, depths, 49, cache)
    for color in colors:
        lower = tuple(max(0, v-12) for v in color)
        upper = tuple(min(255, v+12) for v in color)
        expected = cv2.inRange(image, lower, upper)
        expected[:49-depths[color]] = 0
        flat = np.flatnonzero(expected)
        if len(flat):
            assert np.array_equal(cache[color][2], flat)
        else:
            assert cache[color] is None


@pytest.mark.parametrize("density", [0., .002, .3, 1.])
def test_luma_votes_match_brute_force_including_edges_and_repeated_origins(density):
    from src.vision.mob_templates import _gate_positions
    rng = np.random.default_rng(27)
    image = np.zeros((77, 91, 3), np.uint8)
    image[rng.random(image.shape[:2]) < density] = (80, 100, 120)
    anchors = [(None, 0, 0), (None, 6, 0), (None, 3, 4), (None, 1, 4)]
    dx, dy = np.array([0, 3]), np.array([0, 4])
    gate = {"lower_bgr": [75, 95, 115], "upper_bgr": [85, 105, 125]}
    colors = np.array([[105], [104]], dtype=np.int16)
    # A legitimate match at each legal edge, plus false wrapped-row votes.
    for x, y in [(0, 7), (84, 72), (25, 6)]:
        for _, ax, ay in anchors:
            image[y+ay, x+ax] = (80, 100, 120)
    image[33, -1] = image[34, 5] = (80, 100, 120)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    actual = _gate_positions(gray, ("sample", 7), {}, image, gate, anchors, dx, dy, colors, 7, 5, 7, 4)
    valid = cv2.inRange(image, tuple(gate["lower_bgr"]), tuple(gate["upper_bgr"])) != 0
    expected = []
    for y in range(7, 73):
        for x in range(85):
            count = sum(int(valid[y+ay, x+ax]) for _, ax, ay in anchors)
            if count >= 2 and np.all(np.abs(gray[y+dy, x+dx] - colors[:, 0]) <= 4):
                expected.append(y*image.shape[1] + x)
    assert actual.tolist() == expected


def test_dense_gate_with_one_legal_origin():
    from src.vision.mob_templates import _gate_positions
    image = np.full((3, 5, 3), 70, np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    anchors = [(None, 0, 0), (None, 4, 2)]
    gate = {"lower_bgr": [70]*3, "upper_bgr": [70]*3}
    actual = _gate_positions(gray, ("tiny", 0), {}, image, gate, anchors,
                             np.array([0, 4]), np.array([0, 2]),
                             np.full((2, 1), 70, np.int16), 5, 3, 0, 0)
    assert actual.tolist() == [0]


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
