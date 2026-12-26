"""Offline replay regression for paired-floor fall recovery on optional local recordings."""
import json

import cv2
import pytest

from src.decision.paired_patrol import PairedPatrol
from src.decision.patrol_bounds import MinimapReader
from src.decision.v09 import ROOT
from tests.test_paired_patrol import pipeline
from tools.paired_setup import parse_pair

RECORDING = ROOT / "tests/fixtures/recordings_assassin/record_20261224_231852"


def test_paired_fall_with_missing_facing_rebinds_without_counting_success():
    trial_path = RECORDING / "trial.json"
    first_path = RECORDING / "1.jpg"
    if not trial_path.is_file() or not first_path.is_file():
        pytest.skip("Optional local recording")
    data = json.loads(trial_path.read_text(encoding="utf8"))
    rows = [r for r in data["rows"] if 1140 <= r["frame"] <= 1150]
    if not rows or any(not (RECORDING / f"{r['frame']}.jpg").is_file() for r in rows):
        pytest.skip("Optional local recording")

    first = cv2.imread(str(first_path))
    reader = MinimapReader(data["profile"])
    sample = reader.read(first)
    assert first is not None and sample is not None
    meta = data["patrol_bounds"]
    floors = parse_pair(meta["pair"], sample, meta["options"])

    pipe, _, _ = pipeline(tuple(data["plate"]))
    pair = pipe.paired = PairedPatrol(reader, sample, floors, meta["pair"]["rope_x"], meta["options"])
    pair.bind(pipe, "upper", sample)
    trip = pipe.route
    trip.home = rows[0]["home_feet"]

    offsets = {}
    dx = dy = 0
    for r in data["rows"]:
        delta = (r.get("camera") or {}).get("delta")
        if delta:
            dx += delta[0]
            dy += delta[1]
        offsets[r["frame"]] = (dx, dy)

    expected_feet = rows[0]["world_feet"]
    replayed = []
    for raw in rows:
        frame = cv2.imread(str(RECORDING / f"{raw['frame']}.jpg"))
        assert frame is not None
        assert raw["facing"] is None and raw["platform"] and raw["world_feet"] == expected_feet
        pipe.scene.offset = offsets[raw["frame"]]
        assert raw["platform"]["feet"] - pipe.scene.offset[1] == raw["world_feet"]
        row = dict(raw, position=tuple(raw["position"]), platform=dict(raw["platform"]))
        trip.step(pipe, row, frame, raw["time"] - data["start"])
        replayed.append(row)

    falls = [r for r in replayed if r.get("paired_fall") == "lower"]
    assert len(falls) == 1
    assert pair.name == "lower"
    assert pipe.patrol_bounds.y == floors["lower"].y
    assert pair.arrivals == trip.switch_successes == 0
    assert trip.home == expected_feet
    assert pipe.stop_reason is None


def test_paired_empty_floor_keeps_marked_lease():
    from src.decision.walk_smoothing import MoveLease

    directory = RECORDING.with_name("record_20261224_232324")
    if not (directory / "trial.json").exists() or not (directory / "1.jpg").exists():
        pytest.skip("Optional local recording")
    data = json.loads((directory / "trial.json").read_text())
    meta = data["patrol_bounds"]
    pipe, _, _ = pipeline(tuple(data["plate"]))
    reader = MinimapReader(data["profile"])
    sample = reader.read(cv2.imread(str(directory / "1.jpg")))
    floors = parse_pair(meta["pair"], sample, meta["options"])
    pair = PairedPatrol(reader, sample, floors, meta["pair"]["rope_x"], meta["options"])
    pair.bind(pipe, "lower", sample)
    lease = MoveLease()
    rows = [r for r in data["rows"] if r.get("marked_walk") == "left"]
    assert len(rows) == 741
    for prev, cur in zip(rows, rows[1:]):
        path = directory / f"{cur['frame']}.jpg"
        if not path.exists():
            pytest.skip("Optional local recording thinned")
        lease.publish_auth(prev, cfg=pipe.cfg["walk_smoothing"], grace=pipe.policy.cfg.grace,
                           margin=0, search_buffer=0)
        at = cur["time"]
        assert lease.verify_and_renew(pipe, cv2.imread(str(path)), at, clock=lambda: at) == "marked_hold"


def test_paired_brakes_before_recorded_moving_grabs():
    directory = RECORDING.with_name("record_20261224_231637")
    if not (directory / "trial.json").exists() or not (directory / "1.jpg").exists():
        pytest.skip("Optional local recording")
    data = json.loads((directory / "trial.json").read_text())
    meta = data["patrol_bounds"]
    reader = MinimapReader(data["profile"])
    sample = reader.read(cv2.imread(str(directory / "1.jpg")))
    floors = parse_pair(meta["pair"], sample, meta["options"])
    pipe, _, _ = pipeline(tuple(data["plate"]))
    pair = pipe.paired = PairedPatrol(reader, sample, floors, meta["pair"]["rope_x"], meta["options"])
    pair.bind(pipe, "lower", sample)
    trip = pipe.route
    trip.phase, trip.switch_dir, trip.switch_until = "switch", "up", 60.
    trip.switch_grab_until = trip.switch_retry_at = 0.
    seen = {}
    for raw in data["rows"]:
        i = raw["frame"]
        if i not in (659, 660, 661, 662, 714, 715):
            continue
        path = directory / f"{i}.jpg"
        if not path.exists():
            pytest.skip("Optional local recording thinned")
        r = dict(raw)
        trip.step(pipe, r, cv2.imread(str(path)), raw["time"] - data["start"])
        seen[i] = r["reason"]
    assert seen[660] == "coast_to_rope"
    assert seen[661] == seen[714] == "rope_settle"
    assert trip.switch_jumps == 0
