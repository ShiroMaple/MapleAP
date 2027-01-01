"""Visual checks for stationary home reacquisition."""
from unittest.mock import Mock
import json

import cv2
import numpy as np
import pytest
import yaml

from src.decision.loadout import resolve
from src.decision.stationary_anchor import StationaryAnchor
from src.decision.v09 import ROOT


@pytest.fixture
def anchor():
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    return StationaryAnchor(resolve(base, "assassin", "assassin_main", attack_key="jump+a"))


def test_marker_is_not_a_walk_command(anchor):
    frame = np.zeros((800, 1366, 3), np.uint8)
    origin, pos = (100, 500), (260, 500)
    anchor.reader = reader = Mock()
    reader.read.return_value.xy = (10, 30)
    anchor.lock(frame, origin)
    reader.read.return_value = Mock(xy=(20, 30))
    reader.same_map.return_value = False
    check = lambda: anchor.check(frame, pos, origin, "stable", (0, 0))[0]
    assert check() == "map_changed"
    reader.same_map.return_value = True
    assert check() == "origin_disconnected"
    reader.read.return_value.xy = (20, 36)
    assert check() == "layer_changed"
    reader.read.return_value = None
    assert check() == "minimap_lost"


def test_explicit_camera_shift_requires_consistent_marker_and_floor(anchor):
    frame = np.zeros((800, 1366, 3), np.uint8)
    origin, pos = (100, 500), (280, 500)
    anchor.reader = reader = Mock()
    reader.read.return_value.xy = (10, 30)
    anchor.lock(frame, origin)
    reader.read.return_value = Mock(xy=(20, 30))
    reader.same_map.return_value = True
    anchor.support.span = Mock(return_value=(80, 320))
    assert anchor.check(frame, pos, origin, "shift", (20, 0)) == ("ok", 160, (80, 320))
    assert anchor.check(frame, pos, origin, "shift", (-20, 0))[2] is None
    assert anchor.check(frame, pos, origin, "uncertain", (0, 0))[2] is None


def test_measured_ramp_requires_same_map_ground_consensus_and_unbroken_support(anchor):
    from types import SimpleNamespace

    frame = np.zeros((796, 1366, 3), np.uint8)
    origin, pos = (440, 584), (600, 570)
    anchor.sample = SimpleNamespace(xy=(110, 106))
    anchor.reader = Mock()
    anchor.reader.read.return_value = SimpleNamespace(xy=(110, 107))
    terrain = anchor.terrain = Mock()
    terrain.cfg = {}
    terrain.align.return_value = dict(corrected_x=120, reason="ok", raw_xy=[110, 107])
    # Two supported elevations are insufficient until the profile has verified
    # this ramp, the ground has voted and the two floors overlap along the route.
    def ground(*_):
        anchor.ground_trace = {"ground": True, "delta": [0, 0]}
        return 0, 0
    anchor._ground_shift = ground
    anchor.support.span = Mock(return_value=(400, 680))
    def check():
        return anchor.check(frame, pos, origin, "stable", (0, 0), camera_frames=Mock())
    assert check()[0] == "layer_changed"
    terrain.cfg = {"stationary_ramp": {"rise_px": 14, "minimap_y": [106, 108]}}
    assert check() == ("ok", 160, (400, 680))
    assert anchor.ground_trace["ramp_dy"] == -14
    anchor.support.span.side_effect = [(540, 680), (390, 500)]
    assert check()[0] == "layer_changed"
    anchor.support.span.side_effect = [(430, 680), (400, 570), None]
    assert check()[0] == "layer_changed"
    anchor.support.span.side_effect = None
    anchor._ground_shift = Mock(return_value=None)
    assert check()[0] == "layer_changed"
    anchor._ground_shift = ground
    anchor.sample.xy = (110, 124)
    anchor.reader.read.return_value.xy = (110, 124)
    terrain.align.return_value["raw_xy"] = [110, 124]
    assert check()[0] == "layer_changed"
    anchor.reader.read.return_value.xy = (110, 99)
    assert check()[0] == "layer_changed"


def test_left_clipped_marker_and_pillar_replay(anchor):
    folder = ROOT / "tests/fixtures/recordings_assassin/stationary_record_20261224_010605"
    if not all((folder / name).is_file() for name in ("trial.json", "2.jpg", "1520.jpg", "3832.jpg")):
        pytest.skip("Optional stationary recording unavailable")
    log = json.loads((folder / "trial.json").read_text())
    rows = {r["frame"]: r for r in log["rows"]}
    def frame(n):
        return cv2.imread(str(folder / f"{n}.jpg"))
    origin = log["plate"]
    anchor.lock(frame(2), origin)
    assert anchor.sample is not None
    assert anchor.rock_floor is not None
    # Old policy reported disconnection throughout most of this return attempt.
    recovered = []
    for n in range(1507, 1597):
        if n not in rows or not (folder / f"{n}.jpg").is_file():
            continue
        if rows[n].get("stationary_loot", {}).get("status") != "origin_disconnected":
            continue
        status, dx, span = anchor.check(frame(n), rows[n]["position"], origin, "uncertain", (0, 0))
        recovered.append(status == "ok" and dx > 0 and span is not None)
    if recovered:
        assert sum(recovered) > len(recovered) / 2
    status, _, span = anchor.check(frame(3832), rows[3832]["position"], origin, "stable", (0, 0))
    assert status == "layer_changed" and span is None


def test_rock_match_does_not_bridge_a_large_gap(anchor):
    anchor.fg.support.span = Mock(return_value=(0, 76))
    anchor.support.span = Mock(return_value=(96, 416))
    assert anchor._path(Mock(shape=(800, 1366, 3)), 398, 20, 568, 568) == (0, 416)
    anchor.support.span.return_value = (122, 416)
    assert anchor._path(Mock(shape=(800, 1366, 3)), 398, 20, 568, 568) is None
    anchor.support.span.return_value = (96, 416)
    assert anchor._path(Mock(shape=(800, 1366, 3)), 398, 20, 568, None) is None
