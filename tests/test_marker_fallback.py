"""Single-platform position sources, with no game capture or live input."""
import json
from pathlib import Path
from unittest.mock import Mock

import cv2
import pytest

from src.decision.bounded_patrol import BoundedPatrol
from src.decision.patrol_bounds import Bounds, MinimapReader
from tests.test_bounded_patrol import SETTINGS, _FakeReader, _make_pipe, _row, _run_frame, _sample
from tests.test_walk36 import _make_pair, _move_row


def setup_policy():
    reader = _FakeReader([_sample(43., 86.5)])
    reader.header_matches = Mock(return_value=True)
    bounds = Bounds(30., 70., 86.5, 2., patrol_left=40., patrol_right=60.)
    pb = BoundedPatrol(reader, _sample(), bounds, dict(SETTINGS, idle_width_px=100))
    pipe = _make_pipe()
    pipe.floor_strategy = "same"
    _run_frame(pb, pipe, _row(feet=606), None, 1.)
    reader.set_next(None)
    return pb, pipe


def test_visible_plate_allows_inward_then_live_marker_regains_control():
    pb, pipe = setup_policy()
    clock = Mock(return_value=1.12)
    _, ex, keys = _make_pair(clock_fn=clock)
    r = _run_frame(pb, pipe, _move_row(1, 1.1, 500, side="left"), None, 1.1)
    assert r["patrol_bounds"]["source"] == "nameplate"
    assert r["patrol_bounds"]["xy"] is None
    assert r["patrol_bounds"]["allowed"] == ["right"]
    ex.publish(r, Mock())
    assert ex.apply(r, 1.1, 90) == "right"
    keys.key_down.assert_called_once_with(ex.bindings["right"])
    # Independent plate evidence cannot renew old key holds or validate a jump.
    assert not pb.allow_lease(None, "right")
    r = _run_frame(pb, pipe, _move_row(2, 1.2, 500, view="shift"), None, 1.2)
    assert r["action"] == "pause"
    ex.publish(r, Mock())
    assert ex.held is None
    keys.key_up.assert_called_with(ex.bindings["right"])
    pb.reader.set_next(_sample(50., 86.5))
    r = _run_frame(pb, pipe, _move_row(3, 1.3, 500, side="left"), None, 1.3)
    assert r["action"] == "left" and r["patrol_bounds"]["state"] == "inside"


def test_only_simultaneous_loss_times_out_and_map_mismatch_wins():
    pb, pipe = setup_policy()
    for at in (1.2, 2.2, 5.):
        r = _run_frame(pb, pipe, _row("attack", "direct", "right", eligible=True), None, at)
        assert r["action"] == "attack" and r["stationary"] and not pipe.stop_reason
        assert not r["close_throw"] and "marked_clearance_px" not in r
    r = _run_frame(pb, pipe, _row(supply="potion_hp"), None, 5.1)
    assert r["supply"] == "potion_hp" and not pipe.stop_reason
    for at in (5.2, 6.3):
        _run_frame(pb, pipe, _row(x=None), None, at)
        assert bool(pipe.stop_reason) == (at == 6.3)
    assert pipe.stop_reason == "patrol_bounds_lost"
    pb, pipe = setup_policy()
    pb.reader.header_matches.return_value = False
    _run_frame(pb, pipe, _row(), None, 1.2)
    assert pipe.stop_reason == "patrol_bounds_map_mismatch"


def test_cursor_over_marker_recording():
    base = Path(__file__).resolve().parents[1] / "build/assassin/norecord_20261225_164731"
    paths = [base / f"{i}.jpg" for i in (6288, 6290, 6305)] + [base / "incident.png"]
    if not all(p.exists() for p in [*paths, base / "trial.json"]):
        pytest.skip("Optional local recording")
    data = json.loads((base / "trial.json").read_bytes())
    reader = MinimapReader(data["profile"])
    first, covered, combat, incident = [cv2.imread(str(p)) for p in paths]
    sample = reader.read(first)
    assert sample is not None and reader.read(covered) is None
    assert reader.header_matches(covered, sample)
    opts = data["patrol_bounds"]
    pb = BoundedPatrol(reader, sample, Bounds(**opts["bounds"]), opts["options"])
    pipe = _make_pipe()
    pipe.floor_strategy = "same"
    rows = {r["frame"]: r for r in data["rows"]}
    _run_frame(pb, pipe, rows[6288], first, 1.)
    _run_frame(pb, pipe, rows[6290], covered, 1.1)
    assert _run_frame(pb, pipe, rows[6305], combat, 1.8)["action"] == "attack"
    r = _row("attack", "direct", "left", x=314, feet=606, facing="left", eligible=True)
    _run_frame(pb, pipe, r, incident, 4.2)
    assert not pipe.stop_reason and r["patrol_bounds"]["reason"] == "nameplate_attack"
