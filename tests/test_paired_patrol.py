"""Offline paired patrol replay. No game or input controller."""
from dataclasses import replace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.decision.paired_patrol import PairedPatrol
from src.decision.patrol_bounds import MiniSample
from src.decision.v09 import ROOT
from tests.test_ramp_lease import _assassin_profile, _FakeReader, _sample
from tools import trial_v14
from tools.paired_setup import PairedSetup, parse_pair
from tools.patrol_setup import settings


def pair_data():
    return dict(upper=dict(left=56.,right=98.,y=147.5,patrol_left=68.5,patrol_right=85.5,
                           height_tolerance=4.,tolerance=2.),
                lower=dict(left=37.,right=100.,y=166.5,patrol_left=49.5,patrol_right=87.5,
                           height_tolerance=4.,tolerance=2.), rope_x=58.5)


def pipeline(plate=(513, 528)):
    profile = _assassin_profile()
    pipe = trial_v14.variant()[0](profile, plate, Mock(waiting=False), executing=False,
                                   floor_strategy="paired", seconds=180)
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0., 180.)
    pipe.route.phase, pipe.route.home, pipe.route.until = "combat", 520, 180.
    opts = settings(profile, "same")
    opts['plate_offset'] = 10
    sample = MiniSample(**vars(_sample(74.5, 147.5)))
    sample.signature = np.ones((12, 24), np.float32)
    floors = parse_pair(pair_data(), sample, opts)
    sample.signature = 'mock'
    reader = _FakeReader(sample)
    pair = pipe.paired = PairedPatrol(reader, sample, floors, 58.5, opts)
    pair.bind(pipe, "upper", sample)
    return pipe, pair, reader


def row(y=520, facing="right"):
    return dict(action="wait", reason="await_spawn", phase="combat", floor_scan="clear", facing=facing,
                position=(513, y+10), platform=dict(x=513, feet=y, left=474, right=1155),
                patrol_bounds=dict(xy=(74.5,147.5)))


def test_only_clear_can_start_and_only_a_confirmed_landing_changes_floor():
    pipe, pair, reader = pipeline()
    trip = pipe.route
    frame = np.zeros((796,1366,3), np.uint8)
    def step(t, **kwargs):
        r = row()
        r.update(kwargs)
        trip.step(pipe, r, frame, t)
        return r
    for at in [1., 5.]:
        pair.after_combat(pipe, dict(row(), floor_scan="discovering"), at)
    assert trip.phase == "combat"
    pair.after_combat(pipe, row(), 6.)
    pair.after_combat(pipe, dict(row(), action="attack", eligible=True), 9.)
    pair.after_combat(pipe, row(), 10.)
    assert trip.phase == "combat"
    pair.after_combat(pipe, row(), 13.1)
    assert trip.phase == "switch" and trip.switch_dir == "down"
    assert step(13.2)["reason"] == "drop_settle"
    reader.sample = _sample(58.5,147.5,'wrong')
    assert step(13.3)["action"] == "pause"
    reader.sample = _sample(74.5,147.5,'mock')
    assert step(13.4)["reason"] == "drop_settle"
    drop = step(13.6)
    assert drop["reason"] == "drop_jump"
    ex = object.__new__(trial_v14.PriorityExecutor)
    ex.processing, ex.travel = drop, {"down": "D", "jump": "J"}
    assert ex.key_sequence(drop["action"]) == ["D", "J"]
    reader.sample = _sample(74.5,157.5,'mock')
    assert step(13.7, facing="back")["action"] == "pause"
    reader.sample = _sample(74.5,166.5,'mock')
    for i in range(2):
        assert step(14.+i*.1)["reason"] == "confirm_landing"
        assert pair.name == "upper"
    assert step(14.2)["reason"] == "switch_landed"
    assert pair.name == "lower" and pipe.patrol_bounds.y == 166.5
    for t in (15., 18.1):
        r = dict(row(), action="left", reason="explore",patrol_bounds=dict(xy=reader.sample.xy))
        pair.after_combat(pipe, r, t)
    reader.sample = _sample(58.5,166.5,'mock')
    assert step(18.2)["reason"] == "rope_settle"
    assert step(18.4)["reason"] == "mount_up"
    assert step(18.45,platform=None)["reason"] == "catch_rope"
    reader.sample = _sample(78.5,157.5,'mock')
    assert step(18.48, facing="back")["action"] == "pause"
    reader.sample = _sample(58.5,157.5,'mock')
    assert step(18.5, facing="back")["action"] == "up"
    reader.sample = _sample(58.5,147.5,'mock')
    for t in (19.,19.1,19.2):
        r = step(t)
    assert r["paired_arrivals"] == 2 and pair.name == "upper"


def recording(stamp, i=1):
    file = ROOT/f"tests/fixtures/recordings_assassin/record_20261224_{stamp}/{i}.jpg"
    if not file.exists():
        pytest.skip("Optional local recording")
    return cv2.imread(str(file))


def test_rotting_shaft_store_reopen_and_hanging_start(tmp_path):
    pipe, pair, _ = pipeline()
    setup = PairedSetup("mscw_classic", "assassin_main", pair.options, (513,528))
    setup.directory = tmp_path
    frame = recording("222813")
    setup.sample = setup.reader.read(frame)
    setup.save(pair_data())
    assert setup.select(frame, check_only=True)["start"] == "rope"
    assert setup.load() == pair_data()
    setup.bind(pipe, frame)
    trip = pipe.route
    trip.phase, trip.home = "observe", None
    for i in range(3):
        r = row(facing="back")
        trip.step(pipe, r, frame, .1*i)
    assert r["action"] == "up" and r["confirmed_hang"]
    assert setup.select(recording("222909"), check_only=True)["start"] == "upper"
    assert abs(pair._axis(trip, frame, 525, 362) - 513) <= 2
    setup.sample = replace(setup.sample, signature=np.zeros_like(setup.sample.signature))
    assert setup.load() is None


@pytest.mark.parametrize("key,value", [("height_tolerance",20),("left",59),("patrol_left",56)])
def test_reject_invalid_pair(key,value):
    _,pair,_ = pipeline()
    data=pair_data()
    data["upper"][key]=value
    with pytest.raises(ValueError):
        parse_pair(data,replace(pair.sample,signature=np.ones((20,20),np.float32)),pair.options)


def test_fall_onto_known_layer_rebinds_without_counting_rope_success():
    pipe, pair, reader = pipeline()
    reader.sample = _sample(50.5,166.5,'mock')
    for i in range(3):
        r = row(820)
        pipe.route.step(pipe, r, None, 1+i*.1)
    assert r["paired_fall"] == pair.name == "lower"
    assert pair.arrivals == pipe.route.switch_successes == 0
    assert pipe.route.home == 820


def test_unmarked_hang_never_climbs():
    pipe, pair, reader = pipeline()
    for t in (1.,2.):
        r = row(facing="back")
        pipe.route.step(pipe,r,None,t)
        assert r["action"] == "pause" and r["reason"] == "paired_unplanned_hang"


def test_down_alignment_and_failed_drop_do_not_use_rope_or_spam():
    pipe, pair, reader = pipeline()
    trip = pipe.route
    for at in (5., 8.1):
        pair.after_combat(pipe, row(), at)
    def step(at):
        r = row()
        trip.step(pipe, r, None, at)
        return r
    reader.sample = _sample(58.5,147.5,'mock')
    assert step(8.2)["action"] == "right"
    reader.sample = _sample(74.5,147.5,'mock')
    assert step(8.3)["reason"] == "drop_settle"
    assert step(8.5)["reason"] == "drop_jump"
    assert step(8.6)["reason"] == "await_drop"
    assert step(9.2)["action"] == "pause"
    assert trip.phase == "combat" and pair.name == "upper"
    assert trip.drop_attempts == trip.drop_aborts == 1
    assert trip.next_switch_at >= 9.2 + trip.drop_cfg["drop_retry_sec"]
    assert not trip.drop_sent and not pair.arrivals
