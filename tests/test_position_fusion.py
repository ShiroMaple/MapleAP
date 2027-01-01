"""Offline contracts for partial localization. No live capturer or actuator."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.decision.position_fusion import PositionFusion
from src.decision.classic_patrol import ClassicRoute
from src.decision.mscw_position import MscwPosition
from src.telemetry.model import RunModel
from src.telemetry.schema import clean_row
from src.vision.position_observation import PositionVision
from tests.test_stationary import _profile
from tests.test_classic_modes import _policy, SPAN
from tests.test_classic_patrol import _make_cn_client
from tools.trial_v15 import StationaryPlatform


@pytest.mark.parametrize("stationary,limit", [(False, 3), (True, 6)])
def test_one_surviving_measurement_prevents_wait_but_is_not_a_walk(stationary, limit):
    tracker = PositionFusion(10, stationary=stationary)
    for i in range(80):
        fix = tracker.observe(i/10, screen=None, marker=(30, 10), same_map=True)
        assert fix.state == "map" and not fix.expired and not fix.can_correct
        assert fix.can_patrol == (i < 30)
    for i in range(80, 160):
        fix = tracker.observe(i/10, screen=(300, 100), marker=None, same_map=True)
        assert fix.state == "screen" and not fix.expired and not fix.can_correct
    for i in range(limit*10+1):
        fix = tracker.observe(16+i/10, screen=None, marker=None, same_map=True)
        assert not fix.located and fix.expired == (i == limit*10)
    assert tracker.observe(24, screen=(110, 200), marker=(11, 20), same_map=True).can_correct


def test_camera_compensates_both_axes_and_never_reseeds_from_estimates():
    tracker = PositionFusion(10)
    def scan(t, plate, dot, shift=(0, 0), **kwargs):
        return tracker.observe(t, screen=plate, marker=dot, same_map=True, offset=shift, **kwargs)
    scan(1, (200, 300), (20, 30))
    scan(1.1, (210, 300), (21, 30))
    fix = scan(1.2, None, (24, 32), (-17, 6))
    assert fix.screen == (223, 326) and not fix.measured_screen and fix.measured_map
    rev = scan(1.3, (223, 326), None, (-17, 6))
    assert rev.minimap == (24, 32) and not rev.measured_map and rev.measured_screen
    missing = scan(1.4, None, None, (-17, 6))
    assert missing.state == "estimated" and not missing.located and not missing.can_correct
    assert tracker.anchor.at == 1.1
    assert scan(1.61, None, (25, 33)).screen is None
    assert scan(1.7, None, None).state == "lost"


def test_conflict_title_camera_clock_and_space_invalidate_anchors():
    tracker = PositionFusion(10)
    def scan(at, plate=(500, 300), dot=(50, 30), same=True, **kw):
        return tracker.observe(at, screen=plate, marker=dot, same_map=same, offset=(0, 0), **kw)
    scan(0)
    assert scan(.1, dot=(80, 30)).state == "conflict"
    assert scan(.2, plate=None).screen is None
    scan(.3)
    assert scan(.4, same=False).state == "conflict"
    assert scan(.5, plate=None).screen is None
    scan(.6)
    assert scan(.7, dot=None, space="another").minimap is None
    assert scan(.7).state == "conflict"
    assert scan(.8, blocked=True).state == "conflict"
    assert scan(.9, same=None, dot=None).state == "lost"
    assert scan(1, same=None, dot=None, identity=True).source == "plate_hud"


@pytest.mark.parametrize("client", ["classic_cn", "mscw_classic"])
def test_avatar_requires_current_unique_evidence_and_identity(client):
    from src.core.config import config
    profile = config.profile_data(client)
    vision = PositionVision.classic(profile) if client == "classic_cn" else PositionVision.mscw(profile)
    im = np.zeros((240, 400, 3), np.uint8)
    l, t, r, b = vision.box
    im[150+t:150+b, 180+l:180+r] = np.random.default_rng(3).integers(0, 255, (b-t, r-l, 3))
    now = np.roll(im, 11, axis=1)
    tracker = PositionFusion(10, vision=vision)
    tracker.observe(0, screen=(180, 150), marker=(18, 15), same_map=True, frame=im, offset=(0, 0))
    def scan(at, frame, identity):
        return tracker.observe(at, screen=None, marker=(19, 15), same_map=True, frame=frame,
                               identity=identity, visual=True, offset=(0, 0))
    assert not scan(.1, now, False).visual
    assert not scan(.2, np.zeros_like(now), True).visual
    hit = scan(.3, now, True)
    assert hit.can_correct and hit.visual and hit.screen == (191, 150)
    assert tracker.anchor.at == 0
    assert not scan(.6, now, True).measured_screen


def test_integrated_stationary_uses_dot_across_long_plate_occlusion(monkeypatch):
    pipe = StationaryPlatform(_profile(), (500, 373), Mock(waiting=False, poll=lambda _: (False, 0)),
                              executing=False)
    image = np.zeros((*pipe.size[::-1], 3), np.uint8)
    point = SimpleNamespace(xy=(30, 40))
    reader = Mock(read=Mock(return_value=point), same_map=Mock(return_value=True),
                  header_matches=Mock(return_value=True))
    pipe.position_fusion.reader = reader
    monkeypatch.setattr(pipe, "_locate_plate", lambda _: None)
    monkeypatch.setattr(pipe, "read_vitals", lambda _: (90., 90.))
    monkeypatch.setattr(pipe.stock_monitor, "observe", lambda *a, **kw: None)
    for i in range(67):
        at = 1+i/5
        if i == 36:
            reader.read.return_value = None
        row = pipe.step(image, at, clock=lambda: at+.01)
        assert row["action"] == "pause" and not row.get("side")
        assert row["localization"]["state"] == ("map" if i < 36 else "lost")
        assert bool(pipe.stop_reason) == (i == 66)
    assert pipe.stop_reason == "position_lost"


def test_cn_native_title_and_stationary_share_same_rules(monkeypatch):
    state, policy, _ = _policy(monkeypatch, "--stationary")
    route = ClassicRoute(policy.profile)
    native = _make_cn_client(policy.profile)
    sample = route.read(native)
    partial = _make_cn_client(policy.profile, with_marker=False)
    assert route.header_matches(partial, sample) is True
    assert route.header_matches(_make_cn_client(policy.profile, title_variant=1), sample) is False
    def scan(at, image, point):
        row = dict(target=None)
        fix = policy.observe_position(route, sample, image, point, at, row)
        proposal = policy.choose("wait", "stationary" if point else "marker_missing",
                                 90., 90., at, image, point, SPAN, row)
        return fix, proposal
    assert scan(1, native, sample)[0].state == "confirmed"
    assert scan(8, partial, None)[0].state == "screen"
    state.player = None
    assert scan(9, native, sample)[0].state == "map"
    assert scan(16, native, sample)[1][0] == "wait"
    assert scan(17, partial, None)[1][0] == "wait"
    assert scan(22.9, partial, None)[1][0] == "wait"
    assert scan(23, partial, None)[1][0] == "stop"


def test_telemetry_separates_projection_from_observation():
    model = RunModel(run_id="r", console_id="c", segment_id="s", profile="classic_cn",
                     mode="stationary", execute=False, started=0)
    tracker = PositionFusion(10)
    for at, plate, marker in [(0, (100, 200), (10, 20)), (.1, None, (11, 20)),
                              (.2, None, None), (.3, (110, 200), None)]:
        fix = tracker.observe(at, screen=plate, marker=marker, same_map=True, offset=(0, 0))
        row = dict(position=plate, localization=dict(fix.summary(), name="private", frame="private"))
        model.accept("decision", at, row)
        assert model.last["decision"]["has_position"] == fix.located
        assert clean_row(row)["localization"] == fix.summary()
    assert [e["kind"] for e in model.events if e["kind"].startswith("position_")] == [
        "position_lost", "position_recovered"]


def test_patrol_uses_current_registered_marker_and_blocks_disagreement():
    from tests.test_bounded_patrol import _row, _run_frame, _FakeReader, _sample, _bounds, SETTINGS, _make_pipe
    from src.decision.bounded_patrol import BoundedPatrol
    pipe = _make_pipe()
    pipe.position_fusion = MscwPosition(_profile(), False)
    pipe.floor_strategy = "same"
    reader = _FakeReader([_sample(), None, _sample(56)])
    reader.header_matches = lambda *_: True
    policy = BoundedPatrol(reader, _sample(), _bounds(), SETTINGS)
    image = np.zeros((40, 40, 3), np.uint8)
    _run_frame(policy, pipe, _row(), image, 1.)
    assert pipe.position_fusion.fix.state == "confirmed"
    _run_frame(policy, pipe, _row(), image, 1.1)
    assert pipe.position_fusion.fix.state == "screen"
    row = _run_frame(policy, pipe, _row("right", "explore", "right"), image, 1.2)
    assert pipe.position_fusion.fix.state == "conflict"
    assert reader.calls == 3 and row["action"] == "pause" and not row.get("side")


def test_cn_same_facing_current_attack_only_while_marker_hidden(monkeypatch):
    state, policy, _ = _policy(monkeypatch, "--stationary", "--skip-aligned-turn")
    route = ClassicRoute(policy.profile)
    sample = route.read(_make_cn_client(policy.profile))
    image = _make_cn_client(policy.profile, with_marker=False)
    for at, direction, action in [(1., "right", "attack"), (4., "left", "wait"), (8., None, "wait")]:
        state.facing = direction
        row = dict(target=None)
        policy.observe_position(route, sample, image, None, at, row)
        chosen, _ = policy.choose("wait", "marker_missing", 90., 90., at, image, None, SPAN, row)
        assert chosen == action


def test_cn_no_blind_walk_when_only_dot_survives(monkeypatch):
    state, policy, _ = _policy(monkeypatch)
    route = ClassicRoute(policy.profile)
    image = _make_cn_client(policy.profile)
    sample = route.read(image)
    state.player = None
    for at in (1., 5.):
        row = dict(target=None)
        fix = policy.observe_position(route, sample, image, sample, at, row)
        chosen, _ = policy.choose("right", "patrol_right", 90., 90., at, image, sample, SPAN, row)
        assert fix.located and not fix.measured_screen
    assert chosen == "wait" and not fix.expired


def test_both_clients_use_fresh_joint_measurements_during_floor_changes():
    from tests.test_paired_patrol import pipeline, row
    from tools.classic_floors import ClassicFloors

    pipe, pair, reader = pipeline()
    pipe.position_fusion = MscwPosition(_profile(), False)
    frame = np.zeros((40, 40, 3), np.uint8)
    route = object.__new__(ClassicFloors)
    route.deadline, route.stable, route.pending = 6., 2, ("rope_jump", .9)
    observed = reader.sample
    for now, plate, sample, state in [(1., False, observed, "map"),
                                      (1.1, True, None, "screen"),
                                      (1.2, False, None, "lost"),
                                      (1.3, True, observed, "confirmed")]:
        reader.sample = sample
        data = row()
        if not plate:
            data["position"] = None
        actual = pair._transfer_sample(pipe, data, frame, now)
        fix = pipe.position_fusion.fix
        assert fix.state == state
        assert (actual is not None) == fix.can_transfer
        hold = route.hold_transfer(fix, now)
        assert (hold is None) == fix.can_transfer
        assert route.stable == 0 and route.pending is None
        assert route.deadline == 6.
