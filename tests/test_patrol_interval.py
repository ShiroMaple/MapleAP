"""Dual-interval movement, pickup and clear-floor behavior without a live client."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.decision.bounded_patrol import BoundedPatrol
from src.decision.v09 import command
from tests.test_bounded_patrol import SETTINGS, _FakeReader, _sample, _make_pipe, _row, _run_frame
from tests.test_v14 import make_pipe, visible_tick


def interval(left=18.5, right=49.5, height=7, *, registered=False):
    bounds = SimpleNamespace(left=6, right=62, y=105.5, tolerance=2,
                             patrol_left=left, patrol_right=right, height_tolerance=height)
    start = _sample(34, 105.5)
    reader = _FakeReader([start])
    reader.is_route_map = registered
    reader.trace = {"reason": "ok"}
    return BoundedPatrol(reader, start, bounds,
                         dict(SETTINGS, max_height_tolerance_px=20, idle_width_px=400, pickup_lock_sec=.35))


@pytest.mark.parametrize("right,reason", [(42, "await_spawn"), (43.5, "explore"), (49.5, "explore")])
@pytest.mark.parametrize("screen_left", [0, 96])
def test_marked_width_overrides_visibility(right, reason, screen_left):
    pipe = make_pipe("same")
    pipe.patrol_bounds = interval(right=right)
    pipe.visible_targets = Mock(return_value=[])
    pipe.search.drops.detect = Mock(return_value=[])
    for at in (0, .05, .4):
        assert visible_tick(pipe, at, left=screen_left)["reason"] == reason


def test_inner_turn_and_outer_timeout():
    pipe, pb = _make_pipe(), interval()
    for at, x, expected in [(1, 48.5, "left"), (2, 54, "left"), (7, 54, "left"),
                             (8, 12, "right"), (9, 2, "right")]:
        pb.reader.set_next(_sample(x, 105.5))
        row = _row("right", "explore", "right")
        _run_frame(pb, pipe, row, None, at)
        assert row["action"] == expected
        assert pb.allow_lease(None, expected)
        assert not pb.allow_lease(None, "left" if expected == "right" else "right")
        assert not pipe.stop_reason
    _run_frame(pb, pipe, _row(), None, 13.01)
    assert pipe.stop_reason == "patrol_bounds_timeout"


def test_custom_height_shared_between_lease_and_decision():
    pb, pipe = interval(), _make_pipe()
    for at, y, ok in [(1, 98.5, True), (2, 112.5, True), (3, 113, False)]:
        pb.reader.set_next(_sample(34, y))
        assert pb.allow_lease(None, "left") is ok
        row = _row("left", "explore", "left")
        _run_frame(pb, pipe, row, None, at)
        assert (row["action"] == "left") is ok


def test_pickup_flicker_stays_on_one_side_and_yields_to_combat():
    pipe = make_pipe("same")
    pipe.patrol_bounds = interval(23, 45)
    pipe.visible_targets = Mock(return_value=[])
    pipe.search.drops.detect = Mock(side_effect=[[400], [400], [620], [620], [], []])
    assert visible_tick(pipe, 0)["reason"] == "await_spawn"
    for at in (.05, .1, .15, .20):
        row = visible_tick(pipe, at)
        assert (row["action"], row["drop_x"]) == ("left", 400)
    assert visible_tick(pipe, .41)["reason"] == "await_spawn"
    assert visible_tick(pipe, .45, choice=command("attack", "direct", "left"))["action"] == "attack"
    assert pipe.search.pickup.goal is None


def test_drops_outside_patrol_not_chased():
    pipe = make_pipe("same")
    pipe.patrol_bounds = interval()
    pipe.visible_targets = Mock(return_value=[])
    pipe.search.drops.detect = Mock(return_value=[197,884])
    for at in (0,.05,.1,.15):
        assert visible_tick(pipe, at)["reason"] == "explore"


def test_local_edge_brakes_without_completing_marked_leg():
    pipe = make_pipe("same")
    pb = pipe.patrol_bounds = interval()
    pipe.search.sweep_target = pb.endpoint
    pipe.visible_targets = Mock(return_value=[])
    pipe.search.drops.detect = Mock(return_value=[])
    for i in range(pipe.search.options["edge_frames"]):
        row = visible_tick(pipe, i*.05, right=500+int(pipe.search.buffer)-1)
        assert row["reason"] == "edge_guard" and "edge_reached" not in row
    assert row["local_edge"] == "right" and not pipe.search.visited
    assert visible_tick(pipe, .5)["action"] == "right"
    assert visible_tick(pipe, .6, choice=command("attack", "direct", "left"))["action"] == "attack"
    pipe.search.direction = "left"
    assert visible_tick(pipe, .7)["action"] == "right"
    for at, y in [(1, 90), (2, 105.5)]:
        pb.reader.set_next(_sample(48.5, y))
        row = _row("right", "explore", "right")
        _run_frame(pb, pipe, row, None, at)
        assert row.get("patrol_reached") == (None if at == 1 else "right")
    assert visible_tick(pipe, 2.1)["action"] == "left"


@pytest.mark.parametrize("blocked", ["left", "right"])
def test_registered_sweep_can_reverse_after_repeated_local_edge_without_claiming_endpoint(blocked):
    pipe = make_pipe("same")
    pb = pipe.patrol_bounds = interval(registered=True)
    pipe.search.sweep_target = pb.endpoint = blocked
    pipe.visible_targets = Mock(return_value=[])
    pipe.search.drops.detect = Mock(return_value=[])
    opposite = "right" if blocked == "left" else "left"
    near = int(pipe.search.buffer) - 1
    edges = {blocked: 500 + (near if blocked == "right" else -near)}
    for i in range(pipe.search.options["edge_frames"]):
        at = 1. + .05 * i
        row = visible_tick(pipe, at, **edges)
        row.update(camera={"view": "stable"}, phase="combat", mobs=0)
        _run_frame(pb, pipe, row, None, at)
        assert (row["action"], row["reason"]) == ("pause", "edge_guard")
        assert "patrol_reached" not in row and not pipe.search.visited
        if not row.get("local_edge"):
            assert pb.endpoint == blocked
    assert row["patrol_redirect"]["next_side"] == opposite
    assert pipe.search.sweep_target == pb.endpoint == opposite
    clear = visible_tick(pipe, 1.5, **edges)
    clear.update(camera={"view": "stable"}, phase="combat")
    _run_frame(pb, pipe, clear, None, 1.5)
    assert clear["action"] == opposite and clear["reason"] == "explore"


@pytest.mark.parametrize("missing", ["space", "support", "target", "off_layer", "supply"])
def test_registered_sweep_will_not_turn_blindly(missing):
    pb, pipe = interval(registered=True), _make_pipe()
    pipe.floor_strategy = "same"
    pipe.search.buffer = 195
    pipe.search.sweep_target = pb.endpoint = "left"
    if missing == "off_layer":
        pb.reader.set_next(_sample(34, 119))
    row = _row("pause", "edge_guard", local_edge="left", x=655,
               left=None if missing == "support" else 479, right=810 if missing == "space" else 925,
               mobs=int(missing == "target"), supply="potion_hp" if missing == "supply" else None)
    _run_frame(pb, pipe, row, None, 1.)
    assert pb.endpoint == "left" and "patrol_redirect" not in row
    assert row["action"] == "pause"


def test_steep_walk_and_lease_require_fresh_connected_surface(monkeypatch):
    import numpy as np
    from tests.test_ramp_lease import _make_pair, _move_row

    clock = Mock(return_value=1.04)
    pipe, ex, _, _, _ = _make_pair(clock_fn=clock)
    sup = pipe.scene.support
    sup.steep_cfg = pipe.cfg["steep_grade"]
    sup.sweep_buffer = pipe.search.buffer
    frame = np.zeros((796, 1366, 3), np.uint8)
    for x in range(80, 970):
        frame[500-round(max(0, min(x-480, 90))*2/3):, x] = 180
    pos = (450, 500+sup.cfg.plate_offset)
    for _ in range(sup.cfg.settle_frames):
        sup.update(frame, dict(screen=pos, state="moving"), (0, 0))
    assert sup.steep and sup.steep[1] > 900
    assert sup.span(frame, 450, 500)[1] < 500
    pipe.scene.plate = Mock(head_only=False)
    pipe.pose.read = Mock(return_value="right")
    monkeypatch.setattr("src.decision.walk_smoothing.match_plate_readonly", lambda *args: (pos, .99))
    row = _move_row(1, 1., 450, 500, side="right", facing="right")
    ex.publish(row, Mock())
    assert ex.apply(row, 1., 90.) == "right"
    clock.return_value = 1.09
    assert pipe.move_lease.verify_and_renew(pipe, frame, 1.05, clock=clock) == "renewed"
    assert pipe.move_lease.consume_trace()["source"] == "nameplate_and_ramp"
    frame[:, 485:525] = 0
    assert sup.ramp_span(frame, 450, 500) is None
    clock.return_value = 1.12
    assert pipe.move_lease.verify_and_renew(pipe, frame, 1.08, clock=clock) != "renewed"
    assert ex.held is None
