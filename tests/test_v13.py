from unittest.mock import Mock, call

import pytest
import yaml

from src.decision.rope_trip import Rope
from src.decision.v09 import ROOT, command
from src.decision.v13 import Route, choose
from tools.trial_v13 import ExploreTrip, variant


@pytest.fixture
def rig():
    profile = yaml.safe_load((ROOT/"config/profiles/mscw.yaml").read_text())
    p = variant()[0](profile, (200, 410), None)
    p.targets = Mock(return_value=[])
    route = ExploreTrip(p.cfg, p.v10_cfg, 0, 120)
    p.route = route
    route.vision.find = Mock(return_value=[Rope(200, 150, 330)])
    route.vision.tail_visible = Mock(return_value=False)

    def tick(at, level=400, face="right", x=200, left=0, right=600, reason="empty"):
        ref = dict(left=left, right=right, x=x, feet=level) if level else None
        row = dict(position=(x, (level or 250)+10), facing=face, platform=ref,
                   **command("wait", reason))
        route.step(p, row, Mock(shape=p.size[::-1]), at)
        if route.phase == "combat":
            p.search.step(row, at, p.scene.offset, lambda r: [])
        assert not p.search.fault
        return row

    for i in range(5):
        tick(i*.05)
    assert route.home == 400
    return p, route, tick


def test_prefer_connected_nearby_and_skip_blocked():
    routes = [Route("down", 180, 550, 0), Route("up", 250, 150, 1), Route("down", 500, 650, 3)]
    assert choose(routes, 200, [], 9) == routes[1]
    assert choose(routes, 200, [(245, 149)], 9) == routes[2]
    assert choose([], 200, [], 9) is None


@pytest.mark.parametrize("direction", ["up", "down"])
def test_switch_and_rebase_after_camera_scroll(rig, monkeypatch, direction):
    p, trip, tick = rig
    dest, rope = (150, Rope(200, 150, 330)) if direction == "up" else (650, Rope(200, 400, 580))
    trip.vision.find.return_value = [rope]
    monkeypatch.setattr("tools.trial_v13.connections", lambda *a: [(Route(direction, 200, dest, 1), rope)])
    p.search.visited.add("left")
    assert tick(5)["reason"] == "switch_start"
    assert tick(5.1)["action"] == ("grab" if direction == "up" else "down")
    assert tick(5.2, None, "back")["action"] == direction
    p.scene.offset = (0, 35)
    for i in range(3):
        row = tick(6+i*.05, dest+35)
    assert row["reason"] == "switch_landed" and trip.switch_successes == 1
    assert trip.home == dest and not p.search.visited
    assert not row["eligible"] and not row["travel"]
    tick(7, dest+35)
    assert p.search.level == dest


def test_occupied_or_uncertain_floor_preempts_switch(rig, monkeypatch):
    p, trip, tick = rig
    scan = Mock(return_value=[])
    monkeypatch.setattr("tools.trial_v13.connections", scan)
    p.targets.return_value = [500]
    tick(5)
    p.targets.return_value = []
    tick(6)
    tick(8, reason="cooldown")
    tick(9)
    p.scene.pending_since = 10
    assert tick(12)["reason"] == "camera_recovery"
    scan.assert_not_called()


def test_fall_to_occupied_platform_adopts_it(rig):
    p, trip, tick = rig
    p.targets.return_value = [280]
    tick(1, 650)
    tick(1.1, 400)
    for i in range(3):
        row = tick(2+i*.05, 650)
    assert row["reason"] == "occupied_landing" and trip.home == 650
    tick(3, 650)
    assert p.search.level == 650 and p.stop_reason is None


def test_recover_by_rope_or_rebase_when_disconnected(rig):
    p, trip, tick = rig
    trip.vision.find.return_value = [Rope(200, 400, 580)]
    for i in range(3):
        row = tick(1+i*.05, 650)
    assert row["reason"] == "return_start"
    assert tick(1.2, 650)["action"] == "grab"
    assert tick(1.4, None, "back")["action"] == "up"
    for i in range(3):
        row = tick(2+i*.05)
    assert row["reason"] == "return_landed" and trip.home == 400
    trip.vision.find.return_value = []
    for i in range(3):
        row = tick(3+i*.05, 650)
    assert row["reason"] == "rebase_landing" and trip.home == 650


@pytest.mark.parametrize("landed", [True, False])
def test_short_hop_only_once_and_requires_landing(rig, landed):
    p, trip, tick = rig
    tick(.5, 400, x=530, left=450, right=900)
    p.scene.support.span = Mock(return_value=(450, 900))
    for i in range(3):
        row = tick(1+i*.05, 460, x=400, left=260, right=420)
    assert row["action"] == "right" and row["reason"] == "return_hop"
    assert tick(1.2, None)["action"] == "pause"
    if landed:
        for i in range(3):
            row = tick(2+i*.05, 400, x=530, left=450, right=900)
        assert trip.home == 400 and row["reason"] == "return_landed"
    else:
        assert tick(3, 460)["reason"] == "hop_timeout"
        assert trip.home == 460 and not trip.switch_successes


def test_executor_hop_guard_and_key_release(rig):
    p, _, _ = rig
    profile = yaml.safe_load((ROOT/"config/profiles/mscw.yaml").read_text())
    keys = Mock()
    bindings = profile["keybindings"]
    e = variant()[1](keys, bindings, dict(down_time_min=.001, down_time_mean=.002, down_time_max=.003),
                     p.policy.cfg, lambda: None, 20, 45, clock=lambda: 1., cfg=p.cfg,
                     supply_keys=p.v10_cfg["keybindings"], supply_guard=p.supply_guard, supply_pulse=.001)
    row = dict(travel=True, action="right", side="right", reason="return_hop", time=1., eligible=False)
    e.publish(row, Mock())
    assert e.apply(row, 0., 90) == "discarded"
    keys.key_down.assert_not_called()
    assert e.apply(row, 1., 90) == "right"
    assert keys.key_down.call_args_list == [call(bindings["right"]), call(bindings["jump"])]
    assert keys.key_up.call_args_list == keys.key_down.call_args_list[::-1]
    assert e.held is None


def test_lost_rope_cannot_trigger_immediate_retry(rig, monkeypatch):
    p, trip, tick = rig
    rope = Rope(200, 150, 330)
    monkeypatch.setattr("tools.trial_v13.connections", lambda *a: [(Route("up", 200, 150, 1), rope)])
    tick(5)
    trip.vision.find.return_value = []
    assert tick(7)["reason"] == "switch_rope_lost_fallback"
    tick(8)
    tick(12)
    assert trip.phase == "combat" and trip.switch_attempts == 1
    assert trip.switch_aborts == 1 and trip.switch_successes == 0


def test_rope_must_connect_player_and_observed_monster(rig):
    import numpy as np
    from src.decision.v13 import connections
    p, trip, _ = rig
    image = np.zeros((700, 600, 3), np.uint8)
    ref = dict(left=0, right=600, x=200, feet=400)
    p.scene.offset = (20, 30)
    p.scene.support.span = Mock(return_value=(0, 300))
    p.probe.detect = Mock(return_value=[dict(box=[400, 50, 430, 102])])
    assert not list(connections(p, image, ref, trip.vision))
    p.probe.detect.return_value = [dict(box=[110, 50, 140, 102])]
    assert list(connections(p, image, ref, trip.vision)) == [
        (Route("up", 180, 120, 1), Rope(200, 150, 330))]
    trip.vision.find.return_value = [Rope(550, 150, 330)]
    assert not list(connections(p, image, ref, trip.vision))
