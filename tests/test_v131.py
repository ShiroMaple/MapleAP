import json
from unittest.mock import Mock, call

import numpy as np
import pytest
import yaml

from src.decision.rope_trip import Rope
from src.decision.v09 import ROOT, command
from src.decision.v13 import Route
from src.decision.v131 import (
    LowerFloor,
    discover_lower_floors,
    select_drop_plan,
    validate_drop_settings,
)
from src.scene.support import Support
from tools.trial_v13 import ExploreTrip, MultiExecutor, MultiPlatform
from tools.trial_v131 import DropExecutor, DropExploreTrip, DropPlatform, variant


def _profile():
    return yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())


def _support_frame(height=796, width=1366, y=740, segments=((40, 1320),)):
    """Synthetic high-contrast horizontal floor segments for real Support.span tests."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for l, r in segments:
        frame[y : y + 4, l:r] = 200
    return frame


@pytest.fixture
def rig():
    profile = _profile()
    p = variant()[0](profile, (200, 410), None)
    p.targets = Mock(return_value=[])
    p.probe.detect = Mock(return_value=[])
    route = DropExploreTrip(p.cfg, p.v10_cfg, 0, 120)
    p.route = route
    route.vision.find = Mock(return_value=[])
    route.vision.tail_visible = Mock(return_value=False)

    def tick(at, level=400, face="right", x=300, left=0, right=900, reason="empty"):
        ref = dict(left=left, right=right, x=x, feet=level) if level is not None else None
        row = dict(position=(x, (level or 250) + 10), facing=face, platform=ref,
                   **command("wait", reason))
        route.step(p, row, np.zeros((p.size[1], p.size[0], 3), dtype=np.uint8), at)
        if route.phase == "combat":
            p.search.step(row, at, p.scene.offset, lambda r: [])
        assert not p.search.fault
        json.dumps(row, allow_nan=False)
        return row

    for i in range(5):
        tick(i * 0.05)
    assert route.home == 400
    return p, route, tick


def test_variant_inheritance_and_profile_validation():
    profile = _profile()
    p_factory, e_factory, images = variant()
    p = p_factory(profile, (200, 410), None)
    assert isinstance(p, DropPlatform) and isinstance(p, MultiPlatform)
    assert p.version == "0.13.1"
    assert issubclass(DropExploreTrip, ExploreTrip)
    assert issubclass(DropExecutor, MultiExecutor)
    assert images is not None

    bad = dict(p.cfg["drop_down"], max_drop_px=p.cfg["drop_down"]["min_drop_px"])
    with pytest.raises(ValueError):
        validate_drop_settings(bad, "mscw_classic")
    with pytest.raises(ValueError):
        validate_drop_settings(dict(p.cfg["drop_down"], profile="other"), "mscw_classic")
    with pytest.raises(ValueError):
        validate_drop_settings(dict(p.cfg["drop_down"], allow_hud_bridge=1), "mscw_classic")
    with pytest.raises(ValueError):
        validate_drop_settings(dict(p.cfg["drop_down"], drop_timeout_sec=0.2), "mscw_classic")


def test_discover_lower_floor_independent_of_rope_and_hud_flanks(rig):
    p, _, _ = rig
    profile = _profile()
    support_cfg = profile["vision"]["detection"]["motion"]["support"]
    hud = [(283, 729, 1081, 796)]
    p.scene.support = Support(support_cfg, hud)
    p.scene.offset = (20, 30)
    frame = _support_frame(y=740, segments=((40, 1320),))
    ref = dict(left=150, right=1200, x=600, feet=560)
    low = ref["feet"] + p.cfg["drop_down"]["min_drop_px"]
    top = max(0, low - p.cfg["search"]["scan_height"])
    # Monster on left visible flank (x=140..180, feet=740); no rope anywhere.
    p.probe.detect.return_value = [dict(box=[140, 688 - top, 180, 740 - top])]

    floors = discover_lower_floors(p, frame, ref, p.cfg["drop_down"])
    assert len(floors) == 1
    floor = floors[0]
    assert floor.feet == 740 - 30
    assert floor.count == 1
    # Both visible flanks outside the HUD rect are discovered (camera-compensated).
    assert len(floor.spans) == 2
    assert floor.spans[0][0] < 283 - 20 and floor.spans[0][1] <= 283 - 20
    assert floor.spans[1][0] >= 1081 - 20 and floor.spans[1][1] > 1081 - 20
    assert len(floor.occluded) == 1

    # When only the left flank has real floor (empty pit on right side), do NOT bridge HUD.
    one_side_frame = _support_frame(y=740, segments=((40, 283),))
    one_side = discover_lower_floors(p, one_side_frame, ref, p.cfg["drop_down"])
    assert len(one_side) == 1
    assert len(one_side[0].spans) == 1
    assert one_side[0].occluded == ()

    # Monster strictly inside HUD is ignored.
    p.probe.detect.return_value = [dict(box=[580, 688 - top, 620, 740 - top])]
    assert discover_lower_floors(p, frame, ref, p.cfg["drop_down"]) == []

    # Monster straddling left HUD edge is verified against the visible left flank.
    p.probe.detect.return_value = [dict(box=[265, 688 - top, 315, 740 - top])]
    edge_floors = discover_lower_floors(p, frame, ref, p.cfg["drop_down"])
    assert len(edge_floors) == 1 and len(edge_floors[0].spans) == 2


def test_discover_does_not_merge_disconnected_islands_without_hud(rig):
    p, _, _ = rig
    profile = _profile()
    support_cfg = profile["vision"]["detection"]["motion"]["support"]
    p.scene.support = Support(support_cfg, [])
    frame = _support_frame(y=600, segments=((50, 300), (650, 950)))
    ref = dict(left=100, right=900, x=750, feet=400)
    low = ref["feet"] + p.cfg["drop_down"]["min_drop_px"]
    top = max(0, low - p.cfg["search"]["scan_height"])
    p.probe.detect.return_value = [dict(box=[120, 548 - top, 160, 600 - top])]
    floors = discover_lower_floors(p, frame, ref, p.cfg["drop_down"])
    assert len(floors) == 1
    assert len(floors[0].spans) == 1
    assert floors[0].spans[0][1] <= 310
    assert floors[0].occluded == ()


def test_select_drop_plan_priorities_and_hud_bridge(rig):
    p, _, _ = rig
    opts = p.cfg["drop_down"]
    floor = LowerFloor(
        feet=740,
        count=2,
        spans=((40, 280), (1085, 1320)),
        monster_spans=((40, 280),),
        occluded=((40, 1320),),
    )
    # Visible flank overlaps ref -> prefer visible align over blind HUD-bridged in-place drop.
    ref_wide = dict(left=150, right=1200, x=600, feet=560)
    plan = select_drop_plan([floor], ref_wide, (0, 0), 560, p.policy.cfg.margin, [], 9, opts)
    assert plan is not None and not plan.occluded and not plan.in_place
    assert plan.span == (40, 280)
    assert plan.overlap[0] >= 150 + 64 and plan.overlap[1] <= 280 - 24

    # Player directly above visible flank -> drop in place (no walking).
    ref_in_place = dict(left=150, right=1200, x=230, feet=560)
    plan2 = select_drop_plan([floor], ref_in_place, (0, 0), 560, p.policy.cfg.margin, [], 9, opts)
    assert plan2 is not None and plan2.in_place and not plan2.occluded and plan2.target_x == 230

    # Ref sits solely over HUD: allowed only when allow_hud_bridge is True.
    ref_over_hud = dict(left=350, right=1000, x=650, feet=560)
    bridged = select_drop_plan([floor], ref_over_hud, (0, 0), 560, p.policy.cfg.margin, [], 9, opts)
    assert bridged is not None and bridged.occluded and bridged.in_place
    no_bridge = select_drop_plan(
        [floor], ref_over_hud, (0, 0), 560, p.policy.cfg.margin, [], 9,
        dict(opts, allow_hud_bridge=False),
    )
    assert no_bridge is None

    # Blocked (origin, dest) is skipped.
    assert select_drop_plan([floor], ref_in_place, (0, 0), 560, p.policy.cfg.margin, [(560, 740)], 9, opts) is None
    assert select_drop_plan([floor], ref_in_place, (0, 0), 560, p.policy.cfg.margin, [(560, None)], 9, opts) is None


def test_in_place_drop_once_camera_scroll_and_adopt(rig, monkeypatch):
    p, trip, tick = rig
    floor = LowerFloor(feet=580, count=2, spans=((100, 500),), monster_spans=((100, 500),))
    monkeypatch.setattr("tools.trial_v131.discover_lower_floors", lambda *a: [floor])
    p.search.visited.add("left")

    row = tick(5.0, level=400, x=300, left=0, right=900)
    assert row["phase"] == "drop" and row["travel"] is True and not row["eligible"]
    assert row["action"] == "down" and row["reason"] == "drop_jump"
    assert row["travel_mode"] == "drop_in_place" and row["drop_attempts"] == 1

    # While still waiting / mid-air, never emit a second down+jump.
    row_wait = tick(5.1, level=None, x=300)
    assert row_wait["action"] == "pause" and row_wait["reason"] == "await_drop"

    # Land on target lower floor after camera scrolls +35 vertically.
    p.scene.offset = (0, 35)
    for i in range(3):
        row = tick(5.3 + i * 0.05, level=580 + 35, x=300, left=100, right=500)
    assert row["reason"] == "drop_landed" and row["phase"] == "combat" and not row["travel"]
    assert trip.home == 580 and trip.drop_successes == 1 and not p.search.visited
    tick(6.0, level=580 + 35, x=300, left=100, right=500)
    assert p.search.level == 580


def test_align_settle_single_drop_and_cliff_guard(rig, monkeypatch):
    p, trip, tick = rig
    floor = LowerFloor(feet=580, count=1, spans=((420, 750),), monster_spans=((420, 750),))
    monkeypatch.setattr("tools.trial_v131.discover_lower_floors", lambda *a: [floor])

    # Player at x=250 must align right toward safe overlap [444, 726].
    row = tick(5.0, level=400, x=250, left=0, right=900)
    assert row["phase"] == "drop" and row["action"] == "right" and row["reason"] == "drop_align"
    assert row["travel"] is True and not row["eligible"]

    # Enters safe overlap -> settles first, then emits ONE down+jump.
    row = tick(5.2, level=400, x=450, left=0, right=900)
    assert row["action"] == "pause" and row["reason"] == "drop_settle"
    row = tick(5.4, level=400, x=450, left=0, right=900)
    assert row["action"] == "down" and row["reason"] == "drop_jump"
    assert row["travel_mode"] == "drop_align"
    assert tick(5.5, level=400, x=450)["reason"] == "await_drop"

    # Now test cliff guard abort when safe overlap shrinks during align.
    trip._adopt(p, row, 5.6, "reset")
    floor2 = LowerFloor(feet=620, count=1, spans=((560, 760),), monster_spans=((560, 760),))
    monkeypatch.setattr("tools.trial_v131.discover_lower_floors", lambda *a: [floor2])
    assert tick(10.0, level=400, x=300, left=0, right=900)["reason"] == "empty"
    row = tick(13.1, level=400, x=300, left=0, right=900)
    assert row["reason"] == "drop_align" and row["action"] == "right"
    # Current platform right edge shrinks so safe overlap disappears -> must abort, not walk off.
    row = tick(13.2, level=400, x=540, left=0, right=600)
    assert row["reason"] == "drop_overlap_lost" and row["action"] == "pause"
    assert row["phase"] == "combat" and not row["travel"] and row["drop_fallback"] == "rope"


def test_failed_drop_disables_and_falls_back_to_rope_without_repeat(rig, monkeypatch):
    p, trip, tick = rig
    floor = LowerFloor(feet=580, count=2, spans=((100, 500),), monster_spans=((100, 500),))
    monkeypatch.setattr("tools.trial_v131.discover_lower_floors", lambda *a: [floor])
    rope = Rope(300, 400, 560)
    trip.vision.find.return_value = [rope]
    monkeypatch.setattr("tools.trial_v13.connections", lambda *a: [(Route("down", 300, 580, 2), rope)])

    assert tick(5.0, level=400, x=300)["reason"] == "drop_jump"
    # Stay on origin platform past fail_detect_sec (0.55) with stable_frames (3).
    assert tick(5.2, level=400, x=300)["reason"] == "await_drop"
    assert tick(5.4, level=400, x=300)["reason"] == "await_drop"
    row = tick(5.6, level=400, x=300)
    assert row["reason"] == "drop_no_pass" and row["drop_fallback"] == "rope"
    assert trip.phase == "combat" and trip.drop_aborts == 1 and trip.drop_attempts == 1
    assert (400, 580) in trip.blocked_drops

    # Next empty tick immediately falls back to original rope logic.
    row = tick(5.7, level=400, x=300)
    assert row["reason"] == "switch_start" and row["travel_mode"] == "rope_fallback"
    assert trip.phase == "switch" and trip.drop_attempts == 1

    # Also verify no repeated down+jump when no rope exists.
    trip.vision.find.return_value = []
    monkeypatch.setattr("tools.trial_v13.connections", lambda *a: [])
    trip._abort_switch_to_combat(p, row, 6.0, "switch_rope_lost_fallback")
    for t in (6.5, 9.5, 12.0, 15.0):
        r = tick(t, level=400, x=300)
        assert r["reason"] != "drop_jump"
    assert trip.drop_attempts == 1


def test_drop_unexpected_landing_and_timeout_guards(rig, monkeypatch):
    p, trip, tick = rig
    floor = LowerFloor(feet=580, count=1, spans=((100, 500),), monster_spans=((100, 500),))
    monkeypatch.setattr("tools.trial_v131.discover_lower_floors", lambda *a: [floor])

    assert tick(5.0, level=400, x=300)["reason"] == "drop_jump"
    for i in range(3):
        row = tick(5.2 + i * 0.05, level=680, x=300, left=100, right=500)
    assert row["reason"] == "drop_unexpected_landing" and trip.home == 680
    assert trip.drop_aborts == 1 and (400, 580) in trip.blocked_drops

    # Timeout while airborne triggers safety stop.
    floor2 = LowerFloor(feet=860, count=1, spans=((100, 500),), monster_spans=((100, 500),))
    monkeypatch.setattr("tools.trial_v131.discover_lower_floors", lambda *a: [floor2])
    assert tick(12.0, level=680, x=300, left=100, right=500)["reason"] == "empty"
    assert tick(15.1, level=680, x=300, left=100, right=500)["reason"] == "drop_jump"
    tick(18.0, level=None, x=300)
    assert p.stop_reason == "drop_timeout"


def test_occupied_or_camera_recovery_preempts_drop(rig, monkeypatch):
    p, trip, tick = rig
    scan = Mock(return_value=[])
    monkeypatch.setattr("tools.trial_v131.discover_lower_floors", scan)
    p.targets.return_value = [420]
    tick(5.0)
    p.targets.return_value = []
    p.scene.pending_since = 6.0
    assert tick(9.0)["reason"] == "camera_recovery"
    scan.assert_not_called()
    assert trip.drop_attempts == 0


def test_executor_drop_jump_sequence_and_safety(rig):
    p, _, _ = rig
    profile = _profile()
    keys = Mock()
    bindings = profile["keybindings"]
    e = variant()[1](
        keys,
        bindings,
        dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003),
        p.policy.cfg,
        lambda: None,
        20,
        45,
        clock=lambda: 1.0,
        cfg=p.cfg,
        supply_keys=p.v10_cfg["keybindings"],
        supply_guard=p.supply_guard,
        supply_pulse=0.001,
    )
    # Stale command discarded without key press.
    drop_row = dict(travel=True, action="down", side=None, reason="drop_jump", time=1.0, eligible=False)
    e.publish(drop_row, Mock())
    assert e.apply(drop_row, 0.0, 90) == "discarded"
    keys.key_down.assert_not_called()

    # Valid drop_jump emits down+jump and releases jump then down.
    assert e.apply(drop_row, 1.0, 90) == "down"
    assert keys.key_down.call_args_list == [call(bindings["down"]), call(bindings["jump"])]
    assert keys.key_up.call_args_list == [call(bindings["jump"]), call(bindings["down"])]
    assert e.held is None

    # Normal rope mount_down still emits only down (no jump).
    keys.reset_mock()
    rope_row = dict(travel=True, action="down", side=None, reason="mount_down", time=1.0, eligible=False)
    e.publish(rope_row, Mock())
    assert e.apply(rope_row, 1.0, 90) == "down"
    assert keys.key_down.call_args_list == [call(bindings["down"])]
    assert keys.key_up.call_args_list == [call(bindings["down"])]

    # Inherited return_hop still emits side+jump.
    keys.reset_mock()
    hop_row = dict(travel=True, action="right", side="right", reason="return_hop", time=1.0, eligible=False)
    e.publish(hop_row, Mock())
    assert e.apply(hop_row, 1.0, 90) == "right"
    assert keys.key_down.call_args_list == [call(bindings["right"]), call(bindings["jump"])]
    assert keys.key_up.call_args_list == [call(bindings["jump"]), call(bindings["right"])]


def test_coast_only_while_closing_near_knot(rig, monkeypatch):
    p, trip, tick = rig
    rope = Rope(300, 150, 330)
    trip.vision.find.return_value = [rope]
    monkeypatch.setattr("tools.trial_v13.connections", lambda *a: [(Route("up", 300, 150, 1), rope)])
    assert tick(5, x=330)["reason"] == "switch_start"
    assert tick(5.1, x=326)["action"] == "left"
    row = tick(5.2, x=317)
    assert row["action"] == "pause" and row["reason"] == "coast_to_rope"
    assert tick(5.3, x=317)["action"] == "left"
    assert tick(5.4, x=307)["action"] == "grab"
