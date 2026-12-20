from unittest.mock import Mock
from dataclasses import replace

import numpy as np
import pytest
import yaml

from src.decision.rope_trip import Rope
from src.decision.resources import Inventory
from src.decision.scene_policy import Policy
from src.decision.v09 import ROOT, command, settings
from src.decision.v10 import (
    ActiveSpeciesProbe,
    SmartFrameSaver,
    SupplyGuard,
    V10Executor,
    V10Pipeline,
    V10Pose,
    V10RopeVision,
    V10Trip,
    v10_settings,
)


@pytest.fixture
def profile():
    return yaml.safe_load((ROOT / "config/profiles/mscw_classic.yaml").read_text())


@pytest.fixture
def cfg(profile):
    return settings(profile)


@pytest.fixture
def v10_cfg(profile):
    return v10_settings(profile)


@pytest.fixture
def policy():
    return Policy(0.45, 3, 0.24, 0.25, 135, 64, 42)


def _make_executor(cfg, v10_cfg, policy, profile, clock=lambda: 1.0):
    guard = SupplyGuard(v10_cfg["supply"])
    actor = V10Executor(
        Mock(),
        profile["keybindings"],
        dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003),
        policy,
        lambda: None,
        10.0,
        v10_cfg["supply"]["hp_stop_pct"],
        clock=clock,
        cfg=cfg,
        supply_keys=v10_cfg["keybindings"],
        supply_guard=guard,
        supply_pulse=0.001,
    )
    actor.travel = profile["keybindings"]
    return actor, guard


def test_v10_settings_validation(profile, v10_cfg):
    assert v10_cfg["profile"] == "mscw_classic"
    assert v10_cfg["keybindings"]["potion_hp"] == "shift"
    assert v10_cfg["keybindings"]["potion_mp"] == "end"
    assert v10_cfg["runtime"]["max_gap_sec"] == 0.55
    assert v10_cfg["pose"]["back_similarity"] == 0.70
    assert v10_cfg["pose"]["back_separation"] == 0.25
    assert v10_cfg["floor_switch"]["depart_fallback_sec"] == 3.0
    with pytest.raises(ValueError):
        v10_settings({"profile_name": "absent"})


def test_active_species_probe_filters_refreshes_and_restores():
    poses = [("slime", "s1"), ("slime", "s2"), ("stump", "t1"), ("snail", "n1")]
    recorded = []
    now = [0.0]

    class FakeProbe:
        settings = {"min_fraction": 0.5}
        iou = 0.45
        identity = {}

        def __init__(self):
            self.poses = list(poses)

        def detect(self, image):
            recorded.append(("full", [p[0] for p in self.poses]))
            return [{"species": "stump", "box": [0, 0, 10, 10]}]

        def detect_with_support(self, image, minimum):
            seen = [p[0] for p in self.poses]
            recorded.append(("dws", seen))
            if seen == ["slime", "slime"] and raise_flag[0]:
                raise RuntimeError("boom")
            return [{"species": "slime", "box": [0, 0, 10, 10]}], []

    raise_flag = [False]
    inner = FakeProbe()
    wrapped = ActiveSpeciesProbe(inner, {"full_scan_every": 3, "species_ttl_sec": 5.0}, clock=lambda: now[0])

    # Call 1: no active species -> full scan, learns slime.
    wrapped.detect_with_support(None, 0.3)
    assert len(recorded[-1][1]) == 4 and wrapped.full_scans == 1 and wrapped.fast_scans == 0

    # Call 2: fast scan only checks slime (2 poses).
    now[0] = 1.0
    wrapped.detect_with_support(None, 0.3)
    assert recorded[-1][1] == ["slime", "slime"] and wrapped.fast_scans == 1
    assert inner.poses == poses

    # Call 3: periodic full scan (call % 3 == 0).
    now[0] = 2.0
    wrapped.detect_with_support(None, 0.3)
    assert wrapped.full_scans == 2 and len(recorded[-1][1]) == 4

    # detect() always runs full scan and updates seen_at.
    now[0] = 3.0
    wrapped.detect(None)
    assert recorded[-1] == ("full", ["slime", "slime", "stump", "snail"])

    # After TTL expires, falls back to full scan.
    now[0] = 10.0
    wrapped.detect_with_support(None, 0.3)
    assert wrapped.full_scans == 3 and len(recorded[-1][1]) == 4

    # Exception in fast scan still restores inner.poses.
    raise_flag[0] = True
    wrapped.seen_at = {"slime": now[0]}
    wrapped.calls = 1
    with pytest.raises(RuntimeError, match="boom"):
        wrapped.detect_with_support(None, 0.3)
    assert inner.poses == poses


def test_supply_guard_thresholds_cooldown_and_depletion(v10_cfg):
    g = SupplyGuard(v10_cfg["supply"])
    assert g.evaluate(45.0, 90.0, None, 1.0) == ("health", None)
    assert g.evaluate(None, 90.0, None, 1.0) == ("health", None)
    assert g.evaluate(70.0, 20.0, None, 1.0) == (None, "potion_hp")  # HP beats MP
    g.mark_sent("potion_hp", 1.0)
    assert g.evaluate(70.0, 20.0, None, 1.5) == (None, None)  # cooldown
    assert g.evaluate(70.0, 20.0, None, 2.5) == (None, "potion_hp")
    assert g.evaluate(90.0, 20.0, None, 2.5) == (None, "potion_mp")
    g.mark_sent("potion_mp", 2.5)
    assert g.evaluate(90.0, 20.0, None, 3.0) == (None, None)
    assert g.evaluate(70.0, 90.0, Inventory(4.0, 0, 10), 4.0) == ("hp_potion_depleted", None)
    assert g.evaluate(90.0, 20.0, Inventory(4.0, 10, 0), 4.0) == ("mp_potion_depleted", None)


def test_v10_executor_supply_preserves_pending_and_respects_grace(cfg, v10_cfg, policy, profile):
    clock_t = [1.0]
    actor, guard = _make_executor(cfg, v10_cfg, policy, profile, clock=lambda: clock_t[0])

    # Queue an attack turn first.
    attack_row = dict(action="attack", side="left", eligible=True, facing="left",
                      platform=dict(x=250, left=0, right=800, feet=300))
    assert actor.apply(attack_row, 0.91, 90.0) == "left"
    assert actor.pending == ("left", 0.91)

    # Supply fires shift without wiping pending.
    supply_row = dict(attack_row, action="wait", supply="potion_hp")
    assert actor.apply(supply_row, 0.95, 68.0) == "potion_hp"
    assert actor.pending == ("left", 0.91)
    assert guard.hp_sent == 1
    assert actor.keys.key_down.call_args_list[-1].args == ("shift",)

    # Stale supply frame is discarded without pressing key.
    calls_before = actor.keys.key_down.call_count
    assert actor.apply(dict(supply_row, supply="potion_mp"), 0.50, 90.0) == "supply_discarded"
    assert actor.keys.key_down.call_count == calls_before
    assert guard.mp_sent == 0


def test_v10_trip_floor_switch_and_safe_fallback(cfg, v10_cfg):
    trip = V10Trip(cfg, v10_cfg, 0.0, 60.0, False, True)
    rope = Rope(250, 200, 380)
    trip.vision.find = Mock(return_value=[rope])
    trip.vision.destination_excluding = Mock(return_value=200)
    pipe = Mock()
    pipe.scene.support.cfg.plate_offset = 10
    pipe.scene.offset = (0, 0)
    pipe.policy.cfg.margin = 64

    def step(t, x, y, pose, reason="empty", action="wait", has_ref=True):
        row = dict(command(action, reason), position=(x, y + 10), facing=pose)
        row["platform"] = dict(x=x, left=0, right=800, feet=y) if has_ref else None
        trip.step(pipe, row, None, t)
        return row

    # Before empty_sec: stays in combat.
    assert step(5.0, 260, 400, "right")["phase"] == "combat"
    # After empty_sec (8.5s): triggers switch to upper platform while preserving total deadline.
    row = step(14.0, 260, 400, "right")
    assert (row["phase"], row["reason"], trip.switch_dir, trip.until) == ("switch", "switch_start", "up", 60.0)
    # Approaches rope and issues grab.
    row = step(14.1, 250, 400, "right")
    assert (row["action"], row["reason"]) == ("grab", "mount_up")
    # Grabs rope and climbs up.
    row = step(14.3, 250, 320, "back", has_ref=False)
    assert (row["action"], row["reason"]) == ("up", "to_platform")
    # Lands on target platform (3 stable frames).
    step(15.0, 250, 200, "right")
    step(15.1, 250, 200, "right")
    row = step(15.2, 250, 200, "right")
    assert (row["phase"], row["reason"], trip.switch_successes, trip.until) == ("combat", "switch_landed", 1, 60.0)

    # Timeout while still standing on platform safely falls back to combat.
    trip.next_switch_at = 0.0
    trip.last_landed_at = 0.0
    step(20.0, 260, 200, "right")
    step(29.0, 260, 200, "right")
    assert trip.phase == "switch"
    row = step(trip.switch_until + 0.1, 260, 200, "right")
    assert (row["phase"], row["reason"], trip.switch_aborts) == ("combat", "switch_timeout_fallback", 1)
    pipe.stop.assert_not_called()


def test_v10_trip_blocks_switch_near_deadline(cfg, v10_cfg):
    trip = V10Trip(cfg, v10_cfg, 0.0, 20.0, False, True)
    trip.vision.find = Mock(return_value=[Rope(250, 200, 380)])
    trip.vision.destination_excluding = Mock(return_value=200)
    pipe = Mock()
    pipe.scene.support.cfg.plate_offset = 10
    pipe.scene.offset = (0, 0)
    pipe.policy.cfg.margin = 64

    row = dict(command("wait", "empty"), position=(250, 410), facing="right",
               platform=dict(x=250, left=0, right=800, feet=400))
    trip.step(pipe, row, None, 10.0)
    assert trip.phase == "combat"
    trip.vision.destination_excluding.assert_not_called()


def test_v10_warmup_does_not_mutate_state():
    pipe = V10Pipeline.__new__(V10Pipeline)
    pipe.size = (100, 80)
    pipe.center = (50, 40)
    pipe.warning = Mock()
    pipe.probe = Mock()
    pipe.pose = Mock()
    pipe.read_vitals = Mock(return_value=(90.0, 90.0))
    pipe.previous = None
    pipe.index = 0
    pipe.stop_reason = None

    pipe.warmup_frame(np.zeros((80, 100, 3), dtype=np.uint8))
    assert pipe.previous is None and pipe.index == 0 and pipe.stop_reason is None
    pipe.warning.poll.assert_called_once()
    pipe.probe.detect.assert_called_once()
    pipe.pose.read.assert_called_once()


def test_smart_frame_saver():
    saver = SmartFrameSaver(save_every=3)
    assert saver.should_save(1, {"phase": "combat"})
    assert saver.should_save(10, {"phase": "depart"})
    assert not saver.should_save(10, {"phase": "combat", "sent": "idle"})
    assert saver.should_save(12, {"phase": "combat", "sent": "idle"})
    assert saver.should_save(13, {"phase": "combat", "sent": "attack"})
    assert saver.should_save(14, {"phase": "combat", "sent": "idle"})  # within +5 post-attack window
    assert saver.should_save(18, {"phase": "combat", "sent": "idle"})
    assert not saver.should_save(19, {"phase": "combat", "sent": "idle"})
    assert saver.should_save(20, {"phase": "combat", "supply": "potion_hp"})
    assert saver.should_save(22, {"phase": "combat", "sent": "idle"})  # within +3 post-supply window


def test_v10_trip_switch_down_and_rope_lost_branches(cfg, v10_cfg):
    trip = V10Trip(cfg, v10_cfg, 0.0, 120.0, False, True)
    rope = Rope(250, 200, 380)
    trip.vision.find = Mock(return_value=[rope])
    trip.vision.destination_excluding = Mock(return_value=400)
    pipe = Mock()
    pipe.scene.support.cfg.plate_offset = 10
    pipe.scene.offset = (0, 0)
    pipe.policy.cfg.margin = 64

    def step(t, x, y, pose, reason="empty", action="wait", has_ref=True):
        row = dict(command(action, reason), position=(x, y + 10), facing=pose)
        row["platform"] = dict(x=x, left=0, right=800, feet=y) if has_ref else None
        trip.step(pipe, row, None, t)
        return row

    step(5.0, 250, 200, "right")
    row = step(14.0, 250, 200, "right")
    assert (row["phase"], trip.switch_dir) == ("switch", "down")
    row = step(14.1, 250, 200, "right")
    assert (row["action"], row["reason"]) == ("down", "mount_down")
    row = step(14.3, 250, 290, "back", has_ref=False)
    assert (row["action"], row["reason"]) == ("down", "to_platform")
    # Losing rope while hanging mid-air must still hard-stop.
    trip.vision.find.return_value = []
    step(14.3 + cfg["rope"]["lock_sec"] + 0.1, 250, 310, "back", has_ref=False)
    pipe.stop.assert_called_once_with("rope_lost")

    # Losing rope while still standing safely on platform aborts back to combat.
    pipe.stop.reset_mock()
    trip2 = V10Trip(cfg, v10_cfg, 0.0, 120.0, False, True)
    trip2.vision.find = Mock(return_value=[rope])
    trip2.vision.destination_excluding = Mock(return_value=400)
    row = dict(command("wait", "empty"), position=(250, 210), facing="right",
               platform=dict(x=250, left=0, right=800, feet=200))
    trip2.step(pipe, row, None, 5.0)
    row = dict(command("wait", "empty"), position=(250, 210), facing="right",
               platform=dict(x=250, left=0, right=800, feet=200))
    trip2.step(pipe, row, None, 14.0)
    assert trip2.phase == "switch"
    trip2.vision.find.return_value = []
    row = dict(command("wait", "empty"), position=(250, 210), facing="right",
               platform=dict(x=250, left=0, right=800, feet=200))
    trip2.step(pipe, row, None, 14.0 + cfg["rope"]["lock_sec"] + 0.1)
    assert (row["phase"], row["reason"], trip2.switch_aborts) == ("combat", "switch_rope_lost_fallback", 1)
    pipe.stop.assert_not_called()


def test_v10_trip_respects_max_switches_per_min(cfg, v10_cfg):
    trip = V10Trip(cfg, v10_cfg, 0.0, 200.0, False, True)
    trip.fs = dict(trip.fs, max_switches_per_min=1)
    trip.vision.find = Mock(return_value=[Rope(250, 200, 380)])
    trip.vision.destination_excluding = Mock(return_value=400)
    pipe = Mock()
    pipe.scene.support.cfg.plate_offset = 10
    pipe.scene.offset = (0, 0)
    pipe.policy.cfg.margin = 64

    trip.switch_times.append(10.0)
    trip.empty_since = 20.0
    row = dict(command("wait", "empty"), position=(250, 210), facing="right",
               platform=dict(x=250, left=0, right=800, feet=200))
    trip.step(pipe, row, None, 35.0)
    assert trip.phase == "combat"
    trip.vision.destination_excluding.assert_not_called()
    assert not trip._can_consider_switch(35.0)
    assert trip._can_consider_switch(71.0)


def test_v10_executor_supply_guard_failure_does_not_press_key(cfg, v10_cfg, policy, profile):
    actor, guard = _make_executor(cfg, v10_cfg, policy, profile, clock=lambda: 1.0)
    actor.guard = lambda: "focus"
    row = dict(action="wait", side=None, eligible=False, supply="potion_hp")
    assert actor.apply(row, 0.95, 68.0) == "focus"
    assert actor.stopped.is_set()
    assert guard.hp_sent == 0
    actor.keys.key_down.assert_not_called()


def test_v10_runtime_gap_widened_without_relaxing_grace(cfg, v10_cfg, policy, profile):
    from src.decision.v09 import Pipeline

    max_gap = float(v10_cfg["runtime"]["max_gap_sec"])
    assert max_gap == 0.55
    relaxed = replace(policy, gap=max_gap)
    actor, _ = _make_executor(cfg, v10_cfg, relaxed, profile, clock=lambda: 1.0)
    assert actor.cfg.gap == 0.55
    assert actor.cfg.grace == 0.24

    warning = Mock()
    warning.poll.return_value = (False, None)
    warning.waiting = False
    plate = (683, 400)
    with pytest.MonkeyPatch.context() as mp:
        from src.scene.tracker import Settings
        real_tracker = Settings(0.25, 0.6, 1.0, 200.0, 12.0, 12.0, 8.0, 0.5, 1.0)
        mp.setattr(Pipeline, "__init__", lambda self, p, pl, w: (
            setattr(self, "profile", p["profile_name"]),
            setattr(self, "tracker", real_tracker),
            setattr(self, "scene", Mock(tracker=real_tracker)),
            setattr(self, "probe", Mock(poses=[])),
            setattr(self, "cfg", cfg),
            setattr(self, "policy", Mock(cfg=policy)),
            setattr(self, "warning", w),
            setattr(self, "stop_reason", None),
        ) and None)
        pipe = V10Pipeline(profile, plate, warning, window_id=1)
        assert pipe.tracker.max_gap_sec == 0.55
        assert pipe.scene.tracker.max_gap_sec == 0.55
        assert pipe.policy.cfg.gap == 0.55
        assert pipe.policy.cfg.grace == 0.24
        assert isinstance(pipe.pose, V10Pose)


def test_v10_pose_accepts_climbing_back_without_weakening_left_right(cfg, v10_cfg, monkeypatch):
    import cv2

    pose = V10Pose(cfg, v10_cfg["pose"])
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    samples = {side: id(arr) for side, arr in pose.samples.items()}
    cases = [
        ({"back": 0.751, "left": 0.235, "right": 0.105}, "back"),
        ({"back": 0.72, "left": 0.55, "right": 0.10}, None),
        ({"back": 0.50, "left": 0.10, "right": 0.10}, None),
        ({"left": 0.75, "right": 0.10, "back": 0.10}, None),
        ({"left": 0.78, "right": 0.10, "back": 0.10}, "left"),
    ]
    for scores, expected in cases:
        def fake_match(crop, tmpl, method, _scores=scores):
            for side, tid in samples.items():
                if id(tmpl) == tid:
                    return np.array([[_scores[side]]], dtype=np.float32)
            raise AssertionError("Unknown template")

        monkeypatch.setattr(cv2, "matchTemplate", fake_match)
        assert pose.read(frame, (100, 120)) == expected


def test_v10_trip_climb_survives_brief_facing_none_while_hanging(cfg, v10_cfg):
    trip = V10Trip(cfg, v10_cfg, 0.0, 120.0, False, True)
    rope = Rope(250, 200, 380)
    trip.vision.find = Mock(return_value=[rope])
    trip.vision.destination_excluding = Mock(return_value=200)
    pipe = Mock()
    pipe.scene.support.cfg.plate_offset = 10
    pipe.scene.offset = (0, 0)
    pipe.policy.cfg.margin = 64

    def step(t, x, y, pose, reason="empty", has_ref=True):
        row = dict(command("wait", reason), position=(x, y + 10), facing=pose)
        row["platform"] = dict(x=x, left=0, right=800, feet=y) if has_ref else None
        trip.step(pipe, row, None, t)
        return row

    step(5.0, 250, 400, "right")
    step(14.0, 250, 400, "right")
    assert trip.phase == "switch"
    assert step(14.3, 250, 320, "back", has_ref=False)["action"] == "up"
    row = step(14.4, 250, 300, None, has_ref=False)
    assert (row["action"], row["reason"]) == ("up", "to_platform")
    step(15.0, 250, 200, "right")
    step(15.1, 250, 200, "right")
    row = step(15.2, 250, 200, "right")
    assert (row["phase"], row["reason"], trip.switch_successes) == ("combat", "switch_landed", 1)


def test_v10_trip_depart_falls_back_to_upper_platform_when_empty(cfg, v10_cfg):
    trip = V10Trip(cfg, v10_cfg, 0.0, 120.0, True, True)
    trip.vision.find = Mock(return_value=[Rope(250, 200, 380)])
    trip.vision.destination = Mock(return_value=None)
    pipe = Mock()
    pipe.scene.support.cfg.plate_offset = 10
    pipe.scene.support.span = Mock(return_value=(0, 800))
    pipe.scene.offset = (0, 0)
    pipe.policy.cfg.margin = 64

    def step(t):
        row = dict(command("wait", "empty"), position=(250, 310), facing="back", platform=None)
        trip.step(pipe, row, None, t)
        return row

    r1 = step(0.5)
    assert (r1["reason"], trip.destination) == ("observe_rope", None)
    r2 = step(3.0)
    assert (r2["reason"], trip.destination) == ("observe_rope", None)
    r3 = step(3.6)
    assert (trip.destination, trip.depart_direction, r3["action"], r3["reason"]) == (200, "up", "up", "to_platform")



def _tail_scene(cfg, v10_cfg):
    vision = V10RopeVision(cfg, v10_cfg["rope_fallback"])
    c, fb = vision.c, vision.fb
    pad = c["align"] + c["knot_floor"] + c["shaft_width"]
    tail = vision.tails[-1]
    x = pad + c["tail_axis"]
    top = pad
    end = top + fb["expected_height"]
    frame = np.zeros((end + pad, 2 * pad + tail.shape[1], 3), np.uint8)
    frame[top:end, x] = 255
    y = end - c["tail_end"]
    frame[y:y+len(tail), pad:pad+tail.shape[1]] = tail[:, :, None]
    support = Mock()
    support.span.side_effect = lambda image, axis, level: (0, image.shape[1]) if level == top else None
    return vision, frame, support, Rope(x, top, end)


def test_fallback_only_with_continuous_shaft_and_support(cfg, v10_cfg):
    vision, frame, support, rope = _tail_scene(cfg, v10_cfg)
    assert vision.find(frame, support) == [rope]
    broken = frame.copy()
    middle = (rope.top + rope.end) // 2
    broken[middle:middle + vision.fb["max_gap_px"] + 1] = 0
    assert vision.find(broken, support) == []
    support.span.side_effect = None
    support.span.return_value = None
    assert vision.find(frame, support) == []


def test_fallback_deduplicates_normal_rope(cfg, v10_cfg, monkeypatch):
    from src.decision.rope_trip import RopeVision
    vision, frame, support, rope = _tail_scene(cfg, v10_cfg)
    normal = replace(rope, x=rope.x + 1, top=rope.top + 1)
    monkeypatch.setattr(RopeVision, "find", lambda *args: [normal])
    assert vision.find(frame, support) == [normal]


def test_switch_checks_next_connected_rope_if_nearest_is_empty(cfg, v10_cfg):
    trip = V10Trip(cfg, v10_cfg, 0, 60, False, True)
    near, far = Rope(250, 400, None), Rope(350, 160, 330)
    trip.vision.find = Mock(return_value=[near, far])
    trip.vision.destination_excluding = Mock(side_effect=[None, far.top])
    pipe = Mock()
    pipe.scene.offset = (0, 0)
    pipe.policy.cfg.margin = 64
    for t in (5, 14):
        row = dict(command("wait", "empty"), position=(250, 410), facing="right",
                   platform=dict(x=250, left=0, right=800, feet=400))
        trip.step(pipe, row, None, t)
    assert trip.switch_locked == far
    assert trip.switch_dir == "up"


@pytest.fixture
def climb(cfg, v10_cfg):
    trip = V10Trip(cfg, v10_cfg, 0, 60, False, True)
    trip.vision.find = Mock(return_value=[Rope(250, 200, 380)])
    trip.vision.destination_excluding = Mock(return_value=200)
    pipe = Mock()
    pipe.scene.offset = (0, 30)
    pipe.scene.support.cfg.plate_offset = 10
    pipe.policy.cfg.margin = 64

    def step(t, feet, facing, support=True, x=250):
        row = dict(command("wait", "empty"), position=(x, feet+10), facing=facing,
                   platform=dict(x=x, left=0, right=800, feet=feet) if support else None)
        trip.step(pipe, row, None, t)
        return row

    step(5, 400, "right")
    step(14, 400, "right")
    assert trip.origin_world_feet == 370
    return trip, pipe, step


def test_no_confirmed_grab_cannot_land(climb):
    trip, pipe, step = climb
    step(14.1, 330, "back", False, x=350)
    assert not trip.ever_hung
    for t in (14.2, 14.3, 14.4):
        step(t, 200, "right")
    assert trip.switch_successes == 0


def test_up_uses_world_gain_not_approximate_knot(climb):
    trip, pipe, step = climb
    step(14.1, 330, "back", False)
    assert trip.ever_hung
    pipe.scene.offset = (0, 90)
    y = trip.origin_world_feet + 90 - trip.fs["min_climb_gain_px"]
    for t in (14.2, 14.3):
        assert step(t, y, "right")["phase"] == "switch"
    assert step(14.4, y, "right")["reason"] == "switch_landed"
    assert (trip.switch_successes, trip.switch_aborts) == (1, 0)


def test_fall_back_must_not_count_as_landing(climb):
    trip, pipe, step = climb
    step(14.1, 330, "back", False)
    step(14.2, 200, "right")
    pipe.scene.offset = (0, -60)
    for t in (14.3, 14.4):
        assert step(t, 310, "left")["phase"] == "switch"
    assert step(14.5, 310, "left")["reason"] == "switch_fell_back"
    assert (trip.phase, trip.switch_successes, trip.switch_aborts) == ("combat", 0, 1)


@pytest.mark.parametrize("blink", ["back", None, "left"])
def test_unstable_landing_resets_streak(climb, blink):
    trip, pipe, step = climb
    step(14.1, 330, "back", False)
    step(14.2, 200, "right")
    step(14.3, 200, blink, False)
    step(14.4, 200, "left")
    assert step(14.5, 200, "left")["phase"] == "switch"
    assert step(14.6, 200, "left")["reason"] == "switch_landed"


def test_back_occlusion_requires_two_independent_visible_segments(cfg, v10_cfg):
    vision, frame, support, rope = _tail_scene(cfg, v10_cfg)
    fb = vision.fb
    feet = rope.top + cfg["rope"]["park_depth"]
    frame[feet-fb["hanging_above_feet"]:feet+fb["hanging_below_feet"]] = 0
    assert vision.find(frame, support) == []
    assert vision.find(frame, support, (rope.x+cfg["rope"]["align"]+1, feet)) == []
    assert vision.find(frame, support, (rope.x, feet)) == [rope]
    frame[:feet] = 0
    assert vision.find(frame, support, (rope.x, feet)) == []


def test_locked_tail_occlusion_needs_upper_shaft_and_support(cfg, v10_cfg):
    vision, image, support, rope = _tail_scene(cfg, v10_cfg)
    c = cfg["rope"]
    knot = vision.knots[0]
    u, v = rope.x-c["knot_axis"], rope.top-c["knot_floor"]
    image[v:v+len(knot), u:u+knot.shape[1]] = knot[:, :, None]
    def tracked(x, feet):
        return vision.obscured_tail(image, support, rope, x, feet)
    assert tracked(rope.x, rope.end)
    assert not tracked(rope.x+c["align"]+1, rope.end)
    assert not tracked(rope.x, rope.top)
    support.span.side_effect = None
    support.span.return_value = None
    assert not tracked(rope.x, rope.end)
    support.span.return_value = (0, image.shape[1])
    image[v+len(knot):] = 0
    assert not tracked(rope.x, rope.end)
