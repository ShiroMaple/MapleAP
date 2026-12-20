from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from src.decision.rope_trip import Rope, RopeVision, Trip
from src.decision.scene_loop import Latest
from src.decision.scene_policy import Policy
from src.decision.v09 import Executor, Pose, ROOT, Search, command, locate, settings, template


@pytest.fixture
def profile():
    return yaml.safe_load((ROOT/"config/profiles/mscw_classic.yaml").read_text())


@pytest.fixture
def cfg(profile):
    return settings(profile)


@pytest.fixture
def policy():
    return Policy(.45, 3, .24, .25, 135, 64, 42)


@pytest.fixture
def actor(cfg, policy, profile):
    bindings = profile["keybindings"]
    actor = Executor(Mock(), bindings, dict(down_time_min=.001, down_time_mean=.002, down_time_max=.003),
                     policy, lambda: None, 10, 65, clock=lambda: 1, cfg=cfg)
    actor.travel = bindings
    return actor


def intent(action="attack", pose="left"):
    return dict(action=action, side="left", eligible=True, facing=pose,
                platform=dict(x=250, left=0, right=800, feet=300))


def test_stale_then_fresh(actor):
    assert actor.apply(intent("left"), .7, 90) == "discarded"
    actor.keys.key_down.assert_not_called()
    actor.keys.key_up.assert_not_called()
    assert not actor.stopped.is_set()
    assert actor.apply(intent("left"), .9, 90) == "left"
    assert actor.expired == 0


def test_repeated_expiry(actor):
    for _ in range(actor.max_expired):
        actor.apply(intent("left"), .7, 90)
    assert actor.reason == "expired"
    actor.keys.release_all.assert_called()
    actor.keys.key_down.assert_not_called()


@pytest.mark.parametrize("face", [None, "back", "right", "left"])
def test_after_turn_gate(actor, face):
    assert actor.apply(intent(), .91, 90) == "left"
    actor.clock = lambda: 1.08
    result = actor.apply(intent("wait", face), 1.01, 90)
    assert result == ("attack" if face == "left" else "face_unconfirmed")
    assert actor.keys.key_down.call_count == (2 if face == "left" else 1)


def test_lost_target_between_frames(actor):
    slot = Latest()
    actor.publish(intent(), slot)
    actor.apply(slot.get(), .91, 90)
    actor.publish(command("pause", "lost"), slot)
    actor.publish(intent("wait"), slot)
    actor.clock = lambda: 1.08
    assert actor.apply(slot.get(), 1.01, 90) == "idle"


def test_overdue_and_abort_do_not_mount(actor):
    row = dict(command("grab", "mount"), travel=True, valid_until=.99)
    assert actor.apply(row, .9, 90) == "phase_end"
    actor.halt("hotkey")
    assert actor.apply(row, .9, 90) == "hotkey"
    actor.keys.key_down.assert_not_called()


def test_grab_releases_both_keys(actor):
    actor.rope["pulse_sec"] = .001
    assert actor.apply(dict(command("grab", "mount"), travel=True), .9, 90) == "grab"
    down = actor.keys.key_down.call_args_list
    assert len(down) == 2 and actor.keys.key_up.call_args_list == down[::-1]


def test_fail_closed_on_missing_or_ambiguous_image(profile, cfg):
    w, h = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    image = np.zeros((h, w), np.uint8)
    name = template(cfg, cfg["plate"])
    with pytest.raises(ValueError):
        locate(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), profile)
    for x in (w//4, w//2):
        image[h//2:h//2+len(name), x:x+name.shape[1]] = name
    with pytest.raises(ValueError):
        locate(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), profile)
    assert Pose(cfg).read(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), (w//2, h//2)) is None
    with pytest.raises(ValueError):
        settings({"profile_name": "absent"})


def test_distant_requires_two_scans_never_attacks(cfg, profile, policy):
    search = Search(cfg, profile, policy)
    row = dict(intent(), **command("wait", "empty"))
    for t in (0, .65):
        search.step(row, t, (0, 0), lambda ref: [620])
        assert row["action"] == "wait"
    search.step(row, 1.1, (-10, 0), lambda ref: [610])
    assert (row["action"], row["reason"], row["eligible"]) == ("right", "distant", False)
    search.step(command("pause", "lost"), 1.2, (0, 0), Mock())
    assert search.goal is None


def test_sweep_turns_then_stops(cfg, profile, policy):
    search = Search(cfg, profile, policy)
    def step(t, x):
        row = dict(intent(), **command("wait", "empty"))
        row["platform"]["x"] = x
        search.step(row, t, (0, 0), lambda ref: [])
        return row["action"]
    assert step(0, 250) == "wait"
    assert step(2.1, 250) == "right"
    assert step(3, 410) == "left"
    assert step(4, 80) == "wait"
    assert step(8, 250) == "wait"


def test_nearest_reachable_rope(cfg):
    vision = RopeVision(cfg)
    ref = intent()["platform"]
    near = Rope(270, 60, 235)
    far = Rope(460, 300, None)
    wrong = Rope(255, 90, None)
    edge = Rope(10, 300, None)
    assert vision.nearest([wrong, edge, far, near], ref, 64) == near
    assert vision.nearest([wrong, edge], ref, 64) is None


def route_fixture(cfg, departure):
    trip = Trip(cfg, 0, 1, departure, True)
    trip.vision.find = Mock(return_value=[Rope(250, 60, 235)])
    trip.vision.destination = Mock(return_value=300)
    pipe = Mock()
    pipe.scene.support.cfg.plate_offset = 10
    pipe.scene.offset = (0, 0)
    pipe.policy.cfg.margin = 64
    def step(t, y, pose):
        row = dict(intent(), position=(250, y+10), facing=pose)
        if pose == "back":
            row["platform"] = None
        trip.step(pipe, row, None, t)
        return row
    return trip, pipe, step


def test_depart_and_confirm_landing(cfg):
    trip, pipe, step = route_fixture(cfg, True)
    assert step(.1, 200, "back")["action"] == "down"
    assert step(.2, 300, "left")["action"] == "pause"
    step(.3, 300, "left")
    assert step(.4, 300, "left")["reason"] == "landed"
    assert trip.phase == "combat"
    assert trip.until == pytest.approx(1.4)
    pipe.stop.assert_not_called()


def test_return_requires_stable_back_pose(cfg):
    trip, pipe, step = route_fixture(cfg, False)
    assert step(1.01, 300, "right")["action"] == "grab"
    assert step(1.14, 285, "right")["action"] == "up"
    assert step(1.3, 205, "back")["action"] == "up"
    step(1.5, 173, "back")
    step(1.6, 173, "back")
    pipe.stop.assert_not_called()
    step(2, 173, "back")
    pipe.stop.assert_called_once_with("parked")


def test_rope_timeout_never_falls_through_to_attack(cfg):
    trip, pipe, step = route_fixture(cfg, True)
    trip.vision.find.return_value = []
    assert step(.1, 200, "back")["action"] == "pause"
    step(trip.until, 200, "back")
    pipe.stop.assert_called_once_with("depart_timeout")


def test_depart_does_not_reverse_at_lip(cfg):
    trip, pipe, step = route_fixture(cfg, True)
    trip.vision.destination.return_value = 60
    assert step(.1, 180, "back")["action"] == "up"
    assert step(.2, 59, "back")["action"] == "up"


def test_never_attack_on_travel(actor):
    assert actor.apply(dict(intent(), travel=True), .9, 90) == "idle"
    actor.keys.key_down.assert_not_called()


def test_temporary_rope_loss_is_bounded(cfg):
    trip, pipe, step = route_fixture(cfg, False)
    step(1.01, 300, "right")
    trip.vision.find.return_value = []
    step(1.01+cfg["rope"]["lock_sec"]+.1, 300, "right")
    pipe.stop.assert_called_once_with("rope_lost")


def test_new_intent_beats_expired(actor):
    slot = Latest()
    actor.publish(intent("left"), slot)
    old = slot.get()
    actor.publish(command("pause", "lost"), slot)
    assert actor.apply(old, .6, 90) == "superseded"
    assert actor.expired == 0
    actor.keys.key_down.assert_not_called()


def test_tail_must_match_known_endpoint(cfg):
    vision = RopeVision(cfg)
    tail = vision.tails[0]
    h, w = tail.shape
    pad = cfg["rope"]["align"]
    image = np.zeros((h+4*pad, w+4*pad, 3), np.uint8)
    image[pad:pad+h, pad:pad+w] = cv2.cvtColor(tail, cv2.COLOR_GRAY2BGR)
    x = pad+cfg["rope"]["tail_axis"]
    end = pad+cfg["rope"]["tail_end"]
    assert vision.tail_visible(image, Rope(x, 0, end))
    assert not vision.tail_visible(image, Rope(x, 0, None))
    assert not vision.tail_visible(image, Rope(x+2*pad, 0, end))
    assert not vision.tail_visible(image, Rope(x, 0, end+2*pad))


def test_occluded_knot_rechecks_paired_tail_after_pan(cfg):
    trip, pipe, step = route_fixture(cfg, True)
    trip.vision.destination.return_value = 60
    assert step(.1, 180, "back")["action"] == "up"
    trip.vision.find.return_value = []
    trip.vision.tail_visible = Mock(return_value=True)
    pipe.scene.offset = (0, 12)
    row = step(.1+cfg["rope"]["lock_sec"]+.1, 140, "back")
    assert row["rope_evidence"] == "tail" and row["action"] == "up"
    trip.vision.tail_visible.assert_called_once_with(None, Rope(250, 72, 247))
    pipe.stop.assert_not_called()


def test_fast_align_rope_far_then_fine(cfg, actor):
    trip, pipe, _ = route_fixture(cfg, False)
    rope = Rope(250, 60, 235)
    trip.vision.find.return_value = [rope]
    pipe.policy.cfg.margin = 10

    def step_at(t, x):
        row = dict(intent("wait", "right"), position=(x, 310), facing="right")
        row["platform"] = dict(x=x, left=0, right=800, feet=300)
        trip.step(pipe, row, None, t)
        return row

    far = step_at(1.01, 250 + cfg["rope"]["fast_align_px"] + 1)
    assert (far["action"], far["reason"], far["fast_align"]) == ("left", "align_rope", True)
    near = step_at(1.10, 250 + cfg["rope"]["fast_align_px"])
    assert (near["action"], near["reason"], near["fast_align"]) == ("left", "align_rope", False)

    actor.rope["pulse_sec"] = 0.001
    actor.move = 0.004
    actor.release_at = 5.0
    durations = []
    actor.cancel.wait = durations.append
    far_row = dict(command("left", "align_rope", "left"), travel=True, fast_align=True)
    near_row = dict(command("left", "align_rope", "left"), travel=True, fast_align=False)
    assert actor.apply(far_row, 0.9, 90) == "left"
    assert durations == [0.004]
    actor.release_at = 5.0
    assert actor.apply(near_row, 0.9, 90) == "idle"
    assert len(durations) == 1
    actor.release_at = 0.5
    assert actor.apply(near_row, 0.9, 90) == "left"
    assert durations == [0.004, 0.001]


def test_window_active_front_rejects_stale_focus():
    from types import SimpleNamespace
    from tools.trial_v09 import is_window_active_front

    overlay = SimpleNamespace(window_id=1, pid=10, layer=3, width=400, height=300)
    tiny = SimpleNamespace(window_id=2, pid=20, layer=0, width=1, height=1)
    other = SimpleNamespace(window_id=3, pid=30, layer=0, width=1200, height=800)
    game = SimpleNamespace(window_id=4, pid=40, layer=0, width=1366, height=796)

    assert not is_window_active_front(4, 40, lambda *_: True, lambda: [overlay, tiny, other, game])
    assert is_window_active_front(4, 40, lambda *_: True, lambda: [overlay, tiny, game, other])
    assert not is_window_active_front(4, 40, lambda *_: False, lambda: [overlay, tiny, game, other])
    assert not is_window_active_front(4, 40, lambda *_: True, lambda: [overlay, tiny])
    # Raised game window (e.g. MSCW active at layer 26 above Dock layer 20 and layer-0 apps)
    raised = SimpleNamespace(window_id=4, pid=40, layer=26, width=1366, height=796)
    other_raised = SimpleNamespace(window_id=5, pid=50, layer=26, width=800, height=600)
    assert is_window_active_front(4, 40, lambda *_: True, lambda: [raised, other])
    assert not is_window_active_front(4, 40, lambda *_: True, lambda: [other_raised, raised, other])


def test_locked_rope_adopts_newly_revealed_tail(cfg):
    trip, pipe, step = route_fixture(cfg, False)
    trip.vision.find.return_value = [Rope(250, 300, None)]
    row = step(1.01, 300, "right")
    assert row["rope"] == [250, 300, None]
    assert trip.locked == Rope(250, 300, None)

    # Camera pans left and the rope tail becomes visible in open space.
    pipe.scene.offset = (-10, 0)
    trip.vision.find.return_value = [Rope(240, 300, 475)]
    row = step(1.10, 300, "right")
    assert row["rope"] == [240, 300, 475]
    assert trip.locked == Rope(250, 300, 475)

    # Knot is subsequently occluded while climbing; tail_visible revalidates the learned end.
    trip.vision.find.return_value = []
    trip.vision.tail_visible = Mock(return_value=True)
    pipe.scene.offset = (-15, 0)
    row = step(1.10 + cfg["rope"]["lock_sec"] + 0.1, 360, "back")
    assert row["rope_evidence"] == "tail"
    trip.vision.tail_visible.assert_called_once_with(None, Rope(235, 300, 475))
    pipe.stop.assert_not_called()


def test_grab_and_catch_rope_bypass_release_gate(actor):
    actor.rope["pulse_sec"] = 0.001
    actor.release_at = 5.0
    grab_row = dict(command("grab", "mount_up"), travel=True)
    catch_row = dict(command("up", "catch_rope"), travel=True)
    mount_down_row = dict(command("down", "mount_down"), travel=True)
    fine_align_row = dict(command("left", "align_rope", "left"), travel=True, fast_align=False)

    assert actor.apply(grab_row, 0.9, 90) == "grab"
    actor.release_at = 5.0
    assert actor.apply(catch_row, 0.9, 90) == "up"
    actor.release_at = 5.0
    assert actor.apply(mount_down_row, 0.9, 90) == "idle"
    assert actor.apply(fine_align_row, 0.9, 90) == "idle"


def test_transient_jitter_pauses_without_hard_stop(cfg, profile, policy):
    from unittest.mock import patch
    from src.decision.v09 import Pipeline
    from src.decision.realtime import Realtime

    pipe = Pipeline.__new__(Pipeline)
    pipe.cfg = cfg
    pipe.policy = Mock(cfg=policy)
    pipe.age_limit = cfg["search"]["stale_stop_sec"]
    pipe.stop_reason = None
    pipe.warning = Mock(waiting=False)
    pipe.pose = Mock(read=Mock(return_value="left"))
    pipe.route = None
    pipe.search = Mock()
    pipe.scene = Mock(offset=(0, 0))
    pipe.targets = Mock(return_value=[])

    # Between grace (240ms) and stale_stop_sec (350ms): soft-pause with late_scan, no hard stop.
    base_row = dict(action="left", reason="approach", side="left", eligible=False,
                    target_dx=None, position=(250, 310), platform=None, age_ms=260.0, process_ms=70.0)
    with patch.object(Realtime, "step", return_value=dict(base_row)):
        row = pipe.step(None, 1.0, clock=lambda: 1.26)
    assert (row["action"], row["reason"]) == ("pause", "late_scan")
    assert pipe.stop_reason is None
    pipe.search.reset.assert_called_once()

    # Over stale_stop_sec (350ms): Realtime.step hard-stops with stale_result.
    pipe.stop_reason = "stale_result"
    stopped_row = dict(base_row, action="pause", reason="stale_result")
    with patch.object(Realtime, "step", return_value=stopped_row):
        row = pipe.step(None, 1.0, clock=lambda: 1.40)
    assert row["reason"] == "stale_result"
    assert pipe.stop_reason == "stale_result"


def test_fresh_idle_resets_expired_counter(actor):
    # Two expired attempts, then a fresh idle observation resets the streak.
    assert actor.apply(intent("left"), 0.7, 90) == "discarded"
    assert actor.apply(intent("left"), 0.7, 90) == "discarded"
    assert actor.expired == 2
    assert actor.apply(intent("wait"), 0.9, 90) == "idle"
    assert actor.expired == 0
    assert actor.apply(intent("left"), 0.7, 90) == "discarded"
    assert not actor.stopped.is_set()
    # Three consecutive expired attempts still halt.
    assert actor.apply(intent("left"), 0.7, 90) == "discarded"
    assert actor.apply(intent("left"), 0.7, 90) == "expired"
    assert actor.reason == "expired"
