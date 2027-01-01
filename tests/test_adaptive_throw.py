"""Offline release selection, using the guarded executor and a recording keyboard."""
from dataclasses import replace
from unittest.mock import Mock, call, patch

import numpy as np
import pytest

from src.decision.adaptive_throw import ThrowSelection
from src.decision.local_battle import LocalBattle
from src.scene.surface import Surface
from src.telemetry.schema import clean_row
from tests.test_close_throw import _make_executor, _make_pipe, _row
from tests.test_local_battle import _load_bundle, _mob, _row as local_row
from tests.test_v124 import scene as detection


@pytest.fixture(scope="module")
def setup():
    return _make_pipe()


def actor(setup, *, shadow=False):
    pipe, cls, profile = setup
    ex, keys = _make_executor(cls, pipe, profile, clock=1.133)
    if not shadow:
        ex.throw_selection = replace(ex.throw_selection, mode="adaptive", melee_gap_px=48)
    return ex, keys


def track(dx, vx=0, *, tid=1, width=40, feet=362):
    return dict(id=tid, species="rafflesia", observed=True, state="visible", dx=dx, dy=-13.,
                width_px=width, feet=feet, vel=[vx, 0], same_band=True)


def scene(dx=-305, vx=0, *others, **changes):
    side = "left" if dx < 0 else "right"
    tracks = [track(dx, vx), *others]
    inf = dict(target_track_id=1, evidence="direct", tracks=tracks, player_vx=0.,
               camera_compensated=True, direct_count=len(tracks), observed_count=len(tracks))
    row = _row(action="wait", reason="cooldown", eligible=True, side=side, facing=side,
               target_species="rafflesia", target_dx=dx, target_dy=-13., combat_lock=True,
               platform=dict(left=0, right=1200, x=500, feet=363),
               throw_mode="normal", throw_feet=363, ground_path="clear", inference=inf)
    row.update(changes)
    return row


def cast(ex, row, hp=90.):
    ex.publish(row, Mock())
    ex.pending = row["side"], row["time"] - .05
    return ex.apply(row, row["time"], hp)


def test_unmeasured_defaults_to_shadow_and_preserves_cooldown(setup):
    pipe, _, profile = setup
    ex, keys = actor(setup, shadow=True)
    assert ex.throw_selection.mode == "shadow" and ex.throw_selection.melee_gap_px is None
    job = profile["loadout"]["job"]
    assert ThrowSelection.from_job(job, dict(profile, profile_name="different")) is None
    assert ThrowSelection.from_job(job, dict(profile, keybindings={})) is None
    with pytest.raises(ValueError):
        ThrowSelection.from_job(dict(job, adaptive_throw=dict(job["adaptive_throw"], uncertainty_px=-1)), profile)
    row = scene()
    assert cast(ex, row) == "attack"
    assert row["throw_choice"]["proposed"] == "ground" and row["cast_mode"] == "low"
    assert keys.key_down.call_args_list == [call("alt"), call("a")]
    assert ex.ready == pytest.approx(row["attack_press_time"] + ex.repeat_sec)
    ex.throw_selection = replace(ex.throw_selection, mode="adaptive")
    assert ex.throw_selection.choose(scene(), "low", .13, pipe.close_throw) == "low"


@pytest.mark.parametrize("dx", [-305, 305])
def test_ground_does_not_wait_and_repeat_starts_at_attack(setup, dx):
    ex, keys = actor(setup)
    row = scene(dx)
    assert cast(ex, row) == "attack"
    assert row["cast_mode"] == "ground" and row["cast_reason"] == "adaptive"
    assert ex.last_press == 1.133 and ex.ready == pytest.approx(ex.last_press + ex.repeat_sec)
    assert keys.key_down.call_args_list == [call("a")]
    assert ex.cancel.wait.call_count == 1  # only the key hold
    assert not ex.burst_anchor
    assert cast(ex, scene(dx, time=1.1)) != "attack"
    assert keys.key_down.call_count == 1


@pytest.mark.parametrize("row,nearest", [
    (scene(-242, 42.32, track(-89, tid=2)), 2),  # 4067
    (scene(-93, 84.78), 1),  # 4342
    (scene(-93, 92.1), 1),  # 5259
    (scene(91, -85.46), 1),  # 5445
    (scene(-68, 90.4, close_throw=True), 1),  # 4018
    (scene(305, 0, track(122, tid=2, width=148)), 2),
])
def test_nearest_projected_body_can_require_low_release(setup, row, nearest):
    ex, keys = actor(setup)
    assert cast(ex, row) == "attack"
    assert keys.key_down.call_args_list == [call("alt"), call("a")]
    info = row["throw_choice"]
    assert info["reason"] == "melee_risk" and info["nearest_id"] == nearest
    if row.get("target_dx") == -93 and row["inference"]["tracks"][0]["vel"][0] == 84.78:
        assert info["expected_dx_px"] == pytest.approx(80.03, abs=.01)


def test_relative_motion_camera_and_missing_data(setup):
    battle = LocalBattle(*_load_bundle())
    for i in range(2):
        r = local_row(position=[700 + i*5, 580], camera=dict(view="stable", delta=[3, 0]))
        battle.step(r, None, [_mob(860 + i*3)], 1+i*.1, (0, 0))
    assert r["inference"]["player_vx"] == pytest.approx(20)
    assert r["inference"]["tracks"][0]["width_px"] == 40
    ex, keys = actor(setup)
    for velocity, expected in [(0, "ground"), (160, "low"), (None, "low")]:
        row = scene(112, 0, track(24, tid=2, feet=216))
        row["inference"]["player_vx"] = velocity
        assert ex.throw_selection.choose(row, "low", .15, ex.close_throw) == expected


def test_real_policy_and_tracker_feed_final_cast_and_public_receipt():
    pipe, cls, profile = _make_pipe()
    battle = LocalBattle(*_load_bundle())
    for i in range(2):
        at = 1. + i*.05
        frame = detection(i+1, at, 905)
        stream = frame["streams"]["external"]
        stream["direct"][0].update(score=.95, box=[885, 206, 925, 300])
        stream["density"]["projections"][0].update(center_y=253)
        pipe.policy.image = np.zeros((500, 1200, 3), np.uint8)
        row = pipe.policy.step(frame, "external")
        row.update(phase="combat", position=frame["player"]["screen"], camera=dict(view="stable", delta=[0, 0]),
                   platform=frame["reference"], facing="right", time=at)
        pipe.policy.prioritize(row, at)
        battle.step(row, None, stream["direct"], at, (0, 0))
        row["ground_path"] = pipe.policy.ground_path(row, (0, 0), at)
        row["throw_feet"] = row["position"][1] - pipe.policy.plate_offset
    ex, keys = actor((pipe, cls, profile))
    assert cast(ex, row) == "attack"
    assert keys.key_down.call_args_list == [call("a")]
    assert row["attack_press_time"] == ex.last_press
    row["throw_choice"]["private"] = "unrelated"
    receipt = clean_row(clean_row(row, internal=True))
    assert receipt["throw_choice"]["pressed"] == "attack" and receipt["cast_mode"] == "ground"
    assert receipt["throw_choice"]["actual_ms"] == pytest.approx(83.)
    assert "private" not in receipt["throw_choice"]


def test_close_mob_overrides_safe_far_target_even_if_tentative(setup):
    ex, keys = actor(setup)
    row = scene(-242, 42.32, dict(track(-89, tid=2), state="tentative"))
    assert cast(ex, row) == "attack"
    assert row["throw_choice"]["nearest_id"] == 2 and row["cast_mode"] == "low"


def test_edge_recheck_never_adds_direction_or_turn(setup):
    ex, keys = actor(setup)
    row = scene()
    row["platform"]["left"] = row["platform"]["x"] - ex.cfg.margin
    assert cast(ex, row) == "attack"
    assert row["throw_choice"]["reason"] == "support"
    assert keys.key_down.call_args_list == [call("alt"), call("a")]


def test_active_selection_preserves_inward_pulse_before_cast():
    from tests.test_knockback import executor, scene as edge_scene
    ex, keys = executor()
    ex.throw_selection = replace(ex.throw_selection, mode="adaptive", melee_gap_px=48)
    row = edge_scene()
    assert cast(ex, row) == "left"
    assert keys.key_down.call_args_list == [call(ex.bindings["left"])]
    assert "throw_choice" not in row


def test_ray_requires_fresh_complete_surface_and_ground_cone(setup):
    pipe, _, _ = setup
    policy = pipe.policy
    row = scene(250)
    with patch.object(policy, "frame_time", 1.), patch.object(policy, "seen", 1.), patch.object(
            policy, "surface", Surface(0, 1000, 0, 1000, 363, 0)):
        assert policy.ground_path(row, (0, 0), 1.) == "clear"
        assert policy.ground_path(row, (0, 0), 2.) == "unknown"
        assert policy.ground_path(scene(110, target_dy=-47), (0, 0), 1.) == "cone"
        policy.surface = Surface(0, 1000, 510, 570, 363, -40)
        assert policy.ground_path(row, (0, 0), 1.) == "blocked"


@pytest.mark.parametrize("path", ["unknown", "blocked", "cone"])
def test_never_flatten_a_low_arc_without_clear_path(setup, path):
    ex, keys = actor(setup)
    row = scene(ground_path=path)
    assert cast(ex, row) == "attack"
    assert keys.key_down.call_args_list == [call("alt"), call("a")]


def test_high_terrain_wins_over_close_target(setup):
    ex, keys = actor(setup)
    row = scene(-214.5, 0, track(-68, tid=2), throw_mode="high", target_dy=-146)
    def advance(delay):
        if ex.clock.return_value < 1.2:
            ex.clock.return_value += delay
            ex.publish(dict(time=ex.clock.return_value-.05, phase="combat", reason="await_support",
                            action="pause", side=None, eligible=False), Mock())
    ex.cancel.wait.side_effect = advance
    with patch("src.decision.v09.sample_jump_delay_ms", return_value=325):
        assert cast(ex, row) == "attack"
    assert row["throw_choice"]["reason"] == "terrain_high" and row["cast_mode"] == "high"
    assert row["attack_press_time"] - row["jump_press_time"] == pytest.approx(.325)
    assert keys.key_down.call_args_list == [call("alt"), call("a")]


def test_final_choice_after_repeat_and_without_support(setup):
    for supported in (True, False):
        ex, keys = actor(setup)
        row = scene(reason="stationary", action="attack", stationary=True)
        if not supported:
            row["platform"] = None
        ex.burst_anchor = ("left", (500, 373), 1.4, (0, 1200, 363))
        assert cast(ex, row) == "attack"
        assert row["continued_throw"]
        assert keys.key_down.call_args_list == ([call("a")] if supported else [call("alt"), call("a")])


@pytest.mark.parametrize("marked,shadow,late,expected", [
    (False, True, False, ["a"]), (False, False, False, []),
    (True, False, False, ["alt", "a"]), (True, False, True, []),
])
def test_predicted_close_never_grants_its_own_jump(setup, marked, shadow, late, expected):
    ex, keys = actor(setup, shadow=shadow)
    row = scene(-68, 77.56, action="attack", reason="local_attack", stationary=True,
                throw_mode=None, platform=None, patrol_bounds=dict(state="inside"))
    inf = row["inference"]
    inf.update(adopted=True, evidence="predicted", target_age_sec=.2359, memory_sec=.95,
               direct_count=0, observed_count=0)
    inf["tracks"][0].update(observed=False, state="predicted")
    if marked:
        row["marked_clearance_px"] = 712
    if late:
        ex.clock.return_value = 1 + ex.cfg.grace - ex.close_throw["min_frame_margin_sec"] + .001
    ready = ex.ready
    assert cast(ex, row) == ("attack" if expected else "predicted_melee")
    gate = clean_row(row)["marked_check"]
    assert gate["result"] == ("frame_margin" if late else "authorized" if marked else "not_authorized")
    assert (gate["remaining_ms"] < gate["required_ms"]) == late
    assert keys.key_down.call_args_list == [call(key) for key in expected]
    if not expected:
        assert row["throw_choice"]["pressed"] == "none"
        assert ex.ready == ready and not ex.cancel.wait.called


@pytest.mark.parametrize("cause", ["edge", "health", "focus", "expired", "global_stop", "supply"])
def test_no_attack_authority_from_choice(setup, cause):
    ex, keys = actor(setup)
    row = scene()
    if cause == "edge":
        row.update(close_throw=True, target_dx=-68)
        row["platform"]["left"] = row["platform"]["x"] - ex.cfg.margin
    elif cause == "expired":
        ex.clock.return_value = 1. + ex.cfg.grace + .01
    elif cause in ("focus", "global_stop"):
        ex.guard = lambda: cause
    elif cause == "supply":
        row["supply"] = "potion_hp"
    assert cast(ex, row, 1 if cause == "health" else 90) != "attack"
    assert not any(c in keys.key_down.call_args_list for c in (call("alt"), call("a")))
