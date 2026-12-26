"""Offline unit tests for classic_cn pure single-platform combat decision."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from src.core.config import ConfigManager
from src.decision.classic_combat import ClassicCombat
from src.decision.patrol_bounds import Bounds, resolve_bounds


def _profile(**combat_overrides) -> dict:
    profile = copy.deepcopy(ConfigManager().profile_data("classic_cn"))
    combat_cfg = {
        "default_range_px": 120,
        "job_ranges_px": {
            "warrior": 110,
            "hunter": 280,
        },
        "max_range_px": 400,
        "layer_tolerance_px": 24,
        "approach_limit_px": 320,
        "attack_interval_sec": 1.25,
        "direction_bias_px": 40,
        "center_deadband_px": 12,
        "target_hold_sec": 0.5,
    }
    combat_cfg.update(combat_overrides)
    profile["classic_combat"] = combat_cfg
    return profile


def _bounds(profile: dict) -> Bounds:
    return resolve_bounds(
        Bounds(
            left=30.0,
            right=110.0,
            y=60.0,
            tolerance=2.0,
            patrol_left=40.0,
            patrol_right=100.0,
            height_tolerance=2.5,
        ),
        profile["classic_patrol"],
    )


def _player(x: float = 500.0, y: float = 400.0) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y)


def _mob(
    cx: float,
    foot_y: float = 400.0,
    *,
    w: float = 40.0,
    h: float = 40.0,
    score: float = 0.9,
    species: str = "snail",
) -> dict:
    return {
        "box": [cx - w * 0.5, foot_y - h, cx + w * 0.5, foot_y],
        "score": score,
        "species": species,
    }


def test_init_range_resolution_and_validation():
    profile = _profile()
    assert ClassicCombat(profile, "warrior").range_px == 110
    assert ClassicCombat(profile, "hunter").range_px == 280
    assert ClassicCombat(profile, "Hunter").range_px == 280
    assert ClassicCombat(profile, "beginner").range_px == 120
    assert ClassicCombat(profile, "").range_px == 120
    assert ClassicCombat(profile, "warrior", range_px=200).range_px == 200

    empty_jobs = _profile(job_ranges_px={})
    assert ClassicCombat(empty_jobs, "hunter").range_px == 120

    # Mutating the input profile after construction must not affect the instance.
    combat = ClassicCombat(profile, "warrior")
    profile["classic_combat"]["attack_interval_sec"] = 99.0
    profile["classic_patrol"]["turn_margin_px"] = 20.0
    bounds = _bounds(_profile())
    combat.feedback("right", 0.0)
    combat.feedback("attack", 0.0)
    assert combat.plan(_player(), [_mob(580)], "right", "patrol_right", 60.0, bounds, 0.0)[0] == "wait"
    assert combat.plan(_player(), [_mob(580)], "right", "patrol_right", 60.0, bounds, 1.25)[0] == "attack"

    # Missing sections and required keys fail closed.
    no_combat = _profile()
    del no_combat["classic_combat"]
    with pytest.raises(ValueError, match="classic_combat"):
        ClassicCombat(no_combat, "warrior")

    no_patrol = _profile()
    del no_patrol["classic_patrol"]
    with pytest.raises(ValueError, match="classic_patrol"):
        ClassicCombat(no_patrol, "warrior")

    for missing_key in (
        "default_range_px",
        "job_ranges_px",
        "max_range_px",
        "layer_tolerance_px",
        "approach_limit_px",
        "attack_interval_sec",
        "direction_bias_px",
        "center_deadband_px",
        "target_hold_sec",
    ):
        bad = _profile()
        del bad["classic_combat"][missing_key]
        with pytest.raises(ValueError, match=missing_key):
            ClassicCombat(bad, "warrior")

    missing_margin = _profile()
    del missing_margin["classic_patrol"]["turn_margin_px"]
    with pytest.raises(ValueError, match="turn_margin_px"):
        ClassicCombat(missing_margin, "warrior")

    # Numeric and boundary validation.
    for bad_range in (-1, 401, True, False, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="range_px"):
            ClassicCombat(_profile(), "warrior", range_px=bad_range)

    with pytest.raises(ValueError, match="default_range_px"):
        ClassicCombat(_profile(default_range_px=500), "warrior")
    with pytest.raises(ValueError, match="job_ranges_px"):
        ClassicCombat(_profile(job_ranges_px={"hunter": 500}), "hunter")
    with pytest.raises(ValueError, match="job_ranges_px"):
        ClassicCombat(_profile(job_ranges_px={"hunter": 0}), "hunter")
    with pytest.raises(ValueError, match="attack_interval_sec"):
        ClassicCombat(_profile(attack_interval_sec=0.0), "warrior")
    with pytest.raises(ValueError, match="layer_tolerance_px"):
        ClassicCombat(_profile(layer_tolerance_px=-1.0), "warrior")
    with pytest.raises(ValueError, match="approach_limit_px"):
        ClassicCombat(_profile(approach_limit_px=-1.0), "warrior")
    with pytest.raises(ValueError, match="direction_bias_px"):
        ClassicCombat(_profile(direction_bias_px=-1.0), "warrior")
    with pytest.raises(ValueError, match="center_deadband_px"):
        ClassicCombat(_profile(center_deadband_px=-1.0), "warrior")
    with pytest.raises(ValueError, match="target_hold_sec"):
        ClassicCombat(_profile(target_hold_sec=-1.0), "warrior")

    bad_margin = _profile()
    bad_margin["classic_patrol"]["turn_margin_px"] = -0.5
    with pytest.raises(ValueError, match="turn_margin_px"):
        ClassicCombat(bad_margin, "warrior")

    # Ranged job range > approach_limit_px is allowed and attacks directly in range.
    ranged = ClassicCombat(_profile(approach_limit_px=200), "hunter")
    assert ranged.range_px == 280
    ranged.feedback("right", 0.0)
    action, reason, target = ranged.plan(
        _player(), [_mob(740)], "right", "patrol_right", 60.0, bounds, 1.0
    )
    assert (action, reason) == ("attack", "target_attack")
    assert target is not None and target["dx"] == pytest.approx(240.0)


def test_route_priority_and_unfocused_rejection():
    profile = _profile()
    bounds = _bounds(profile)
    combat = ClassicCombat(profile, "warrior")
    combat.feedback("right", 0.0)
    dets = [_mob(560)]

    for r_action, r_reason in (
        ("stop", "unfocused"),
        ("stop", "low_hp"),
        ("stop", "map_changed"),
        ("stop", "marker_missing"),
        ("stop", "stuck"),
        ("wait", "idle"),
        ("right", "return_inner_right"),
        ("left", "return_inner_left"),
    ):
        assert combat.plan(_player(), dets, r_action, r_reason, 60.0, bounds, 1.0) == (
            r_action,
            r_reason,
            None,
        )

    assert combat.plan(_player(), dets, "right", "return_inner_left", 60.0, bounds, 1.0) == (
        "stop",
        "route_invalid",
        None,
    )
    assert combat.plan(_player(), dets, "jump", "patrol_right", 60.0, bounds, 1.0) == (
        "stop",
        "route_invalid",
        None,
    )
    assert combat.plan(_player(), dets, None, "patrol_right", 60.0, bounds, 1.0) == (
        "stop",
        "route_invalid",
        None,
    )


def test_no_player_and_vanished_target_never_attacks():
    profile = _profile()
    bounds = _bounds(profile)
    combat = ClassicCombat(profile, "warrior")
    combat.feedback("right", 0.0)

    # Missing or invalid nameplate keeps original patrol direction and never attacks.
    assert combat.plan(None, [_mob(560)], "right", "patrol_right", 60.0, bounds, 1.0) == (
        "right",
        "patrol_right",
        None,
    )
    assert combat.plan(
        SimpleNamespace(x=float("nan"), y=400.0), [_mob(560)], "left", "patrol_left", 60.0, bounds, 1.1
    ) == ("left", "patrol_left", None)
    assert combat.plan(
        SimpleNamespace(x=500.0, y=True), [_mob(560)], "right", "turn_right", 60.0, bounds, 1.2
    ) == ("right", "turn_right", None)
    assert combat.plan(None, [_mob(560)], "left", "patrol_left", 41.5, bounds, 1.3) == (
        "wait",
        "bound_left",
        None,
    )

    # Attack once, then target dies/disappears: immediately resume patrol even during cooldown.
    act, rsn, tgt = combat.plan(_player(), [_mob(560)], "right", "patrol_right", 60.0, bounds, 2.0)
    assert (act, rsn) == ("attack", "target_attack")
    assert tgt is not None
    combat.feedback("attack", 2.0)

    assert combat.plan(_player(), [], "left", "turn_left", 60.0, bounds, 2.2) == (
        "left",
        "turn_left",
        None,
    )


def test_face_feedback_dry_prefix_cooldown_and_json_target():
    profile = _profile()
    bounds = _bounds(profile)
    combat = ClassicCombat(profile, "warrior")
    mob_r = _mob(580, 405, score=0.87, species="blue_snail")

    # Facing starts unknown: plan proposes face_right but never assumes it succeeded.
    act, rsn, tgt = combat.plan(_player(), [mob_r], "left", "patrol_left", 60.0, bounds, 0.0)
    assert (act, rsn) == ("face_right", "target_face")
    assert tgt is not None
    assert set(tgt.keys()) == {"species", "dx", "dy", "score", "box"}
    assert tgt["species"] == "blue_snail"
    assert tgt["dx"] == pytest.approx(80.0)
    assert tgt["dy"] == pytest.approx(5.0)
    assert tgt["score"] == pytest.approx(0.87)
    assert json.loads(json.dumps(tgt, allow_nan=False)) == tgt

    # Mutating returned target must not corrupt internal state.
    tgt["box"][0] = -9999.0

    # Ignored or unconfirmed feedback does not unlock attacking.
    for ignored in ("wait", "stop", "blocked", "", "dry_blocked", None):
        combat.feedback(ignored, 0.0)  # type: ignore[arg-type]
    combat.feedback("dry_face_right", float("nan"))
    assert combat.plan(_player(), [mob_r], "left", "patrol_left", 60.0, bounds, 0.1)[0] == "face_right"

    # dry_ prefixed feedback confirms facing.
    combat.feedback("dry_face_right", 0.1)
    assert combat.plan(_player(), [mob_r], "left", "patrol_left", 60.0, bounds, 0.2) == (
        "attack",
        "target_attack",
        {
            "species": "blue_snail",
            "dx": 80.0,
            "dy": 5.0,
            "score": 0.87,
            "box": [560.0, 365.0, 600.0, 405.0],
        },
    )

    # Without attack feedback, cooldown must not be consumed.
    assert combat.plan(_player(), [mob_r], "right", "patrol_right", 60.0, bounds, 0.3)[0] == "attack"

    # Falsy timestamp 0.0 on a fresh instance still tracks cooldown correctly.
    fresh = ClassicCombat(profile, "warrior")
    fresh.feedback("right", 0.0)
    fresh.feedback("dry_attack", 0.0)
    assert fresh.plan(_player(), [mob_r], "right", "patrol_right", 60.0, bounds, 0.5)[0:2] == (
        "wait",
        "attack_cooldown",
    )
    assert fresh.plan(_player(), [mob_r], "right", "patrol_right", 60.0, bounds, 1.24)[0:2] == (
        "wait",
        "attack_cooldown",
    )
    assert fresh.plan(_player(), [mob_r], "right", "patrol_right", 60.0, bounds, 1.25)[0:2] == (
        "attack",
        "target_attack",
    )
    fresh.feedback("attack", 1.25)
    # Stale attack feedback must not pull cooldown backwards.
    fresh.feedback("attack", 0.1)
    assert fresh.plan(_player(), [mob_r], "right", "patrol_right", 60.0, bounds, 2.0)[0:2] == (
        "wait",
        "attack_cooldown",
    )

    # Target switch to opposite side sends face_left first; dry_left confirms it.
    mob_l = _mob(420, 400)
    assert fresh.plan(_player(), [mob_l], "right", "patrol_right", 60.0, bounds, 3.0)[0:2] == (
        "face_left",
        "target_face",
    )
    fresh.feedback("dry_left", 3.0)
    assert fresh.plan(_player(), [mob_l], "right", "patrol_right", 60.0, bounds, 3.1)[0:2] == (
        "attack",
        "target_attack",
    )


def test_layer_filter_in_range_priority_and_approach_limit():
    profile = _profile()
    bounds = _bounds(profile)
    combat = ClassicCombat(profile, "warrior")  # range 110, layer tol 24, approach 320
    combat.feedback("right", 0.0)

    above = _mob(540, 375.9)
    below = _mob(540, 424.1)
    assert combat.plan(_player(), [above, below], "right", "patrol_right", 60.0, bounds, 0.0) == (
        "right",
        "patrol_right",
        None,
    )

    exact_layer = _mob(540, 424.0)
    assert combat.plan(_player(), [exact_layer], "right", "patrol_right", 60.0, bounds, 0.1)[0:2] == (
        "attack",
        "target_attack",
    )

    zero_layer = ClassicCombat(_profile(layer_tolerance_px=0.0), "warrior")
    zero_layer.feedback("right", 0.0)
    assert zero_layer.plan(_player(), [_mob(540, 400.1)], "right", "patrol_right", 60.0, bounds, 0.0)[0] == "right"
    assert zero_layer.plan(_player(), [_mob(540, 400.0)], "right", "patrol_right", 60.0, bounds, 0.1)[0] == "attack"

    # Approach within limit, ignore beyond limit, and prefer in-range over approach.
    far_ok = _mob(820, 400.0)  # dx = 320.0
    far_beyond = _mob(820.1, 400.0)  # dx = 320.1
    assert combat.plan(_player(), [far_beyond], "left", "patrol_left", 60.0, bounds, 0.2) == (
        "left",
        "patrol_left",
        None,
    )
    act, rsn, tgt = combat.plan(_player(), [far_ok], "left", "patrol_left", 60.0, bounds, 0.3)
    assert (act, rsn) == ("right", "approach")
    assert tgt is not None and tgt["dx"] == pytest.approx(320.0)

    # In-range target takes immediate priority over held approach target.
    close_l = _mob(420, 400.0)  # dx = -80.0
    assert combat.plan(_player(), [far_ok, close_l], "left", "patrol_left", 60.0, bounds, 0.4)[0:2] == (
        "face_left",
        "target_face",
    )

    no_approach = ClassicCombat(_profile(approach_limit_px=0.0), "warrior")
    no_approach.feedback("right", 0.0)
    assert no_approach.plan(_player(), [_mob(700)], "left", "patrol_left", 60.0, bounds, 0.0) == (
        "left",
        "patrol_left",
        None,
    )
    assert no_approach.plan(_player(), [_mob(580)], "left", "patrol_left", 60.0, bounds, 0.1)[0] == "attack"


def test_direction_bias_center_deadband_and_target_hold():
    profile = _profile(direction_bias_px=40, center_deadband_px=12, target_hold_sec=0.5)
    bounds = _bounds(profile)
    combat = ClassicCombat(profile, "warrior")
    combat.feedback("right", 0.0)

    # Bias favors current direction: right (+100, cost 60) beats left (-80, cost 80).
    right_100 = _mob(600, species="snail")
    left_80 = _mob(420, species="slime")
    act, rsn, tgt = combat.plan(_player(), [right_100, left_80], "right", "patrol_right", 60.0, bounds, 0.0)
    assert (act, rsn) == ("attack", "target_attack")
    assert tgt is not None and tgt["species"] == "snail"

    # Held target stays selected while still visible and overlapping within target_hold_sec.
    right_105 = _mob(605, species="snail")
    left_50 = _mob(450, species="slime")
    act, rsn, tgt = combat.plan(_player(), [right_105, left_50], "right", "patrol_right", 60.0, bounds, 0.2)
    assert (act, rsn) == ("attack", "target_attack")
    assert tgt is not None and tgt["species"] == "snail"

    # After hold window expires, switch to the much closer left target (-50 < 105 - 40).
    act, rsn, tgt = combat.plan(_player(), [right_105, left_50], "right", "patrol_right", 60.0, bounds, 0.6)
    assert (act, rsn) == ("face_left", "target_face")
    assert tgt is not None and tgt["species"] == "slime"

    # Held target disappears: immediately switch to remaining current-frame target.
    act, rsn, tgt = combat.plan(_player(), [right_105], "right", "patrol_right", 60.0, bounds, 0.65)
    assert (act, rsn) == ("attack", "target_attack")
    assert tgt is not None and tgt["species"] == "snail"

    # Close-quarters center jitter inside deadband never triggers needless turnaround.
    for t, cx in ((0.7, 504), (0.8, 494), (0.9, 502), (1.0, 488)):
        assert combat.plan(_player(), [_mob(cx)], "right", "patrol_right", 60.0, bounds, t)[0:2] == (
            "attack",
            "target_attack",
        )

    # Initial unknown facing with target inside deadband follows route direction.
    fresh = ClassicCombat(profile, "warrior")
    assert fresh.plan(_player(), [_mob(497)], "right", "patrol_right", 60.0, bounds, 0.0)[0:2] == (
        "face_right",
        "target_face",
    )


def test_bounds_turn_margin_bait_and_in_place_attack():
    profile = _profile()
    bounds = _bounds(profile)  # outer [30, 110], inner [40, 100], turn_margin 1.5 -> [41.5, 98.5]
    combat = ClassicCombat(profile, "warrior")

    # Left edge: refuse out-of-range left bait and refuse outward face_left when facing is unknown/right.
    bait_left = _mob(300)  # dx = -200
    in_range_left = _mob(420)  # dx = -80
    right_mob = _mob(700)  # dx = +200
    assert combat.plan(_player(), [bait_left], "right", "turn_right", 41.5, bounds, 0.0) == (
        "right",
        "turn_right",
        None,
    )
    assert combat.plan(_player(), [in_range_left], "right", "turn_right", 41.5, bounds, 0.1) == (
        "right",
        "turn_right",
        None,
    )
    assert combat.plan(_player(), [bait_left, right_mob], "right", "turn_right", 41.5, bounds, 0.2)[0:2] == (
        "right",
        "approach",
    )
    # Buggy route attempting to step further left is also blocked.
    assert combat.plan(_player(), [bait_left], "left", "patrol_left", 41.5, bounds, 0.3) == (
        "wait",
        "bound_left",
        None,
    )

    # With facing already confirmed left, in-place attack (and cooldown wait) is allowed at left edge.
    combat.feedback("left", 0.3)
    assert combat.plan(_player(), [in_range_left], "right", "turn_right", 41.5, bounds, 0.4)[0:2] == (
        "attack",
        "target_attack",
    )
    combat.feedback("attack", 0.4)
    assert combat.plan(_player(), [in_range_left], "right", "turn_right", 41.5, bounds, 0.8)[0:2] == (
        "wait",
        "attack_cooldown",
    )
    # Out-of-range bait on left is still ignored even when facing left.
    assert combat.plan(_player(), [bait_left], "right", "turn_right", 41.5, bounds, 0.9) == (
        "right",
        "turn_right",
        None,
    )

    # Right edge mirror checks.
    right_combat = ClassicCombat(profile, "warrior")
    bait_right = _mob(700)
    in_range_right = _mob(580)
    assert right_combat.plan(_player(), [bait_right], "left", "turn_left", 98.5, bounds, 0.0) == (
        "left",
        "turn_left",
        None,
    )
    assert right_combat.plan(_player(), [in_range_right], "left", "turn_left", 98.5, bounds, 0.1) == (
        "left",
        "turn_left",
        None,
    )
    assert right_combat.plan(_player(), [bait_right], "right", "patrol_right", 98.5, bounds, 0.2) == (
        "wait",
        "bound_right",
        None,
    )
    right_combat.feedback("right", 0.2)
    assert right_combat.plan(_player(), [in_range_right], "left", "turn_left", 98.5, bounds, 0.3)[0:2] == (
        "attack",
        "target_attack",
    )

    # Outside inner bounds (but inside outer bounds) returns inward if route forgot to.
    assert combat.plan(_player(), [in_range_left], "left", "patrol_left", 39.0, bounds, 1.0) == (
        "right",
        "return_inner_right",
        None,
    )
    assert combat.plan(_player(), [in_range_right], "right", "patrol_right", 101.0, bounds, 1.1) == (
        "left",
        "return_inner_left",
        None,
    )
    # Outside outer bounds fails closed.
    assert combat.plan(_player(), [in_range_left], "left", "patrol_left", 29.0, bounds, 1.2) == (
        "stop",
        "outside_left",
        None,
    )
    assert combat.plan(_player(), [in_range_right], "right", "patrol_right", 111.0, bounds, 1.3) == (
        "stop",
        "outside_right",
        None,
    )

    # Minimal duck-typed bounds exposing only patrol_left / patrol_right.
    minimal = SimpleNamespace(patrol_left=40.0, patrol_right=100.0)
    assert combat.plan(_player(), [], "right", "patrol_right", 60.0, minimal, 1.4) == (
        "right",
        "patrol_right",
        None,
    )
    assert combat.plan(_player(), [in_range_left], "left", "patrol_left", 39.0, minimal, 1.5) == (
        "stop",
        "outside_inner_left",
        None,
    )

    # Degenerate inner bounds (width <= 2 * turn_margin_px) forbid outward moves on both sides.
    tight = Bounds(
        left=30.0, right=50.0, y=60.0, tolerance=2.0, patrol_left=40.0, patrol_right=42.0, height_tolerance=2.5
    )
    tight_combat = ClassicCombat(profile, "warrior")
    assert tight_combat.plan(_player(), [in_range_left], "right", "patrol_right", 41.0, tight, 0.0) == (
        "wait",
        "bound_right",
        None,
    )
    tight_combat.feedback("left", 0.0)
    assert tight_combat.plan(_player(), [in_range_left], "right", "patrol_right", 41.0, tight, 0.1)[0:2] == (
        "attack",
        "target_attack",
    )


def test_large_gaps_numeric_and_malformed_inputs():
    profile = _profile()
    bounds = _bounds(profile)
    combat = ClassicCombat(profile, "warrior")
    combat.feedback("right", 0.0)

    # Main-screen player/detection coordinates are never mixed with minimap coordinates.
    # Huge screen distances and malformed detections are safely ignored.
    malformed = [
        None,
        "not_a_dict",
        {"box": [540, 360, 580, 400], "score": 0.9, "species": ""},
        {"box": [540, 360, 580, 400], "score": 0.9, "species": 123},
        {"box": [540, 360, 580, 400], "score": -0.1, "species": "snail"},
        {"box": [540, 360, 580, 400], "score": float("nan"), "species": "snail"},
        {"box": [540, 360, 580, 400], "score": True, "species": "snail"},
        {"box": [540, 360, 580], "score": 0.9, "species": "snail"},
        {"box": [580, 360, 540, 400], "score": 0.9, "species": "snail"},
        {"box": [540, 400, 580, 360], "score": 0.9, "species": "snail"},
        {"box": [540, 360, True, 400], "score": 0.9, "species": "snail"},
        {"box": [-1e308, 360, 1e308, 400], "score": 0.9, "species": "snail"},
        _mob(1_000_000.0, 400.0),
    ]
    assert combat.plan(_player(x=1200.0, y=400.0), malformed, "right", "patrol_right", 45.0, bounds, 0.0) == (
        "right",
        "patrol_right",
        None,
    )
    assert combat.plan(_player(), "bad_detections", "right", "patrol_right", 60.0, bounds, 0.1) == (
        "right",
        "patrol_right",
        None,
    )
    assert combat.plan(_player(), {"box": [540, 360, 580, 400]}, "right", "patrol_right", 60.0, bounds, 0.2) == (
        "right",
        "patrol_right",
        None,
    )

    # Invalid minimap x, bounds, or timestamps fail closed.
    for bad_x in (float("nan"), float("inf"), float("-inf"), True, None, "60"):
        assert combat.plan(_player(), [_mob(560)], "right", "patrol_right", bad_x, bounds, 1.0) == (
            "stop",
            "position_invalid",
            None,
        )

    for bad_bounds in (
        None,
        SimpleNamespace(patrol_left=40.0),
        SimpleNamespace(patrol_left=100.0, patrol_right=40.0),
        SimpleNamespace(patrol_left=float("nan"), patrol_right=100.0),
        SimpleNamespace(patrol_left=True, patrol_right=100.0),
        SimpleNamespace(left=30.0, patrol_left=40.0, patrol_right=100.0),
        SimpleNamespace(left=50.0, right=110.0, patrol_left=40.0, patrol_right=100.0),
    ):
        assert combat.plan(_player(), [_mob(560)], "right", "patrol_right", 60.0, bad_bounds, 1.0) == (
            "stop",
            "bounds_invalid",
            None,
        )

    for bad_now in (float("nan"), float("inf"), True, None, "1.0"):
        assert combat.plan(_player(), [_mob(560)], "right", "patrol_right", 60.0, bounds, bad_now) == (
            "stop",
            "invalid_time",
            None,
        )

    # Backwards clock fails closed relative to both plan and attack feedback.
    assert combat.plan(_player(), [_mob(560)], "right", "patrol_right", 60.0, bounds, 2.0)[0] == "attack"
    assert combat.plan(_player(), [_mob(560)], "right", "patrol_right", 60.0, bounds, 1.5) == (
        "stop",
        "time_went_backwards",
        None,
    )
    combat.feedback("attack", 5.0)
    assert combat.plan(_player(), [_mob(560)], "right", "patrol_right", 60.0, bounds, 4.0) == (
        "stop",
        "time_went_backwards",
        None,
    )
