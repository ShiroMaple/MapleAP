"""Upper-terrace targeting for the Assassin job."""
import numpy as np
import pytest

from tests.test_throw_priority import pipe, sample as scene_sample


def sample(pipe, *args, **kwargs):
    scene = scene_sample(pipe, *args, **kwargs)
    pipe.policy.image = np.zeros((400, 1200, 3), np.uint8)
    return scene


@pytest.mark.parametrize("distance", [105, 220, 391])
def test_confirmed_upper_target_prefers_apex_even_outside_low_cone(pipe, distance):
    policy = pipe.policy
    scene = sample(pipe, True, x=600 + distance, dy=-63)
    policy.step(scene, "external")
    mode, aim, *_ = policy.modes[distance, -63]
    assert mode == "high"
    row = dict(phase="combat", platform=scene["reference"], eligible=True,
               target_dx=distance, facing="right", action="attack")
    policy.prioritize(row, 1.)
    assert row["throw_mode"] == "high" and row["aim"] == aim


def test_high_mode_does_not_apply_to_level_target_or_ground_attack(pipe):
    policy = pipe.policy
    for i, (dy, jump) in enumerate(((0, True), (-63, False)), 1):
        policy.jumping = jump
        policy.step(sample(pipe, True, dy=dy, seq=i, now=i*.1), "external")
        assert policy.modes[200, dy][0] == "normal"


@pytest.mark.parametrize("evidence,grounded,expected", [
    ("direct", True, True), ("predicted", True, False),
    ("bar", True, False), ("direct", False, False),
])
def test_local_throw_requires_same_visible_target_and_support(pipe, evidence, grounded, expected):
    policy = pipe.policy
    scene = sample(pipe, True, dy=-63)
    policy.step(scene, "external")
    species = scene["streams"]["external"]["direct"][0]["species"]
    row = dict(platform=scene["reference"] if grounded else None, stationary=True,
               target_dx=200, target_dy=-63, target_species=species, inference=dict(evidence=evidence))
    policy.local_apex(row)
    assert bool(row.get("throw_mode") == "high") == expected
    assert row["stationary"] is not expected


def test_local_apex_requires_matching_live_box_when_projection_lags(pipe):
    policy = pipe.policy
    policy.image = np.zeros((400, 1200, 3), np.uint8)
    origin = 310 - policy.origin_offset
    row = dict(platform=dict(x=600, feet=300), position=(600, 310), stationary=True,
               target_dx=150, target_dy=-52, target_species="dark_stump",
               inference=dict(evidence="direct"))
    hit = dict(species="dark_stump", box=[720, origin - 77, 780, origin - 27])
    policy.local_apex(row, [dict(hit, species="fire_boar")])
    assert row["stationary"]
    policy.local_apex(row, [hit], (10, 0))
    assert not row["stationary"] and row["throw_mode"] == "high"
    assert row["aim"][1] == 740


def test_occluded_upper_target_does_not_fall_back_to_ground_cast(pipe):
    policy = pipe.policy
    scene = sample(pipe, True, dy=-63)
    policy.step(scene, "external")
    species = scene["streams"]["external"]["direct"][0]["species"]
    row = dict(position=scene["player"]["screen"], stationary=True, action="attack",
               target_species=species, target_dx=200, target_dy=-63)
    assert policy.obstructed_fallback(row, scene["offset"], 1.2)
    assert not policy.obstructed_fallback(dict(row, target_dy=3), scene["offset"], 1.2)
    assert not policy.obstructed_fallback(dict(row, stationary=False), scene["offset"], 1.2)
    assert not policy.obstructed_fallback(row, scene["offset"], 2.)


def test_apex_lift_does_not_extend_floor_limit(pipe):
    policy = pipe.policy
    scene = sample(pipe, True, x=991, dy=-226)
    src = scene["streams"]["external"]
    feet = 310 - policy.plate_offset
    bottom = feet - 234
    src["density"]["projections"][0]["feet"] = bottom
    src["direct"][0]["box"][3] = bottom
    assert policy.cone.contains(391, -226 + policy.terrain["apex_lift_px"])
    assert policy.cone.allows_floor(feet, feet - 220)
    assert not policy.cone.allows_floor(feet, bottom)
    policy.step(scene, "external")
    assert not policy.shots and not policy.modes
    assert src["density"]["projections"]  # perception stays intact
