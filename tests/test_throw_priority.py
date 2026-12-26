"""Offline checks for independent ranged target and travel permissions."""
from unittest.mock import Mock, call

import pytest
import yaml

from src.decision.loadout import resolve
from src.decision.v09 import ROOT
from src.decision.throw_cone import ThrowCone
from tests.test_trial_buffs import make_actor, tick
from tests.test_v124 import scene
from tools.trial_v14 import variant


@pytest.fixture
def pipe():
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    profile = resolve(base, "assassin", "assassin_main", attack_key="jump+a")
    return variant()[0](profile, (600, 310), Mock(waiting=False), executing=False)


def test_envelope_and_current_evidence(pipe):
    cone = pipe.policy.cone
    assert cone.contains(-249, -70) and cone.contains(373, 65)
    assert cone.contains(20, -20) and not cone.contains(20, 21)
    assert not cone.contains(200, -80) and cone.contains(200, -80, True)
    assert not cone.contains(200, 80, True)
    p = dict(x=220, center_y=100, observed=True, confirmed=True)
    assert cone.targets([p, dict(p, confirmed=False), dict(p, observed=False),
                         dict(p, x=521)], 120, 100, 3, 400) == [p]
    with pytest.raises(ValueError):
        ThrowCone(dict(up_deg=90, down_deg=20, minimum_px=20, jump_lift_px=10))


def sample(pipe, supported, x=800, dy=-65, seq=1, now=1.):
    frame = scene(seq, now, x)
    y = 310-pipe.policy.origin_offset+dy
    src = frame["streams"]["external"]
    src["direct"][0].update(box=[x-10, y-10, x+10, y+10])
    src["density"]["projections"][0].update(feet=y+10, center_y=y, height_ok=False)
    if not supported:
        frame["reference"] = src["density"]["platform"] = None
    pipe.policy.image = None
    return frame


def test_cone_does_not_authorize_travel_or_change_support(pipe):
    import numpy as np
    frame = sample(pipe, True)
    frame["reference"]["right"] = 700
    pipe.policy.image = np.zeros((400,1200,3), np.uint8)
    result = pipe.policy.step(frame, "external")
    assert result["action"] == "attack" and result["target_dx"] == 200
    assert frame["reference"]["right"] == 700
    assert not frame["streams"]["external"]["density"]["projections"][0]["height_ok"]
    clear = scene(2, 1.05)
    assert pipe.policy.step(clear, "external")["reason"] == "recheck_target"


@pytest.mark.parametrize("change,expected", [
    ({}, True), ({"facing":"left"}, False), ({"head_only":True}, False),
    ({"travel":True}, False), ({"reason":"camera_recovery"}, False),
    ({"reason":"late_scan"}, False), ({"phase":"drop"}, False)])
def test_no_ground_requires_matching_current_facing(pipe, change, expected):
    frame = sample(pipe, False)
    pipe.policy.step(frame, "external")
    row = dict(phase="combat", reason="await_support", facing="right", platform=None)
    row.update(change)
    pipe.policy.prioritize(row, 1.)
    assert bool(row.get("stationary")) == expected


def test_expired_or_disappearing_target_never_arms_shot(pipe):
    frame = sample(pipe, False)
    frame["streams"]["external"]["direct"] = []
    pipe.policy.step(frame, "external")
    assert not pipe.policy.shots
    pipe.policy.step(sample(pipe, False, seq=3, now=1.1), "external")
    assert not pipe.policy.shots


def test_stationary_key_only_and_health_priority():
    ex, keys = make_actor("jump+a")
    extra = dict(combat_lock=True, stationary=True, platform=None, hungry=True,
                 position=(200,500), reason="stationary")
    assert tick(ex, .1, **extra, supply="potion_hp") == "potion_hp"
    assert tick(ex, .2, **extra, supply="potion_mp") == "potion_mp"
    keys.reset_mock()
    assert tick(ex, .3, **extra) == "attack"
    assert tick(ex, .4, **extra) == "idle"
    assert keys.mock_calls == [call.key_down("a"),call.key_up("a")]
    ex.guard = lambda: "focus"
    assert tick(ex, 2., **extra) == "focus"
    assert keys.mock_calls.count(call.key_down("a")) == 1


def test_ground_combat_defers_due_buff_and_food():
    ex, keys = make_actor("jump+a")
    tick(ex, 0., combat_lock=True, hungry=True)
    assert tick(ex, .1, combat_lock=True, hungry=True) == "attack"
    assert call.key_down("1") not in keys.mock_calls and call.key_down("5") not in keys.mock_calls
    assert tick(ex, 1., action="wait", eligible=False) == "buff_haste"


def test_hp_lead_and_stop(pipe):
    guard = pipe.supply_guard
    assert guard.hp_heal_pct == 60
    assert guard.evaluate(65, 75, None, 1.) == (None,None)
    assert guard.evaluate(62, 75, None, 1.05) == (None,"potion_hp")
    assert guard.evaluate(62, 75, None, 2.) == (None,None)
    assert guard.evaluate(24, 75, None, 2.1) == ("health",None)


def test_stationary_does_not_bypass_lockout_or_stop():
    ex, keys = make_actor("jump+a")
    assert tick(ex, 0.) == "buff_haste"
    extra = dict(combat_lock=True, stationary=True, platform=None,
                 position=(200, 500), reason="stationary")
    assert tick(ex, .3, **extra) == "buff_recovery"
    assert tick(ex, .9, **extra) == "attack"
    assert tick(ex, 1., **extra) == "idle"
    assert keys.mock_calls.count(call.key_down("a")) == 1
    assert call.key_down("alt") not in keys.mock_calls
    row = ex.latest
    assert ex.apply(row, 1., 18.) == "health"
    keys.release_all.assert_called_once()


def test_ctrl_groundless_cast_never_turns():
    ex, keys = make_actor("ctrl")
    assert tick(ex, 0., combat_lock=True, stationary=True, platform=None,
                position=(200, 500), reason="stationary") == "attack"
    assert keys.mock_calls == [call.key_down("ctrl"), call.key_up("ctrl")]


def test_no_attack_on_expired_input():
    ex, keys = make_actor("jump+a")
    ex.clock.return_value = 2.
    ex.latest = dict(combat_lock=True, stationary=True, phase="combat", facing="right",
                     side="right", position=(200, 500), action="attack", eligible=True,
                     time=0., reason="stationary")
    assert ex.apply(ex.latest, 0., 90) == "discarded"
    keys.key_down.assert_not_called()


def test_low_mp_is_not_starved_by_hp_cooldown(pipe):
    guard = pipe.supply_guard
    assert guard.evaluate(55, 20, None, 0) == (None, "potion_hp")
    guard.mark_sent("potion_hp", 0)
    assert guard.evaluate(55, 20, None, .2) == (None, "potion_mp")
    guard.mark_sent("potion_mp", .2)
    assert guard.evaluate(55, 20, None, .3) == (None, None)
    assert guard.evaluate(55, 20, None, 1.7) == (None, "potion_hp")
    assert guard.evaluate(22, 20, None, 1.8) == ("health", None)
