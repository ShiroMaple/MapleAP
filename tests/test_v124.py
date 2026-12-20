from queue import SimpleQueue
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from src.decision.scene_policy import Policy, ScenePolicy
from src.decision.v09 import ROOT
from src.decision.v124 import FocusPolicy, Strike
from src.scene.tracker import Settings
from src.vision.combat_bars import find_bars
from tests import test_v123 as previous
from tools.trial_v124 import FocusExecutor

BASE = ROOT / "config/profiles"
PROFILE = yaml.safe_load((BASE / "mscw_classic.yaml").read_text())
BAR = yaml.safe_load((BASE / "mscw_classic/v124.yaml").read_text())["bar"]
MOB = "green_mushroom"


@pytest.fixture
def policy():
    tracker = Settings(**PROFILE["vision"]["detection"]["scene"])
    p = FocusPolicy(Policy(.45, 3, .24, .25, 300, 64, 42), tracker, 22, BAR, SimpleQueue())
    p.image = np.zeros((400, 1200, 3), np.uint8)
    return p


def bar(image, x=800, fill=23):
    patch = image[215:223, x-25:x+25]
    patch[:] = 255
    patch[1:-1, 1:-1] = 0
    patch[2:-2, 2:2+fill] = (0, 200, 0)


def scene(seq, time, *targets, shift=0):
    direct = [dict(species=MOB, box=[x-10, 270, x+10, 300]) for x in targets]
    points = [dict(x=x, feet=300, observed=True, confirmed=True, height_ok=True) for x in targets]
    return dict(seq=seq, captured=time, offset=(shift, 0), registered=True, view="stable",
                reference=dict(x=600, feet=300, left=0, right=1150),
                player=dict(state="still", screen=(600, 310), velocity=None),
                streams=dict(external=dict(direct=direct, tracks=[],
                                           density=dict(platform={}, projections=points))))


def test_wounded_target_over_opposite_approach_then_reacquire(policy):
    old = ScenePolicy(policy.cfg)
    policy.strikes.put(Strike(MOB, 800, 300, 1.))
    bar(policy.image)
    for i in range(1, 7):
        frame = scene(i, 1+i*.1, 33)
        control = old.step(frame, "external")
        result = policy.step(frame, "external")
        assert result["reason"] == "await_target" and not result["eligible"]
        assert result["side"] is None and result["bar_fraction"] == .5
    assert control["action"] == "left"
    # Another confirmed mob is closer and in range. Camera has moved 60px.
    policy.image.fill(0)
    frame = scene(7, 1.7, 480, 860, shift=60)
    choice = policy.step(frame, "external")
    assert choice["action"] == "attack" and choice["target_dx"] == 260


def test_no_lock_from_bar_alone_or_expired_strike(policy):
    bar(policy.image)
    assert policy.step(scene(1, 1., 320), "external")["action"] == "attack"
    policy.strikes.put(Strike(MOB, 800, 300, 1.))
    for i in range(2, 11):
        choice = policy.step(scene(i, .8+i*.2, 320), "external")
    assert policy.focus is None and choice["target_dx"] == -280


@pytest.mark.parametrize("fill", [0, 46])
def test_full_and_depleted_bars_do_not_prolong_focus(policy, fill):
    bar(policy.image, fill=fill)
    assert not find_bars(policy.image, 300, BAR)
    policy.strikes.put(Strike(MOB, 800, 300, 1.))
    assert policy.step(scene(1, 1.1, 320), "external")["reason"] == "await_target"
    assert policy.step(scene(2, 1.3, 320), "external")["side"] is None
    assert policy.step(scene(3, 1.4, 320), "external")["side"] == "left"


def test_contact_overrides_focus(policy):
    policy.strikes.put(Strike(MOB, 800, 300, 1.))
    bar(policy.image)
    choice = policy.step(scene(1, 1.1, 580, 800), "external")
    assert choice["target_dx"] == -20 and choice["focus_evidence"] == "contact"


def test_prediction_only_postpones_target_change(policy):
    policy.strikes.put(Strike(MOB, 800, 300, 1.))
    frame = scene(1, 1.4, 320)
    frame["streams"]["external"]["tracks"].append(
        dict(species=MOB, box=[790, 270, 810, 300], observed=False))
    choice = policy.step(frame, "external")
    assert choice["focus_evidence"] == "memory" and not choice["eligible"]
    assert policy.step(scene(2, 1.5, 320), "external")["target_dx"] == -280


@pytest.mark.parametrize("x", [600, 899, 930])
def test_unattackable_match_does_not_block_other_mob(policy, x):
    policy.strikes.put(Strike(MOB, x, 300, 1.))
    choice = policy.step(scene(1, 1.1, 320, x), "external")
    assert choice["target_dx"] == -280 and policy.focus is None


@pytest.mark.parametrize("change", [dict(view="uncertain"), dict(registered=False),
                                    dict(offset=(0, 80)), dict(seq=3)])
def test_broken_scene_cancels_focus(policy, change):
    policy.step(scene(1, .95), "external")
    policy.strikes.put(Strike(MOB, 800, 300, 1.))
    frame = scene(2, 1.1)
    frame.update(change)
    policy.step(frame, "external")
    assert policy.focus is None


def test_feedback_only_on_executed_attack(monkeypatch):
    strikes = SimpleQueue()
    monkeypatch.setattr(previous, "RepeatExecutor",
                        lambda *args, **kw: FocusExecutor(*args, strikes=strikes, **kw))
    executor, now = previous.runner()
    assert previous.submit(executor, now, 0, action="attack") == "aligned"
    assert strikes.empty()
    assert previous.submit(executor, now, .1, world_x=600, world_feet=300, target_dx=-200) == "attack"
    assert strikes.get_nowait() == Strike(MOB, 400, 300, executor.last_press)
    row = previous.frame(.2, eligible=False, side=None, reason="await_target")
    executor.publish(row, Mock())
    assert executor.apply(row, .2, 90) == "idle"
    assert strikes.empty()
    assert executor.keys.key_down.call_count == executor.keys.key_up.call_count == 1
