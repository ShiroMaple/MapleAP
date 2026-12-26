from queue import SimpleQueue

import numpy as np
import pytest

from src.decision.v126 import CrowdPolicy, choose_side
from src.scene.tracker import Settings
from tests import test_v123 as old
from tests.test_v124 import BAR, PROFILE, scene
from tools.trial_v126 import CrowdExecutor


@pytest.fixture
def policy():
    tracker = Settings(**PROFILE["vision"]["detection"]["scene"])
    p = CrowdPolicy(old.Policy(.45, 3, .24, .55, 300, 64, 42), tracker, 22, BAR,
                    SimpleQueue(), labels={}, similarity=.8)
    p.image = np.zeros((400, 1200, 3), np.uint8)
    return p


def test_urgent_contact_but_no_ping_pong(policy):
    policy.facing = "right"
    assert policy.step(scene(1, 1, 420, 770), "external")["side"] == "right"
    urgent = policy.step(scene(2, 1.1, 570, 770), "external")
    assert urgent["two_sided"] and urgent["side"] == "left"
    assert policy.step(scene(3, 1.2, 570, 610), "external")["side"] == "left"
    assert choose_side([dict(x=470, closing=True), dict(x=850)], 600, "right", 42) == "left"


def test_knockback_preserves_side_not_target(policy):
    policy.step(scene(1, 1, 800), "external")
    lost = dict(scene(2, 1.1, 400), reference=None)
    assert policy.step(lost, "external")["action"] == "pause"
    resumed = policy.step(scene(3, 1.3, 510, 780), "external")
    assert resumed["reacquired"] and resumed["side"] == "right"
    empty = policy.step(scene(4, 1.4), "external")
    assert not empty["eligible"] and not empty["side"]


@pytest.mark.parametrize("change", [dict(view="uncertain"), dict(registered=False), dict(seq=4)])
def test_discontinuity_clears_preference(policy, change):
    policy.step(scene(1, 1, 800), "external")
    policy.step(dict(scene(2, 1.1), **change), "external")
    assert policy.memory is None


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setattr(old, "RepeatExecutor", lambda *args, **kw:
                        CrowdExecutor(*args, strikes=SimpleQueue(), **kw))
    ex, now = old.runner()
    ex.cancel.wait = lambda delay: now.__setitem__(0, now[0]+delay)
    ex.last_cast, ex.ready = 0., .85
    def send(at, **options):
        row = dict(world_x=500, world_feet=300, target_dx=-100, facing="right")
        row.update(options)
        return old.submit(ex, now, at, **row)
    return ex, send


def test_turn_during_cooldown_then_only_attack_on_fresh_confirmation(runner):
    ex, send = runner
    assert send(.6) == "idle"
    assert send(.67) == "left"
    assert ex.ready == .85 and ex.processing["turn_lead_ms"] == 180
    assert send(.78, facing="left") == "idle"
    assert send(.86, facing="left") == "attack"
    assert ex.processing["cast_gap_ms"] == 860


@pytest.mark.parametrize("change", [dict(action="pause"), dict(eligible=False), dict(facing=None),
                                    dict(platform=None), dict(focus_evidence="label"),
                                    dict(platform=dict(x=20, left=0, right=900))])
def test_no_speculative_turn(runner, change):
    ex, send = runner
    send(.64)
    send(.72, **change)
    ex.keys.key_down.assert_not_called()


def test_potion_then_recover_without_waiting_for_policy_edge(runner):
    ex, send = runner
    assert send(.88, supply="potion_hp") == "potion_hp"
    assert send(.96) == "idle"
    assert send(1.04) == "left"
    assert send(1.13, facing="left") == "attack"


def test_stop_interrupts_early_turn(runner):
    ex, send = runner
    send(.63)
    ex.guard = lambda: "hotkey"
    assert send(.7) == "hotkey"
    ex.keys.key_down.assert_not_called()


def test_no_repeated_preparation_while_waiting_for_turn(runner):
    ex, send = runner
    send(.62)
    assert send(.69) == "left"
    for at in (.8, .92, 1.05, 1.2):
        send(at)
    assert ex.keys.key_down.call_count == 1


def test_recovered_facing_breaks_tie_after_hit(policy):
    policy.step(scene(1, 1., 800), "external")
    policy.step(dict(scene(2, 1.1), reference=None), "external")
    policy.facing = "left"
    row = policy.step(scene(3, 1.2, 570, 625), "external")
    assert row["reacquired"] and row["two_sided"] and row["side"] == "left"


def test_other_floor_discards_previous_direction(policy):
    policy.step(scene(1, 1., 800), "external")
    row = policy.step(dict(scene(2, 1.1, 490, 780), offset=(0, 90)), "external")
    assert not row["reacquired"] and row["side"] == "left"


def test_one_frame_crowd_reversal_does_not_turn(runner):
    ex, send = runner
    assert send(.9, action="attack", two_sided=True) == "idle"
    assert ex.processing["reason"] == "confirm_crowd_side"
    ex.keys.key_down.assert_not_called()
    assert send(.99, two_sided=True) == "left"
    assert send(1.10, two_sided=True, facing="left") == "attack"
