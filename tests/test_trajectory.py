from queue import SimpleQueue
from unittest.mock import Mock, call, patch

import pytest

from src.decision.shot_feedback import Attempt
from src.scene.surface import Surface
from tests.test_throw_priority import pipe
from tests.test_trial_buffs import make_actor


@pytest.mark.parametrize("interrupt", [None, "focus", "hotkey", "health", "potion_hp",
                                       "potion_mp", "travel", "stale", "timeout"])
def test_high_jump_uses_timer_and_preserves_interlocks(interrupt):
    ex, keys = make_actor("jump+a")
    row = dict(phase="combat", action="attack", facing="right", side="right", time=0.,
               eligible=True, platform=dict(left=0, right=1000, x=500), throw_mode="high")
    ex.latest = ex.processing = row

    def advance(delay):
        if ex.clock.return_value:
            return
        assert .310 <= delay <= .340
        ex.clock.return_value = .41 if interrupt == "timeout" else delay
        fresh = dict(phase="combat", action="pause", reason="await_support",
                     eligible=False, facing=None, platform=None, side=None, time=delay-.06)
        if interrupt in ("focus", "hotkey"):
            ex.guard = lambda: interrupt
        if interrupt == "health":
            ex.halt("health")
        if interrupt == "travel":
            fresh["travel"] = True
        if interrupt in ("potion_hp", "potion_mp"):
            fresh["supply"] = interrupt
        if interrupt != "stale":
            ex.publish(fresh, Mock())

    ex.cancel.wait.side_effect = advance
    result = ex.tap("attack", .05, 0.)
    assert call.key_up("alt") in keys.mock_calls and not ex.timing_jump
    if interrupt:
        assert result != "attack" and call.key_down("a") not in keys.mock_calls
    else:
        assert result == "attack" and 310 <= row["apex_elapsed_ms"] <= 340
        assert keys.mock_calls == [call.key_down("alt"), call.key_down("a"),
                                   call.key_up("a"), call.key_up("alt")]


@pytest.mark.parametrize("mode,limits", [("normal", (15, 35, 25)), ("high", (310, 340, 325))])
def test_independent_jitter_per_jump(mode, limits):
    ex, _ = make_actor("jump+a")
    ex.latest = ex.processing = dict(phase="combat", action="attack", facing="left",
                                    side="left", time=0., platform=True, throw_mode=mode)
    with patch("src.decision.loadout.random.triangular", side_effect=limits[:2]) as draw:
        for expected in limits[:2]:
            assert ex.tap("attack", .05, 0.) == "attack"
            assert ex.processing["jump_delay_ms"] == expected
        assert draw.call_args_list == [call(*limits)] * 2


def test_two_unconfirmed_hits_change_tactics_and_late_damage_resets(pipe):
    policy = pipe.policy
    policy.surface = Surface(0, 900, 390, 470, 520, 56)
    f = policy.feedback
    f.events = SimpleQueue()
    point = dict(x=180, center_y=490, feet=510)

    def choose():
        policy.reset_shots()
        if policy.terrain_mode(point, "mob", -360, -34, (0, 0), True):
            return policy.modes[-360, -34][0]
        return policy.rejected[0][-1]

    def shoot(at, mode, visible=True):
        f.events.put(Attempt("mob", 180, 510, mode, at, 1.))
        f.update(at+.7, None, (0, 0), {(180, 510): "mob"} if visible else {})

    assert choose() == "normal"
    shoot(0., "normal", False)
    assert f.attempts[0].misses == 0
    shoot(1., "normal")
    assert choose() == "normal"
    shoot(2., "normal")
    assert choose() == "high"
    shoot(3., "high")
    assert choose() == "high"
    shoot(4., "high")
    assert choose() == "retry_later" and policy.reposition == "left"
    with patch.object(f, "health", return_value=.6):
        f.update(4.8, None, (0, 0), {(180, 510): "mob"})
    assert choose() == "normal"


def test_underground_exclusion_ends_as_soon_as_bat_emerges(pipe):
    policy = pipe.policy
    policy.surface = Surface(0, 900, 390, 470, 520, 56)
    bat = dict(x=860, center_y=610, feet=627)
    assert not policy.terrain_mode(bat, "bat", 320, 64, (0, 0), True)
    assert policy.rejected[-1][-1] == "buried" and policy.reposition is None
    policy.reset_shots()
    bat.update(center_y=560, feet=577)
    assert policy.terrain_mode(bat, "bat", 320, 14, (0, 0), True)
    assert policy.modes[320, 14][0] == "normal"


def test_ctrl_cannot_authorize_a_high_throw(pipe):
    policy = pipe.policy
    policy.jumping = False
    policy.surface = Surface(0, 900, 390, 470, 520, 56)
    mob = dict(x=180, center_y=495, feet=515)
    assert not policy.terrain_mode(mob, "mob", -360, -51, (0, 0), True)
    assert policy.rejected[-1][-1] == "blocked"
