"""Interleave an early potion notice and a final map veto with real V15 mock pulses."""
from unittest.mock import Mock, call

import pytest
import yaml

from src.decision.loadout import resolve
from src.decision.scene_loop import IntentQueue
from src.decision.v09 import ROOT, command
from tests.test_close_throw import _row
from tests.test_repeat_throw import fire
from tests.test_v15 import run_pair


@pytest.fixture
def actor():
    raw = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf8"))
    profile = resolve(raw, "assassin", attack_key="jump+" + raw["keybindings"]["attack"])
    pipe, ex, _keys = run_pair(profile)
    ex.supply_guard = pipe.supply_guard
    return ex


def _apply(ex, queue, row):
    ex.publish(row, queue)
    return ex.apply(queue.get_nowait(), row["time"], 90.)


def _veto(ex, queue, kind):
    at = ex.clock.return_value + .001
    ex.clock.return_value = at
    ex.yield_to_supply(kind, at)
    assert ex.latest["reason"] == "supply_review"
    assert ex.burst_anchor is ex.pending is ex.candidate is ex.previous is ex.prepared_for is None
    review = dict(time=at, hp=90., phase="combat", **command("pause", "map_review"))
    ex.publish(review, queue)
    assert ex.latest is review


def _check_review(ex, queue):
    review = queue.get_nowait()
    assert ex.apply(review, review["time"], review["hp"]) == "map_review"
    assert ex.supply_guard.hp_sent == ex.supply_guard.mp_sent == 0
    assert ex.burst_anchor is ex.pending is ex.candidate is ex.previous is ex.prepared_for is None
    ex.cancel.wait.side_effect = None


def _throw():
    return _row(1., action="attack", reason="direct", side="right", eligible=True,
                close_throw=True, throw_mode="normal", combat_lock=True)


@pytest.mark.parametrize("kind", ["potion_hp", "potion_mp"])
def test_attack_already_down_keeps_receipt_and_cooldown_but_not_launch_area(actor, kind):
    queue, row = IntentQueue(), _throw()

    def during_pulse(seconds):
        if "attack_press_time" not in row:
            actor.clock.return_value += seconds
            return
        assert actor.active == "attack" and actor.timing_jump
        _veto(actor, queue, kind)
        assert actor.cancel.is_set()

    actor.cancel.wait.side_effect = during_pulse
    assert _apply(actor, queue, row) == "attack"
    pressed = row["attack_press_time"]
    assert row["jump_press_time"] <= pressed < actor.latest["time"]
    assert row["pressed_action"] == "attack" and row["cast_mode"] == "low"
    assert actor.last_cast == actor.last_press == pressed
    jump, attack = actor.travel["jump"], actor.bindings["attack"]
    assert actor.keys.mock_calls == [
        call.key_down(jump), call.key_down(attack), call.key_up(attack), call.key_up(jump)]
    _check_review(actor, queue)
    assert actor.last_cast == pressed and actor.ready == pytest.approx(pressed+actor.repeat_sec)
    actor.keys.reset_mock()
    assert not fire(actor).get("continued_throw")
    assert actor.keys.key_down.call_args_list == [call(attack)]


@pytest.mark.parametrize("prepare", [True, False], ids=["during-cooldown", "ordinary-turn"])
def test_real_turn_cannot_rearm_an_interrupted_attack(actor, prepare):
    queue = IntentQueue()
    options = dict(reason="direct", side="left", facing="right", eligible=True, combat_lock=True)
    if prepare:
        actor.ready = actor.clock.return_value + actor.cfg.grace / 2
        actor.last_cast = actor.ready - actor.repeat_sec
        assert _apply(actor, queue, _row(.96, action="wait", **options)) == "idle"
        assert actor.candidate == ("left", .96)
    row = _row(1., action="wait" if prepare else "attack", **options)

    def during_turn(_duration):
        assert actor.active == "left"
        _veto(actor, queue, "potion_hp")
        assert actor.cancel.is_set()

    actor.cancel.wait.side_effect = during_turn
    assert _apply(actor, queue, row) == "left"
    assert actor.turn_done == actor.clock.return_value and row["pressed_action"] == "left"
    assert actor.keys.mock_calls == [call.key_down(actor.bindings["left"]), call.key_up(actor.bindings["left"])]
    assert actor.pending is actor.prepared_for is None
    _check_review(actor, queue)


def test_supply_after_release_still_revokes_context_without_a_cancel_flag(actor):
    queue, row = IntentQueue(), _throw()

    def after_release(sample):
        assert sample == (row, row["attack_press_time"])
        assert actor.active is None and not actor.timing_jump
        _veto(actor, queue, "potion_mp")
        assert not actor.cancel.is_set()

    actor.strike_samples = Mock()
    actor.strike_samples.append.side_effect = after_release
    assert _apply(actor, queue, row) == "attack"
    assert actor.last_cast == row["attack_press_time"]
    _check_review(actor, queue)


def test_notice_before_attack_does_not_claim_a_cast(actor):
    queue, row = IntentQueue(), _throw()
    actor.cancel.wait.side_effect = lambda _: _veto(actor, queue, "potion_hp")
    assert _apply(actor, queue, row) == "discarded"
    assert row["combo_cancel_reason"] == "potion_hp" and "attack_press_time" not in row
    assert actor.last_cast is actor.last_press is None
    jump = actor.travel["jump"]
    assert actor.keys.mock_calls == [call.key_down(jump), call.key_up(jump)]
    _check_review(actor, queue)


def test_unrelated_newer_combat_frame_does_not_invalidate_launch_area(actor):
    queue, row = IntentQueue(), _throw()
    fresh = dict(_throw(), time=actor.clock.return_value+.001)

    def during_pulse(seconds):
        if "attack_press_time" in row:
            actor.clock.return_value = fresh["time"]
            actor.publish(fresh, queue)

    actor.cancel.wait.side_effect = during_pulse
    assert _apply(actor, queue, row) == "attack"
    assert actor.latest is fresh and actor.burst_anchor
    actor.cancel.wait.side_effect = None
    assert fire(actor).get("continued_throw")


def test_preemption_during_repeat_knockback_check_never_uses_a_removed_anchor(actor, monkeypatch):
    queue = IntentQueue()
    assert _apply(actor, queue, _throw()) == "attack"
    actor.keys.reset_mock()
    actor.clock.return_value = actor.ready + .01
    row = _row(actor.ready, action="attack", reason="stationary", side="right", eligible=True,
               stationary=True, throw_mode="normal", target_dy=0., combat_lock=True,
               inference={"evidence": "direct"})
    row["platform"] = None
    original = actor._continue_low_throw

    def interrupt_after_check(item, now):
        assert original(item, now)
        _veto(actor, queue, "potion_hp")
        return True

    monkeypatch.setattr(actor, "_continue_low_throw", interrupt_after_check)
    assert _apply(actor, queue, row) in ("idle", "superseded")
    assert not actor.keys.mock_calls
    _check_review(actor, queue)


def test_notice_while_validating_a_prepared_turn_cannot_restore_candidate(actor):
    queue = IntentQueue()

    class DelayedObservation(dict):
        checking = False

        def __getitem__(self, key):
            if self.checking and key == "action":
                # Simulate a context switch after the initial latest-row test
                # and before the candidate is stored and the tap rechecks.
                self.checking = False
                _veto(actor, queue, "potion_mp")
            return super().__getitem__(key)

    row = DelayedObservation(_row(1., action="wait", reason="cooldown", side="left", facing="right",
                                  eligible=True, combat_lock=True))
    actor.candidate = ("left", .96)
    actor.publish(row, queue)
    row.checking = True
    assert actor.apply(queue.get_nowait(), row["time"], 90.) == "superseded"
    assert not actor.keys.mock_calls
    _check_review(actor, queue)
