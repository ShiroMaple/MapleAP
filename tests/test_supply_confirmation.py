"""Deterministic interleavings at the final V15 potion dispatch boundary."""
from unittest.mock import Mock, call

import pytest
import yaml

from src.decision.loadout import input_timing, resolve
from src.decision.patrol_options import executor_bindings
from src.decision.scene_loop import IntentQueue
from src.decision.v09 import ROOT, command
from tools import trial_v15


@pytest.fixture(scope="module")
def profile():
    raw = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf8"))
    return resolve(raw, "assassin", attack_key="jump+" + raw["keybindings"]["attack"])


@pytest.fixture(params=[trial_v15.variant, trial_v15.stationary_variant], ids=["patrol", "stationary"])
def actor(profile, request):
    # Keep the actual V15 inheritance chain and share the planner's guard.
    make_pipe, make_actor, _ = request.param()
    pipe = make_pipe(profile, None, Mock(waiting=False), executing=False, floor_strategy="same")
    guard = pipe.supply_guard
    executor = make_actor(
        Mock(), executor_bindings(profile), input_timing(profile, {}), pipe.policy.cfg,
        Mock(return_value=None), 100., guard.hp_stop_pct, clock=Mock(return_value=1.),
        cfg=pipe.cfg, supply_keys=pipe.v10_cfg["keybindings"], supply_guard=guard,
        supply_pulse=pipe.v10_cfg["supply"]["pulse_sec"],
    )
    executor.cancel.wait = Mock()
    return executor


def _intent(actor, at, kind="potion_hp"):
    guard = actor.supply_guard
    if kind == "potion_hp":
        hp, mp = (guard.hp_stop_pct + guard.hp_heal_pct) / 2, 100.
    else:
        hp, mp = 100., guard.mp_heal_pct / 2
    assert guard.evaluate(hp, mp, None, at) == (None, kind)
    return dict(time=at, phase="combat", hp=hp, mp=mp, supply=kind, **command("wait", "empty"))


def _apply(actor, row, now):
    actor.clock.return_value = now
    return actor.apply(row, row["time"], row["hp"])


def _state(actor):
    guard = actor.supply_guard
    return guard.next_hp_at, guard.next_mp_at, guard.hp_sent, guard.mp_sent


def _no_receipt(row):
    assert "supply_pressed" not in row and "supply_press_time" not in row


@pytest.mark.parametrize("kind", ["potion_hp", "potion_mp"])
@pytest.mark.parametrize("reason", ["global_stop", "focus"])
def test_stop_during_hold_keeps_own_receipt_and_stop_reason(actor, kind, reason):
    queue = IntentQueue()
    row = _intent(actor, 1., kind)
    actor.publish(row, queue)
    pressed = 1.01
    # A coarse clock can return the same timestamp as the preceding action.
    actor.last_press = pressed
    later = dict(row, time=1.02)

    def stop_after_key_down(_duration):
        assert row["supply_pressed"] == kind and row["supply_press_time"] == pressed
        actor.publish(later, queue)
        actor.halt(reason)

    actor.cancel.wait.side_effect = stop_after_key_down
    assert _apply(actor, queue.get_nowait(), pressed) == reason
    assert actor.stopped.is_set() and actor.reason == reason
    assert row["supply_pressed"] == kind and row["supply_press_time"] == pressed
    _no_receipt(later)
    assert _state(actor)[2:] == ((1, 0) if kind == "potion_hp" else (0, 1))
    key = actor.supply_keys[kind]
    actor.keys.key_down.assert_called_once_with(key)
    actor.keys.key_up.assert_called_once_with(key)
    actor.keys.release_all.assert_called_once_with()


def test_failed_key_down_does_not_claim_dispatch(actor):
    row = _intent(actor, 1.)
    actor.publish(row, IntentQueue())
    actor.keys.key_down.side_effect = RuntimeError("key down failed")
    before = _state(actor)
    assert _apply(actor, row, 1.01) == "input_error"
    assert actor.stopped.is_set()
    actor.keys.key_down.assert_called_once()
    actor.keys.release_all.assert_called_once_with()
    _no_receipt(row)
    assert actor.last_press is None and actor.active is None
    assert _state(actor) == before
    actor.cancel.wait.assert_not_called()


class _Input:
    def __init__(self, succeeds):
        self.succeeds = succeeds
        self.attempt = Mock()
        self.fallback = Mock()
        self.key_up = Mock()
        self.release_all = Mock()


class _CheckedWindows(_Input):
    def key_down(self, key):
        self.fallback(key)
        self.try_key_down(key)

    def try_key_down(self, key):
        self.attempt(key)
        return self.succeeds


class _CheckedMac(_Input):
    def key_down(self, key):
        self.fallback(key)
        try:
            self.checked_key_down(key)
        except RuntimeError:
            pass

    def checked_key_down(self, key):
        self.attempt(key)
        if not self.succeeds:
            raise RuntimeError("blocked")


@pytest.mark.parametrize("backend", [_CheckedWindows, _CheckedMac])
@pytest.mark.parametrize("succeeds", [True, False])
def test_checked_backend_sends_once_and_stops_on_refusal(actor, backend, succeeds):
    keys = actor.keys = backend(succeeds)
    row = _intent(actor, 1.)
    actor.publish(row, IntentQueue())
    before = _state(actor)
    key = actor.supply_keys["potion_hp"]
    result = _apply(actor, row, 1.01)
    keys.attempt.assert_called_once_with(key)
    keys.fallback.assert_not_called()
    if succeeds:
        assert result == row["supply_pressed"] == "potion_hp"
        assert row["supply_press_time"] == 1.01 and actor.supply_guard.hp_sent == 1
        keys.key_up.assert_called_once_with(key)
        keys.release_all.assert_not_called()
    else:
        assert result == actor.reason == "input_error" and actor.stopped.is_set()
        assert _state(actor) == before and actor.last_press is actor.active is None
        _no_receipt(row)
        keys.release_all.assert_called_once_with()
        actor.cancel.wait.assert_not_called()


@pytest.mark.parametrize("wrapper", ["subclass", "proxy", "instance"])
def test_checked_backend_keeps_key_down_interlocks(actor, wrapper):
    class Guarded(_CheckedWindows):
        def key_down(self, key):
            self.fallback(key)
            return False

    class Proxy:
        def __init__(self, sender):
            self.sender = sender

        def key_down(self, key):
            self.sender.fallback(key)
            return False

        def __getattr__(self, name):
            return getattr(self.sender, name)

    keys = Guarded(True) if wrapper == "subclass" else _CheckedWindows(True)
    if wrapper == "instance":
        keys.fallback.return_value = False
        keys.key_down = keys.fallback
    actor.keys = Proxy(keys) if wrapper == "proxy" else keys
    row = _intent(actor, 1.)
    actor.publish(row, IntentQueue())
    assert _apply(actor, row, 1.01) == "input_error"
    keys.fallback.assert_called_once_with(actor.supply_keys["potion_hp"])
    keys.attempt.assert_not_called()
    keys.release_all.assert_called_once_with()
    _no_receipt(row)


def test_legacy_direct_tap_does_not_require_receipt(actor):
    assert actor.supply_tap("potion_hp", 1.) == "potion_hp"
    assert actor.last_press == 1. and _state(actor)[2:] == (1, 0)


@pytest.mark.parametrize("kind", ["potion_hp", "potion_mp"])
def test_adjacent_frames_decided_before_first_key_down_cannot_double_dose(actor, kind):
    queue = IntentQueue()
    actor.publish(_intent(actor, 1., kind), queue)
    first = queue.get_nowait()
    # The next decision can finish while the input thread owns the previous row.
    second = _intent(actor, 1.01, kind)
    assert _apply(actor, first, 1.02) == kind
    assert first["supply_pressed"] == kind and first["supply_press_time"] == 1.02
    sent = _state(actor)
    actor.publish(second, queue)
    assert _apply(actor, queue.get_nowait(), 1.04) == "supply_cooldown"
    _no_receipt(second)
    assert _state(actor) == sent
    key = actor.supply_keys[kind]
    assert actor.keys.mock_calls == [call.key_down(key), call.key_up(key)]


def test_warning_releases_only_movement_before_full_dispatch(actor):
    queue = IntentQueue()
    actor.held = actor.active = "left"
    actor.press_row, actor.until = {}, 1.12
    actor.pending = ("left", 1.)
    before = _state(actor)
    row = _intent(actor, 1.)
    actor.yield_to_supply("potion_hp", 1.)
    assert actor.held is actor.pending is None
    assert actor.press_row["release_reason"] == "supply_review"
    assert actor.keys.mock_calls == [call.key_up(actor.bindings["left"])]
    assert _state(actor) == before and queue.empty()
    actor.publish(row, queue)
    actor.yield_to_supply("potion_hp", 1.)
    assert actor.latest is row
    assert _apply(actor, queue.get_nowait(), 1.01) == "potion_hp"
    assert actor.supply_guard.hp_sent == 1


def test_early_notice_interrupts_combo_but_does_not_bypass_review(actor):
    queue = IntentQueue()
    actor.publish(_intent(actor, 1.), queue)
    old = queue.get_nowait()
    actor.timing_jump = True
    actor.yield_to_supply("potion_mp", 1.01)
    assert actor.cancel.is_set()
    assert actor._combo_cancel_reason == "potion_mp"
    actor.timing_jump = False
    before = _state(actor)
    assert _apply(actor, old, 1.02) == "superseded"
    review = dict(time=1.01, hp=old["hp"], phase="combat", **command("pause", "map_review"))
    actor.publish(review, queue)
    assert _apply(actor, queue.get_nowait(), 1.03) == "map_review"
    assert not actor.keys.mock_calls and _state(actor) == before


def test_early_notice_cannot_hide_stop_or_invalid_hp(actor):
    old = _intent(actor, 1.)
    actor.yield_to_supply("potion_hp", 1.01)
    assert actor.apply(old, 1., actor.hp_min) == "health"
    assert actor.stopped.is_set()
    assert actor.keys.mock_calls == [call.release_all()]


def test_map_review_supersedes_an_already_dequeued_potion(actor):
    queue = IntentQueue()
    actor.publish(_intent(actor, 1.), queue)
    old = queue.get_nowait()
    review = dict(time=1.01, hp=old["hp"], phase="combat", **command("pause", "map_review"))
    actor.publish(review, queue)
    before = _state(actor)
    assert _apply(actor, old, 1.02) == "superseded"
    assert _apply(actor, queue.get_nowait(), 1.03) == "map_review"
    assert _state(actor) == before
    assert not actor.keys.mock_calls


def test_waiting_in_queue_does_not_make_a_cooldown_frame_fresh(actor):
    queue = IntentQueue()
    actor.publish(_intent(actor, 1.), queue)
    first = queue.get_nowait()
    assert _apply(actor, first, 1.02) == "potion_hp"
    before = _state(actor)
    ready = actor.supply_guard.next_hp_at
    # Inject an otherwise valid intent just inside the cooldown. At dispatch
    # both the cooldown and the ordinary age test would pass on wall time alone.
    captured = ready - actor.cfg.grace / 4
    copied = dict(first, time=captured)
    actor.publish(copied, queue)
    assert _apply(actor, queue.get_nowait(), ready + actor.cfg.grace / 4) == "supply_cooldown"
    _no_receipt(copied)
    assert _state(actor) == before
    assert actor.keys.key_down.call_count == 1
    actor.publish(_intent(actor, ready + actor.cfg.grace / 2), queue)
    assert _apply(actor, queue.get_nowait(), ready + actor.cfg.grace * .75) == "potion_hp"
    assert actor.keys.key_down.call_count == actor.supply_guard.hp_sent == 2


@pytest.mark.parametrize("offset", [None, 0, -1], ids=["missing", "cutoff", "below"])
def test_queued_potion_still_checks_final_health_with_macros_disabled(actor, offset):
    assert actor.macro is None
    row = _intent(actor, 1.)
    row["hp"] = None if offset is None else actor.hp_min + offset
    actor.publish(row, IntentQueue())
    before = _state(actor)
    assert _apply(actor, row, 1.01) == "health"
    assert actor.reason == "health" and actor.stopped.is_set()
    assert actor.keys.mock_calls == [call.release_all()]
    assert _state(actor) == before


@pytest.mark.parametrize("reason", ["focus", "global_stop", "interlock"])
def test_stop_or_focus_loss_wins_before_dispatch(actor, reason):
    queue = IntentQueue()
    actor.publish(_intent(actor, 1.), queue)
    row = queue.get_nowait()
    actor.guard.return_value = reason
    before = _state(actor)
    assert _apply(actor, row, 1.01) == reason
    _no_receipt(row)
    assert actor.reason == reason and actor.stopped.is_set()
    assert actor.keys.mock_calls == [call.release_all()]
    assert _state(actor) == before


def test_latched_manual_stop_wins_over_expiry_even_after_dequeue(actor):
    queue = IntentQueue()
    actor.publish(_intent(actor, 1.), queue)
    row = queue.get_nowait()
    before = _state(actor)
    actor.halt("manual")
    assert _apply(actor, row, 1. + actor.cfg.grace + .01) == "manual"
    assert actor.stopped.is_set() and actor.reason == "manual"
    assert actor.keys.mock_calls == [call.release_all()]
    assert _state(actor) == before


def test_expired_intent_does_not_start_cooldown_and_fresh_intent_can_fire(actor):
    queue = IntentQueue()
    actor.publish(_intent(actor, 1.), queue)
    before = _state(actor)
    now = 1. + actor.cfg.grace + .01
    assert _apply(actor, queue.get_nowait(), now) == "supply_discarded"
    assert not actor.keys.mock_calls and _state(actor) == before
    actor.publish(_intent(actor, now + .01), queue)
    pressed = now + .02
    assert _apply(actor, queue.get_nowait(), pressed) == "potion_hp"
    key = actor.supply_keys["potion_hp"]
    assert actor.keys.mock_calls == [call.key_down(key), call.key_up(key)]
    assert _state(actor) == (pressed + actor.supply_guard.cooldown_sec, before[1], 1, 0)
