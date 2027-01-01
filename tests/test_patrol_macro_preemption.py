"""Deterministic handoffs between V15 decisions and one mocked input thread."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import call

import pytest
import yaml

from src.decision.scene_loop import IntentQueue
from src.decision.v09 import ROOT, command
from tests.test_supply_confirmation import actor, profile
from tools.patrol_assist import load_macro_config


@pytest.fixture(scope="module")
def macro_config():
    data = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf8"))
    return load_macro_config(data, "assassin", "assassin_main")


@pytest.fixture
def setup(actor, macro_config):
    actor.enable_macros(macro_config, lambda: "high")
    queue = IntentQueue()
    actor.publish(_combat(1.), queue)
    return actor, queue, queue.get_nowait()


def _combat(at):
    return dict(time=at, phase="combat", **command("wait", "grace"))


def _veto(actor, queue, kind):
    # The normal frame is already visible when the input thread resumes.
    with actor.lock:
        if kind in ("potion_hp", "potion_mp"):
            actor.yield_to_supply(kind, 1.01)
        elif kind == "published":
            actor.publish(dict(_combat(1.01), supply="potion_hp"), queue)
        elif kind == "map_review":
            actor.publish(dict(_combat(1.01), action="pause", reason="map_review"), queue)
        elif kind == "travel":
            actor.publish(dict(_combat(1.01), travel=True), queue)
        elif kind == "phase_changed":
            actor.publish(dict(_combat(1.01), phase="observe"), queue)
        actor.publish(_combat(1.02), queue)
        actor.clock.return_value = 1.02


@pytest.mark.parametrize("kind", ["potion_hp", "potion_mp", "published", "map_review", "travel", "phase_changed"])
def test_macro_veto_cannot_be_undone_by_a_newer_combat_frame(setup, kind):
    actor, queue, row = setup
    cfg = actor.macro.cfg
    actor.macro.wait = lambda _: _veto(actor, queue, kind)
    assert actor.apply(row, row["time"], 90.) == "macro_cancelled"
    assert row["combo_cancel_reason"] == ("potion_hp" if kind == "published" else kind)
    assert actor.keys.mock_calls == [call.key_down(cfg["jump_key"]), call.key_up(cfg["jump_key"])]
    assert "attack_press_time" not in row and not actor.macro.keys.held and actor.active is None
    assert actor.last_cast is None and not actor.stopped.is_set()
    assert not actor.supply_guard.hp_sent and not actor.supply_guard.mp_sent

    # Only a separately accepted, fresh macro may arm another jump.
    actor.clock.return_value = 2.
    actor.macro.wait = lambda dt: setattr(actor.clock, "return_value", actor.clock() + dt)
    fresh = _combat(2.)
    actor.publish(fresh, queue)
    assert actor.apply(fresh, 2., 90.) == "macro_high"
    assert fresh["attack_press_time"] > fresh["jump_press_time"] == 2.
    assert actor.keys.mock_calls[-2:] == [call.key_up(cfg["attack_key"]), call.key_up(cfg["jump_key"])]


def test_veto_after_last_check_before_attack_still_rejects_second_key(setup):
    actor, queue, row = setup
    cfg = actor.macro.cfg
    actor.macro.wait = lambda _: None
    down = actor.macro.keys.key_down

    def between_check_and_press(key):
        if key == cfg["attack_key"]:
            _veto(actor, queue, "potion_hp")
        down(key)

    actor.macro.keys.key_down = between_check_and_press
    assert actor.apply(row, 1., 90.) == "macro_cancelled"
    assert actor.keys.mock_calls == [call.key_down(cfg["jump_key"]), call.key_up(cfg["jump_key"])]
    assert row["combo_cancel_reason"] == "potion_hp" and "attack_press_time" not in row


def test_normal_target_change_and_outdated_potion_do_not_interrupt_the_macro(setup):
    actor, queue, row = setup

    def advance(seconds):
        if actor.latest is row:
            # A generic pause cancels automatic moves, not a physical trigger.
            actor.publish(dict(_combat(1.01), action="pause", reason="await_support"), queue)
            actor.yield_to_supply("potion_hp", 1.)
            assert actor.cancel.is_set()
        actor.clock.return_value += seconds

    actor.macro.wait = advance
    assert actor.apply(row, 1., 90.) == "macro_high"
    assert row["attack_press_time"] > row["jump_press_time"]
    assert not actor.stopped.is_set() and not actor.macro.keys.held


@pytest.mark.parametrize("kind", ["potion_hp", "map_review", "halt", "stop_signal"])
def test_veto_wakes_the_running_wait_without_waiting_for_another_frame(setup, kind):
    actor, queue, row = setup
    entered = Event()
    wait = actor.macro.wait

    def wait_for_interrupt(_):
        entered.set()
        assert wait(5.), "macro delay must be interrupted"

    actor.macro.wait = wait_for_interrupt
    with ThreadPoolExecutor(max_workers=2) as pool:
        legacy = pool.submit(actor.stopped.wait, 5.)
        outcome = pool.submit(actor.apply, row, 1., 90.)
        try:
            assert entered.wait(2.)
            if kind == "halt":
                actor.halt("global_stop")
            elif kind == "stop_signal":
                actor.stopped.set()
            else:
                _veto(actor, queue, kind)
            assert outcome.result(timeout=1.) == ("global_stop" if kind == "halt" else "macro_cancelled")
            assert not actor.macro.keys.held and actor.active is None
            assert "attack_press_time" not in row and actor.keys.key_down.call_count == 1
            if kind in ("halt", "stop_signal"):
                assert legacy.result(timeout=1.) and actor.stopped.is_set()
            else:
                assert not legacy.done() and not actor.stopped.is_set()
            if kind == "halt":
                actor.keys.release_all.assert_called_once_with()
                actor.keys.key_up.assert_not_called()
            else:
                actor.keys.key_up.assert_called_once_with(actor.macro.cfg["jump_key"])
        finally:
            actor.stopped.set()


def test_supply_during_hold_preserves_actual_cast_and_releases_in_reverse_order(setup):
    actor, queue, row = setup
    cfg = actor.macro.cfg
    wait = actor.macro.wait

    def advance(_):
        if "attack_press_time" not in row:
            actor.clock.return_value = 1.005
            return
        _veto(actor, queue, "potion_mp")
        assert wait(0.)

    actor.macro.wait = advance
    assert actor.apply(row, 1., 90.) == "macro_high"
    assert actor.last_cast == row["attack_press_time"] == 1.005
    assert actor.macro.next_due == actor.ready == actor.last_cast + cfg["repeat_sec"]
    assert actor.keys.mock_calls == [call.key_down(cfg["jump_key"]), call.key_down(cfg["attack_key"]),
                                     call.key_up(cfg["attack_key"]), call.key_up(cfg["jump_key"])]
    assert not actor.supply_guard.mp_sent
