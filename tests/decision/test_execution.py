"""The executor leases input to one action and discards duplicate intents."""

from threading import Thread

import pytest

from src.decision import execution as execution_module
from src.decision.execution import Execution, MovementHold
from src.decision.grinding import Action, Decision, State
from src.decision.resources import Resource


def test_movement_holds_across_frames_and_releases_without_an_engine_tick(monkeypatch):
    now = 1.0
    timers = []
    events = []

    class FakeTimer:
        def __init__(self, delay, callback):
            self.callback = callback
            self.expires = now + delay
            self.cancelled = False

        def start(self):
            timers.append(self)

        def cancel(self):
            self.cancelled = True

    monkeypatch.setattr(execution_module, "monotonic", lambda: now)
    monkeypatch.setattr(execution_module, "Timer", FakeTimer)
    hold = MovementHold(events.append, lambda: events.append("release"))
    hold.renew("right", 1.35)
    now = 1.2
    hold.renew("right", 1.55)
    assert len(timers) == 1 and events == ["right"]
    now = 1.35
    timers[0].callback()
    assert timers[-1].expires == pytest.approx(1.55)
    assert events == ["right"]
    now = 1.55
    timers[-1].callback()
    assert events == ["right", "release"]

    hold.renew("left", 1.9)
    hold.cancel()
    assert timers[-1].cancelled
    timers[-1].callback()
    assert events == ["right", "release", "left", "release"]


def test_cancellation_revokes_input_even_inside_the_active_executor():
    events = []
    execution = Execution(lambda: events.append("release"))

    def perform(_decision):
        assert execution.permits_input()
        other_thread = Thread(target=lambda: events.append(execution.permits_input()))
        other_thread.start()
        other_thread.join()
        execution.interrupt()
        assert not execution.permits_input()

    decision = Decision(State(), Action.ATTACK, "target", False)
    assert execution.dispatch(decision, 1, allowed=lambda: True, perform=perform, alert=events.append)
    assert events == [False, "release"]
    assert not execution.permits_input()
    assert not execution.dispatch(decision, 1, allowed=lambda: True, perform=perform, alert=events.append)


def test_recovery_attempt_is_dispatched_once_and_stock_alarm_has_no_input_authority():
    events = []
    execution = Execution(lambda: events.append("release"))

    def perform(decision):
        assert execution.permits_input()
        events.append(decision.target)

    def alert(resource):
        assert not execution.permits_input()
        events.append(resource)

    recovery = Decision(State(), Action.RECOVER, "timeout", True, (Resource.HP,), target="waypoint:1")
    assert execution.dispatch(recovery, 2, allowed=lambda: True, perform=perform, alert=alert)
    same_attempt = Decision(State(), Action.RECOVER, "recovering", False, target="waypoint:1")
    assert not execution.dispatch(same_attempt, 3, allowed=lambda: True, perform=perform, alert=alert)
    assert events == ["release", Resource.HP, "waypoint:1"]


def test_failed_executor_revokes_its_lease_and_releases_keys():
    releases = []
    execution = Execution(lambda: releases.append(True))

    def fail(_decision):
        assert execution.permits_input()
        raise RuntimeError("invalid move")

    decision = Decision(State(), Action.MOVE, "waypoint", False)
    with pytest.raises(RuntimeError, match="invalid move"):
        execution.dispatch(decision, 1, allowed=lambda: True, perform=fail, alert=lambda _: None)
    assert releases == [True]
    assert not execution.permits_input()
