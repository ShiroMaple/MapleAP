from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from src.decision.realtime import Realtime
from src.decision.scene_execution import SceneExecution
from src.decision.scene_policy import Policy


@pytest.fixture
def trial():
    return SceneExecution(Mock(), dict(left="l", right="r", attack="x"),
                          dict(down_time_min=.001, down_time_mean=.002, down_time_max=.003),
                          Policy(.45, 3, .24, .25, 135, 64, 42), lambda: None, 10, 65, lambda: 1)


def intent(action="attack"):
    return dict(action=action, eligible=True, side="left", platform=dict(left=0, x=150, right=500))


def test_attack_needs_a_second_fresh_observation(trial):
    assert trial.apply(intent(), .9, 100) == "left"
    assert trial.apply(intent("wait"), .99, 100) == "attack"
    assert trial.apply(intent(), 1, 100) == "idle"
    assert trial.keys.key_up.call_count == 2


def test_missing_after_turn_cancels(trial):
    trial.apply(intent(), .9, 100)
    assert trial.apply(dict(intent("wait"), eligible=False), .94, 100) == "idle"
    assert trial.apply(intent("wait"), .99, 100) == "idle"
    trial.keys.key_down.assert_called_once_with("l")


@pytest.mark.parametrize("reason", ["focus", "hotkey", "interlock"])
def test_stop_latches(trial, reason):
    trial.guard = lambda: reason
    assert trial.apply(intent(), 1, 100) == reason
    trial.guard = lambda: None
    assert trial.apply(intent(), 1, 100) == reason
    trial.keys.key_down.assert_not_called()
    trial.keys.release_all.assert_called()


def test_health_and_expiry(trial):
    assert trial.apply(intent(), 1, 65) == "health"
    trial.keys.key_down.assert_not_called()


def test_expired(trial):
    assert trial.apply(intent("left"), .2, 100) == "expired"
    trial.keys.key_down.assert_not_called()


def test_warning_preempts_perception(monkeypatch):
    monkeypatch.setattr("src.decision.realtime.TemplateProbe.for_live", lambda *a: Mock(
        poses=[(None,)*4+(40,)], settings={"min_fraction": .55}))
    monkeypatch.setattr("src.decision.realtime.Calibration.from_profile",
                        lambda *a: Mock(layout=Mock(region=Mock(left=-1))))
    profile = yaml.safe_load(Path("config/profiles/mscw.yaml").read_text())
    guard = Mock()
    guard.poll.return_value = (True, 1)
    rt = Realtime(profile, (200, 300), guard)
    image = np.zeros((*rt.size[::-1], 3), dtype=np.uint8)
    assert rt.step(image, 1, lambda: 1)["reason"] == "human_required"
    guard.poll.return_value = (False, 0)
    assert rt.step(image, 2, lambda: 2)["reason"] == "human_required"
    rt.probe.detect_with_support.assert_not_called()


def test_latest_replaces_backlog_and_rejects_old_press(trial):
    from src.decision.scene_loop import Latest
    slot = Latest()
    first = intent("left")
    last = intent("pause")
    trial.publish(first, slot)
    trial.publish(last, slot)
    assert slot.get_nowait() is last and slot.empty()
    assert trial.apply(first, .99, 100) == "superseded"
    trial.keys.key_down.assert_not_called()


def test_frame_taken_before_turn_release_cannot_authorize_attack(trial):
    from src.decision.scene_loop import Latest
    slot = Latest()
    trial.publish(intent(), slot)
    assert trial.apply(slot.get(), .90, 100) == "left"
    trial.publish(intent("wait"), slot)
    assert trial.apply(slot.get(), .98, 100) == "await_fresh"
    trial.clock = lambda: 1.03
    trial.publish(intent("wait"), slot)
    assert trial.apply(slot.get(), 1.01, 100) == "attack"


def test_concurrent_pause_interrupts_active_motion(trial):
    from src.decision.scene_loop import Latest
    from threading import Event, Thread
    slot = Latest()
    down = Event()
    trial.keys.key_down.side_effect = lambda key: down.set()
    trial.move = 2
    trial.publish(intent("left"), slot)
    pulse = Thread(target=trial.apply, args=(slot.get(), .99, 100))
    pulse.start()
    assert down.wait(.5)
    trial.publish(intent("pause"), slot)
    pulse.join(.5)
    assert not pulse.is_alive()
    trial.keys.key_up.assert_called_once_with("l")


def test_fault_in_capture_stops_all_workers(trial):
    from src.decision.scene_loop import SceneLoop
    from time import monotonic
    trial.deadline = monotonic()+2
    trial.clock = monotonic
    def source():
        yield 1, monotonic(), None
    loop = SceneLoop(trial, Mock(), lambda image: 100, lambda *args: None)
    assert not loop.run(source())
    assert trial.reason == "capture"
    trial.keys.release_all.assert_called()


def test_appearance_halts_before_next_decision(trial):
    from src.decision.scene_loop import SceneLoop
    from time import monotonic
    trial.deadline = monotonic() + 2
    trial.clock = monotonic
    watch, pipeline = Mock(), Mock()
    watch.poll.return_value = True
    frame, at = np.zeros((3, 4, 3), dtype=np.uint8), monotonic()
    loop = SceneLoop(trial, pipeline, lambda image: 100, Mock(), appearance=watch)
    loop.run([(1, at, frame)])
    watch.poll.assert_called_once_with(frame, at)
    assert trial.reason == "appearance_alert"
    assert trial.stopped.is_set() and trial.cancel.is_set()
    trial.keys.release_all.assert_called()
    trial.keys.key_down.assert_not_called()
    pipeline.step.assert_not_called()


def test_decision_failure_preserves_stop_reason(trial):
    from src.decision.scene_loop import SceneLoop
    from time import monotonic
    trial.deadline = monotonic() + 2
    trial.clock = monotonic
    pipeline = Mock()
    pipeline.step.side_effect = ValueError("missing plate")
    loop = SceneLoop(trial, pipeline, lambda image: 100, Mock())
    with pytest.raises(ValueError, match="missing plate"):
        loop.run([(1, monotonic(), object())])
    assert trial.reason == "decision_error"
    assert "missing plate" in loop.errors[0]
    trial.keys.key_down.assert_not_called()
    trial.keys.release_all.assert_called()


def test_stall_diagnostics_show_which_worker_fell_behind(trial, monkeypatch):
    from src.decision import scene_loop
    monkeypatch.setattr(scene_loop, "monotonic", lambda: 5.0)
    loop = scene_loop.SceneLoop(trial, Mock(), Mock(), Mock())
    loop.last_capture, loop.last_decision = 4.95, 4.0
    loop.monitor()
    assert trial.reason == "stalled"
    assert loop.stop_timing["capture_gap_ms"] == pytest.approx(50)
    assert loop.stop_timing["decision_gap_ms"] == pytest.approx(1000)
    trial.keys.release_all.assert_called()


def test_session_runs_discovery_off_thread_and_stops_it(trial):
    from threading import Event, get_ident
    from time import monotonic
    from src.decision.scene_loop import SceneLoop

    started, finished = Event(), Event()
    main_thread = get_ident()
    def worker(stopped):
        assert get_ident() != main_thread
        started.set()
        assert stopped.wait(2)
        finished.set()

    discovery = Mock()
    discovery.worker.side_effect = worker
    frame = object()
    trial.clock = monotonic
    trial.deadline = monotonic() + 3
    pipeline = Mock(stop_reason="done")
    def source():
        assert started.wait(1)
        yield 1, monotonic(), frame
    loop = SceneLoop(trial, pipeline, lambda _: 100, Mock(), discovery=discovery)
    loop.run(source())
    assert finished.is_set()
    assert discovery.begin_frame.call_args.args == pipeline.step.call_args.args
    assert trial.reason == "done"
    trial.keys.key_down.assert_not_called()
