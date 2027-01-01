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


@pytest.mark.parametrize("reason", ["health", "appearance_alert", "position_lost", "map_review"])
def test_safety_action_precedes_optional_image_copy(trial, reason):
    from src.decision.scene_loop import SceneLoop
    from time import monotonic
    trial.clock, trial.deadline = monotonic, monotonic() + 5
    trial.active = "left"
    pipeline = Mock(stop_reason="position_lost" if reason == "position_lost" else None)
    pipeline.step.return_value = dict(intent("pause"), reason=reason, map_review={"elapsed": 0})
    watch = Mock(poll=Mock(return_value=reason == "appearance_alert"))
    loop = SceneLoop(trial, pipeline, lambda _: 0 if reason == "health" else 100, Mock(), appearance=watch)
    checks = []

    def on_copy():
        checks.append((trial.stopped.is_set(), trial.cancel.is_set(), loop.intents.empty()))
        return None

    frame = Mock(copy=Mock(side_effect=on_copy))
    loop.frames.publish((1, monotonic(), frame))
    if reason == "map_review":
        loop.frames.get = Mock(side_effect=[(1, monotonic(), frame), None])
    loop.decide()
    expected = (False, True, False) if reason == "map_review" else (True, True, True)
    assert checks and all(check == expected for check in checks)
    if reason == "map_review":
        assert loop.rows[0]["timing"]["publish_ms"] >= 0
    trial.keys.key_down.assert_not_called()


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


@pytest.mark.parametrize("threads", [1, 4, 8, 20])
def test_vision_worker_respects_lower_thread_limits(monkeypatch, threads):
    from src.core import frame_work

    selected = []
    monkeypatch.setattr(frame_work.cv2, "getNumThreads", lambda: threads)
    monkeypatch.setattr(frame_work.cv2, "setNumThreads", selected.append)
    frame_work.limit_worker_threads()
    assert selected == ([8] if threads > 8 else [])


@pytest.mark.parametrize("delta, reason", [(.031, "stale_result"), (.00, "stale_capture")])
def test_freshness_guard_logs_unpublished_frame_without_authorizing_keys(trial, delta, reason):
    from src.decision.scene_loop import SceneLoop
    from types import SimpleNamespace
    from time import perf_counter
    from concurrent.futures import ThreadPoolExecutor

    image = np.zeros((8, 12, 3), np.uint8)
    pipe = Realtime.__new__(Realtime)
    pipe.size = image.shape[1::-1]
    pipe.age_limit = .35
    pipe.index, pipe.stop_reason, pipe.previous = 0, None, None
    pipe.warning = Mock(waiting=False)
    pipe.warning.poll.return_value = False, 0
    pipe.detect = Mock(return_value={"direct": []})
    pipe.marker = Mock(matches=lambda f: False)
    pipe.scene = Mock()
    pipe.scene.step.return_value = dict(registered=True, player=dict(screen=(4, 6)), reference=None)
    pipe.policy = SimpleNamespace(step=lambda *_: intent())
    start = 1.36 - delta
    clock = iter((start, start, start, 1.36)).__next__
    pipe.step = lambda frame, at: Realtime.step(pipe, frame, at, clock)
    loop = SceneLoop(trial, pipe, lambda _: 90., Mock())
    with ThreadPoolExecutor(2) as pool:
        loop.vision_pool = pool
        # Only the last pending capture may reach the worker.
        loop.frames.publish((1, .9, image, dict(grab_ms=10), perf_counter()))
        loop.frames.publish((2, 1., image, dict(grab_ms=20), perf_counter()))
        loop.decide()
    assert trial.reason == reason and not loop.rows and loop.intents.empty()
    assert loop.stop_timing["frame"] == 2
    t = loop.stop_timing["timing"]
    assert t["grab_ms"] == 20 and t["skipped"] == 1 and t["wait_ms"] >= 0
    assert t["input_age_ms"] == pytest.approx((start - 1.) * 1000)
    assert loop.timing_summary()["stages"]["pipeline_ms"]["n"] == 1
    assert loop.timing_summary()["stages"]["decision_age_ms"]["n"] == 1
    if delta:
        assert t["check_age_ms"] == 360 and t["warning_ms"] >= 0 and t["scene_ms"] >= 0
        assert loop.stop_timing["age_ms"] == pytest.approx(360)
    else:
        pipe.detect.assert_not_called()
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

def test_live_edit_applies_once_on_decision_thread_and_is_logged(trial):
    from types import SimpleNamespace
    from src.decision.scene_loop import SceneLoop
    from src.decision.live_settings import LiveSettings
    from tools.patrol_worker import PatrolObserver
    observer = PatrolObserver()
    settings = LiveSettings(64, 42, False, True)
    observer._settings = settings
    guard = SimpleNamespace(hp_stop_pct=25, next_hp_at=9.)
    pipe = SimpleNamespace(local_battle=SimpleNamespace(allow_prediction=True), supply_guard=guard,
                           stop_reason=None)
    loop = SceneLoop(trial, pipe, lambda _: 90., Mock(), observer=observer)

    def step(frame, at):
        assert guard.hp_heal_pct == 64 and guard.mp_heal_pct == 42 and pipe.local_battle.one_shot
        assert guard.next_hp_at == 9. and guard.hp_stop_pct == 25
        loop.frames.publish(None)
        return dict(action="idle")

    pipe.step = step
    loop.frames.publish((1, 1., np.zeros((8, 12, 3), np.uint8)))
    loop.decide()
    assert loop.rows[0]["settings_applied"] == settings.to_dict()
    assert observer.take_settings() is None
    assert any(ev["kind"] == "settings_applied" for ev in observer._events)
    trial.keys.key_down.assert_not_called()
