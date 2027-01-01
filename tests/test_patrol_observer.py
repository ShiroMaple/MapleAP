"""Offline tests for the lightweight V0.15 patrol subprocess observer hooks."""
from copy import deepcopy
import json
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from src.decision import exit_hide, patrol_bounds as pb
from src.decision.scene_loop import SceneLoop
from tools import paired_editor, paired_setup, patrol_bounds_editor, patrol_setup
from tools import trial_v111 as runner, trial_v14, trial_v15


def _patch_trial_env(monkeypatch, tmp_path, *, execute=True, focus_state=None,
                     warning_detect=(False, 0.0), cap_frame=None):
    monkeypatch.setattr(runner.config, "_config", deepcopy(runner.config._config))
    monkeypatch.setattr(runner.config, "user_path", runner.config.user_path)

    # Resolve the platform imports before stubbing Quartz on macOS. Other hosts need the
    # fake Quartz module before importing the macOS input adapter.
    if sys.platform == "darwin":
        import pynput.keyboard
        import pyautogui  # Queries the main display size at import time.
    monkeypatch.setattr("tools.patrol_platform.is_windows", lambda: False)
    frame = np.zeros((796, 1366, 3), dtype=np.uint8) if cap_frame is None else cap_frame
    cap = Mock(hwnd=1)
    cap.find_window.return_value = 1
    cap.grab_frame.return_value = frame

    for name, attrs in {
        "Quartz": dict(CGPreflightScreenCaptureAccess=lambda: True, CGPreflightPostEventAccess=lambda: True),
        "src.capture.macos": dict(MacOSCapturer=lambda: cap),
        "src.capture.macos_window": dict(
            window_by_id=lambda _: SimpleNamespace(pid=10),
            is_window_focused=lambda *_: True if focus_state is None else focus_state["ok"],
            visible_windows=lambda: [SimpleNamespace(id=1, pid=10)],
        ),
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))

    for flag in ("is_running", "lie_detector_active", "is_paused"):
        monkeypatch.setattr(runner.context, flag, False)

    monkeypatch.setattr(
        runner,
        "is_window_active_front",
        lambda *_: True if focus_state is None else focus_state["ok"],
    )
    monkeypatch.setattr(runner, "FocusGuard", Mock(return_value=Mock(_is_key_pressed=lambda _: False)))
    monkeypatch.setattr(runner, "AppearanceWatch", lambda _: SimpleNamespace(hit=None, poll=lambda *_: False))
    monkeypatch.setattr(runner, "wait_for_plate", lambda *a, **kw: (0.0, frame, (300, 610)))
    monkeypatch.setattr(
        runner,
        "ProfileWarningStrategy",
        lambda _: Mock(detect=Mock(return_value=warning_detect), timeout=2.0),
    )
    announce = Mock()
    monkeypatch.setattr(runner, "announce_stop", announce)
    alarm_mock = Mock()
    monkeypatch.setattr(runner, "LieDetectorGuard", Mock(return_value=alarm_mock))

    kb = Mock(spec=["press", "release"])
    from src.input import macos
    monkeypatch.setattr(macos, "Controller", lambda: kb)
    monkeypatch.setattr(trial_v14.PriorityPlatform, "warmup_frame", lambda *_: None)
    monkeypatch.setattr(trial_v14.PriorityPlatform, "read_vitals", lambda *_: (82.0, 70.0))

    hide_spy = Mock(wraps=exit_hide.run_exit_hide)
    monkeypatch.setattr(runner, "run_exit_hide", hide_spy)

    sample = pb.MiniSample(np.zeros((150, 160, 3), np.uint8), (54.0, 91.0), np.ones((3, 5)))
    monkeypatch.setattr(pb.MinimapReader, "read", lambda self, _frame: sample)
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))

    return SimpleNamespace(cap=cap, kb=kb, announce=announce, alarm=alarm_mock,
                           hide_spy=hide_spy, frame=frame, sample=sample)


def _single_editor_settings(timeout_sec=5.0):
    return {
        "start_y_tolerance_px": 4.0,
        "default_tolerance_px": 2.0,
        "min_width_px": 10.0,
        "max_tolerance_px": 10.0,
        "editor_timeout_sec": timeout_sec,
        "turn_margin_px": 1.5,
        "same_layer_y_px": 4.0,
        "pixels_per_minimap_px": 10.0,
        "patrol_inset_px": 200.0,
        "idle_width_px": 400.0,
        "max_height_tolerance_px": 20.0,
    }


def _pair_editor_options(timeout_sec=5.0):
    return {
        "pixels_per_minimap_px": 10.0,
        "plate_offset": 30.0,
        "patrol_inset_px": 200.0,
        "same_layer_y_px": 4.0,
        "editor_timeout_sec": timeout_sec,
        "default_tolerance_px": 2.0,
    }


class _RecordingObserver:
    def __init__(self, stop_fn=None, event_fn=None, decision_fn=None, executed_fn=None):
        self._stop_fn = stop_fn or (lambda: None)
        self._event_fn = event_fn
        self._decision_fn = decision_fn
        self._executed_fn = executed_fn
        self.events = []
        self.decisions = []
        self.executed_rows = []

    def stop_reason(self):
        return self._stop_fn()

    def event(self, kind, **payload):
        self.events.append((kind, payload))
        if self._event_fn is not None:
            self._event_fn(kind, **payload)

    def decision(self, row, frame):
        self.decisions.append((row, frame))
        if self._decision_fn is not None:
            self._decision_fn(row, frame)

    def executed(self, row):
        self.executed_rows.append(row)
        if self._executed_fn is not None:
            self._executed_fn(row)


class _FakeExecutor:
    def __init__(self, *, on_publish=None, on_apply=None, on_halt=None):
        self.stopped = Event()
        self.reason = None
        self.cfg = SimpleNamespace(gap=1.0, cooldown=0.5)
        self.hp_min = 45.0
        self.last_press = None
        self.halts = []
        self.published = []
        self.applied = []
        self._on_publish = on_publish
        self._on_apply = on_apply
        self._on_halt = on_halt

    def halt(self, reason):
        if self.reason is None:
            self.reason = reason
        self.halts.append(reason)
        self.stopped.set()
        if self._on_halt is not None:
            self._on_halt(reason)

    def check(self):
        return not self.stopped.is_set()

    def publish(self, row, queue):
        self.published.append(row)
        if self._on_publish is not None:
            self._on_publish(row, queue)
        queue.publish(row)

    def apply(self, row, at, hp):
        self.applied.append(row)
        if self._on_apply is not None:
            return self._on_apply(row, at, hp)
        self.last_press = at + 0.01
        return "attack"


def test_cli_without_observer_passes_no_extra_kwargs(monkeypatch, tmp_path):
    captured_main = {}
    def fake_runner_main(**kwargs):
        captured_main.update(kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(runner, "main", fake_runner_main)
        trial_v15.main()
    assert "observer" not in captured_main

    captured_run = {}
    def fake_run(args, *, variant=None, stationary_variant=None, integrated=False):
        captured_run.update(variant=variant, stationary_variant=stationary_variant, integrated=integrated)
    monkeypatch.setattr(runner, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--read-only", "--output", str(tmp_path / "unused"),
    ])
    runner.main(variant=trial_v15.variant(), stationary_variant=trial_v15.stationary_variant(),
                custom_trial=True, floor_strategy=True, integrated=True)
    assert captured_run["integrated"] is True

    monkeypatch.undo()
    env = _patch_trial_env(monkeypatch, tmp_path, execute=False)

    def strict_edit(profile, character, snapshot, options):
        b = pb.Bounds(30.0, 120.0, 91.0, 2.0)
        pb.save_bounds(profile, character, snapshot, b, options, replace_current=True)
        return b

    monkeypatch.setattr(patrol_bounds_editor, "edit_bounds", strict_edit)
    real_select = patrol_setup.PatrolSetup.select
    select_calls = []

    def strict_select(self, image, *, redraw=False, check_only=False):
        select_calls.append((redraw, check_only))
        return real_select(self, image, redraw=redraw, check_only=check_only)

    monkeypatch.setattr(patrol_setup.PatrolSetup, "select", strict_select)

    class StrictLoop:
        def __init__(self, executor, pipeline, health, save, *, appearance=None, discovery=None):
            self.executor = executor
            self.rows = []
            self.errors = []
            self.captured = 0
            self.unsaved = 0
            self.stop_timing = {}

        def run(self, _frames):
            self.executor.halt("deadline")

    monkeypatch.setattr(runner, "SceneLoop", StrictLoop)
    output = tmp_path / "legacy_run"
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
        "--attack-key", "jump+a", "--floor-strategy", "same", "--read-only",
        "--seconds", "15", "--output", str(output),
    ])
    trial_v15.main()
    data = json.loads((output / "trial.json").read_text())
    assert data["stats"]["stop"] == "deadline"
    assert env.kb.mock_calls == []
    assert select_calls == [(False, False)]


def test_observer_lifecycle_events_for_assassin_and_magician(monkeypatch, tmp_path):
    env = _patch_trial_env(monkeypatch, tmp_path)
    from src.input import macos
    def save_edit(profile, character, snapshot, options):
        b = pb.Bounds(30.0, 120.0, 91.0, 2.0)
        pb.save_bounds(profile, character, snapshot, b, options, replace_current=True)
        return b
    monkeypatch.setattr(patrol_bounds_editor, "edit_bounds", lambda p, c, s, o, cancelled=None: save_edit(p, c, s, o))

    seen_loops = []
    def finish_deadline(loop, _frames):
        seen_loops.append(loop)
        loop.executor.halt("deadline")
    monkeypatch.setattr(runner.SceneLoop, "run", finish_deadline)

    # 1) Assassin same-floor execute -> bounds, warmup, running, stopping, final with exit_hide.
    obs = _RecordingObserver()
    out_exec = tmp_path / "assassin_exec"
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
        "--attack-key", "jump+a", "--floor-strategy", "same", "--execute",
        "--seconds", "30", "--output", str(out_exec),
    ])
    trial_v15.main(observer=obs)
    assert seen_loops[-1].observer is obs
    assert [k for k, _ in obs.events] == ["bounds", "warmup", "running", "stopping", "final"]
    running_payload = obs.events[2][1]
    assert set(running_payload) == {"start", "seconds"}
    assert running_payload["seconds"] == 30
    assert obs.events[3][1] == {"reason": "deadline"}
    final_payload = obs.events[4][1]
    assert final_payload["reason"] == "deadline"
    assert final_payload["hide"]["pressed"] is True and final_payload["hide"]["reason"] == "sent"
    assert isinstance(final_payload["elapsed"], float) and final_payload["elapsed"] >= 0.0
    expected_4 = macos.KeyCode.from_vk(0x15)
    assert env.kb.mock_calls == [call.press(expected_4), call.release(expected_4)]

    # 2) Assassin read-only -> final reason falls back to executor.reason, no keys sent.
    env.kb.reset_mock()
    obs_ro = _RecordingObserver()
    out_ro = tmp_path / "assassin_ro"
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
        "--attack-key", "jump+a", "--floor-strategy", "same", "--read-only",
        "--seconds", "15", "--output", str(out_ro),
    ])
    trial_v15.main(observer=obs_ro)
    assert [k for k, _ in obs_ro.events] == ["bounds", "warmup", "running", "stopping", "final"]
    assert obs_ro.events[-1][1]["reason"] == "deadline"
    assert obs_ro.events[-1][1]["hide"]["reason"] == "read_only"
    assert env.kb.mock_calls == []

    # 3) Magician auto -> no bounds event, hide=None.
    obs_mg = _RecordingObserver()
    out_mg = tmp_path / "mage_exec"
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--execute", "--seconds", "20", "--output", str(out_mg),
    ])
    trial_v15.main(observer=obs_mg)
    assert [k for k, _ in obs_mg.events] == ["warmup", "running", "stopping", "final"]
    assert obs_mg.events[-1][1]["hide"] is None
    assert obs_mg.events[-1][1]["reason"] == "deadline"

    # 4) Assassin exit_hide lie detector -> final reason is human_required, no key press.
    env.kb.reset_mock()
    env.alarm.reset_mock()
    monkeypatch.setattr(
        runner,
        "ProfileWarningStrategy",
        lambda _: Mock(detect=Mock(return_value=(True, 0.99)), timeout=2.0),
    )
    obs_ld = _RecordingObserver()
    out_ld = tmp_path / "assassin_ld"
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
        "--attack-key", "jump+a", "--floor-strategy", "same", "--execute",
        "--seconds", "20", "--output", str(out_ld),
    ])
    trial_v15.main(observer=obs_ld)
    assert obs_ld.events[-1][1]["reason"] == "human_required"
    assert obs_ld.events[-1][1]["hide"]["reason"] == "lie_detector"
    env.alarm.trigger_alarm.assert_called_once_with("V111_exit_hide", 0.99)
    assert env.kb.mock_calls == []


@pytest.mark.parametrize("stop_reason", ["paused", "human_required", "interlock"])
def test_observer_cancels_startup_warmup_and_pre_loop(monkeypatch, tmp_path, stop_reason):
    # Cancel before MacOSCapturer / find_window.
    env = _patch_trial_env(monkeypatch, tmp_path)
    obs = _RecordingObserver(stop_fn=lambda: stop_reason)
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--execute", "--output", str(tmp_path / "pre"),
    ])
    with pytest.raises(RuntimeError, match=stop_reason):
        trial_v15.main(observer=obs)
    env.cap.find_window.assert_not_called()
    assert env.kb.mock_calls == []

    # Cancel during warmup (after warmup event was emitted).
    state = {"reason": None}
    warmup_calls = {"n": 0}
    def cancel_in_warmup(*_):
        warmup_calls["n"] += 1
        state["reason"] = stop_reason
    monkeypatch.setattr(trial_v14.PriorityPlatform, "warmup_frame", cancel_in_warmup)
    run_spy = Mock()
    monkeypatch.setattr(runner.SceneLoop, "run", run_spy)
    obs_wu = _RecordingObserver(stop_fn=lambda: state["reason"])
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--execute", "--output", str(tmp_path / "wu"),
    ])
    with pytest.raises(RuntimeError, match=stop_reason):
        trial_v15.main(observer=obs_wu)
    assert warmup_calls["n"] == 1
    assert [k for k, _ in obs_wu.events] == ["warmup"]
    run_spy.assert_not_called()
    assert env.kb.mock_calls == []

    # Cancel right after guard in initial_capture does not activate game window.
    monkeypatch.undo()
    real_wait_for_plate = runner.wait_for_plate
    env = _patch_trial_env(monkeypatch, tmp_path)
    monkeypatch.setattr(runner, "wait_for_plate", real_wait_for_plate)
    from src.decision import v09
    monkeypatch.setattr(v09, "locate", lambda *_: (300, 610))
    calls = {"n": 0}
    def cancel_in_guard():
        calls["n"] += 1
        return None if calls["n"] == 1 else stop_reason
    env.cap.focus_window = Mock()
    obs_g = _RecordingObserver(stop_fn=cancel_in_guard)
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--execute", "--output", str(tmp_path / "guard"),
    ])
    with pytest.raises(RuntimeError, match=stop_reason):
        trial_v15.main(observer=obs_g)
    env.cap.focus_window.assert_not_called()
    assert env.kb.mock_calls == []


def test_annotation_wait_ignores_focus_loss_and_cancel_skips_reactivation(monkeypatch, tmp_path):
    focus_state = {"ok": True}
    env = _patch_trial_env(monkeypatch, tmp_path, focus_state=focus_state)
    plate_calls = []
    def fake_wait_for_plate(*args, **kwargs):
        plate_calls.append(kwargs.get("activate"))
        return (0.0, env.frame, (300, 610))
    monkeypatch.setattr(runner, "wait_for_plate", fake_wait_for_plate)
    run_spy = Mock()
    monkeypatch.setattr(runner.SceneLoop, "run", run_spy)

    obs_state = {"reason": None}
    seen_cancelled = []
    def fake_edit(profile, character, snapshot, options, *, cancelled=None):
        assert cancelled is not None
        focus_state["ok"] = False  # browser steals focus during annotation
        assert cancelled() is None
        seen_cancelled.append("focus_ignored")
        obs_state["reason"] = "human_required"
        assert cancelled() == "human_required"
        raise RuntimeError("巡航边界标定已中止 (human_required)")

    monkeypatch.setattr(patrol_bounds_editor, "edit_bounds", fake_edit)
    obs = _RecordingObserver(stop_fn=lambda: obs_state["reason"])
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
        "--attack-key", "jump+a", "--floor-strategy", "same", "--execute",
        "--output", str(tmp_path / "bounds_cancel"),
    ])
    with pytest.raises(RuntimeError, match="human_required"):
        trial_v15.main(observer=obs)

    assert seen_cancelled == ["focus_ignored"]
    assert len(plate_calls) == 1  # no post-editor game window reactivation
    env.cap.focus_window.assert_not_called()
    run_spy.assert_not_called()
    assert env.kb.mock_calls == []
    assert [k for k, _ in obs.events] == ["bounds"]

    # Even if editor finishes saving right as observer flips to 'paused', skip reactivation.
    focus_state["ok"] = True
    plate_calls.clear()
    obs_state["reason"] = None

    def save_then_cancel(profile, character, snapshot, options, *, cancelled=None):
        b = pb.Bounds(30.0, 120.0, 91.0, 2.0)
        pb.save_bounds(profile, character, snapshot, b, options, replace_current=True)
        obs_state["reason"] = "paused"
        return b

    monkeypatch.setattr(patrol_bounds_editor, "edit_bounds", save_then_cancel)
    obs_after = _RecordingObserver(stop_fn=lambda: obs_state["reason"])
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
        "--attack-key", "jump+a", "--floor-strategy", "same", "--edit-bounds", "--execute",
        "--output", str(tmp_path / "bounds_cancel_after"),
    ])
    with pytest.raises(RuntimeError, match="paused"):
        trial_v15.main(observer=obs_after)
    assert len(plate_calls) == 1
    env.cap.focus_window.assert_not_called()
    run_spy.assert_not_called()
    assert env.kb.mock_calls == []


def test_single_and_paired_editors_cancel_and_close_server(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    opened = Mock(return_value=True)
    monkeypatch.setattr(patrol_bounds_editor.webbrowser, "open", opened)
    monkeypatch.setattr(paired_editor.webbrowser, "open", opened)

    sample = pb.MiniSample(np.zeros((150, 160, 3), np.uint8), (54.0, 91.0), np.ones((3, 5)))
    frame = np.zeros((100, 120, 3), np.uint8)

    # Pre-cancelled before browser opens.
    with pytest.raises(RuntimeError, match="paused"):
        patrol_bounds_editor.edit_bounds(
            "mscw_classic", "assassin_main", sample, _single_editor_settings(),
            cancelled=lambda: "paused",
        )
    with pytest.raises(RuntimeError, match="interlock"):
        paired_editor.edit_pair(
            frame, sample, (60.0, 50.0), _pair_editor_options(), None, Mock(),
            cancelled=lambda: "interlock",
        )
    opened.assert_not_called()

    # Cancel while waiting closes loopback HTTP server cleanly (single-floor).
    created_single = []
    real_single = patrol_bounds_editor.PatrolBoundsEditorSession
    class TrackedSingle(real_single):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created_single.append(self)
    monkeypatch.setattr(patrol_bounds_editor, "PatrolBoundsEditorSession", TrackedSingle)
    polls = {"n": 0}
    def cancel_on_second():
        polls["n"] += 1
        return "human_required" if polls["n"] >= 3 else None
    with pytest.raises(RuntimeError, match="human_required"):
        patrol_bounds_editor.edit_bounds(
            "mscw_classic", "assassin_main", sample, _single_editor_settings(),
            cancelled=cancel_on_second,
        )
    assert opened.call_count == 1
    assert created_single[0]._server is None
    assert created_single[0]._thread is None
    assert created_single[0]._status == "cancelled"

    # Cancel while waiting closes loopback HTTP server cleanly (paired).
    created_pair = []
    real_pair = paired_editor.PairedEditorSession
    class TrackedPair(real_pair):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created_pair.append(self)
    monkeypatch.setattr(paired_editor, "PairedEditorSession", TrackedPair)
    save_spy = Mock()
    pair_polls = {"n": 0}
    def cancel_pair():
        pair_polls["n"] += 1
        return "paused" if pair_polls["n"] >= 3 else None
    with pytest.raises(RuntimeError, match="paused"):
        paired_editor.edit_pair(
            frame, sample, (60.0, 50.0), _pair_editor_options(), None, save_spy,
            cancelled=cancel_pair,
        )
    assert opened.call_count == 2
    assert created_pair[0]._server is None
    assert created_pair[0]._thread is None
    assert created_pair[0]._status == "cancelled"
    save_spy.assert_not_called()

    # Broken cancelled callback closes server and aborts.
    def boom():
        raise ValueError("broken")
    with pytest.raises(RuntimeError, match="callback_error"):
        paired_editor.edit_pair(
            frame, sample, (60.0, 50.0), _pair_editor_options(), None, save_spy,
            cancelled=boom,
        )

    # PatrolSetup.select and PairedSetup.select forward cancelled callback.
    monkeypatch.setattr(pb.MinimapReader, "read", lambda self, _f: sample)
    edit_bounds_spy = Mock(side_effect=RuntimeError("stop_single"))
    monkeypatch.setattr(patrol_bounds_editor, "edit_bounds", edit_bounds_spy)
    single_cb = lambda: None
    setup = patrol_setup.PatrolSetup("mscw_classic", "assassin_main", _single_editor_settings())
    with pytest.raises(RuntimeError, match="stop_single"):
        setup.select(frame, cancelled=single_cb)
    assert edit_bounds_spy.call_args.kwargs["cancelled"] is single_cb

    edit_pair_spy = Mock(side_effect=RuntimeError("stop_pair"))
    monkeypatch.setattr(paired_editor, "edit_pair", edit_pair_spy)
    pair_cb = lambda: None
    psetup = paired_setup.PairedSetup("mscw_classic", "assassin_main", _pair_editor_options(), (60.0, 50.0))
    with pytest.raises(RuntimeError, match="stop_pair"):
        psetup.select(frame, cancelled=pair_cb)
    assert edit_pair_spy.call_args.kwargs["cancelled"] is pair_cb


def test_scene_loop_observer_decision_and_executed_distinct_and_readonly():
    order = []
    decision_seen = Event()
    executed_seen = Event()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    decision_payload = {"action": "attack", "reason": "target", "age_ms": 5.0}

    def on_publish(row, _q):
        order.append(("publish", row["sent"]))
        row["side"] = "right"  # Simulate a synchronous amendment by the executor.

    def on_decision(row, seen_frame):
        order.append(("decision", row["sent"]))
        assert seen_frame is frame
        decision_seen.set()

    def on_apply(row, at, _hp):
        assert decision_seen.wait(timeout=1.0)
        order.append(("apply", row["sent"]))
        executor.last_press = at + 0.02
        return "attack"

    def on_executed(row):
        order.append(("executed", row["sent"], "execute_done" in row, "press_time" in row))
        executed_seen.set()

    def source():
        yield (1, 10.0, frame)
        assert executed_seen.wait(timeout=1.0)

    executor = _FakeExecutor(on_publish=on_publish, on_apply=on_apply)
    pipeline = SimpleNamespace(step=lambda _f, _t: dict(decision_payload), stop_reason=None)
    obs = _RecordingObserver(decision_fn=on_decision, executed_fn=on_executed)
    saved = []
    loop = SceneLoop(executor, pipeline, lambda _f: 85.0, lambda idx, img: saved.append((idx, img)), observer=obs)
    rows = loop.run(source())

    assert len(rows) == 1
    assert order == [
        ("publish", "superseded"),
        ("decision", "superseded"),
        ("apply", "superseded"),
        ("executed", "attack", True, True),
    ]
    intent = obs.decisions[0][0]
    assert intent is not rows[0]
    assert intent["frame"] == rows[0]["frame"] == 1
    assert intent["sent"] == "superseded" and "side" not in intent and "press_time" not in intent
    assert rows[0]["side"] == "right"
    assert obs.decisions[0][1] is frame
    assert obs.executed_rows[0] is rows[0]
    assert rows[0]["sent"] == "attack"
    assert rows[0]["press_time"] == pytest.approx(10.02)


@pytest.mark.parametrize("failing_hook", ["decision", "executed"])
def test_scene_loop_observer_callback_error_halts_and_stops_further_input(failing_hook):
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    apply_calls = []

    def on_apply(row, at, _hp):
        apply_calls.append(row["frame"])
        executor.last_press = at + 0.01
        return "attack"

    def boom(*_args):
        raise BrokenPipeError(f"{failing_hook} disconnected")

    executor = _FakeExecutor(on_apply=on_apply)
    pipeline = SimpleNamespace(step=lambda _f, _t: {"action": "attack", "age_ms": 1.0}, stop_reason=None)
    obs = _RecordingObserver(
        decision_fn=boom if failing_hook == "decision" else None,
        executed_fn=boom if failing_hook == "executed" else None,
    )
    def source():
        yield (1, 1.0, frame)
        if failing_hook == "executed":
            executor.stopped.wait(timeout=1.0)
        yield (2, 2.0, frame)
        yield (3, 3.0, frame)

    loop = SceneLoop(executor, pipeline, lambda _f: 85.0, lambda *_: None, observer=obs)
    with pytest.raises(RuntimeError, match=f"observer_{failing_hook}"):
        loop.run(source())

    assert executor.stopped.is_set()
    assert executor.reason == "worker_error"
    assert len(apply_calls) <= 1


def test_observer_stop_reason_and_event_errors_fail_closed(monkeypatch, tmp_path):
    # 1) stop_reason() raising inside guard() returns 'interlock' and skips exit_hide.
    env = _patch_trial_env(monkeypatch, tmp_path)
    state = {"broken": False}
    def flaky_stop():
        if state["broken"]:
            raise RuntimeError("ipc dead")
        return None
    def trigger_broken_stop(loop, _frames):
        state["broken"] = True
        assert loop.executor.guard() == "interlock"
        loop.executor.halt(loop.executor.guard())
    monkeypatch.setattr(runner.SceneLoop, "run", trigger_broken_stop)
    obs = _RecordingObserver(stop_fn=flaky_stop)
    out1 = tmp_path / "stop_err"
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
        "--attack-key", "jump+a", "--execute", "--output", str(out1),
    ])
    trial_v15.main(observer=obs)
    data1 = json.loads((out1 / "trial.json").read_text())
    assert data1["stats"]["stop"] == "interlock"
    assert data1["exit_hide"]["pressed"] is False
    assert env.kb.mock_calls == []

    # 2) event('running') raising halts executor and never enters loop.run.
    run_spy = Mock()
    monkeypatch.setattr(runner.SceneLoop, "run", run_spy)
    def fail_running(kind, **_kw):
        if kind == "running":
            raise BrokenPipeError("running pipe closed")
    obs_run = _RecordingObserver(event_fn=fail_running)
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
        "--attack-key", "jump+a", "--execute", "--output", str(tmp_path / "run_err"),
    ])
    with pytest.raises(BrokenPipeError, match="running pipe closed"):
        trial_v15.main(observer=obs_run)
    run_spy.assert_not_called()
    assert env.kb.mock_calls == []

    # 3) event('stopping') raising prevents exit_hide key press while still writing trial.json.
    def finish_deadline(loop, _frames):
        loop.executor.halt("deadline")
    monkeypatch.setattr(runner.SceneLoop, "run", finish_deadline)
    def fail_stopping(kind, **_kw):
        if kind == "stopping":
            raise BrokenPipeError("stopping pipe closed")
    obs_stop = _RecordingObserver(event_fn=fail_stopping)
    out3 = tmp_path / "stopping_err"
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
        "--attack-key", "jump+a", "--execute", "--output", str(out3),
    ])
    trial_v15.main(observer=obs_stop)
    data3 = json.loads((out3 / "trial.json").read_text())
    assert data3["exit_hide"]["pressed"] is False
    assert data3["exit_hide"]["reason"] == "loop_error"
    assert any("observer_event:stopping" in err for err in data3["errors"])
    assert "final" in [k for k, _ in obs_stop.events]
    assert env.kb.mock_calls == []

    # 4) event('stopping') and event('final') raising do NOT mask original loop.run exception.
    def crash_loop(loop, _frames):
        loop.executor.halt("worker_error")
        raise RuntimeError("original_loop_boom")
    monkeypatch.setattr(runner.SceneLoop, "run", crash_loop)
    def fail_finally(kind, **_kw):
        if kind in ("stopping", "final"):
            raise BrokenPipeError(f"{kind} boom")
    obs_boom = _RecordingObserver(event_fn=fail_finally)
    out4 = tmp_path / "preserve_exc"
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
        "--attack-key", "jump+a", "--execute", "--output", str(out4),
    ])
    with pytest.raises(RuntimeError, match="original_loop_boom"):
        trial_v15.main(observer=obs_boom)
    assert (out4 / "trial.json").is_file()
    assert env.kb.mock_calls == []


@pytest.mark.parametrize("stage", ["plate", "warmup"])
def test_early_appearance_alert_notifies_desktop(monkeypatch, tmp_path, stage):
    env = _patch_trial_env(monkeypatch, tmp_path)
    obs = _RecordingObserver()
    if stage == "plate":
        monkeypatch.setattr(runner, "wait_for_plate",
                            Mock(side_effect=runner.StartupAppearanceAlert("appearance")))
    else:
        monkeypatch.setattr(runner, "AppearanceWatch", lambda _: SimpleNamespace(hit={}, poll=lambda *_: True))
        monkeypatch.setattr(runner, "announce_appearance", Mock())
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--read-only", "--output", str(tmp_path / "alert"),
    ])
    with pytest.raises(SystemExit) as stopped:
        trial_v15.main(observer=obs)
    assert stopped.value.code == 1
    assert obs.events[-1] == ("stopping", {"reason": "appearance_alert"})
    assert not env.kb.mock_calls


@pytest.mark.parametrize("cause,outcome", [
    ("stale_result", outcome) for outcome in
    ("resumed", "global_stop", "paused", "health", "human_required", "delayed_low", "deadline")
] + [("patrol_bounds_lost", "resumed")])
def test_integrated_wait_keeps_original_session_only(monkeypatch, tmp_path, cause, outcome):
    from tools import patrol_recovery
    from time import monotonic, sleep

    env = _patch_trial_env(monkeypatch, tmp_path, execute=False)
    monkeypatch.setattr(patrol_recovery.patrol_platform, "pump_events", sleep)
    env.frame[:] = 255
    monkeypatch.setattr(runner, "locate", lambda *_: (300, 610))
    monkeypatch.setattr(patrol_recovery, "locate", lambda *_: (300, 610))
    def warning_poll(_):
        if outcome == "delayed_low" and loops:
            raise patrol_recovery.WarningScanDelayed("late")
        return outcome == "human_required", 1.
    monkeypatch.setattr(runner, "ProfileWarningStrategy", lambda _: SimpleNamespace(
        invalidate=lambda: None, poll=warning_poll, waiting=False))
    monkeypatch.setattr(patrol_bounds_editor, "edit_bounds",
                        lambda *a, **kw: pb.Bounds(30., 120., 91., 2.))
    obs = _RecordingObserver()
    obs.recover_transient = True
    loops, grabs = [], []
    def on_event(kind, **kw):
        if kind == "waiting":
            if outcome in ("global_stop", "paused"):
                obs._stop_fn = lambda: outcome
            if outcome in ("health", "delayed_low"):
                loops[0].pipeline.read_vitals = lambda f: (4., 90.)
            if outcome == "deadline":
                loops[0].executor.deadline = monotonic()
            env.cap.grab_frame.side_effect = probe
    def probe():
        grabs.append(1)
        if len(grabs) > 12:
            pytest.fail("Recovery never completed")
        # Even one good observation followed by a gap must not be enough.
        return None if len(grabs) == 2 else env.frame
    obs._event_fn = on_event
    def segment(loop, frames):
        packet = next(frames)
        loops.append(loop)
        assert packet[0] == len(loops)
        loop.quiescent = True
        if len(loops) == 1:
            loop.executor.skip_aligned_turn = True
            loop.pipeline.supply_guard.next_hp_at = monotonic() + 30
            if cause == "patrol_bounds_lost":
                loop.pipeline.stop_reason = cause
                loop.stop_timing = dict(frame=packet[0], patrol_bounds=dict(lost_sec=6.02),
                                        minimap_terrain=dict(reason="low_confidence", deadline=17.,
                                                             timeout_sec=6., deadline_source="patrol_bounds"))
            loop.executor.halt(cause)
        else:
            assert len(grabs) >= 4
            assert len(loops) == 2
            old = loops[0]
            assert old.executor.stopped.is_set() and not loop.executor.stopped.is_set()
            assert old.executor.deadline == loop.executor.deadline
            assert old.rows is loop.rows and old.intents is not loop.intents
            assert old.pipeline is not loop.pipeline
            assert old.pipeline.supply_guard is loop.pipeline.supply_guard
            assert loop.executor.skip_aligned_turn
            loop.executor.halt("deadline")
    monkeypatch.setattr(runner.SceneLoop, "run", segment)
    out = tmp_path / "retry"
    monkeypatch.setattr(sys, "argv", [
        "trial", "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
        "--attack-key", "jump+a", "--floor-strategy", "same", "--read-only",
        "--seconds", "15", "--output", str(out),
    ])
    trial_v15.main(observer=obs)
    kinds = [kind for kind, _ in obs.events]
    assert kinds.count("running") == kinds.count("waiting") == kinds.count("final") == 1
    assert kinds.count("resumed") == int(outcome == "resumed")
    expected = {"resumed": "deadline", "delayed_low": "health"}.get(outcome, outcome)
    assert obs.events[-1][1]["reason"] == expected
    assert not env.kb.mock_calls
    if outcome != "resumed":
        assert not env.hide_spy.called
    assert json.loads((out / "trial.json").read_text(encoding="utf8"))["wait_reasons"] == {cause: 1}
    history = [json.loads(line) for line in (out / "recovery.jsonl").read_text().splitlines()]
    event = history[0]
    assert event["event"] == "waiting" and event["executor_reason"] == cause
    if cause == "patrol_bounds_lost":
        assert event["source"] == "pipeline" and event["frame"] == 1
        assert event["terrain_reason"] == "low_confidence" and event["lost_sec"] == 6.02
        assert event["deadline"] == 17. and event["deadline_source"] == "patrol_bounds"
    else:
        assert event["source"] == "executor"
    assert history[-1]["event"] == ("confirmed" if outcome == "resumed" else "ended")
    if outcome == "resumed":
        assert history[-1]["probes"] >= 2 and any(r["event"] == "first_fix" for r in history)


@pytest.mark.parametrize("terminal", ["global_stop", "human_required", "input_error", "paused", "deadline"])
def test_terminal_stop_overrides_simultaneous_transient(terminal):
    from src.decision.scene_execution import SceneExecution
    from src.decision.session_recovery import suspension
    from threading import Event, RLock
    from unittest.mock import Mock

    obj = SimpleNamespace(reason=None, stopped=Event(), lock=RLock(), cancel=Event(), keys=Mock())
    SceneExecution.halt(obj, "capture")
    loop = SimpleNamespace(executor=obj, errors=[], quiescent=False, stop_timing={},
                           pipeline=SimpleNamespace(stop_reason=None), appearance=None)
    assert suspension(loop) is None
    loop.quiescent = True
    assert suspension(loop) == "capture"
    SceneExecution.halt(obj, terminal)
    SceneExecution.halt(obj, "finished")
    assert obj.reason == terminal and suspension(loop) is None
    assert obj.cancel.is_set() and obj.keys.release_all.called
