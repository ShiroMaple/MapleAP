"""Offline integration tests for PatrolWindow, patrol_state, and desktop routing."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta
import math
from pathlib import Path
from time import monotonic

import pytest

from src.core.config import config
from src.core.context import context
from src.core.i18n import i18n
from src.gui import app, patrol_state, patrol_window
from src.gui.patrol_state import Round, decision_kind, execution_kind
from src.gui.patrol_window import PatrolWindow, clock_text, label
from src.gui.qt_compat import QMessageBox, QtCore, Signal


class FakeTransport(QtCore.QObject):
    packet = Signal(object)
    log = Signal(str)
    finished = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.busy = False
        self.starts: list[list[str]] = []
        self.requests: list[str] = []

    def start(self, args: list[str]) -> None:
        self.starts.append(list(args))
        self.busy = True

    def request(self, command: str) -> bool:
        self.requests.append(command)
        return self.busy

    def complete(self, reason: str, *, code: int = 0, elapsed: float | None = 1.2,
                 hide: dict | None = None, send_final: bool = True) -> None:
        self.packet.emit({"kind": "stopping", "reason": reason})
        if send_final:
            final = {"kind": "final", "reason": reason}
            if elapsed is not None:
                final["elapsed"] = elapsed
            if hide is not None:
                final["hide"] = hide
            self.packet.emit(final)
        self.busy = False
        self.finished.emit(code)


class FakePreview:
    def __init__(self) -> None:
        self.started = self.stopped = 0
        self.running = False

    def start(self) -> None:
        self.started += 1
        self.running = True

    def stop(self) -> None:
        self.stopped += 1
        self.running = False


def record_startup_prompts(monkeypatch):
    """Record and decline unexpected dialogs without blocking the Qt event loop."""
    prompts = []

    def intercept(*args, **kwargs):
        prompts.append(args)
        return QMessageBox.StandardButton.No

    for method in ("question", "information", "warning", "critical", "exec"):
        monkeypatch.setattr(QMessageBox, method, intercept)
    return prompts


def _flag(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def _select_job(win: PatrolWindow, job: str) -> None:
    win.panel.job_tabs.setCurrentIndex(win.panel._job_order.index(job))


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "_config", deepcopy(config._config))
    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    monkeypatch.setattr(i18n, "current_language", "zh_CN")
    for attr, val in (("is_running", False), ("is_paused", False), ("lie_detector_active", False),
                      ("latest_frame", None), ("latest_frame_monotonic", None), ("latest_frame_seq", 0)):
        monkeypatch.setattr(context, attr, val)
    monkeypatch.setattr(patrol_state, "get_runtime_root", lambda: tmp_path)
    ticks = iter(range(1, 1000))

    class _Clock:
        @staticmethod
        def now() -> datetime:
            return datetime(2026, 12, 26, 17, 0, 0) + timedelta(seconds=next(ticks))

    monkeypatch.setattr(patrol_state, "datetime", _Clock)
    monkeypatch.setattr(patrol_window, "PatrolTransport", FakeTransport)
    monkeypatch.setattr(patrol_window, "preview_source",
                        lambda: (_ for _ in ()).throw(AssertionError("must not open real capture")))
    monkeypatch.setattr(patrol_window.QtGui.QDesktopServices, "openUrl",
                        lambda _url: (_ for _ in ()).throw(AssertionError("must not open launcher")))
    return tmp_path


def _make_window(env, profile: str = "mscw_classic"):
    transport, preview = FakeTransport(), FakePreview()
    return PatrolWindow(profile, transport=transport, preview_factory=lambda: preview), transport, preview


def _cleanup(win: PatrolWindow, transport: FakeTransport) -> None:
    transport.busy = False
    win.close()


def _assert_panel_locked(win: PatrolWindow, *, allow_map: bool = False) -> None:
    assert win.panel._session_locked is True
    assert win.panel._allow_map is allow_map
    live = allow_map and win.state in ("running", "manual_waiting", "manual_active", "paused")
    assert win.panel.top_bar.isEnabled() is live
    assert win.panel.common_bar.isEnabled() is live
    assert not win.panel.cb_timer.isEnabled()
    assert not win.panel.combo_record.isEnabled()
    assert win.panel.run_mode_box.isEnabled() is False
    assert win.panel.job_picker.isEnabled() is False
    assert win.panel.job_tabs.isEnabled() is live
    assert win.panel.env_tabs.tabBar().isEnabled() is False
    assert win.panel.env_tabs.isEnabled() is allow_map


def _assert_panel_unlocked(win: PatrolWindow) -> None:
    assert win.panel._session_locked is False
    assert win.panel.top_bar.isEnabled() is True
    assert win.panel.common_bar.isEnabled() is True
    assert win.panel.run_mode_box.isEnabled() is True
    assert win.panel.job_picker.isEnabled() is True
    assert win.panel.job_tabs.isEnabled() is True
    assert win.panel.env_tabs.tabBar().isEnabled() is True
    assert win.panel.env_tabs.isEnabled() is True


def test_read_only_flow_pause_resume_and_deadline(qapp, env, monkeypatch):
    monkeypatch.setattr(app.sys, "platform", "darwin")
    assert app.has_patrol_console("mscw_classic") is True
    assert app.has_patrol_console("mscw_modern") is True
    win, transport, preview = _make_window(env)
    try:
        assert win.state == "ready" and win.panel.radio_execute.isChecked() is True
        assert win.panel.radio_read_only.isChecked() is False
        win.panel.radio_read_only.setChecked(True)
        assert win.run.text() == label("auto_mode") and win.manual.text() == label("manual_start")
        assert win.panel.isEnabled() is True and win.profile_box.isEnabled() is True

        _select_job(win, "assassin")
        same_w = win.panel._env_widgets["same"]
        assert same_w.btn_edit_bounds.isEnabled() is True
        assert win.panel.cb_timer.isChecked() is False
        assert win.dashboard.clock.text() == label("unlimited")
        win.panel.cb_timer.setChecked(True)
        win.panel.spin_seconds.setValue(5 * 3600)

        win.run.click()
        assert len(transport.starts) == 1
        first_args = transport.starts[0]
        assert "--read-only" in first_args and "--execute" not in first_args
        assert "--edit-bounds" not in first_args and _flag(first_args, "--job") == "assassin"
        assert _flag(first_args, "--seconds") == "18000"
        assert Path(_flag(first_args, "--output")).is_relative_to(env)
        _assert_panel_locked(win, allow_map=True)
        assert win.profile_box.isEnabled() is False
        assert win.capture.isEnabled() is False and win.takeover.isEnabled() is True

        started = monotonic() - 5.0
        for pkt in ({"kind": "bounds"}, {"kind": "warmup"}, {"kind": "running", "start": started}):
            transport.packet.emit(pkt)
            assert win.state == pkt["kind"]

        transport.packet.emit({"kind": "decision", "row": {
            "frame": 42, "action": "attack", "throw_mode": "high", "reason": "attack",
            "side": "right", "target_species": "green_mushroom", "evidence": "direct",
            "hp": 62.4, "mp": 41.2,
        }})
        transport.packet.emit({"kind": "execution", "row": {
            "frame": 42, "sent": "attack", "jump_press_time": started,
            "attack_press_time": started + 0.3, "throw_mode": "high",
        }})
        d = win.dashboard
        assert d.decision.text() == label("high") and d.feedback.text() == f"#42   {label('input_high')}"
        assert d.target.text() == "green_mushroom   ·   direct"
        assert (d.hp.value(), d.hp.format()) == (62, "HP  62%")
        assert (d.mp.value(), d.mp.format()) == (41, "MP  41%")

        win._run()
        assert transport.requests == ["pause"] and win.state == "stopping"
        for late in (
            {"kind": "running", "start": started + 99.0}, {"kind": "warmup"},
            {"kind": "decision", "row": {"frame": 99, "action": "attack", "hp": 10, "mp": 5}},
            {"kind": "execution", "row": {"frame": 99, "sent": "attack", "jump_press_time": 1.0}},
        ):
            transport.packet.emit(late)
        assert win.state == "stopping" and win._started == started
        assert win._decision["frame"] == 42 and win._execution["frame"] == 42
        assert d.hp.value() == 0 and d.feedback.text() == f"#42   {label('input_high')}"

        remaining = 18000 - math.ceil(12.1)
        transport.complete("pause", elapsed=12.1, hide={"confirmed": True})
        assert win.state == "paused" and win.plan is not None
        assert win._remaining == remaining and d.clock.text() == clock_text(remaining)
        _assert_panel_locked(win, allow_map=True)
        assert win.profile_box.isEnabled() is False
        assert preview.started == 1 and preview.running is True and win._monitor is True

        win.run.click()
        assert len(transport.starts) == 2 and preview.stopped == 1
        second_args = transport.starts[1]
        assert "--edit-bounds" not in second_args and "--read-only" in second_args
        assert _flag(second_args, "--seconds") == str(remaining)
        assert _flag(second_args, "--output") != _flag(first_args, "--output")
        for key in ("--job", "--character", "--attack-key", "--floor-strategy", "--hp-pct", "--mp-pct"):
            assert _flag(second_args, key) == _flag(first_args, key)

        transport.packet.emit({"kind": "running", "start": monotonic()})
        transport.complete("deadline", elapsed=remaining)
        assert win.state == "ended" and win.plan is None and win._remaining == 0
        _assert_panel_unlocked(win)
        assert win.profile_box.isEnabled() is True
    finally:
        _cleanup(win, transport)


def test_windows_stop_cues_are_async_and_skip_handoffs_and_dedicated_alarms(monkeypatch):
    scheduled = []
    monkeypatch.setattr(patrol_window.sys, "platform", "win32")
    monkeypatch.setattr(patrol_window.QTimer, "singleShot", lambda delay, cb: scheduled.append((delay, cb)))
    for reason in ("focus", "pause", "paused", "appearance_alert", "lie_detector", "human_required"):
        patrol_window._notify_windows_stop(reason)
    assert not scheduled
    patrol_window._notify_windows_stop("health")
    assert [ms for ms, _ in scheduled] == [0, 500, 1000]
    assert all(cb == patrol_window.QApplication.beep for _, cb in scheduled)


@pytest.mark.parametrize("reason", ["health", "expired"])
def test_safety_pause_never_auto_resumes(qapp, env, reason):
    win, transport, _ = _make_window(env)
    try:
        win.panel.radio_read_only.setChecked(True)
        win.run.click()
        transport.packet.emit({"kind": "running", "start": monotonic()})
        transport.complete(reason, elapsed=2.3)
        win._tick()
        qapp.processEvents()
        assert win.state == "paused" and win.reason == reason
        assert win._locked is False and win.plan is not None and len(transport.starts) == 1
        _assert_panel_locked(win, allow_map=False)
        win.takeover.click()
        assert win.state == "ended" and win.plan is None
        _assert_panel_unlocked(win)
        assert win.profile_box.isEnabled() is True
    finally:
        _cleanup(win, transport)


@pytest.mark.parametrize("execute", [False, True])
def test_manual_focus_feedback_and_diagnostics(qapp, env, execute):
    win, transport, _ = _make_window(env)
    try:
        _select_job(win, "assassin")
        win.panel.radio_execute.setChecked(execute)
        if not execute:
            win.panel.radio_read_only.setChecked(True)
        win.plan = Round.prepare(win.profile, win.panel.arguments())
        win._active_mode = "manual"
        transport.busy = True
        emit = transport.packet.emit
        emit(dict(kind="manual", focused=False))
        emit(dict(kind="macro_feedback", status="waiting", reason="unfocused",
                  focus_cause="front_pid_mismatch", focus_stage="pre_capture",
                  expected_pid=123, expected_window=321, front_pid=456, title="PRIVATE"))
        assert win.dashboard.decision.text() == label("manual_waiting")
        log = win.dashboard.history.toPlainText()
        assert "front_pid_mismatch" in log and "front_pid=456" in log and "PRIVATE" not in log
        assert win.dashboard.feedback.text() == label("wait_unfocused")
        emit(dict(kind="macro_feedback", status="waiting", reason="verifying_frame"))
        assert win.dashboard.decision.text() == label("manual_verifying")
        assert not win._manual_focused
        emit(dict(kind="manual", focused=True))
        active = label("manual_active" if execute else "manual_reading")
        assert win.dashboard.decision.text() == active
        assert "manual focused=true" in win.dashboard.history.toPlainText()
        if execute:
            emit(dict(kind="macro_feedback", status="rejected", reason="not_armed", mode="high"))
            assert win.dashboard.decision.text() == label("manual_release")
            emit(dict(kind="macro_feedback", status="ready", reason="trigger_released"))
            assert win.dashboard.decision.text() == active
            assert win.dashboard.feedback.text() == label("macro_listen")
        emit(dict(kind="manual", focused=False))
        assert win.dashboard.decision.text() == label("manual_waiting")
        assert not transport.starts and not win._manual_throws
    finally:
        _cleanup(win, transport)


def test_focus_loss_transitions_to_manual_and_never_restarts_auto(qapp, env):
    win, transport, _ = _make_window(env)
    try:
        win.panel.radio_read_only.setChecked(True)
        win.run.click()
        transport.packet.emit({"kind": "await_focus"})
        assert win.state == "await_focus" and win._started is None
        assert win.dashboard.detail.text() == label("await_focus_detail")
        transport.packet.emit({"kind": "running", "start": monotonic()})
        transport.complete("focus", elapsed=2.3)
        win._tick()
        qapp.processEvents()
        assert win.state == "manual_starting" and win._active_mode == "manual"
        assert len(transport.starts) == 2 and transport.starts[1][0] == "--manual-assist"
        assert win._locked is False and win.plan is not None
        _assert_panel_locked(win, allow_map=True)
        transport.packet.emit({"kind": "manual", "focused": False})
        assert win.state == "manual_waiting"
        assert win.dashboard.detail.text() == label("manual_waiting_detail")
        transport.packet.emit({"kind": "manual", "focused": True})
        assert win.state == "manual_active" and len(transport.starts) == 2
        assert win.dashboard.detail.text() == label("manual_active_read")
        win.takeover.click()
        assert transport.requests[-1] == "global_stop" and win.state == "stopping"
        assert not win._locked and not win.takeover.isEnabled()
        transport.complete("paused", elapsed=0)
        assert win.state == "ended" and win.plan is None and win._locked is False
        _assert_panel_unlocked(win)
        assert win.profile_box.isEnabled() is True
    finally:
        _cleanup(win, transport)


@pytest.mark.parametrize("reason", ["human_required", "appearance_alert", "lie_detector"])
def test_locked_reasons_require_ack_and_manual_resume(qapp, env, reason):
    win, transport, _ = _make_window(env)
    try:
        win.panel.radio_read_only.setChecked(True)
        win.run.click()
        transport.packet.emit({"kind": "running", "start": monotonic()})
        transport.complete(reason, elapsed=1.4)
        assert win.state == "locked" and win._locked is True
        assert win.run.isEnabled() is False and win.manual.isEnabled() is False
        _assert_panel_locked(win, allow_map=False)
        assert win.takeover.isEnabled() is True and win.takeover.text() == label("ack")
        win._shortcut("stop")
        win._shortcut("toggle")
        win._run()
        assert win._locked and len(transport.starts) == 1 and not transport.requests
        win.takeover.click()
        assert win._locked is False and win.state == "paused" and len(transport.starts) == 1
        win.run.click()
        assert len(transport.starts) == 2
    finally:
        _cleanup(win, transport)


@pytest.mark.parametrize("mode", ["auto", "manual"])
@pytest.mark.parametrize("execute", [False, True])
def test_modes_start_without_prompt_and_f12_waits_for_worker_exit(qapp, env, monkeypatch, mode, execute):
    prompts = record_startup_prompts(monkeypatch)
    win, worker, preview = _make_window(env)
    try:
        _select_job(win, "assassin")
        (win.panel.radio_execute if execute else win.panel.radio_read_only).click()
        button = win.run if mode == "auto" else win.manual
        for flag in ("is_running", "is_paused", "lie_detector_active"):
            monkeypatch.setattr(context, flag, True)
            button.click()
            assert not worker.starts and not prompts and win._problem == label("interlock")
            monkeypatch.setattr(context, flag, False)
        button.click()
        assert not prompts and len(worker.starts) == 1
        args, = worker.starts
        assert ("--manual-assist" in args) is (mode == "manual")
        assert ("--execute" in args) is execute and ("--read-only" in args) is not execute
        assert win.plan.execute is execute and not win.panel.run_mode_box.isEnabled()
        (win.panel.radio_read_only if execute else win.panel.radio_execute).click()
        assert win.panel.radio_execute.isChecked() is execute
        running = (dict(kind="running", start=monotonic()) if mode == "auto"
                   else dict(kind="manual", focused=True))
        worker.packet.emit(running)
        assert win.state == ("running" if mode == "auto" else "manual_active")
        win._shortcut("stop")
        assert worker.requests == ["global_stop"] and win.state == "stopping"
        assert worker.busy and win._global_stopping and not win._locked
        assert not win.run.isEnabled() and not win.manual.isEnabled() and not win.takeover.isEnabled()
        worker.packet.emit(running)
        worker.packet.emit(dict(kind="final", reason="global_stop", elapsed=1.0))
        win._shortcut("toggle")
        assert worker.busy and win.state == "stopping" and not win.profile_box.isEnabled()
        assert len(worker.starts) == 1 and worker.requests == ["global_stop"]
        assert not win.takeover.isEnabled() and win.takeover.text() != label("ack")
        worker.busy = False
        worker.finished.emit(0)
        worker.packet.emit(running)
        worker.packet.emit(dict(kind="manual", focused=True))
        assert win.state == "ended" and win.reason == "global_stop" and win.plan is None
        assert not win._locked and not win._global_stopping and not preview.running
        assert win.run.isEnabled() and win.manual.isEnabled() and win.profile_box.isEnabled()
        assert not win.takeover.isEnabled() and win.takeover.text() != label("ack")
        _assert_panel_unlocked(win)
        assert len(worker.starts) == 1
        button.click()
        assert len(worker.starts) == 2 and not prompts
    finally:
        _cleanup(win, worker)


def test_f12_cancels_pending_mode_change_but_cannot_dismiss_a_real_alert(qapp, env):
    win, worker, _ = _make_window(env)
    try:
        win.panel.radio_read_only.click()
        win.run.click()
        worker.packet.emit(dict(kind="running", start=monotonic()))
        win.manual.click()
        assert win._pending and worker.requests == ["pause"]
        win._shortcut("stop")
        assert worker.requests == ["pause", "global_stop"] and win._pending is None
        worker.packet.emit(dict(kind="human_required"))
        worker.complete("global_stop")
        assert win._locked and win.state == "locked" and win.takeover.text() == label("ack")
        win._shortcut("stop")
        win._shortcut("toggle")
        assert win._locked and not win.run.isEnabled() and not win.manual.isEnabled()
        win.takeover.click()
        assert not win._locked and win.plan is None and len(worker.starts) == 1
    finally:
        _cleanup(win, worker)


def test_close_waits_for_finish_and_missing_final_fails(qapp, env):
    win, transport, _ = _make_window(env)
    try:
        win.panel.radio_read_only.setChecked(True)
        win.show()
        qapp.processEvents()
        win.run.click()
        transport.packet.emit({"kind": "running", "start": monotonic()})
        win.close()
        assert transport.requests == ["close"] and win.state == "stopping" and win.isVisible() is True
        transport.complete("close", elapsed=1.0)
        qapp.processEvents()
        qapp.processEvents()
        assert win.isVisible() is False and win.timer.isActive() is False
    finally:
        _cleanup(win, transport)

    win2, transport2, _ = _make_window(env)
    try:
        win2.panel.radio_read_only.setChecked(True)
        win2.run.click()
        transport2.packet.emit({"kind": "running", "start": monotonic()})
        transport2.complete("pause", code=0, send_final=False)
        assert win2.state == "failed" and win2._problem == label("failed")
        assert win2.plan is None and win2.panel.isEnabled() is True
    finally:
        _cleanup(win2, transport2)


@pytest.mark.parametrize("job,expected_key", [("magician", None), ("assassin", "4")])
def test_execute_without_modal_keeps_hide_status_and_interlock(qapp, env, monkeypatch, job, expected_key):
    prompts = record_startup_prompts(monkeypatch)
    win, transport, _ = _make_window(env)
    try:
        _select_job(win, job)
        win.panel.radio_execute.setChecked(True)
        for flag in ("is_running", "is_paused", "lie_detector_active"):
            monkeypatch.setattr(context, flag, True)
            win.run.click()
            assert prompts == [] and transport.starts == [] and win._problem == label("interlock")
            monkeypatch.setattr(context, flag, False)

        win.run.click()
        assert len(transport.starts) == 1 and "--execute" in transport.starts[0]
        transport.packet.emit({"kind": "running", "start": monotonic()})
        win._run()
        transport.complete("pause", elapsed=1.0, hide={"confirmed": False})
        if expected_key:
            assert win._hide == "check_hide"

        win.run.click()
        assert len(transport.starts) == 2 and not prompts
    finally:
        _cleanup(win, transport)


def _plan(attack: str, *, stationary: bool = False) -> Round:
    return Round((), "tester", attack, "a", "", 60, False, stationary)


def test_decision_and_execution_kind_classification():
    throw_p, basic_p, skill_p = _plan("jump_throw"), _plan("basic"), _plan("skill")
    jbasic_p, stay_p = _plan("jump_basic"), _plan("jump_throw", stationary=True)

    for row, plan, want in (
        ({"action": "left", "reason": "explore"}, throw_p, "patrol"),
        ({"action": "up"}, throw_p, "transfer"),
        ({"phase": "switch"}, throw_p, "transfer"),
        ({"phase": "drop", "reason": "position_recovery", "action": "pause"}, throw_p, "transfer_locating"),
        ({"phase": "switch", "reason": "camera_recovery", "action": "wait"}, throw_p, "transfer_locating"),
        ({"phase": "combat", "reason": "position_recovery", "action": "pause"}, throw_p, "locating"),
        ({"paired_travel": True}, throw_p, "transfer"),
        ({"action": "attack", "throw_mode": "low"}, throw_p, "low"),
        ({"action": "attack", "throw_mode": "high"}, throw_p, "high"),
        ({"action": "attack"}, skill_p, "skill"),
        ({"action": "attack"}, basic_p, "basic"),
        ({"action": "attack"}, jbasic_p, "jump_basic"),
        ({"action": "loot_pick", "stationary_loot": {"stage": "pick"}}, stay_p, "loot"),
        ({"action": "none", "stationary_loot": {"stage": "approach"}}, stay_p, "loot"),
        ({"action": "none", "reason": "cooldown"}, throw_p, "cooldown"),
        ({"action": "none", "reason": "await_spawn"}, throw_p, "spawn"),
        ({"action": "none"}, stay_p, "stationary"),
        ({"action": "none"}, throw_p, "scanning"),
        ({"supply": "potion_hp"}, throw_p, "potion_hp"),
        ({"supply": "potion_mp"}, skill_p, "potion_mp"),
    ):
        assert decision_kind(row, plan) == want

    for row, plan, want in (
        ({"sent": "hold_left"}, throw_p, "left"),
        ({"sent": "hold_right"}, throw_p, "right"),
        ({"sent": "up"}, throw_p, "up"),
        ({"sent": "grab"}, throw_p, "grab"),
        ({"sent": "attack", "jump_press_time": 1.0, "attack_press_time": 1.1, "throw_mode": "low"}, throw_p, "low"),
        ({"sent": "attack", "jump_press_time": 1.0, "attack_press_time": 1.3, "throw_mode": "high"}, throw_p, "high"),
        ({"sent": "attack", "jump_press_time": 1.0, "attack_press_time": None}, throw_p, "jump_only"),
        ({"jump_press_time": 1.0, "attack_press_time": None}, throw_p, "jump_only"),
        ({"sent": "attack", "jump_press_time": 1.0, "attack_press_time": 1.1}, jbasic_p, "jump_basic"),
        ({"sent": "attack"}, skill_p, "skill"),
        ({"sent": "attack"}, basic_p, "basic"),
        ({"sent": "potion_hp"}, throw_p, "potion_hp"),
        ({"sent": "potion_mp"}, skill_p, "potion_mp"),
        ({"sent": None}, throw_p, "idle"),
    ):
        assert execution_kind(row, plan) == want


def test_cancel_during_setup_and_early_appearance_lock(qapp, env):
    win, worker, preview = _make_window(env)
    try:
        win.panel.radio_read_only.setChecked(True)
        win.capture.click()
        win.run.click()
        worker.packet.emit({"kind": "bounds"})
        win._run()
        worker.packet.emit({"kind": "error", "reason": "paused", "message": "cancel before run"})
        worker.busy = False
        worker.finished.emit(1)
        assert win.state == "ended" and win.reason == "cancelled"
        assert win.panel.isEnabled() and win.plan is None and preview.started == 2
        win.run.click()
        worker.packet.emit({"kind": "stopping", "reason": "appearance_alert"})
        worker.packet.emit({"kind": "error", "message": "check required"})
        worker.busy = False
        worker.finished.emit(1)
        assert win.state == "locked" and not win.run.isEnabled()
        _assert_panel_locked(win, allow_map=False)
        win.takeover.click()
        _assert_panel_unlocked(win)
        assert not worker.busy
        assert len(worker.starts) == 2
    finally:
        _cleanup(win, worker)


def test_stale_preview_and_mode_labels(qapp, env, monkeypatch):
    import numpy as np

    win, worker, _ = _make_window(env)
    try:
        win.panel.radio_read_only.setChecked(True)
        win.capture.click()
        monkeypatch.setattr(context, "latest_frame", np.zeros((36, 64, 3), dtype=np.uint8))
        win._tick()  # Capture cleared the time while a frame was still referenced.
        assert win._picture is None
        context.latest_frame_monotonic = monotonic()
        win._tick()
        assert win._picture and not win._picture.isNull()
        context.latest_frame_monotonic -= 5
        win._tick()
        assert win._picture is None
        win.panel.radio_execute.setChecked(True)
        assert label("execute") in win.dashboard.caption.text()
        assert win.dashboard.note.text() == label("armed")
        win.panel.radio_read_only.setChecked(True)
        assert label("read") in win.dashboard.caption.text()
        assert not worker.starts
    finally:
        _cleanup(win, worker)


def test_no_late_state_changes_and_malformed_feedback_blocks_patrol(qapp, env):
    win, worker, _ = _make_window(env)
    try:
        win.panel.radio_read_only.setChecked(True)
        _select_job(win, "assassin")
        win.run.click()
        worker.packet.emit({"kind": "running", "start": monotonic()})
        attack = dict(frame=30, action="attack", throw_mode="high", sent="right")
        worker.packet.emit({"kind": "execution", "row": attack})
        assert label("turn_right") in win.dashboard.feedback.text()
        assert win.dashboard.recent.text() == "—"
        attack.update(frame=31, sent="attack", jump_press_time=1, attack_press_time=1.23)
        worker.packet.emit({"kind": "execution", "row": attack})
        worker.packet.emit({"kind": "execution", "row": dict(frame=33, sent="idle")})
        assert label("idle") in win.dashboard.feedback.text()
        assert label("input_high") in win.dashboard.recent.text()
        worker.packet.emit({"kind": "decision", "row": {"action": "attack"}})
        assert worker.requests[-1] == "close" and not win.run.isEnabled()
        worker.complete("interlock", code=1, send_final=False)
        assert win.state == "failed"
        worker.packet.emit({"kind": "running", "start": monotonic()})
        assert win.state == "failed" and not worker.busy
    finally:
        _cleanup(win, worker)


def test_profile_router_and_transient_launch(qapp, env, monkeypatch):
    """All profiles use PatrolWindow; uncalibrated ones display cleanly with runs disabled."""
    from src import main

    # Routing only. Do not touch OS bootstrap, run Qt's event loop or start an engine.
    monkeypatch.setattr(app.sys, "platform", "darwin")
    assert app.has_patrol_console("mscw_classic") is True
    assert app.has_patrol_console("mscw_modern") is True
    assert app.has_patrol_console("classic_cn") is True
    for name in ("bootstrap_sys_paths", "install_gui_excepthook", "configure_app_logging",
                 "require_windows_admin_or_exit"):
        monkeypatch.setattr(main, name, lambda *args, **kw: None)
    monkeypatch.setattr(main.sys, "argv", ["app", "--profile", "mscw_classic"])
    opened = []
    monkeypatch.setattr(app, "launch_gui", lambda: opened.append(app.Desktop()) or 0)
    assert main.main() == 0
    desktop = opened[0]
    try:
        first = desktop.window
        assert not Path(config.user_path).exists()
        assert isinstance(first, PatrolWindow) and desktop.patrol is True
        assert first._available is True and not first.transport.busy and not first.source
        assert first.profile == config.get("active_profile") == "mscw_classic"

        # Disabled profile box prevents switching.
        first.profile_box.setCurrentIndex(first.profile_box.findData("classic_cn"))
        first._switch()
        first.profile_box.setEnabled(False)
        qapp.processEvents()
        assert desktop.window is first and config.get("active_profile") == "mscw_classic"

        # Uncalibrated profiles stay in PatrolWindow, disable runs, and do not borrow templates.
        for uncal in ("classic_cn",):
            cur = desktop.window
            cur.profile_box.setEnabled(True)
            cur.profile_box.setCurrentIndex(cur.profile_box.findData(uncal))
            cur._switch()
            qapp.processEvents()
            w = desktop.window
            assert isinstance(w, PatrolWindow) and desktop.patrol is True
            assert w.profile == config.get("active_profile") == uncal
            assert w._available is False
            assert w.run.isEnabled() is False and w.manual.isEnabled() is False and w.capture.isEnabled() is True
            assert w.profile_box.isEnabled() is True
            assert w.dashboard.decision.text() == label("ready")
            assert w.dashboard.detail.text() == label("standby")
            assert w.dashboard.note.text() in (label("cn_safe"), label("hud_read"))
            assert w.classic.status.text() and w.classic.isVisible()
            assert w.panel.isVisible() and w.panel.client_controls is w.classic
            assert w.panel.run_mode_box.isVisible() and not w.panel.run_mode_box.isEnabled()
            assert w.panel.radio_read_only.isChecked() and w.panel.env_tabs.count() == 4
            assert not w.classic.edit.isEnabled() and not w.manual.isEnabled()

        # Switching back to calibrated profile restores PatrolWindow controls cleanly.
        cur = desktop.window
        cur.profile_box.setCurrentIndex(cur.profile_box.findData("mscw_classic"))
        cur._switch()
        qapp.processEvents()
        restored = desktop.window
        assert isinstance(restored, PatrolWindow) and desktop.patrol is True
        assert restored._available is True and not restored.transport.busy and not restored.source
        assert restored.run.isEnabled() is True and restored.manual.isEnabled() is True
    finally:
        desktop.window.close()


@pytest.mark.parametrize("language", ["zh_CN", "zh_TW", "en_US"])
def test_desktop_fonts_and_activation(qapp, env, monkeypatch, language):
    from src.gui.qt_compat import QWidget
    from src.gui.theme import MIN_UI_FONT_PX, apply_dark_theme

    monkeypatch.setattr(i18n, "current_language", language)
    apply_dark_theme(qapp)
    win, worker, _ = _make_window(env)
    try:
        win.show()
        _select_job(win, "assassin")
        for mode in win.panel._env_order:
            win.panel.env_tabs.setCurrentIndex(win.panel._env_order.index(mode))
            qapp.processEvents()
            for widget in win.findChildren(QWidget):
                font = widget.font()
                assert font.pixelSize() >= MIN_UI_FONT_PX or font.pointSizeF() >= 9, widget.objectName()
        assert win.dashboard.decision.text() == label("ready") != "ready"
        assert win.dashboard.recent_title.text() == label("recent") != "recent"
    finally:
        _cleanup(win, worker)


def _select_env(win: PatrolWindow, mode: str) -> None:
    win.panel.env_tabs.setCurrentIndex(win.panel._env_order.index(mode))


@pytest.mark.parametrize("mode,payload,want", [
    ("same", {"kind": "annotation_saved", "mode": "same",
              "bounds": {"left": 10, "right": 140, "patrol_left": 24, "patrol_right": 131.5}},
     lambda: label("annotation_saved_same", left="24", right="131.5")),
    ("paired", {"kind": "annotation_saved", "mode": "paired",
                "pair": {"rope_x": 80.5, "upper": {"y": 103.5}, "lower": {"y": 145}}},
     lambda: label("annotation_saved_paired", upper="103.5", lower="145", rope="80.5")),
])
def test_annotation_save_preserves_state_and_settings(qapp, env, monkeypatch, mode, payload, want):
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("annotation must not confirm execute")))
    win, transport, preview = _make_window(env)
    try:
        _select_job(win, "assassin")
        win.panel.radio_execute.setChecked(True)
        win.panel.cb_timer.setChecked(True)
        win.panel.spin_seconds.setValue(900)
        prior_output = env / "prior_run"
        prior_output.mkdir()
        win.output = prior_output
        win._last_plan = _plan("jump_throw")
        win._execution = {"frame": 7, "sent": "attack", "jump_press_time": 1.0, "attack_press_time": 1.2, "throw_mode": "low"}
        win._recent = (7, "low")
        win._hide = "check_hide" if mode == "same" else ""
        win._log("prior patrol log")
        prior_log = win.dashboard.history.toPlainText()
        win.capture.click()
        assert preview.started == 1 and preview.stopped == 0

        _select_env(win, mode)
        win.panel._env_widgets[mode].btn_edit_bounds.click()
        assert len(transport.starts) == 1
        args = transport.starts[0]
        assert args[0] == "--annotate-only"
        assert _flag(args, "--profile") == "mscw_classic"
        assert _flag(args, "--job") == "assassin"
        assert _flag(args, "--character") == "assassin_main"
        assert _flag(args, "--floor-strategy") == mode
        for forbidden in ("--execute", "--read-only", "--output", "--scene", "--edit-bounds"):
            assert forbidden not in args
        assert win.state == "annotation_capture" and win.plan is None
        assert win.dashboard.caption.text() == label("annotation_read")
        assert win.dashboard.caption.styleSheet() == ""
        if mode == "same":
            assert win.dashboard.note.text() == label("check_hide")
            assert win.dashboard.detail.text() == label("annotation_hint")
        else:
            assert win.dashboard.note.text() == label("annotation_hint")
            assert "assassin_main" in win.dashboard.detail.text()
        _assert_panel_locked(win, allow_map=False)
        assert win.profile_box.isEnabled() is False
        assert win.run.isEnabled() is False and win.cancel_editor.isEnabled() is True
        assert win.cancel_editor.isHidden() is False
        assert win.cancel_editor.text() == label("annotation_cancel")
        assert preview.started == 1 and preview.stopped == 0

        # Duplicate requests, patrol starts, and profile switches are ignored while annotating.
        win._annotate(mode)
        win._run()
        win.profile_box.setCurrentIndex(win.profile_box.findData("classic_cn"))
        win._switch()
        assert len(transport.starts) == 1 and win.profile == "mscw_classic"

        transport.packet.emit({"kind": "annotating"})
        assert win.state == "annotating" and win.dashboard.decision.text() == label("annotating")
        transport.packet.emit(payload)
        transport.busy = False
        transport.finished.emit(0)
        transport.packet.emit({"kind": "annotating"})  # late event ignored

        expected = want()
        assert win.state == "ready" and win.plan is None and win._annotation is None
        assert win.panel.isEnabled() is True and win.profile_box.isEnabled() is True
        assert win.run.isEnabled() is True and win.cancel_editor.isHidden() is True
        assert win.cancel_editor.isEnabled() is False
        assert win.panel.radio_execute.isChecked() is True and win.panel.spin_seconds.value() == 900
        assert win.dashboard.clock.text() == clock_text(900)
        assert win.output == prior_output and win.dashboard.folder.isEnabled() is True
        if mode == "same":
            assert win._hide == "check_hide" and win.dashboard.note.text() == label("check_hide")
        else:
            assert win.dashboard.note.text() == label("armed")
        assert win._recent == (7, "low") and label("input_low") in win.dashboard.recent.text()
        assert prior_log in win.dashboard.history.toPlainText()
        assert expected in win.dashboard.history.toPlainText()
        assert expected in win.dashboard.detail.text()
        assert "assassin_main" in win.dashboard.history.toPlainText()
        assert preview.started == 1 and preview.stopped == 0 and win._monitor is True

        # Saved coordinates stay visible until a job switch or another start.
        win._sync()
        assert expected in win.dashboard.detail.text()
        assert win.plan is None and len(transport.starts) == 1

        # The prior character's range belongs in the log, not the new job's status.
        _select_job(win, "magician")
        assert win.dashboard.detail.text() == label("standby")
        assert expected in win.dashboard.history.toPlainText()
        assert len(transport.starts) == 1
    finally:
        _cleanup(win, transport)


def test_annotation_cancel_and_late_saved_ignored(qapp, env):
    win, transport, _ = _make_window(env)
    try:
        _select_job(win, "assassin")
        _select_env(win, "same")
        win.panel.radio_execute.setChecked(True)
        win.panel._env_widgets["same"].btn_edit_bounds.click()
        assert win.dashboard.note.text() == label("annotation_hint")
        assert win.dashboard.preview.text() == label("annotation_browser")
        transport.packet.emit({"kind": "annotating"})

        win.cancel_editor.click()
        assert transport.requests == ["pause"] and win.state == "annotation_stopping"
        assert win.cancel_editor.isEnabled() is False
        transport.packet.emit({"kind": "annotation_saved", "mode": "same",
                               "bounds": {"patrol_left": 10, "patrol_right": 90}})
        transport.packet.emit({"kind": "error", "reason": "paused", "message": "cancelled"})
        transport.busy = False
        transport.finished.emit(1)

        assert win.state == "ready" and win.plan is None and win.panel.isEnabled() is True
        assert win.panel.radio_execute.isChecked() is True
        assert label("annotation_cancelled") in win.dashboard.detail.text()
        assert label("annotation_saved_same", left="10", right="90") not in win.dashboard.history.toPlainText()
        assert len(transport.starts) == 1
    finally:
        _cleanup(win, transport)


@pytest.mark.parametrize("packets,code,expected_key", [
    ([{"kind": "error", "reason": "browser_closed", "message": "window closed"}], 1, "annotation_failed"),
    ([{"kind": "annotation_cancelled"}], 0, "annotation_cancelled"),
    ([{"kind": "error", "reason": "cancelled", "message": "closed in browser"}], 1, "annotation_cancelled"),
    ([{"kind": "annotation_saved", "mode": "paired",
       "pair": {"rope_x": 50, "upper": {"y": 10}, "lower": {"y": 40}}}], 0, "annotation_failed"),
    ([{"kind": "annotation_saved", "mode": "same",
       "bounds": {"patrol_left": True, "patrol_right": 80}}], 0, "annotation_failed"),
    ([{"kind": "annotation_saved", "mode": "same",
       "bounds": {"patrol_left": 80, "patrol_right": 80}}], 0, "annotation_failed"),
    ([{"kind": "annotation_saved", "mode": "same",
       "bounds": {"patrol_left": 12, "patrol_right": 80}}], 1, "annotation_failed"),
    ([], 0, "annotation_failed"),
])
def test_annotation_errors_never_report_saved(qapp, env, packets, code, expected_key):
    win, transport, _ = _make_window(env)
    try:
        _select_job(win, "assassin")
        _select_env(win, "same")
        win.panel._env_widgets["same"].btn_edit_bounds.click()
        transport.packet.emit({"kind": "annotating"})
        for pkt in packets:
            transport.packet.emit(pkt)
        transport.busy = False
        transport.finished.emit(code)

        assert win.state == "ready" and win.plan is None and win.panel.isEnabled() is True
        assert label(expected_key) in win.dashboard.detail.text()
        assert label(expected_key) in win.dashboard.history.toPlainText()
        history = win.dashboard.history.toPlainText()
        assert not any(saved in history for saved in ("12–80", "Y 10", "80–80"))
    finally:
        _cleanup(win, transport)


def test_annotation_start_error_close_wait_and_interlocks(qapp, env, monkeypatch):
    win, transport, _ = _make_window(env)
    try:
        win.panel.radio_read_only.setChecked(True)
        _select_job(win, "assassin")
        _select_env(win, "same")
        for flag in ("is_running", "is_paused", "lie_detector_active"):
            monkeypatch.setattr(context, flag, True)
            win.panel._env_widgets["same"].btn_edit_bounds.click()
            assert transport.starts == [] and win._problem == label("interlock")
            monkeypatch.setattr(context, flag, False)

        win._annotate("auto")
        assert transport.starts == [] and win._problem == label("annotation_failed")

        with monkeypatch.context() as mp:
            mp.setattr(win.panel, "annotation_arguments",
                       lambda: ["--annotate-only", "--profile", "mscw_classic", "--job", "assassin",
                                "--character", "assassin_main", "--floor-strategy", "paired"])
            win._annotate("same")
            assert transport.starts == [] and win._problem == label("annotation_failed")

        def _boom(_args):
            raise RuntimeError("spawn failed")

        orig_start = transport.start
        transport.start = _boom
        win.panel._env_widgets["same"].btn_edit_bounds.click()
        assert win.state == "ready" and win._annotation is None and win.panel.isEnabled() is True
        assert label("annotation_failed") in win.dashboard.detail.text()
        assert "spawn failed" in win.dashboard.note.text()
        transport.start = orig_start

        # Ordinary user pause allows editing but must not re-arm any helper.
        win.run.click()
        transport.packet.emit({"kind": "running", "start": monotonic()})
        transport.complete("pause", elapsed=1.0)
        assert win.plan is not None
        _assert_panel_locked(win, allow_map=True)
        win._annotate("same")
        assert len(transport.starts) == 2 and transport.starts[1][0] == "--annotate-only"
        transport.packet.emit({"kind": "annotation_cancelled"})
        transport.busy = False
        transport.finished.emit(0)
        assert len(transport.starts) == 2 and win.state == "paused"
        assert not transport.busy and win.plan is not None
        win.manual.click()
        assert len(transport.starts) == 3 and transport.starts[2][0] == "--manual-assist"

        # Protection pause blocks annotation; single global stop clears paused plan.
        transport.complete("health", elapsed=0)
        assert win.state == "paused" and win.reason == "health"
        _assert_panel_locked(win, allow_map=False)
        win._annotate("same")
        assert len(transport.starts) == 3
        win.takeover.click()
        assert win.plan is None and win.state == "ended"

        # Window close waits for annotation process to finish.
        win.show()
        qapp.processEvents()
        win.panel._env_widgets["same"].btn_edit_bounds.click()
        win.close()
        assert transport.requests[-1] == "close" and win.state == "annotation_stopping"
        assert win.isVisible() is True
        transport.packet.emit({"kind": "annotation_saved", "mode": "same",
                               "bounds": {"patrol_left": 1, "patrol_right": 50}})
        transport.busy = False
        transport.finished.emit(1)
        qapp.processEvents()
        qapp.processEvents()
        assert win.isVisible() is False and win.timer.isActive() is False
    finally:
        _cleanup(win, transport)


def test_annotation_locked_reason_requires_ack(qapp, env):
    win, transport, _ = _make_window(env)
    try:
        _select_job(win, "assassin")
        _select_env(win, "paired")
        win.panel._env_widgets["paired"].btn_edit_bounds.click()
        transport.packet.emit({"kind": "error", "reason": "appearance_alert", "message": "alert"})
        transport.busy = False
        transport.finished.emit(1)
        assert win.state == "locked" and win._locked is True
        _assert_panel_locked(win, allow_map=False)
        assert win.run.isEnabled() is False
        win.takeover.click()
        assert win._locked is False
        _assert_panel_unlocked(win)
    finally:
        _cleanup(win, transport)

def test_annotation_save_committed_just_before_cancel(qapp, env):
    win, transport, _ = _make_window(env)
    try:
        _select_job(win, "assassin")
        win.panel._env_widgets["same"].btn_edit_bounds.click()
        transport.packet.emit({"kind": "annotating"})
        win.cancel_editor.click()
        transport.packet.emit({"kind": "annotation_saved", "mode": "same",
                               "bounds": {"patrol_left": 11, "patrol_right": 93}})
        transport.busy = False
        transport.finished.emit(0)
        assert win.dashboard.detail.text() == label("annotation_saved_same", left="11", right="93")
        assert not win.plan and len(transport.starts) == 1
    finally:
        _cleanup(win, transport)

@pytest.mark.parametrize("metric", ["hp", "mp"])
def test_threshold_drag_and_keys_keep_real_reading_separate(qapp, env, metric):
    from src.gui.qt_compat import QT_LIB, Qt
    if QT_LIB == "PyQt6":
        from PyQt6.QtTest import QTest
    else:
        from PySide6.QtTest import QTest
    win, tx, _ = _make_window(env)
    try:
        win.show()
        qapp.processEvents()
        win._paint_vitals(81, 45)
        bar = getattr(win.dashboard, metric)
        spin = getattr(win.panel, "spin_" + metric)
        reading = bar.value()
        key = getattr(win.panel, "hk_" + metric)
        assert win.dashboard.card.isAncestorOf(bar) and bar.isAncestorOf(spin) and bar.isAncestorOf(key)
        assert spin.isVisible() and key.isVisible()
        for pct in (100, 0, 53):
            spin.setFocus()
            spin.selectAll()
            QTest.keyClicks(spin, str(pct))
            QTest.keyClick(spin, Qt.Key.Key_Return)
            assert spin.value() == pct and bar.value() == reading
        point = QtCore.QPoint(round(6 + .7 * (bar.width() - 12)), 24)
        QTest.mousePress(bar, Qt.MouseButton.LeftButton, pos=QtCore.QPoint(6, 24))
        QTest.mouseMove(bar, point)
        QTest.mouseRelease(bar, Qt.MouseButton.LeftButton, pos=point)
        assert spin.value() == 70 and bar.value() == reading
        QTest.keyClick(bar, Qt.Key.Key_Left)
        assert spin.value() == 69 and bar.value() == reading
        win._locked = True
        win._sync()
        QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=QtCore.QPoint(6, 24))
        assert spin.value() == 69
    finally:
        _cleanup(win, tx)


@pytest.mark.parametrize("switch", [True, False])
def test_recovery_display_cannot_override_user_action(qapp, env, switch):
    win, transport, _ = _make_window(env)
    try:
        win.panel.radio_read_only.setChecked(True)
        win.run.click()
        send = transport.packet.emit
        send(dict(kind="running", start=monotonic()))
        send(dict(kind="waiting", reason="focus"))
        assert win.dashboard.decision.text() == label("recovery_wait")
        assert label("auto_mode") in win.dashboard.detail.text()
        assert win._active_mode == "auto" and len(transport.starts) == 1
        send(dict(kind="resumed", reason="focus"))
        assert win._recovery_reason is None and win._active_mode == "auto"
        send(dict(kind="waiting", reason="health_unreadable"))
        if switch:
            win.manual.click()
            assert transport.requests[-1] == "pause"
        else:
            win.takeover.click()
            assert transport.requests[-1] == "global_stop"
        send(dict(kind="resumed", reason="health_unreadable"))
        send(dict(kind="waiting", reason="capture"))
        assert win._recovery_reason is None and win.state == "stopping"
        transport.complete("paused", elapsed=1.0)
        qapp.processEvents()
        assert len(transport.starts) == (2 if switch else 1)
        if switch:
            assert win._active_mode == "manual"
            send(dict(kind="manual", focused=True))
            send(dict(kind="waiting", reason="capture"))
            assert label("manual_mode") in win.dashboard.detail.text()
            win.takeover.click()
            transport.complete("global_stop", elapsed=0.)
        assert win.plan is None
    finally:
        win.close()
