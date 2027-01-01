"""No game capture, window activation, native key dispatch or browser."""
import json
from pathlib import Path
import sys
from threading import get_ident
from types import SimpleNamespace

import pytest

import tools
from src.core.config import config
from src.gui.patrol_transport import PatrolTransport
from src.gui.patrol_window import PatrolWindow
from src.gui.qt_compat import QtCore, QtWidgets, Signal
from tests.test_patrol_transport import _FakeProcess, _wait_until
from tests.test_patrol_window import env
from tools import patrol_worker
from tools.patrol_bounds_editor import EditorCancelled
from tools.route_channel import (
    MAX_ROUTE_PACKET_BYTES, RouteChannel, bind_channel, current_channel, reply_line,
)


@pytest.mark.parametrize("flags", [
    ["--profile", "mscw_modern"],
    ["--annotate-only", "--floor-strategy", "paired"],
    ["--classic-patrol", "--edit"],
])
def test_worker_dispatch_binds_and_resets_route_context(monkeypatch, flags):
    from src.core import patrol_performance

    called = []
    obs = patrol_worker.PatrolObserver(emit=lambda _: None)
    assert obs._handle_line(b"ping")

    def run(*args, observer):
        called.append((observer, current_channel()))

    monkeypatch.setattr(patrol_performance, "configure_worker", lambda *_: None)
    monkeypatch.setattr(tools, "trial_v15", SimpleNamespace(main=run), raising=False)
    monkeypatch.setattr(tools, "patrol_annotation", SimpleNamespace(annotate=run), raising=False)
    monkeypatch.setitem(sys.modules, "tools.classic_session", SimpleNamespace(run_classic=run))
    monkeypatch.setattr(sys, "argv", ["worker", *flags])
    outer = object()
    with bind_channel(outer):
        assert patrol_worker._run_with_observer(obs) == 0
        assert current_channel() is outer
    assert current_channel() is None
    assert called == [(obs, obs.route_channel)]


def test_retry_ack_original_model_local_result_and_heartbeat():
    model = dict(mode="paired", map_source="fixed", image="A" * 50000,
                 nested=[{"choices": [list(range(128))]}])
    receipt, events, saves = object(), [], []
    thread = get_ident()

    def submit(data):
        assert get_ident() == thread
        saves.append(data)
        if len(saves) == 1:
            raise ValueError("重试")
        if len(saves) == 2:
            raise OSError("只读")
        return receipt

    def emit(packet):
        assert current_channel() is None
        events.append(packet)
        if packet["kind"] in {"route_open", "route_failed"}:
            obs._handle_line(b"ping")
            obs._handle_line(reply_line("stale", None).rstrip())
            obs._handle_line(reply_line(packet["editor"], {"x": len(events)}).rstrip())

    obs = patrol_worker.PatrolObserver(emit=emit)
    assert obs._handle_line(b"ping")
    obs.start()
    try:
        with bind_channel(obs.route_channel):
            result = current_channel().edit_route(model, submit, cancelled=obs.stop_reason, timeout=3)
    finally:
        obs.close()
    assert result is receipt and obs.stop_reason() is None
    assert saves == [{"x": 1}, {"x": 2}, {"x": 3}]
    assert [event["kind"] for event in events] == ["route_open", "route_failed", "route_failed", "route_saved"]
    assert events[0]["model"] == model
    assert [p["message"] for p in events[1:3]] == ["重试", "只读"]
    assert set(events[-1]) == {"kind", "editor"}


@pytest.mark.parametrize("cause, error", [
    ("cancel", EditorCancelled), ("timeout", TimeoutError), ("heartbeat", RuntimeError),
    ("global_stop", RuntimeError), ("close", RuntimeError), ("pause", RuntimeError),
    ("callback", RuntimeError), ("pipe", RuntimeError),
])
def test_cancel_or_terminal_signal_during_validation_never_commits(cause, error):
    now = [0.]
    events = []
    saved = []
    stop = [None]
    obs = patrol_worker.PatrolObserver(clock=lambda: now[0])
    assert obs._handle_line(b"ping")

    def emit(packet):
        events.append(packet)
        if packet["kind"] == "route_open":
            assert obs._handle_line(reply_line(packet["editor"], {"x": 2}).rstrip())

    channel = obs.route_channel
    channel._send = emit

    def submit(data):
        if cause == "cancel":
            obs._handle_line(reply_line(events[0]["editor"], None).rstrip())
        elif cause == "callback":
            stop[0] = "abort"
        elif cause == "pipe":
            obs._fail_pipe()
        elif cause in ("heartbeat", "timeout"):
            now[0] = 4.0 if cause == "heartbeat" else 1.0
        else:
            obs._handle_line(cause.encode())
        channel.check_active()
        saved.append(data)

    with pytest.raises(error):
        channel.edit_route({"mode": "same"}, submit, cancelled=lambda: stop[0], timeout=1)
    assert [p["kind"] for p in events] == ["route_open", "route_closed"]
    assert not saved
    if cause == "heartbeat":
        assert obs.stop_reason() == "interlock"


def test_cancel_while_waiting_and_late_replies_cannot_reach_next_edit():
    events, saved = [], []

    def emit(packet):
        events.append(packet)
        if packet["kind"] == "route_open":
            assert channel.receive(json.dumps({"op": "submit", "editor": "old", "payload": {"x": 45}}))
            assert channel.receive(json.dumps({"op": "cancel", "editor": packet["editor"]}))

    channel = RouteChannel(emit, lambda: None)
    for _ in range(2):
        with pytest.raises(EditorCancelled):
            channel.edit_route({"mode": "same"}, saved.append, cancelled=None, timeout=1)
    assert events[0]["editor"] != events[2]["editor"]
    assert not saved
    with pytest.raises(ValueError):
        channel.edit_route({"image": "x" * MAX_ROUTE_PACKET_BYTES}, saved.append, cancelled=None, timeout=1)
    assert len(events) == 4


def test_timeout_without_any_reply_or_broken_guard_never_submits():
    packets = []
    channel = RouteChannel(packets.append, lambda: None)

    def fail():
        raise ValueError("broken stop guard")

    def submit(_):
        pytest.fail("unrequested save")

    with pytest.raises(TimeoutError):
        channel.edit_route({"mode": "same"}, submit, cancelled=None, timeout=.02)
    with pytest.raises(RuntimeError):
        channel.edit_route({"mode": "paired"}, submit, cancelled=fail, timeout=1)
    assert [p["kind"] for p in packets] == ["route_open", "route_closed"]


def test_invalid_or_nonfinite_reply_is_a_terminal_protocol_error():
    for cmd in (b"route {", b'route {"op":"submit","editor":"x","payload":{"x":NaN}}',
                b'route {"op":"submit","editor":"x","payload":{"x":1e999}}',
                b'route {"op":"submit","editor":"x","payload":[]}'):
        obs = patrol_worker.PatrolObserver()
        assert not obs._handle_line(cmd)
        assert obs.stop_reason() == "interlock"
    with pytest.raises(ValueError):
        reply_line("editor", {"image": "A" * patrol_worker.MAX_CMD_LINE_BYTES})


class _Dialog(QtWidgets.QDialog):
    submitted = Signal(dict)

    def __init__(self, parent, model, theme):
        super().__init__(parent)
        self.model, self.theme = model, theme
        self.errors = []
        self.committed = False

    def saved(self):
        self.committed = True
        self.accept()

    def failed(self, error):
        self.errors.append(error)

    def exec(self):
        pytest.fail("The editor must not run a blocking dialog loop")


def _deliver(proc, kind, editor, **fields):
    packet = dict(kind=kind, editor=editor, **fields)
    proc.stdout_queue.extend(json.dumps(packet).encode("utf8") + b"\n")
    proc.readyReadStandardOutput.emit()


@pytest.mark.parametrize("version, mode", [("mscw_classic", "same"), ("mscw_modern", "paired"), ("classic_cn", "same")])
def test_attached_dialog_heartbeat_retry_ack_stop_and_stale_events(qapp, env, monkeypatch, version, mode):
    assert config.switch_profile(version, persist=False)
    monkeypatch.setitem(sys.modules, "src.gui.route_editor", SimpleNamespace(RouteEditorDialog=_Dialog))
    transport = PatrolTransport()
    monkeypatch.setattr(transport, "_create_process", lambda: _FakeProcess(transport))
    window = PatrolWindow(version, transport=transport, preview_factory=lambda: pytest.fail("no capture"))
    model = dict(mode=mode, image="A" * 20000)
    normal = QtCore.QProcess.ExitStatus.NormalExit

    def launch():
        transport.start(["--offline"])
        proc = transport._process
        proc.started.emit()
        return proc

    try:
        proc = launch()
        session = transport.route_session
        _deliver(proc, "route_open", "first", model=model)
        dialog = window._route.dialog
        assert dialog.isVisible() and dialog.parent() is window
        assert dialog.model == model and dialog.theme is window.appearance.theme
        dialog.submitted.emit({"left": 1})
        dialog.submitted.emit({"left": 2})
        assert proc.writes == [b"ping\n", reply_line("first", {"left": 1})]
        assert transport._heartbeat_timer.isActive()
        transport._on_heartbeat_timeout()
        assert proc.writes[-1] == b"ping\n"
        _deliver(proc, "route_failed", "late", message="old")
        _deliver(proc, "route_failed", "first", message="retry")
        assert dialog.errors == ["retry"] and dialog.isVisible()
        dialog.submitted.emit({"left": 3})
        assert proc.writes[-1] == reply_line("first", {"left": 3})
        _deliver(proc, "route_saved", "first")
        assert dialog.committed and not dialog.isVisible()
        _deliver(proc, "route_open", "second", model=model)
        window._route.dialog.reject()
        assert proc.writes[-1] == reply_line("second", None)
        _deliver(proc, "route_closed", "second")
        assert transport._heartbeat_timer.isActive()
        _deliver(proc, "route_open", "third", model=model)
        abandoned = window._route.dialog
        proc.finished.emit(0, normal)
        assert not abandoned.isVisible() and window._route.dialog is None

        proc = launch()
        window._packet(dict(kind="route_open", route_session=session, editor="old", model=model))
        assert window._route.dialog is None
        assert not transport.send_route(session, "old", {"x": 3})
        _deliver(proc, "route_open", "new", model=model)
        other = window._route.dialog
        abandoned.submitted.emit({"x": 5})
        _deliver(proc, "route_saved", "old")
        assert proc.writes == [b"ping\n"] and other.isVisible()
        other.submitted.emit({"x": 7})
        window._shortcut("stop")
        assert not other.isVisible() and window._route.dialog is None
        assert proc.writes[-1] == b"global_stop\n"
        assert not transport._heartbeat_timer.isActive()
        _deliver(proc, "route_open", "during_stop", model=model)
        assert window._route.dialog is None
    finally:
        if transport.busy:
            transport._process.finished.emit(0, normal)
        window.close()
        window.deleteLater()


@pytest.mark.parametrize("stop", ["button", "shortcut", "exit"])
def test_actual_busy_dialog_cannot_block_terminal_actions(qapp, env, monkeypatch, stop):
    from tests.test_route_editor import _model

    assert config.switch_profile("mscw_classic", persist=False)
    transport = PatrolTransport()
    monkeypatch.setattr(transport, "_create_process", lambda: _FakeProcess(transport))
    window = PatrolWindow("mscw_classic", transport=transport, preview_factory=lambda: pytest.fail("no capture"))
    window.show()
    transport.start(["--offline"])
    proc = transport._process
    proc.started.emit()
    try:
        _deliver(proc, "route_open", "pending", model=_model(previous=True))
        dialog = window._route.dialog
        dialog.save.click()
        dialog.reject()
        assert dialog.busy and dialog.isVisible()
        if stop == "button":
            window.takeover.click()
        elif stop == "shortcut":
            window._shortcut("stop")
        else:
            window.close()
        assert proc.writes[-1] == (b"close\n" if stop == "exit" else b"global_stop\n")
        assert not dialog.isVisible() and not window._route.active
        _deliver(proc, "route_saved", "pending")
        assert window._route.dialog is None
    finally:
        proc.finished.emit(0, QtCore.QProcess.ExitStatus.NormalExit)
        qapp.processEvents()
        window.close()
        window.deleteLater()


@pytest.mark.parametrize("paired", [False, True])
def test_native_dialog_round_trip_through_actual_worker_pipes(qapp, env, monkeypatch, paired):
    """A stub trial and synthetic image exercise the real JSON, QProcess and Qt dialog."""
    from src.core.i18n import i18n
    from src.gui import patrol_transport
    from src.gui.route_editor import RouteEditorDialog
    from tests.test_route_editor import _model

    model = _model(paired=paired, previous=True)
    model["padding"] = "q" * 65536  # exceed one pipe buffer
    path = env / "model.json"
    path.write_text(json.dumps(model), encoding="utf8")
    stub = """
import json, sys, tools
from pathlib import Path
from types import SimpleNamespace
from tools import patrol_worker
from tools.route_channel import current_channel
model = json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
def trial(*, observer):
    attempts = []
    def submit(data):
        assert ('upper' if model['mode']=='paired' else 'review') in data
        attempts.append(data)
        if len(attempts) == 1:
            raise ValueError('retry-synthetic')
        current_channel().check_active()
        return object()
    current_channel().edit_route(model, submit, cancelled=observer.stop_reason, timeout=15)
    observer.event('final', reason='done')
tools.trial_v15 = SimpleNamespace(main=trial)
sys.argv = ['worker']
raise SystemExit(patrol_worker.main())
"""
    monkeypatch.setattr(patrol_transport, "build_patrol_worker_command",
                        lambda _: (sys.executable, ["-u", "-c", stub, str(path)], str(env)))
    # Child imports the same isolated workspace even when pytest was not run from the root.
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1]))
    assert config.switch_profile("mscw_classic", persist=False)
    transport = PatrolTransport()
    window = PatrolWindow("mscw_classic", transport=transport, preview_factory=lambda: pytest.fail("no capture"))
    logs, exit_codes, accepted = [], [], []
    transport.log.connect(logs.append)
    transport.finished.connect(exit_codes.append)
    window.show()
    try:
        transport.start(["--synthetic"])
        assert _wait_until(lambda: window._route.dialog is not None or bool(exit_codes))
        dialog = window._route.dialog
        assert isinstance(dialog, RouteEditorDialog), logs
        assert dialog.isVisible() and not dialog.isModal()
        assert window.takeover.isEnabled() and not window.run.isEnabled() and not window.manual.isEnabled()
        assert not window.profile_box.isEnabled() and not window.layout_box.isEnabled()
        window._shortcut("toggle")
        assert transport.route_session is not None
        titles = set()
        for code in ("en_US", "zh_TW", "zh_CN"):
            monkeypatch.setattr(i18n, "current_language", code)
            window._translate()
            titles.add(dialog.windowTitle())
        assert len(titles) >= 2
        window.appearance.toggle_light()
        window._tick()
        assert dialog.theme is window.appearance.theme
        dialog.accepted.connect(lambda: accepted.append(True))
        assert dialog.save.isEnabled()
        dialog.save.click()
        assert _wait_until(lambda: not dialog.busy or bool(exit_codes))
        assert dialog.message.text() == "retry-synthetic" and dialog.isVisible()
        assert transport._heartbeat_timer.isActive()
        was_active = dialog.isActiveWindow()
        dialog.save.click()
        assert _wait_until(lambda: bool(exit_codes))
        assert exit_codes == [0] and accepted == [True], logs
        assert window._route.dialog is None and not window._route.active
        assert window.isVisible() and window.profile_box.isEnabled()
        if was_active:
            assert _wait_until(window.isActiveWindow)
    finally:
        if transport.busy:
            window._request("close")
            _wait_until(lambda: not transport.busy)
        window.close()
        window.deleteLater()
