"""Offline unit tests for PatrolTransport using fakes and local Python stubs."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable

import pytest

from src.core.paths import get_bundle_root
from src.gui import patrol_transport
from src.gui.patrol_transport import (
    MAX_PROTOCOL_LINE_BYTES,
    PatrolTransport,
    build_patrol_worker_command,
)
from src.gui.qt_compat import QtCore, Signal


@pytest.fixture(scope="module")
def core_app(qapp) -> QtCore.QCoreApplication:
    return qapp


def _wait_until(condition: Callable[[], bool], timeout_ms: int = 8000) -> bool:
    if condition():
        return True
    loop = QtCore.QEventLoop()
    poll_timer = QtCore.QTimer()
    poll_timer.setInterval(10)
    deadline_timer = QtCore.QTimer()
    deadline_timer.setSingleShot(True)
    timed_out = False

    def _on_poll() -> None:
        if condition():
            loop.quit()

    def _on_timeout() -> None:
        nonlocal timed_out
        timed_out = True
        loop.quit()

    poll_timer.timeout.connect(_on_poll)
    deadline_timer.timeout.connect(_on_timeout)
    poll_timer.start()
    deadline_timer.start(timeout_ms)
    loop.exec()
    poll_timer.stop()
    deadline_timer.stop()
    return not timed_out and condition()


class _FakeProcess(QtCore.QObject):
    started = Signal()
    readyReadStandardOutput = Signal()
    readyReadStandardError = Signal()
    errorOccurred = Signal(object)
    finished = Signal(int, object)

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self.cwd: str | None = None
        self.channel_mode: object | None = None
        self.started_program: str | None = None
        self.started_args: list[str] | None = None
        self.writes: list[bytes] = []
        self.stdout_queue = bytearray()
        self.stderr_queue = bytearray()
        self.error_text = ""
        self.delete_later_called = False
        self.on_start: Callable[[_FakeProcess], None] | None = None
        self.write_return_override: int | None = None

    def setWorkingDirectory(self, path: str) -> None:
        self.cwd = path

    def setProcessChannelMode(self, mode: object) -> None:
        self.channel_mode = mode

    def start(self, program: str, arguments: list[str]) -> None:
        self.started_program = program
        self.started_args = list(arguments)
        if self.on_start is not None:
            self.on_start(self)

    def write(self, data: bytes) -> int:
        if self.write_return_override is not None:
            return self.write_return_override
        self.writes.append(bytes(data))
        return len(data)

    def readAllStandardOutput(self) -> bytes:
        data = bytes(self.stdout_queue)
        self.stdout_queue.clear()
        return data

    def readAllStandardError(self) -> bytes:
        data = bytes(self.stderr_queue)
        self.stderr_queue.clear()
        return data

    def errorString(self) -> str:
        return self.error_text

    def deleteLater(self) -> None:
        self.delete_later_called = True

    def kill(self) -> None:
        raise AssertionError("PatrolTransport must never call kill()")

    def terminate(self) -> None:
        raise AssertionError("PatrolTransport must never call terminate()")

    def waitForStarted(self, _msecs: int = 0) -> bool:
        raise AssertionError("PatrolTransport must never block with waitForStarted()")

    def waitForFinished(self, _msecs: int = 0) -> bool:
        raise AssertionError("PatrolTransport must never block with waitForFinished()")

    def waitForReadyRead(self, _msecs: int = 0) -> bool:
        raise AssertionError("PatrolTransport must never block with waitForReadyRead()")

    def waitForBytesWritten(self, _msecs: int = 0) -> bool:
        raise AssertionError("PatrolTransport must never block with waitForBytesWritten()")


def _write_stub_worker(path: Path) -> None:
    path.write_text(
        """
import json
import os
import sys
import threading
import time

watchdog = threading.Timer(8.0, lambda: os._exit(9))
watchdog.daemon = True
watchdog.start()

stdout = sys.stdout.buffer
stderr = sys.stderr.buffer
stdin = sys.stdin.buffer


def send_raw(data):
    stdout.write(data)
    stdout.flush()


def send_json(obj):
    send_raw((json.dumps(obj, ensure_ascii=False) + "\\n").encode("utf-8"))


first_line = stdin.readline().decode("utf-8").strip()
first_ts = time.monotonic()
send_json({"kind": "first_stdin", "line": first_line})
if first_line != "ping":
    send_raw(json.dumps({"kind": "early_exit", "line": first_line}).encode("utf-8"))
    os._exit(0)

# Malformed stdout protocol lines
send_raw(b"not-json\\n")
send_raw(b"[1, 2, 3]\\n")
send_raw(b'{"missing": "kind"}\\n')
send_raw(b'{"kind": 123}\\n')

# Split multi-byte UTF-8 Chinese text across stderr chunks
err_bytes = "中文日志第一行\\n".encode("utf-8")
split_err = err_bytes.index("中".encode("utf-8")) + 1
stderr.write(err_bytes[:split_err])
stderr.flush()
time.sleep(0.01)
stderr.write(err_bytes[split_err:])
stderr.flush()

# Chunked ~2MB preview JSON line split inside a UTF-8 Chinese character
preview_obj = {
    "kind": "preview",
    "data": "A" * (2 * 1024 * 1024),
    "note": "中文预览",
}
preview_bytes = (json.dumps(preview_obj, ensure_ascii=False) + "\\n").encode("utf-8")
note_idx = preview_bytes.index("中".encode("utf-8")) + 1
chunk_size = 32768
pos = 0
while pos < len(preview_bytes):
    end = min(pos + chunk_size, len(preview_bytes))
    if pos < note_idx < end:
        end = note_idx
    send_raw(preview_bytes[pos:end])
    if end == note_idx:
        time.sleep(0.01)
    pos = end

second_line = stdin.readline().decode("utf-8").strip()
second_ts = time.monotonic()
send_json(
    {
        "kind": "second_stdin",
        "line": second_line,
        "dt": round(second_ts - first_ts, 3),
    }
)

third_line = stdin.readline().decode("utf-8").strip()
stderr.write("收尾无换行中文日志".encode("utf-8"))
stderr.flush()
send_raw(json.dumps({"kind": "tail", "line": third_line}, ensure_ascii=False).encode("utf-8"))
""".lstrip(),
        encoding="utf-8",
    )


def test_build_patrol_worker_command_source_and_frozen() -> None:
    rel_exe = os.path.join("some_venv", "bin", "python")
    prog, args, cwd = build_patrol_worker_command(
        ["--profile", "mscw_classic"],
        frozen=False,
        executable=rel_exe,
    )
    assert os.path.isabs(prog)
    assert prog == os.path.abspath(rel_exe)
    assert args == ["-u", "-m", "tools.patrol_worker", "--profile", "mscw_classic"]
    assert cwd == get_bundle_root()

    frozen_prog, frozen_args, frozen_cwd = build_patrol_worker_command(
        ["--read-only"],
        frozen=True,
        executable=sys.executable,
    )
    assert frozen_prog == os.path.abspath(sys.executable)
    assert frozen_args == ["--patrol-worker", "--read-only"]
    assert frozen_cwd == get_bundle_root()

    with pytest.raises(TypeError):
        build_patrol_worker_command("--bad-string")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_patrol_worker_command(b"--bad-bytes")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_patrol_worker_command([123])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        build_patrol_worker_command(["--bad\x00arg"])


def test_invalid_start_arguments_do_not_change_busy_or_emit_finished(
    core_app: QtCore.QCoreApplication,
) -> None:
    transport = PatrolTransport()
    finished_codes: list[int] = []
    transport.finished.connect(finished_codes.append)

    with pytest.raises(TypeError):
        transport.start("--not-a-list")  # type: ignore[arg-type]

    assert transport.busy is False
    assert finished_codes == []


def test_stub_handshake_heartbeat_chunked_2mb_preview_stderr_and_tail(
    core_app: QtCore.QCoreApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    stub = tmp_path / "stub_worker.py"
    _write_stub_worker(stub)
    monkeypatch.setattr(
        patrol_transport,
        "build_patrol_worker_command",
        lambda args: (os.path.abspath(sys.executable), ["-u", str(stub), *args], str(tmp_path)),
    )

    transport = PatrolTransport()
    events: list[tuple[str, object]] = []
    packets: list[dict[str, object]] = []
    logs: list[str] = []
    finished_codes: list[int] = []
    busy_at_finish: list[bool] = []

    def _on_packet(pkt: object) -> None:
        assert isinstance(pkt, dict)
        packets.append(pkt)
        events.append(("packet", pkt.get("kind")))
        if pkt.get("kind") == "second_stdin":
            assert transport.request("close") is True

    def _on_log(text: str) -> None:
        logs.append(text)
        events.append(("log", text))

    def _on_finished(code: int) -> None:
        busy_at_finish.append(transport.busy)
        finished_codes.append(code)
        events.append(("finished", code))

    transport.packet.connect(_on_packet)
    transport.log.connect(_on_log)
    transport.finished.connect(_on_finished)

    transport.start(["--stub"])
    assert transport.busy is True
    assert _wait_until(lambda: len(finished_codes) >= 1, timeout_ms=8000)

    assert finished_codes == [0]
    assert busy_at_finish == [False]
    assert transport.busy is False
    assert events[-1] == ("finished", 0)

    by_kind = {pkt["kind"]: pkt for pkt in packets}
    assert by_kind["first_stdin"]["line"] == "ping"
    assert by_kind["second_stdin"]["line"] == "ping"
    assert 0.25 <= float(by_kind["second_stdin"]["dt"]) <= 4.0
    assert by_kind["tail"]["line"] == "close"

    preview = by_kind["preview"]
    assert preview["note"] == "中文预览"
    assert preview["data"] == "A" * (2 * 1024 * 1024)

    assert "中文日志第一行" in logs
    assert "收尾无换行中文日志" in logs
    assert any("JSON 解析失败" in msg for msg in logs)
    assert any("JSON 对象" in msg for msg in logs)
    assert any("kind" in msg for msg in logs)


@pytest.mark.parametrize("command", ["pause", "takeover", "close"])
def test_stub_early_cancel_before_started_sends_command_without_ping(
    core_app: QtCore.QCoreApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    command: str,
) -> None:
    stub = tmp_path / f"stub_early_{command}.py"
    _write_stub_worker(stub)
    monkeypatch.setattr(
        patrol_transport,
        "build_patrol_worker_command",
        lambda args: (os.path.abspath(sys.executable), ["-u", str(stub), *args], str(tmp_path)),
    )

    transport = PatrolTransport()
    packets: list[dict[str, object]] = []
    finished_codes: list[int] = []
    transport.packet.connect(packets.append)
    transport.finished.connect(finished_codes.append)

    transport.start(["--stub"])
    assert transport.request(command) is True
    assert _wait_until(lambda: len(finished_codes) >= 1, timeout_ms=5000)

    assert finished_codes == [0]
    assert packets[0] == {"kind": "first_stdin", "line": command}
    assert packets[1] == {"kind": "early_exit", "line": command}


def test_inline_started_signal_prioritizes_stop_and_discards_stale_heartbeat(core_app, monkeypatch):
    """Reproduce Windows' synchronous started emission on every test platform."""
    transport = PatrolTransport()
    old, new = _FakeProcess(transport), _FakeProcess(transport)
    processes = iter((old, new))
    old.on_start = new.on_start = lambda p: p.started.emit()
    monkeypatch.setattr(transport, "_create_process", lambda: next(processes))
    transport.start(["--one"])
    assert transport.request("takeover")
    assert old.writes == [b"takeover\n"]
    old.finished.emit(0, QtCore.QProcess.ExitStatus.NormalExit)

    transport.start(["--two"])
    core_app.processEvents()
    assert old.writes == [b"takeover\n"]
    assert new.writes == [b"ping\n"]
    assert transport._heartbeat_timer.isActive()
    new.finished.emit(0, QtCore.QProcess.ExitStatus.NormalExit)


def test_fake_control_ordering_duplicate_start_and_heartbeat_stop(
    core_app: QtCore.QCoreApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeProcess] = []
    transport = PatrolTransport()

    def _factory() -> _FakeProcess:
        proc = _FakeProcess(transport)
        created.append(proc)
        return proc

    monkeypatch.setattr(transport, "_create_process", _factory)
    monkeypatch.setattr(
        patrol_transport,
        "build_patrol_worker_command",
        lambda args: ("/abs/python", ["-u", "-m", "tools.patrol_worker", *args], "/abs/root"),
    )

    finished_codes: list[int] = []
    transport.finished.connect(finished_codes.append)

    with pytest.raises(ValueError):
        transport.request("resume")
    assert transport.request("pause") is False

    # Case 1: pause then close before started; never sends ping
    transport.start(["--one"])
    assert transport.busy is True
    with pytest.raises(RuntimeError):
        transport.start(["--dup"])
    assert len(created) == 1

    proc1 = created[0]
    assert proc1.started_program == "/abs/python"
    assert proc1.started_args == ["-u", "-m", "tools.patrol_worker", "--one"]
    assert proc1.cwd == "/abs/root"
    assert proc1.channel_mode == QtCore.QProcess.ProcessChannelMode.SeparateChannels

    assert transport.request("pause") is True
    assert transport.request("pause") is False
    assert transport.request("close") is True
    assert transport.request("takeover") is False
    assert proc1.writes == []

    proc1.started.emit()
    assert proc1.writes == [b"pause\n", b"close\n"]
    assert transport._heartbeat_timer.isActive() is False

    proc1.finished.emit(0, QtCore.QProcess.ExitStatus.NormalExit)
    assert finished_codes == [0]
    assert transport.busy is False
    assert proc1.delete_later_called is True

    # Case 2: normal start sends ping, pause stops heartbeat, close still forwarded
    transport.start(["--two"])
    proc2 = created[1]
    proc2.started.emit()
    assert proc2.writes == [b"ping\n"]
    assert transport._heartbeat_timer.isActive() is True

    assert transport.request("pause") is True
    assert proc2.writes == [b"ping\n", b"pause\n"]
    assert transport._heartbeat_timer.isActive() is False

    assert transport.request("close") is True
    assert proc2.writes == [b"ping\n", b"pause\n", b"close\n"]
    assert transport.request("takeover") is False

    # CrashExit with exitCode 0 must not report 0, and must never auto-restart
    proc2.finished.emit(0, QtCore.QProcess.ExitStatus.CrashExit)
    assert finished_codes == [0, -1]
    assert len(created) == 2
    assert proc2.delete_later_called is True


def test_failed_to_start_sync_async_write_error_and_real_qprocess(
    core_app: QtCore.QCoreApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    transport = PatrolTransport()
    finished_codes: list[int] = []
    logs: list[str] = []
    transport.finished.connect(finished_codes.append)
    transport.log.connect(logs.append)

    monkeypatch.setattr(
        patrol_transport,
        "build_patrol_worker_command",
        lambda args: ("/abs/python", ["-u", *args], "/abs/root"),
    )

    # Asynchronous FailedToStart followed by spurious finished signal
    fake1 = _FakeProcess(transport)
    monkeypatch.setattr(transport, "_create_process", lambda: fake1)
    transport.start(["--async-fail"])
    fake1.error_text = "No such file"
    fake1.errorOccurred.emit(QtCore.QProcess.ProcessError.FailedToStart)
    fake1.finished.emit(0, QtCore.QProcess.ExitStatus.NormalExit)
    assert finished_codes == [-1]
    assert transport.busy is False
    assert fake1.delete_later_called is True
    assert any("启动失败" in msg and "No such file" in msg for msg in logs)

    # Synchronous FailedToStart emitted inside proc.start()
    fake2 = _FakeProcess(transport)
    fake2.on_start = lambda p: p.errorOccurred.emit(QtCore.QProcess.ProcessError.FailedToStart)
    monkeypatch.setattr(transport, "_create_process", lambda: fake2)
    transport.start(["--sync-fail"])
    assert finished_codes == [-1, -1]
    assert transport.busy is False
    assert fake2.delete_later_called is True

    # Synchronous exception raised inside proc.start()
    fake3 = _FakeProcess(transport)

    def _boom(_proc: _FakeProcess) -> None:
        raise OSError("launch boom")

    fake3.on_start = _boom
    monkeypatch.setattr(transport, "_create_process", lambda: fake3)
    transport.start(["--exc-fail"])
    assert finished_codes == [-1, -1, -1]
    assert transport.busy is False
    assert any("launch boom" in msg for msg in logs)

    # WriteError stops heartbeat and waits for finished without emitting finished early
    fake4 = _FakeProcess(transport)
    monkeypatch.setattr(transport, "_create_process", lambda: fake4)
    transport.start(["--write-err"])
    fake4.started.emit()
    assert transport._heartbeat_timer.isActive() is True
    fake4.errorOccurred.emit(QtCore.QProcess.ProcessError.WriteError)
    assert transport._heartbeat_timer.isActive() is False
    assert finished_codes == [-1, -1, -1]
    assert any("写入" in msg for msg in logs)
    fake4.finished.emit(2, QtCore.QProcess.ExitStatus.NormalExit)
    assert finished_codes == [-1, -1, -1, 2]

    # Real QProcess FailedToStart using a guaranteed nonexistent binary path
    missing_bin = str(tmp_path / "does_not_exist_patrol_stub")
    monkeypatch.undo()
    monkeypatch.setattr(
        patrol_transport,
        "build_patrol_worker_command",
        lambda args: (missing_bin, list(args), str(tmp_path)),
    )
    real_transport = PatrolTransport()
    real_codes: list[int] = []
    real_logs: list[str] = []
    real_transport.finished.connect(real_codes.append)
    real_transport.log.connect(real_logs.append)
    real_transport.start([])
    assert _wait_until(lambda: len(real_codes) >= 1, timeout_ms=5000)
    assert real_codes == [-1]
    assert real_transport.busy is False
    assert any("启动失败" in msg for msg in real_logs)


def test_stale_signals_ignored_and_restart_allowed_inside_finished(
    core_app: QtCore.QCoreApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeProcess] = []
    transport = PatrolTransport()
    monkeypatch.setattr(
        transport,
        "_create_process",
        lambda: (p := _FakeProcess(transport), created.append(p))[0],
    )
    monkeypatch.setattr(
        patrol_transport,
        "build_patrol_worker_command",
        lambda args: ("/abs/python", ["-u", *args], "/abs/root"),
    )

    packets: list[dict[str, object]] = []
    logs: list[str] = []
    finished_codes: list[int] = []
    transport.packet.connect(packets.append)
    transport.log.connect(logs.append)

    def _on_finished(code: int) -> None:
        finished_codes.append(code)
        if len(finished_codes) == 1:
            assert transport.busy is False
            transport.start(["--second"])

    transport.finished.connect(_on_finished)

    transport.start(["--first"])
    sid1 = transport._session_id
    proc1 = created[0]
    proc1.finished.emit(0, QtCore.QProcess.ExitStatus.NormalExit)

    assert len(created) == 2
    proc2 = created[1]
    assert transport.busy is True
    assert proc1.delete_later_called is True
    assert proc2.writes == []

    # Simulate both disconnected signal emissions and already-queued callbacks from proc1
    proc1.stdout_queue.extend(b'{"kind":"stale_signal"}\n')
    proc1.stderr_queue.extend("过期日志\n".encode("utf-8"))
    proc1.started.emit()
    proc1.readyReadStandardOutput.emit()
    proc1.readyReadStandardError.emit()
    proc1.errorOccurred.emit(QtCore.QProcess.ProcessError.FailedToStart)
    proc1.finished.emit(9, QtCore.QProcess.ExitStatus.NormalExit)

    transport._on_started(sid1, proc1)
    transport._on_stdout_ready(sid1, proc1)
    transport._on_stderr_ready(sid1, proc1)
    transport._on_error(sid1, proc1, QtCore.QProcess.ProcessError.FailedToStart)
    transport._on_process_finished(sid1, proc1, 9, QtCore.QProcess.ExitStatus.NormalExit)

    assert packets == []
    assert logs == []
    assert finished_codes == [0]
    assert transport.busy is True
    assert proc2.writes == []

    proc2.started.emit()
    assert proc2.writes == [b"ping\n"]
    proc2.stdout_queue.extend(b'{"kind":"fresh"}')
    proc2.readyReadStandardOutput.emit()
    proc2.finished.emit(0, QtCore.QProcess.ExitStatus.NormalExit)

    assert packets == [{"kind": "fresh"}]
    assert finished_codes == [0, 0]
    assert transport.busy is False
    assert proc2.delete_later_called is True


def test_oversized_stdout_and_invalid_utf8_resynchronize(
    core_app: QtCore.QCoreApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = PatrolTransport()
    fake = _FakeProcess(transport)
    monkeypatch.setattr(transport, "_create_process", lambda: fake)
    monkeypatch.setattr(
        patrol_transport,
        "build_patrol_worker_command",
        lambda args: ("/abs/python", ["-u", *args], "/abs/root"),
    )

    packets: list[dict[str, object]] = []
    logs: list[str] = []
    finished_codes: list[int] = []
    transport.packet.connect(packets.append)
    transport.log.connect(logs.append)
    transport.finished.connect(finished_codes.append)

    transport.start(["--framing"])
    fake.started.emit()

    fake.stdout_queue.extend(b"x" * (MAX_PROTOCOL_LINE_BYTES + 16))
    fake.readyReadStandardOutput.emit()
    fake.stdout_queue.extend(b'junk\n\r\n\xff\xfe\r\n{"kind":"recovered"}\r\n')
    fake.readyReadStandardOutput.emit()
    fake.stderr_queue.extend(b"\xff\xe4\xb8\xad\n")
    fake.readyReadStandardError.emit()
    fake.finished.emit(0, QtCore.QProcess.ExitStatus.NormalExit)

    assert packets == [{"kind": "recovered"}]
    assert finished_codes == [0]
    assert sum("超过" in msg for msg in logs) == 1
    assert any("UTF-8" in msg for msg in logs)
    assert any("中" in msg for msg in logs)


@pytest.mark.parametrize("job,via_main", [("magician", False), ("assassin", True)])
def test_real_configuration_checks_over_transport(qapp, job, via_main, tmp_path, monkeypatch):
    """Use real stdin/stdout and v15's offline path. Never start a capture session."""
    from src.gui.patrol_panel import PatrolPanel

    panel = PatrolPanel("mscw_classic")
    try:
        panel.job_tabs.setCurrentIndex(panel._job_order.index(job))
        panel.cb_skip_turn.setChecked(True)
        # The desktop now defaults to execute. Never carry it into an offline worker.
        panel.radio_read_only.setChecked(True)
        args = panel.arguments()
        assert args[-1] == "--read-only"
        args[-1] = "--check-loadout"
        output = tmp_path / "not created"
        args.extend(["--output", str(output)])
    finally:
        panel.close()

    if via_main:
        def entry_point(arguments):
            program, flags, cwd = build_patrol_worker_command(arguments, frozen=True)
            return program, ["-u", "-m", "src.main", *flags], cwd
        monkeypatch.setattr(patrol_transport, "build_patrol_worker_command", entry_point)

    worker = PatrolTransport()
    loop = QtCore.QEventLoop()
    codes, packets, logs = [], [], []
    worker.finished.connect(codes.append)
    worker.finished.connect(loop.quit)
    worker.packet.connect(packets.append)
    worker.log.connect(logs.append)
    deadline = QtCore.QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    deadline.start(30000)
    worker.start(args)
    if worker.busy:
        loop.exec()
    deadline.stop()
    if worker.busy:
        worker.request("close")
        worker._process.waitForFinished(5000)
        pytest.fail("Timed out waiting for offline configuration check")
    from src.version import __version__
    assert codes == [0], (codes, logs, packets)
    assert packets == [{"kind": "loadout_checked", "version": __version__, "profile": "mscw_classic",
                        "job": job, "character": args[args.index("--character") + 1]}]
    assert not output.exists()
    assert any("verified / verified" in msg for msg in logs)
    assert any(job in msg for msg in logs)
