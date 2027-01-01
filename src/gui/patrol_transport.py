"""Non-blocking Qt QProcess transport for the patrol worker subprocess."""

from __future__ import annotations

import codecs
import json
import os
import sys
from time import time
from typing import Any, Callable, Sequence
from uuid import uuid4

from src.core.paths import get_bundle_root, is_frozen
from src.gui.qt_compat import QtCore, Signal
from src.telemetry import startup
from tools.route_channel import MAX_ROUTE_PACKET_BYTES, ROUTE_EVENTS, reply_line

HEARTBEAT_INTERVAL_MS = 500
MAX_PROTOCOL_LINE_BYTES = MAX_ROUTE_PACKET_BYTES
MAX_STDERR_LINE_BYTES = 64 * 1024
_LOG_PREVIEW_LIMIT = 160
_PING_BYTES = b"ping\n"
_CONTROL_COMMANDS = frozenset({"pause", "global_stop", "takeover", "close"})

_ERROR_MESSAGES = {
    QtCore.QProcess.ProcessError.FailedToStart: "巡航子进程启动失败",
    QtCore.QProcess.ProcessError.Crashed: "巡航子进程异常退出",
    QtCore.QProcess.ProcessError.Timedout: "巡航子进程操作超时",
    QtCore.QProcess.ProcessError.WriteError: "写入巡航子进程失败",
    QtCore.QProcess.ProcessError.ReadError: "读取巡航子进程输出失败",
    QtCore.QProcess.ProcessError.UnknownError: "巡航子进程发生未知错误",
}


def build_patrol_worker_command(
    arguments: Sequence[str],
    *,
    frozen: bool | None = None,
    executable: str | None = None,
    cwd: str | None = None,
) -> tuple[str, list[str], str]:
    """Build ``(program, args, cwd)`` for launching the patrol worker without a shell."""
    if isinstance(arguments, (str, bytes)):
        raise TypeError("arguments 必须是字符串序列，不能是单个字符串或字节串")
    arg_list: list[str] = []
    for item in arguments:
        if not isinstance(item, str):
            raise TypeError(f"arguments 元素必须是 str，收到 {type(item).__name__}")
        if "\x00" in item:
            raise ValueError("arguments 元素不能包含空字符")
        arg_list.append(item)

    raw_executable = sys.executable if executable is None else executable
    if not isinstance(raw_executable, str) or not raw_executable.strip():
        raise ValueError("可执行文件路径不能为空")
    program = os.path.abspath(raw_executable)

    work_dir = get_bundle_root() if cwd is None else os.path.abspath(cwd)
    use_frozen = is_frozen() if frozen is None else bool(frozen)
    if use_frozen:
        command_args = ["--patrol-worker", *arg_list]
    else:
        command_args = ["-u", "-m", "tools.patrol_worker", *arg_list]
    return program, command_args, work_dir


def _to_bytes(chunk: object) -> bytes:
    if not chunk:
        return b""
    if isinstance(chunk, (bytes, bytearray)):
        return bytes(chunk)
    if isinstance(chunk, memoryview):
        return chunk.tobytes()
    data = getattr(chunk, "data", None)
    if callable(data):
        raw = data()
        if isinstance(raw, (bytes, bytearray)):
            return bytes(raw)
        return bytes(raw)
    return bytes(chunk)


def _truncate_text(text: str, limit: int = _LOG_PREVIEW_LIMIT) -> str:
    compact = text.replace("\r", "\\r").replace("\n", "\\n")
    if len(compact) <= limit:
        return compact
    return f"{compact[:limit]}..."


def _normalize_exit_code(exit_code: int, exit_status: object) -> int:
    code = int(exit_code)
    if exit_status != QtCore.QProcess.ExitStatus.NormalExit and code == 0:
        return -1
    return code


class PatrolTransport(QtCore.QObject):
    """Manage a single patrol worker QProcess with JSON-line framing and heartbeats."""

    packet = Signal(object)
    log = Signal(str)
    finished = Signal(int)

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._heartbeat_timer = QtCore.QTimer(self)
        self._heartbeat_timer.setSingleShot(False)
        self._heartbeat_timer.setInterval(HEARTBEAT_INTERVAL_MS)
        self._heartbeat_timer.timeout.connect(self._on_heartbeat_timeout)

        self._process: QtCore.QProcess | None = None
        self._starting_process: QtCore.QProcess | None = None
        self._signal_connections: list[tuple[Any, Callable[..., Any]]] = []
        self._session_id = 0
        self._console_id = uuid4().hex
        self.observation_profile = ""
        self._view_token = self._view_start = ""
        self._startup_mode = None
        self._startup_execute = False
        self._startup_evidence = None
        self.map_profile = ""
        self.map_enabled = self._map_start_enabled = False
        self._active = False
        self._finishing = False
        self._started = False
        self._stopping = False
        self._finished_emitted = False

        self._pending_commands: list[str] = []
        self._sent_commands: set[str] = set()

        self._stdout_buffer = bytearray()
        self._stdout_scan_pos = 0
        self._discarding_oversized_stdout_line = False

        self._stderr_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._stderr_text_buffer = ""

    @property
    def busy(self) -> bool:
        """Return True while a subprocess session is launching, running, or winding down."""
        return self._active

    def entry_failure(self, mode, execute, message, fallback):
        """A failed preflight has no child. Reserve its own ordered segment."""
        if self.busy or not self.observation_profile:
            return
        self._session_id += 1
        startup.publish(console=self._console_id, segment=self._session_id,
                        profile=self.observation_profile, mode=mode, execute=execute,
                        evidence=startup.classify(message, fallback))

    def start(self, arguments: list[str]) -> None:
        """Start the patrol worker subprocess with the given CLI arguments."""
        if self.busy:
            raise RuntimeError("巡航子进程已在运行中，不能重复启动")

        program, command_args, work_dir = build_patrol_worker_command(arguments)

        self._session_id += 1
        session_id = self._session_id
        self._startup_mode = self._startup_evidence = None
        self._launch_time = time()
        if (self.observation_profile and ("--read-only" in arguments or "--execute" in arguments)
                and not any(flag in arguments for flag in ("--annotate-only", "--edit", "--check-loadout"))):
            self._startup_execute = "--execute" in arguments
            self._startup_mode = ("manual" if "--manual-assist" in arguments or "--manual" in arguments
                                  else "stationary" if "--stationary" in arguments
                                  else "patrol")
        self._active = True
        self._finishing = False
        self._started = False
        self._stopping = False
        self._finished_emitted = False
        self._pending_commands.clear()
        self._sent_commands.clear()
        self._stdout_buffer.clear()
        self._stdout_scan_pos = 0
        self._discarding_oversized_stdout_line = False
        self._stderr_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._stderr_text_buffer = ""

        proc: QtCore.QProcess | None = None
        try:
            proc = self._create_process()
            self._process = proc
            if isinstance(proc, QtCore.QProcess):
                # An automatic/manual handoff starts a fresh process. Group the
                # segments without exposing the character, HWND or output path.
                env = QtCore.QProcessEnvironment.systemEnvironment()
                env.insert("MAPLEAP_CONSOLE_ID", self._console_id)
                self._view_start = self._view_token
                env.insert("MAPLEAP_VIEW_TOKEN", self._view_start)
                env.insert("MAPLEAP_VIEW_PROFILE", self.observation_profile)
                self._map_start_enabled = bool(self.map_enabled)
                env.insert("MAPLEAP_MAPPING_PROFILE", self.map_profile)
                env.insert("MAPLEAP_MAPPING", "1" if self.map_enabled else "0")
                env.insert("MAPLEAP_SEGMENT_ID", str(session_id))
                from src.core.patrol_performance import preset
                env.insert("MAPLEAP_PERFORMANCE", preset(getattr(self, "performance_preset", None)).name)
                if env.value("MAPLEAP_EFFICIENCY") != "0":
                    env.insert("MAPLEAP_EFFICIENCY", "1" if getattr(self, "track_efficiency", False) else "0")
                proc.setProcessEnvironment(env)
            proc.setWorkingDirectory(work_dir)
            proc.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.SeparateChannels)
            self._connect_process(session_id, proc)
            self._starting_process = proc
            try:
                proc.start(program, command_args)
            finally:
                self._starting_process = None
        except Exception as exc:
            if self._active and session_id == self._session_id and not self._finished_emitted:
                self._finish_session(session_id, proc, -1, error_log=f"启动巡航子进程异常：{exc}")

    @property
    def route_session(self) -> int | None:
        """Only an actively running process can accept an editor reply."""
        if (not self._active or not self._started or self._finishing
                or self._stopping or self._process is None):
            return None
        return self._session_id

    def send_route(self, session: int, editor: str, payload: dict | None) -> bool:
        # A dialog callback can outlive its QProcess during a mode switch.
        # Editor replies are not terminal commands: keep heartbeats running.
        if session is None or session != self.route_session:
            return False
        return self._write_bytes(self._process, reply_line(editor, payload), "巡航标注")

    def update_settings(self, settings) -> bool:
        if (not self._active or not self._started or self._finishing
                or self._stopping or self._process is None):
            return False
        payload = json.dumps(settings.to_dict(), allow_nan=False, separators=(",", ":"))
        return self._write_bytes(self._process, f"settings {payload}\n".encode("ascii"), "运行设置")

    def set_view(self, token):
        """Only this console can relay a locally granted view to its child."""
        self._view_token = token or ""
        if self.route_session is not None:
            line = "view " + (self._view_token or "off") + "\n"
            self._write_bytes(self._process, line.encode("ascii"), "MCP")

    def set_mapping(self, enabled):
        self.map_enabled = bool(enabled)
        if (self.map_profile and self._active and self._started and not self._finishing
                and not self._stopping and self._process is not None):
            self._write_bytes(self._process, b"mapping_on\n" if enabled else b"mapping_off\n", "地图采集")

    def review(self, command: str) -> bool:
        """A mark or view toggle must never suspend the independent heartbeat."""
        if command not in ("review_mark", "evidence_on", "evidence_off"):
            return False
        if (not self._active or not self._started or self._finishing
                or self._stopping or self._process is None):
            return False
        return self._write_bytes(self._process, (command + "\n").encode("ascii"), "回放")

    def request(self, command: str) -> bool:
        """Send a terminal request and stop heartbeats for this worker."""
        if not isinstance(command, str) or command not in _CONTROL_COMMANDS:
            raise ValueError(f"不支持的巡航控制指令：{command!r}")
        if not self._active or self._finishing or self._process is None:
            return False

        self._stopping = True
        self._heartbeat_timer.stop()

        if not self._started:
            if "close" in self._pending_commands or command in self._pending_commands:
                return False
            self._pending_commands.append(command)
            return True

        if "close" in self._sent_commands or command in self._sent_commands:
            return False
        return self._write_control_command(self._process, command)

    def _create_process(self) -> QtCore.QProcess:
        return QtCore.QProcess(self)

    def _is_active(self, session_id: int, proc: QtCore.QProcess | None) -> bool:
        return (
            self._active
            and not self._finishing
            and not self._finished_emitted
            and session_id == self._session_id
            and proc is not None
            and proc is self._process
        )

    def _connect_process(self, session_id: int, proc: QtCore.QProcess) -> None:
        connections: list[tuple[Any, Callable[..., Any]]] = [
            (proc.started, lambda sid=session_id, p=proc: self._on_started(sid, p)),
            (
                proc.readyReadStandardOutput,
                lambda sid=session_id, p=proc: self._on_stdout_ready(sid, p),
            ),
            (
                proc.readyReadStandardError,
                lambda sid=session_id, p=proc: self._on_stderr_ready(sid, p),
            ),
            (
                proc.errorOccurred,
                lambda err, sid=session_id, p=proc: self._on_error(sid, p, err),
            ),
            (
                proc.finished,
                lambda code, status, sid=session_id, p=proc: self._on_process_finished(
                    sid, p, code, status
                ),
            ),
        ]
        self._signal_connections = []
        for sig, slot in connections:
            sig.connect(slot)
            self._signal_connections.append((sig, slot))

    def _detach_process(self, proc: QtCore.QProcess | None) -> None:
        for sig, slot in self._signal_connections:
            try:
                sig.disconnect(slot)
            except (TypeError, RuntimeError, ValueError):
                pass
        self._signal_connections.clear()
        if self._process is proc:
            self._process = None
        if proc is not None:
            delete_later = getattr(proc, "deleteLater", None)
            if callable(delete_later):
                delete_later()

    def _on_started(self, session_id: int, proc: QtCore.QProcess) -> None:
        if not self._is_active(session_id, proc) or self._started:
            return
        self._started = True

        if self._stopping:
            pending = list(self._pending_commands)
            self._pending_commands.clear()
            for cmd in pending:
                if not self._is_active(session_id, proc):
                    return
                if not self._write_control_command(proc, cmd):
                    break
            return

        # Windows can emit started inside QProcess.start(). Give an immediate
        # pause/stop on this UI turn priority, without delaying control writes.
        if self._starting_process is proc:
            QtCore.QTimer.singleShot(0, lambda: self._begin_heartbeat(session_id, proc))
        else:
            self._begin_heartbeat(session_id, proc)

    def _begin_heartbeat(self, session_id: int, proc: QtCore.QProcess) -> None:
        if not self._is_active(session_id, proc) or self._stopping:
            return
        if self._write_bytes(proc, _PING_BYTES, "心跳指令"):
            if self._is_active(session_id, proc) and self._started and not self._stopping:
                self._heartbeat_timer.start()
                if self.map_enabled != self._map_start_enabled:
                    self.set_mapping(self.map_enabled)
                if self._view_token != self._view_start:
                    self.set_view(self._view_token)

    def _on_heartbeat_timeout(self) -> None:
        proc = self._process
        if (
            not self._active
            or self._finishing
            or self._stopping
            or not self._started
            or proc is None
        ):
            self._heartbeat_timer.stop()
            return
        if not self._write_bytes(proc, _PING_BYTES, "心跳指令"):
            self._heartbeat_timer.stop()

    def _write_control_command(self, proc: QtCore.QProcess, command: str) -> bool:
        self._sent_commands.add(command)
        return self._write_bytes(proc, f"{command}\n".encode("utf-8"), f"控制指令 {command}")

    def _write_bytes(self, proc: QtCore.QProcess, data: bytes, label: str) -> bool:
        try:
            written = proc.write(data)
        except Exception as exc:
            self._heartbeat_timer.stop()
            self.log.emit(f"向巡航子进程发送{label}失败：{exc}")
            return False
        if written is None or written < len(data):
            self._heartbeat_timer.stop()
            detail = self._safe_error_string(proc)
            message = f"向巡航子进程发送{label}失败"
            if detail:
                message = f"{message}：{detail}"
            self.log.emit(message)
            return False
        return True

    def _on_stdout_ready(self, session_id: int, proc: QtCore.QProcess) -> None:
        if not self._is_active(session_id, proc):
            return
        events = self._drain_stdout(proc, flush_remainder=False)
        self._emit_events(events)

    def _on_stderr_ready(self, session_id: int, proc: QtCore.QProcess) -> None:
        if not self._is_active(session_id, proc):
            return
        events = self._drain_stderr(proc, flush_remainder=False)
        self._emit_events(events)

    def _on_error(
        self,
        session_id: int,
        proc: QtCore.QProcess,
        error: object,
    ) -> None:
        if not self._is_active(session_id, proc):
            return
        base = _ERROR_MESSAGES.get(error, f"巡航子进程错误（{error}）")
        detail = self._safe_error_string(proc)
        message = f"{base}：{detail}" if detail else base
        if error == QtCore.QProcess.ProcessError.FailedToStart:
            self._finish_session(session_id, proc, -1, error_log=message)
            return
        if error == QtCore.QProcess.ProcessError.WriteError:
            self._heartbeat_timer.stop()
        self.log.emit(message)

    def _on_process_finished(
        self,
        session_id: int,
        proc: QtCore.QProcess,
        exit_code: int,
        exit_status: object,
    ) -> None:
        if not self._is_active(session_id, proc):
            return
        normalized_code = _normalize_exit_code(exit_code, exit_status)
        self._finish_session(session_id, proc, normalized_code)

    def _finish_session(
        self,
        session_id: int,
        proc: QtCore.QProcess | None,
        exit_code: int,
        *,
        error_log: str | None = None,
    ) -> None:
        if (
            self._finished_emitted
            or self._finishing
            or session_id != self._session_id
            or (proc is not None and proc is not self._process)
        ):
            return

        if self._stopping:
            self._startup_mode = None  # user cancellation, stop or handoff
        self._finishing = True
        self._stopping = True
        self._heartbeat_timer.stop()

        events: list[tuple[str, object]] = []
        if proc is not None:
            events.extend(self._drain_stdout(proc, flush_remainder=True))
            events.extend(self._drain_stderr(proc, flush_remainder=True))
        if error_log:
            events.append(("log", error_log))

        self._detach_process(proc)
        self._pending_commands.clear()
        self._sent_commands.clear()
        self._stdout_buffer.clear()
        self._stdout_scan_pos = 0
        self._discarding_oversized_stdout_line = False
        self._stderr_text_buffer = ""

        self._emit_events(events)

        if exit_code and self._startup_mode:
            startup.publish(console=self._console_id, segment=session_id,
                            profile=self.observation_profile, mode=self._startup_mode,
                            execute=self._startup_execute, worker_since=self._launch_time,
                            evidence=self._startup_evidence or ("starting", "worker_error"))
        self._startup_mode = None
        self._active = False
        self._finishing = False
        self._started = False
        self._stopping = False
        self._finished_emitted = True
        self.finished.emit(int(exit_code))

    def _drain_stdout(
        self,
        proc: QtCore.QProcess,
        *,
        flush_remainder: bool,
    ) -> list[tuple[str, object]]:
        data = _to_bytes(proc.readAllStandardOutput())
        return self._consume_stdout_bytes(data, flush_remainder=flush_remainder)

    def _drain_stderr(
        self,
        proc: QtCore.QProcess,
        *,
        flush_remainder: bool,
    ) -> list[tuple[str, object]]:
        data = _to_bytes(proc.readAllStandardError())
        return self._consume_stderr_bytes(data, flush_remainder=flush_remainder)

    def _consume_stdout_bytes(
        self,
        data: bytes,
        *,
        flush_remainder: bool,
    ) -> list[tuple[str, object]]:
        events: list[tuple[str, object]] = []
        if data:
            if self._discarding_oversized_stdout_line:
                newline_idx = data.find(b"\n")
                if newline_idx == -1:
                    if flush_remainder:
                        self._discarding_oversized_stdout_line = False
                    return events
                self._discarding_oversized_stdout_line = False
                data = data[newline_idx + 1 :]
            if data:
                self._stdout_buffer.extend(data)

        while self._stdout_buffer:
            newline_idx = self._stdout_buffer.find(b"\n", self._stdout_scan_pos)
            if newline_idx == -1:
                if len(self._stdout_buffer) > MAX_PROTOCOL_LINE_BYTES:
                    self._stdout_buffer.clear()
                    self._stdout_scan_pos = 0
                    self._discarding_oversized_stdout_line = not flush_remainder
                    events.append(
                        (
                            "log",
                            f"stdout 单行协议数据超过 {MAX_PROTOCOL_LINE_BYTES} 字节上限，已丢弃异常行",
                        )
                    )
                else:
                    self._stdout_scan_pos = len(self._stdout_buffer)
                break

            if newline_idx > MAX_PROTOCOL_LINE_BYTES:
                del self._stdout_buffer[: newline_idx + 1]
                self._stdout_scan_pos = 0
                events.append(
                    (
                        "log",
                        f"stdout 单行协议数据超过 {MAX_PROTOCOL_LINE_BYTES} 字节上限，已丢弃异常行",
                    )
                )
                continue

            raw_line = bytes(self._stdout_buffer[:newline_idx])
            del self._stdout_buffer[: newline_idx + 1]
            self._stdout_scan_pos = 0
            event = self._parse_protocol_line(raw_line)
            if event is not None:
                events.append(event)

        if flush_remainder:
            if self._discarding_oversized_stdout_line:
                self._discarding_oversized_stdout_line = False
            elif self._stdout_buffer:
                raw_line = bytes(self._stdout_buffer)
                self._stdout_buffer.clear()
                self._stdout_scan_pos = 0
                event = self._parse_protocol_line(raw_line)
                if event is not None:
                    events.append(event)

        return events

    def _consume_stderr_bytes(
        self,
        data: bytes,
        *,
        flush_remainder: bool,
    ) -> list[tuple[str, object]]:
        events: list[tuple[str, object]] = []
        if data:
            self._stderr_text_buffer += self._stderr_decoder.decode(data, final=False)
        if flush_remainder:
            self._stderr_text_buffer += self._stderr_decoder.decode(b"", final=True)

        while True:
            newline_idx = self._stderr_text_buffer.find("\n")
            if newline_idx == -1:
                break
            line = self._stderr_text_buffer[:newline_idx].rstrip("\r")
            self._stderr_text_buffer = self._stderr_text_buffer[newline_idx + 1 :]
            if line:
                events.append(("log", line))

        if flush_remainder:
            tail = self._stderr_text_buffer.rstrip("\r")
            self._stderr_text_buffer = ""
            if tail:
                events.append(("log", tail))
        elif len(self._stderr_text_buffer) > MAX_STDERR_LINE_BYTES:
            chunk = self._stderr_text_buffer.rstrip("\r")
            self._stderr_text_buffer = ""
            if chunk:
                events.append(("log", chunk))

        return events

    def _parse_protocol_line(self, raw_line: bytes) -> tuple[str, object] | None:
        cleaned = raw_line.rstrip(b"\r")
        if not cleaned.strip():
            return None
        try:
            text = cleaned.decode("utf-8")
        except UnicodeDecodeError:
            preview = _truncate_text(cleaned.decode("utf-8", errors="replace"))
            return ("log", f"stdout 协议行不是有效 UTF-8：{preview}")
        try:
            payload = json.loads(text)
        except (json.JSONDecodeError, ValueError, RecursionError):
            return ("log", f"stdout 协议行 JSON 解析失败：{_truncate_text(text)}")
        if not isinstance(payload, dict):
            return ("log", f"stdout 协议行必须是 JSON 对象：{_truncate_text(text)}")
        kind = payload.get("kind")
        if not isinstance(kind, str) or not kind.strip():
            return ("log", f"stdout 协议行缺少有效的 kind 字段：{_truncate_text(text)}")
        return ("packet", payload)

    def _emit_events(self, events: list[tuple[str, object]]) -> None:
        session = self._session_id
        for channel, payload in events:
            if channel == "packet":
                if self._startup_mode:
                    if payload["kind"] in ("running", "classic_ready", "manual", "decision",
                                           "execution", "waiting", "resumed", "stopping", "final", "human_required"):
                        self._startup_mode = None
                    elif payload["kind"] == "error":
                        self._startup_evidence = startup.classify(
                            payload.get("message"), ("starting", "startup_error"))
                if payload["kind"] in ROUTE_EVENTS:
                    payload = dict(payload, route_session=session)
                self.packet.emit(payload)
            else:
                self.log.emit(str(payload))

    @staticmethod
    def _safe_error_string(proc: QtCore.QProcess) -> str:
        error_string = getattr(proc, "errorString", None)
        if not callable(error_string):
            return ""
        try:
            return str(error_string()).strip()
        except Exception:
            return ""
