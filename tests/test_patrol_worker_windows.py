"""Platform-independent fake tests and real-Windows native pipe tests for patrol_winpipe/patrol_worker."""
from __future__ import annotations

import ast
import ctypes
import io
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import textwrap
import threading
import time
import types
from typing import Any

import pytest

import tools
from tools import patrol_winpipe as wp
from tools import patrol_worker as pw

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self._lock = threading.Lock()
        self._now = start

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._now += seconds


def _wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class _PipeBuffer:
    """Thread-safe in-memory byte pipe used to emulate Windows anonymous pipes."""

    def __init__(self, *, initial: bytes = b"", closed: bool = False) -> None:
        self._lock = threading.Lock()
        self._data = bytearray(initial)
        self._eof = closed
        self.broken_write = False
        self.written = bytearray()

    def feed(self, data: bytes) -> None:
        with self._lock:
            self._data.extend(data)

    def close_writer(self) -> None:
        with self._lock:
            self._eof = True

    def peek(self) -> int:
        with self._lock:
            if self._data:
                return len(self._data)
            if self._eof:
                raise EOFError("pipe closed")
            return 0

    def read(self, size: int) -> bytes:
        with self._lock:
            if not self._data:
                return b""
            chunk = bytes(self._data[:size])
            del self._data[:size]
            return chunk

    def write(self, data: bytes, *, max_chunk: int | None = None) -> int:
        with self._lock:
            if self.broken_write:
                raise BrokenPipeError("broken pipe")
            chunk = data if max_chunk is None else data[:max_chunk]
            if not chunk:
                raise BrokenPipeError("zero write")
            self.written.extend(chunk)
            return len(chunk)


class _FakeWinAPI:
    """In-memory fake of Win32PipeAPI with strict handle ownership tracking."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_handle = 100
        self._next_fd = 900
        self.std_handles: dict[int, int | None] = {
            wp.STD_INPUT_HANDLE: None,
            wp.STD_OUTPUT_HANDLE: None,
            wp.STD_ERROR_HANDLE: None,
        }
        self.handle_types: dict[int, int] = {}
        self.console_handles: set[int] = set()
        self.pipes: dict[int, _PipeBuffer] = {}
        self.osf_handles: dict[int, int] = {}
        self.duplicated_from: dict[int, tuple[int, bool]] = {}
        self.closed_handles: list[int] = []
        self.set_std_calls: list[tuple[int, int | None]] = []
        self.peek_calls = 0
        self.read_calls = 0
        self.write_max_chunk: int | None = None
        self.real_fd_to_handle: dict[int, int] = {}
        self.set_std_result = True
        self.dup_error: Exception | None = None
        self.file_type_error: Exception | None = None
        self.peek_error: Exception | None = None
        self.read_error: Exception | None = None
        self.opened_os_fds: dict[int, tuple[int, int]] = {}

    def register_pipe(
        self,
        pipe: _PipeBuffer,
        *,
        file_type: int = wp.FILE_TYPE_PIPE,
        is_console: bool = False,
        std_id: int | None = None,
        fd: int | None = None,
    ) -> int:
        with self._lock:
            h = self._next_handle
            self._next_handle += 1
            self.pipes[h] = pipe
            self.handle_types[h] = file_type
            if is_console:
                self.console_handles.add(h)
            if std_id is not None:
                self.std_handles[std_id] = h
            if fd is not None:
                self.osf_handles[fd] = h
            return h

    def bind_real_pipe_fd(self, fd: int, *, file_type: int = wp.FILE_TYPE_PIPE) -> int:
        with self._lock:
            h = self._next_handle
            self._next_handle += 1
            self.handle_types[h] = file_type
            self.osf_handles[fd] = h
            self.real_fd_to_handle[h] = fd
            return h

    def get_std_handle(self, std_id: int) -> int | None:
        return self.std_handles.get(std_id)

    def set_std_handle(self, std_id: int, handle: int | None) -> bool:
        self.set_std_calls.append((std_id, handle))
        if not self.set_std_result:
            return False
        self.std_handles[std_id] = handle
        return True

    def duplicate_handle(self, handle: int, *, inheritable: bool = False) -> int:
        if self.dup_error is not None:
            raise self.dup_error
        with self._lock:
            if handle not in self.handle_types:
                raise OSError(f"invalid handle {handle}")
            dup = self._next_handle
            self._next_handle += 1
            self.handle_types[dup] = self.handle_types[handle]
            if handle in self.console_handles:
                self.console_handles.add(dup)
            if handle in self.pipes:
                self.pipes[dup] = self.pipes[handle]
            if handle in self.real_fd_to_handle:
                self.real_fd_to_handle[dup] = self.real_fd_to_handle[handle]
            self.duplicated_from[dup] = (handle, inheritable)
            return dup

    def close_handle(self, handle: int) -> None:
        with self._lock:
            self.closed_handles.append(handle)
            fd = self.real_fd_to_handle.pop(handle, None)
            self.pipes.pop(handle, None)
            self.handle_types.pop(handle, None)
            self.console_handles.discard(handle)
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def get_file_type(self, handle: int) -> tuple[int, int]:
        if self.file_type_error is not None:
            raise self.file_type_error
        if handle not in self.handle_types:
            return wp.FILE_TYPE_UNKNOWN, 6
        return self.handle_types[handle], 0

    def get_console_mode(self, handle: int) -> bool:
        return handle in self.console_handles

    def peek_named_pipe(self, handle: int) -> int:
        self.peek_calls += 1
        if self.peek_error is not None:
            raise self.peek_error
        pipe = self.pipes.get(handle)
        if pipe is None:
            raise OSError(f"bad handle {handle}")
        return pipe.peek()

    def read_file(self, handle: int, size: int) -> bytes:
        self.read_calls += 1
        if self.read_error is not None:
            raise self.read_error
        pipe = self.pipes.get(handle)
        if pipe is None:
            raise OSError(f"bad handle {handle}")
        return pipe.read(size)

    def write_file(self, handle: int, data: bytes) -> int:
        pipe = self.pipes.get(handle)
        if pipe is None:
            raise OSError(f"bad handle {handle}")
        return pipe.write(data, max_chunk=self.write_max_chunk)

    def get_osfhandle(self, fd: int) -> int:
        if fd not in self.osf_handles:
            raise OSError(f"invalid fd {fd}")
        return self.osf_handles[fd]

    def open_osfhandle(self, handle: int, flags: int) -> int:
        pipe = self.pipes.get(handle)
        if pipe is None:
            raise OSError(f"cannot open handle {handle}")
        # Create a real OS pipe pair so os.fdopen/os.dup2 behave authentically on POSIX too.
        r_fd, w_fd = os.pipe()
        self.opened_os_fds[w_fd] = (handle, flags)
        self.osf_handles[w_fd] = handle
        self.real_fd_to_handle[handle] = r_fd
        return w_fd

    def drain_opened_stderr(self, handle: int) -> bytes:
        r_fd = self.real_fd_to_handle.get(handle)
        if r_fd is None:
            return b""
        chunks: list[bytes] = []
        os.set_blocking(r_fd, False)
        while True:
            try:
                data = os.read(r_fd, 4096)
            except BlockingIOError:
                break
            except OSError:
                break
            if not data:
                break
            chunks.append(data)
        return b"".join(chunks)


class _DummyStream:
    def __init__(self, fd: int | None = None, *, raise_on_fileno: Exception | None = None) -> None:
        self._fd = fd
        self._raise = raise_on_fileno
        self.flushed = False

    def fileno(self) -> int:
        if self._raise is not None:
            raise self._raise
        if self._fd is None:
            raise io.UnsupportedOperation("no fileno")
        return self._fd

    def flush(self) -> None:
        self.flushed = True


def _parse_json_lines(raw: bytes) -> list[dict]:
    assert b"\r\n" not in raw, f"Unexpected CRLF in protocol stdout: {raw!r}"
    lines = raw.decode("utf-8").splitlines()
    parsed = [json.loads(line) for line in lines]
    assert all(isinstance(item, dict) and isinstance(item.get("kind"), str) for item in parsed)
    return parsed


def test_winpipe_has_no_qt_select_or_top_level_win_imports() -> None:
    tree = ast.parse(Path(wp.__file__).read_text(encoding="utf-8"))
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module)
    assert not any(name.startswith(("PyQt", "PySide", "qtpy")) for name in top_imports)
    assert "select" not in top_imports
    assert "msvcrt" not in top_imports
    assert pw.HEARTBEAT_TIMEOUT_SEC == 3.0


def test_handle_validation_and_reader_writer_primitives() -> None:
    for bad in (None, 0, -1, -2, True, False, ctypes.c_void_p(-1).value, ctypes.c_void_p(-2).value, "12"):
        assert not wp.is_valid_handle(bad)
    assert wp.is_valid_handle(42)

    api = _FakeWinAPI()
    pipe = _PipeBuffer()
    h = api.register_pipe(pipe, file_type=wp.FILE_TYPE_PIPE)

    for bad_interval in (0.0, -0.01, float("nan"), float("inf"), 0.5):
        with pytest.raises(ValueError):
            wp.WinPipeReader(h, api, poll_interval=bad_interval)

    unknown_h = api.register_pipe(_PipeBuffer(), file_type=wp.FILE_TYPE_UNKNOWN)
    with pytest.raises(OSError):
        wp.WinPipeReader(unknown_h, api)

    console_h = api.register_pipe(_PipeBuffer(), file_type=wp.FILE_TYPE_CHAR, is_console=True)
    with pytest.raises(OSError, match="console"):
        wp.WinPipeReader(console_h, api)

    nul_h = api.register_pipe(_PipeBuffer(), file_type=wp.FILE_TYPE_CHAR, is_console=False)
    with pytest.raises(OSError):
        wp.WinPipeReader(nul_h, api)

    # Disk file reads directly without PeekNamedPipe.
    disk_pipe = _PipeBuffer(initial=b"ping\n", closed=True)
    disk_h = api.register_pipe(disk_pipe, file_type=wp.FILE_TYPE_DISK)
    disk_reader = wp.WinPipeReader(disk_h, api)
    stop = threading.Event()
    assert disk_reader.poll_read(stop) == b"ping\n"
    assert disk_reader.poll_read(stop) == b""
    assert api.peek_calls == 0

    # Pipe polls with bounded wait (no busy spin) and wakes immediately on stop_event.
    reads_before = api.read_calls
    pipe_reader = wp.WinPipeReader(h, api, poll_interval=0.05)
    t0 = time.monotonic()
    assert pipe_reader.poll_read(stop) is None
    elapsed = time.monotonic() - t0
    assert elapsed >= 0.04
    assert api.peek_calls == 1 and api.read_calls == reads_before

    stop.set()
    t1 = time.monotonic()
    assert pipe_reader.poll_read(stop) is None
    assert time.monotonic() - t1 < 0.02

    # Partial read strictly bounded by available bytes and chunk size.
    stop.clear()
    pipe.feed(b"abcdef")
    assert pipe_reader.poll_read(stop, chunk_size=4) == b"abcd"
    assert pipe_reader.poll_read(stop, chunk_size=4) == b"ef"
    pipe.close_writer()
    assert pipe_reader.poll_read(stop) == b""

    # Writer handles partial writes and binary bytes including NUL and LF without CRLF.
    out_pipe = _PipeBuffer()
    out_h = api.register_pipe(out_pipe)
    api.write_max_chunk = 3
    writer = wp.WinPipeWriter(out_h, api, own_handle=True)
    payload = b'{"kind":"ok","msg":"\xe4\xb8\xad\xe6\x96\x87"}\x00\n'
    writer.write_all(payload)
    assert bytes(out_pipe.written) == payload
    assert b"\r\n" not in out_pipe.written
    out_pipe.broken_write = True
    with pytest.raises(BrokenPipeError):
        writer.write_all(b"x\n")
    writer.close()
    assert out_h in api.closed_handles


def test_gui_none_stdio_recovery_isolation_and_restore(monkeypatch) -> None:
    api = _FakeWinAPI()
    in_pipe = _PipeBuffer(initial=b"ping\n")
    out_pipe = _PipeBuffer()
    err_pipe = _PipeBuffer()
    orig_in_h = api.register_pipe(in_pipe, std_id=wp.STD_INPUT_HANDLE)
    orig_out_h = api.register_pipe(out_pipe, std_id=wp.STD_OUTPUT_HANDLE)
    orig_err_h = api.register_pipe(err_pipe, std_id=wp.STD_ERROR_HANDLE)

    runner_calls: list[list[str]] = []
    fake_trial = types.ModuleType("tools.trial_v15")

    def fake_main(*, observer=None) -> None:
        assert observer is not None
        runner_calls.append(list(sys.argv[1:]))
        print("运行日志：中文 stdout 噪声")
        print("错误日志：中文 stderr 噪声", file=sys.stderr, flush=True)
        observer.event("running", start=1.0, seconds=5.0)
        observer.event("final", reason="done", message="完成")

    fake_trial.main = fake_main
    monkeypatch.setattr(tools, "trial_v15", fake_trial, raising=False)
    monkeypatch.setattr(sys, "argv", ["tools.patrol_worker", "--profile", "mscw_classic"])
    monkeypatch.setattr(sys, "stdin", None)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    rc = pw._main_windows(win_api=api)
    assert rc == 0
    assert runner_calls == [["--profile", "mscw_classic"]]
    assert sys.stdin is None and sys.stdout is None and sys.stderr is None

    # Original inherited handles were duplicated non-inheritably and never closed.
    assert orig_in_h not in api.closed_handles
    assert orig_out_h not in api.closed_handles
    assert orig_err_h not in api.closed_handles
    assert len(api.duplicated_from) == 3
    assert all(inheritable is False for _src, inheritable in api.duplicated_from.values())

    # All duplicated handles were closed after exit; STD_OUTPUT_HANDLE restored.
    dup_err_h = next(h for h, (src, _inh) in api.duplicated_from.items() if src == orig_err_h)
    dup_in_h = next(h for h, (src, _inh) in api.duplicated_from.items() if src == orig_in_h)
    dup_out_h = next(h for h, (src, _inh) in api.duplicated_from.items() if src == orig_out_h)
    assert dup_in_h in api.closed_handles
    assert dup_out_h in api.closed_handles
    assert api.std_handles[wp.STD_OUTPUT_HANDLE] == orig_out_h
    assert (wp.STD_OUTPUT_HANDLE, dup_err_h) in api.set_std_calls
    assert api.opened_os_fds[next(iter(api.opened_os_fds))][1] == (os.O_WRONLY | getattr(os, "O_BINARY", 0))

    # Protocol stdout contains only valid LF-delimited JSON objects, zero logs, zero CRLF.
    msgs = _parse_json_lines(bytes(out_pipe.written))
    assert [m["kind"] for m in msgs] == ["running", "final"]
    assert msgs[1]["message"] == "完成"
    assert "中文 stdout 噪声".encode("utf-8") not in out_pipe.written
    assert "中文 stderr 噪声".encode("utf-8") not in out_pipe.written

    # stderr received UTF-8 logs without CRLF corruption.
    stderr_bytes = api.drain_opened_stderr(dup_err_h)
    assert "运行日志：中文 stdout 噪声\n".encode("utf-8") in stderr_bytes
    assert "错误日志：中文 stderr 噪声\n".encode("utf-8") in stderr_bytes
    assert b"\r\n" not in stderr_bytes


def test_gui_none_stdout_still_diverts_matching_crt_fd_1(monkeypatch) -> None:
    api = _FakeWinAPI()
    in_pipe = _PipeBuffer(initial=b"ping\n")
    out_pipe = _PipeBuffer()
    err_pipe = _PipeBuffer()
    out_r, out_w = os.pipe()
    try:
        api.register_pipe(in_pipe, std_id=wp.STD_INPUT_HANDLE)
        orig_out_h = api.register_pipe(out_pipe, std_id=wp.STD_OUTPUT_HANDLE, fd=out_w)
        orig_err_h = api.register_pipe(err_pipe, std_id=wp.STD_ERROR_HANDLE)
        # Simulate CRT fd 1 matching STD_OUTPUT_HANDLE even though sys.stdout is None.
        api.osf_handles[1] = orig_out_h

        saved_dup = os.dup
        saved_dup2 = os.dup2
        dup_calls: list[tuple[int, int]] = []
        monkeypatch.setattr(os, "dup", lambda fd: saved_dup(out_w if fd == 1 else fd))

        def _fake_dup2(src: int, dst: int) -> int:
            dup_calls.append((src, dst))
            return saved_dup2(src, out_w if dst == 1 else dst)

        monkeypatch.setattr(os, "dup2", _fake_dup2)

        fake_trial = types.ModuleType("tools.trial_v15")

        def fake_main(*, observer=None) -> None:
            os.write(out_w, b"fd1 c noise\n")
            observer.event("final", reason="ok")

        fake_trial.main = fake_main
        monkeypatch.setattr(tools, "trial_v15", fake_trial, raising=False)
        monkeypatch.setattr(sys, "argv", ["tools.patrol_worker"])
        monkeypatch.setattr(sys, "stdin", None)
        monkeypatch.setattr(sys, "stdout", None)
        monkeypatch.setattr(sys, "stderr", None)

        assert pw._main_windows(win_api=api) == 0
        assert any(dst == 1 for _src, dst in dup_calls)
        assert _parse_json_lines(bytes(out_pipe.written)) == [{"kind": "final", "reason": "ok"}]
        assert b"fd1 c noise" not in out_pipe.written
        dup_err_h = next(h for h, (src, _inh) in api.duplicated_from.items() if src == orig_err_h)
        assert b"fd1 c noise\n" in api.drain_opened_stderr(dup_err_h)
    finally:
        os.close(out_r)
        os.close(out_w)


def test_console_stdio_redirects_raw_fd_and_restores(monkeypatch) -> None:
    api = _FakeWinAPI()
    in_pipe = _PipeBuffer(initial=b"ping\r\n")
    out_pipe = _PipeBuffer()
    err_pipe = _PipeBuffer()
    # Real pipe fd simulates CRT fd 1 in console python.exe.
    out_r, out_w = os.pipe()
    try:
        api.register_pipe(in_pipe, std_id=wp.STD_INPUT_HANDLE, fd=1001)
        orig_out_h = api.register_pipe(out_pipe, std_id=wp.STD_OUTPUT_HANDLE, fd=out_w)
        orig_err_h = api.register_pipe(err_pipe, std_id=wp.STD_ERROR_HANDLE, fd=1003)

        orig_stdin = _DummyStream(fd=1001)
        orig_stdout = _DummyStream(fd=out_w)
        orig_stderr = _DummyStream(fd=1003)
        fake_trial = types.ModuleType("tools.trial_v15")

        def fake_main(*, observer=None) -> None:
            assert observer is not None
            os.write(out_w, b"c-level stdout noise\n")
            print("py stdout noise")
            observer.event("running", start=0.0, seconds=1.0)

        fake_trial.main = fake_main
        monkeypatch.setattr(tools, "trial_v15", fake_trial, raising=False)
        monkeypatch.setattr(sys, "argv", ["tools.patrol_worker"])
        monkeypatch.setattr(sys, "stdin", orig_stdin)
        monkeypatch.setattr(sys, "stdout", orig_stdout)
        monkeypatch.setattr(sys, "stderr", orig_stderr)

        rc = pw._main_windows(win_api=api)
        assert rc == 0
        assert orig_stdout.flushed and orig_stderr.flushed
        assert sys.stdin is orig_stdin
        assert sys.stdout is orig_stdout
        assert sys.stderr is orig_stderr
        assert api.std_handles[wp.STD_OUTPUT_HANDLE] == orig_out_h

        # Verify restored raw fd still writes to the original pipe, not closed stderr.
        os.write(out_w, b"after-restore\n")
        os.set_blocking(out_r, False)
        assert os.read(out_r, 4096) == b"after-restore\n"

        msgs = _parse_json_lines(bytes(out_pipe.written))
        assert [m["kind"] for m in msgs] == ["running"]
        assert b"c-level stdout noise" not in out_pipe.written
        assert b"py stdout noise" not in out_pipe.written

        dup_err_h = next(h for h, (src, _inh) in api.duplicated_from.items() if src == orig_err_h)
        stderr_bytes = api.drain_opened_stderr(dup_err_h)
        assert b"c-level stdout noise\n" in stderr_bytes
        assert b"py stdout noise\n" in stderr_bytes
    finally:
        os.close(out_r)
        os.close(out_w)


def test_missing_stderr_uses_devnull_without_polluting_stdout(monkeypatch) -> None:
    api = _FakeWinAPI()
    in_pipe = _PipeBuffer(initial=b"ping\n")
    out_pipe = _PipeBuffer()
    api.register_pipe(in_pipe, std_id=wp.STD_INPUT_HANDLE)
    api.register_pipe(out_pipe, std_id=wp.STD_OUTPUT_HANDLE)
    # No stderr handle registered; simulate os.devnull handle lookup.
    orig_get_osf = api.get_osfhandle
    monkeypatch.setattr(
        api,
        "get_osfhandle",
        lambda fd: 5000 if fd not in api.osf_handles else orig_get_osf(fd),
    )

    fake_trial = types.ModuleType("tools.trial_v15")

    def fake_main(*, observer=None) -> None:
        print("should go to devnull")
        print("stderr too", file=sys.stderr)
        observer.event("final", reason="ok")

    fake_trial.main = fake_main
    monkeypatch.setattr(tools, "trial_v15", fake_trial, raising=False)
    monkeypatch.setattr(sys, "argv", ["tools.patrol_worker"])
    monkeypatch.setattr(sys, "stdin", None)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    assert pw._main_windows(win_api=api) == 0
    msgs = _parse_json_lines(bytes(out_pipe.written))
    assert [m["kind"] for m in msgs] == ["final"]
    assert b"should go to devnull" not in out_pipe.written
    assert b"stderr too" not in out_pipe.written


@pytest.mark.parametrize("missing", ["stdin", "stdout", "both", "console_stdin", "unknown_stdout"])
def test_missing_or_invalid_stdio_refuses_launch_with_no_runner(monkeypatch, missing: str) -> None:
    api = _FakeWinAPI()
    in_pipe = _PipeBuffer(initial=b"ping\n")
    out_pipe = _PipeBuffer()
    err_pipe = _PipeBuffer()
    orig_err_h = api.register_pipe(err_pipe, std_id=wp.STD_ERROR_HANDLE)
    if missing == "stdin":
        api.register_pipe(out_pipe, std_id=wp.STD_OUTPUT_HANDLE)
    elif missing == "stdout":
        api.register_pipe(in_pipe, std_id=wp.STD_INPUT_HANDLE)
    elif missing == "console_stdin":
        api.register_pipe(in_pipe, file_type=wp.FILE_TYPE_CHAR, is_console=True, std_id=wp.STD_INPUT_HANDLE)
        api.register_pipe(out_pipe, std_id=wp.STD_OUTPUT_HANDLE)
    elif missing == "unknown_stdout":
        api.register_pipe(in_pipe, std_id=wp.STD_INPUT_HANDLE)
        api.register_pipe(out_pipe, file_type=wp.FILE_TYPE_UNKNOWN, std_id=wp.STD_OUTPUT_HANDLE)

    runner_called = False
    fake_trial = types.ModuleType("tools.trial_v15")

    def fake_main(*, observer=None) -> None:
        nonlocal runner_called
        runner_called = True

    fake_trial.main = fake_main
    monkeypatch.setattr(tools, "trial_v15", fake_trial, raising=False)
    monkeypatch.setattr(sys, "argv", ["tools.patrol_worker"])
    monkeypatch.setattr(sys, "stdin", None)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    rc = pw._main_windows(win_api=api)
    assert rc == 1
    assert not runner_called
    if missing in ("stdin", "console_stdin"):
        msgs = _parse_json_lines(bytes(out_pipe.written))
        assert [m["kind"] for m in msgs] == ["error"]
        assert msgs[0]["reason"] == "interlock"
    dup_err_h = next(h for h, (src, _inh) in api.duplicated_from.items() if src == orig_err_h)
    assert b"patrol_worker:" in api.drain_opened_stderr(dup_err_h)


def test_stub_missing_capabilities_never_weaken_safety(monkeypatch) -> None:
    # 1. DuplicateHandle failure refuses launch.
    api = _FakeWinAPI()
    api.register_pipe(_PipeBuffer(initial=b"ping\n"), std_id=wp.STD_INPUT_HANDLE)
    api.register_pipe(_PipeBuffer(), std_id=wp.STD_OUTPUT_HANDLE)
    api.register_pipe(_PipeBuffer(), std_id=wp.STD_ERROR_HANDLE)
    api.dup_error = NotImplementedError("stub lacks DuplicateHandle")

    called = False

    def _must_not_run(*, observer=None) -> None:
        nonlocal called
        called = True
        raise AssertionError("must not run")

    fake_trial = types.ModuleType("tools.trial_v15")
    fake_trial.main = _must_not_run
    monkeypatch.setattr(tools, "trial_v15", fake_trial, raising=False)
    monkeypatch.setattr(sys, "argv", ["tools.patrol_worker"])
    monkeypatch.setattr(sys, "stdin", None)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert pw._main_windows(win_api=api) == 1
    assert not called

    # 2. SetStdHandle returning False refuses launch rather than risking C stdout leak.
    api2 = _FakeWinAPI()
    api2.register_pipe(_PipeBuffer(initial=b"ping\n"), std_id=wp.STD_INPUT_HANDLE)
    out_pipe2 = _PipeBuffer()
    api2.register_pipe(out_pipe2, std_id=wp.STD_OUTPUT_HANDLE)
    api2.register_pipe(_PipeBuffer(), std_id=wp.STD_ERROR_HANDLE)
    api2.set_std_result = False
    assert pw._main_windows(win_api=api2) == 1
    msgs = _parse_json_lines(bytes(out_pipe2.written))
    assert msgs == [{"kind": "error", "reason": "interlock", "message": "无法重定向标准输出句柄，启动已中止"}]

    # 3. PeekNamedPipe failing mid-session latches interlock and never falls back to ReadFile.
    api3 = _FakeWinAPI()
    in_pipe3 = _PipeBuffer(initial=b"ping\n")
    h3 = api3.register_pipe(in_pipe3)
    reader3 = wp.WinPipeReader(h3, api3, poll_interval=0.01)
    api3.peek_error = NotImplementedError("no PeekNamedPipe")
    obs = pw.PatrolObserver(in_reader=reader3)
    obs.start()
    try:
        assert not obs.wait_for_ping(timeout=1.0)
        assert obs.stop_reason() == "interlock"
        assert api3.read_calls == 0
    finally:
        obs.close()

    # 4. Incomplete out_writer latches interlock instead of silently continuing.
    class _BrokenWriterStub:
        pass

    obs_w = pw.PatrolObserver(out_writer=_BrokenWriterStub())
    obs_w.start()
    try:
        obs_w.event("running", start=0.0, seconds=1.0)
        assert _wait_until(lambda: obs_w.stop_reason() == "interlock")
    finally:
        obs_w.close()


def test_observer_windows_commands_heartbeat_eof_and_nonblocking_close(monkeypatch) -> None:
    def _forbid(*_args, **_kwargs):
        raise AssertionError("select.select must not be called on Windows pipe path")

    monkeypatch.setattr(select, "select", _forbid)

    # Full command cycle + fragmented read + CRLF + pause/takeover priority + close wake.
    api = _FakeWinAPI()
    in_pipe = _PipeBuffer()
    out_pipe = _PipeBuffer()
    in_h = api.register_pipe(in_pipe)
    out_h = api.register_pipe(out_pipe)
    reader = wp.WinPipeReader(in_h, api, poll_interval=0.01, own_handle=True)
    writer = wp.WinPipeWriter(out_h, api, own_handle=True)
    clock = _FakeClock()

    obs = pw.PatrolObserver(in_reader=reader, out_writer=writer, clock=clock, heartbeat_timeout=3.0)
    obs.start()
    try:
        in_pipe.feed(b"pi")
        time.sleep(0.02)
        in_pipe.feed(b"ng\r\n")
        assert obs.wait_for_ping(timeout=1.0)
        assert obs.stop_reason() is None

        # Heartbeat silence > 3 s latches interlock even while pipe stays open and idle.
        clock.advance(2.9)
        assert obs.stop_reason() is None
        clock.advance(0.2)
        assert _wait_until(lambda: obs.stop_reason() == "interlock")

        # ping/pause cannot clear interlock; takeover overrides to human_required.
        in_pipe.feed(b"ping\npause\n")
        time.sleep(0.05)
        assert obs.stop_reason() == "interlock"
        in_pipe.feed(b"takeover\n")
        assert _wait_until(lambda: obs.stop_reason() == "human_required")
        obs.event("final", reason="human_required")

        # close() exits immediately while pipe is open and empty (no blocking read thread).
        t0 = time.monotonic()
        obs.close(timeout=1.0)
        assert time.monotonic() - t0 < 0.5
        assert not obs.is_reader_alive()
        assert not obs.is_writer_alive()
    finally:
        reader.close()
        writer.close()

    msgs = _parse_json_lines(bytes(out_pipe.written))
    assert msgs == [{"kind": "final", "reason": "human_required"}]

    # EOF latches interlock.
    eof_pipe = _PipeBuffer(initial=b"ping\n", closed=True)
    eof_h = api.register_pipe(eof_pipe)
    eof_reader = wp.WinPipeReader(eof_h, api, poll_interval=0.01)
    obs_eof = pw.PatrolObserver(in_reader=eof_reader)
    obs_eof.start()
    try:
        assert _wait_until(lambda: obs_eof.stop_reason() == "interlock")
    finally:
        obs_eof.close()

    # pause does not resume on ping; close latches interlock; malformed UTF-8 latches interlock.
    for cmd_bytes, expected in (
        (b"ping\npause\nping\n", "paused"),
        (b"ping\nclose\n", "interlock"),
        (b"ping\n\xff\xfe\n", "interlock"),
        (b"ping\n" + b"a" * (pw.MAX_CMD_LINE_BYTES + 1), "interlock"),
    ):
        p = _PipeBuffer(initial=cmd_bytes)
        r = wp.WinPipeReader(api.register_pipe(p), api, poll_interval=0.01)
        o = pw.PatrolObserver(in_reader=r)
        o.start()
        try:
            assert _wait_until(lambda: o.stop_reason() == expected)
            time.sleep(0.03)
            assert o.stop_reason() == expected
        finally:
            o.close()


def test_observer_win32_fd_mode_skips_select_and_os_pipe(monkeypatch) -> None:
    def _forbid(*_args, **_kwargs):
        raise AssertionError("select.select / os.pipe must not be used on win32")

    monkeypatch.setattr(select, "select", _forbid)
    monkeypatch.setattr(os, "pipe", _forbid)
    monkeypatch.setattr(pw.sys, "platform", "win32")

    api = _FakeWinAPI()
    in_pipe = _PipeBuffer(initial=b"ping\n")
    out_pipe = _PipeBuffer()
    api.register_pipe(in_pipe, fd=2001)
    api.register_pipe(out_pipe, fd=2002)

    obs = pw.PatrolObserver(in_fd=2001, out_fd=2002, win_api=api)
    obs.start()
    try:
        assert obs.wait_for_ping(timeout=1.0)
        obs.event("running", start=1.0, seconds=2.0)
    finally:
        obs.close()

    assert _parse_json_lines(bytes(out_pipe.written)) == [{"kind": "running", "start": 1.0, "seconds": 2.0}]

    # Invalid in_fd latches interlock instead of crashing start().
    obs_bad = pw.PatrolObserver(in_fd=9999, win_api=api)
    obs_bad.start()
    try:
        assert _wait_until(lambda: obs_bad.stop_reason() == "interlock")
    finally:
        obs_bad.close()


def test_main_windows_does_not_close_handle_if_reader_thread_still_alive(monkeypatch) -> None:
    entered = threading.Event()
    release = threading.Event()

    class _SlowAPI(_FakeWinAPI):
        def peek_named_pipe(self, handle: int) -> int:
            entered.set()
            release.wait(timeout=1.0)
            return 0

    api = _SlowAPI()
    in_pipe = _PipeBuffer()
    out_pipe = _PipeBuffer()
    err_pipe = _PipeBuffer()
    orig_in_h = api.register_pipe(in_pipe, std_id=wp.STD_INPUT_HANDLE)
    api.register_pipe(out_pipe, std_id=wp.STD_OUTPUT_HANDLE)
    api.register_pipe(err_pipe, std_id=wp.STD_ERROR_HANDLE)

    orig_close = pw.PatrolObserver.close
    monkeypatch.setattr(pw.PatrolObserver, "close", lambda self, timeout=2.0: orig_close(self, timeout=0.05))
    monkeypatch.setattr(pw.PatrolObserver, "wait_for_ping", lambda self, timeout=None: False)
    monkeypatch.setattr(sys, "argv", ["tools.patrol_worker"])
    monkeypatch.setattr(sys, "stdin", None)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    try:
        rc = pw._main_windows(win_api=api)
        assert rc == 1
        assert entered.is_set()
        dup_in_h = next(h for h, (src, _inh) in api.duplicated_from.items() if src == orig_in_h)
        assert dup_in_h not in api.closed_handles
    finally:
        release.set()
        time.sleep(0.05)


@pytest.mark.skipif(sys.platform != "win32", reason="Real Windows named/anonymous pipe test")
def test_real_windows_subprocess_pipe_binary_utf8_and_heartbeat() -> None:
    body = textwrap.dedent(
        """
        import sys, types
        from tools import patrol_worker
        mod = types.ModuleType('tools.trial_v15')
        def fake_main(*, observer=None):
            print("中文 stdout 噪声")
            print("中文 stderr 噪声", file=sys.stderr, flush=True)
            observer.event("running", start=1.0, seconds=5.0)
            observer.event("final", reason="ok", message="完成")
        mod.main = fake_main
        sys.modules['tools.trial_v15'] = mod
        sys.argv = ['tools.patrol_worker']
        raise SystemExit(patrol_worker.main())
        """
    )
    # Keep the heartbeat pipe open. Closing it via run(input=...) is itself a
    # shutdown request and can race the worker handshake on slower machines.
    with subprocess.Popen(
        [sys.executable, "-u", "-c", body],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        cwd=REPO_ROOT,
    ) as proc:
        try:
            proc.stdin.write(b"ping\n")
            proc.stdin.flush()
            proc.wait(timeout=15)
        finally:
            if proc.poll() is None:
                proc.kill()
            out, err = proc.communicate(timeout=5)
    assert proc.returncode == 0, err
    msgs = _parse_json_lines(out)
    assert [m["kind"] for m in msgs] == ["running", "final"]
    assert "中文 stdout 噪声".encode("utf-8") in err
    assert "中文 stderr 噪声".encode("utf-8") in err
    assert b"\r\n" not in out
    assert b"\r\n" not in err
