"""Windows native stdio/pipe adapter for ``tools.patrol_worker``.

No Qt, no third-party dependencies, and no Windows-only imports at module load
time so POSIX hosts stay unaffected and fake-API unit tests run anywhere.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
import sys
from threading import Event
from typing import Any

STD_INPUT_HANDLE = -10
STD_OUTPUT_HANDLE = -11
STD_ERROR_HANDLE = -12

FILE_TYPE_UNKNOWN = 0x0000
FILE_TYPE_DISK = 0x0001
FILE_TYPE_CHAR = 0x0002
FILE_TYPE_PIPE = 0x0003

DUPLICATE_SAME_ACCESS = 0x00000002

ERROR_HANDLE_EOF = 38
ERROR_BROKEN_PIPE = 109
ERROR_NO_DATA = 232
ERROR_PIPE_NOT_CONNECTED = 233

_EOF_ERRORS = frozenset({ERROR_HANDLE_EOF, ERROR_BROKEN_PIPE, ERROR_NO_DATA, ERROR_PIPE_NOT_CONNECTED})
_IN_FILE_TYPES = (FILE_TYPE_PIPE, FILE_TYPE_DISK)
_OUT_FILE_TYPES = (FILE_TYPE_PIPE, FILE_TYPE_DISK, FILE_TYPE_CHAR)

_O_BINARY = getattr(os, "O_BINARY", 0)
_INVALID_HANDLES = frozenset({
    None,
    0,
    -1,
    -2,
    ctypes.c_void_p(-1).value,
    ctypes.c_void_p(-2).value,
})

DEFAULT_POLL_INTERVAL_SEC = 0.01
MAX_POLL_INTERVAL_SEC = 0.1
DEFAULT_READ_SIZE = 4096


def is_valid_handle(handle: Any) -> bool:
    """Return True when ``handle`` is a usable non-sentinel handle integer."""
    if isinstance(handle, bool) or not isinstance(handle, int):
        return False
    return handle not in _INVALID_HANDLES


class Win32PipeAPI:
    """Thin ctypes + msvcrt wrapper around classic Win32 pipe/handle APIs."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Win32PipeAPI requires Windows")
        from ctypes import wintypes
        import msvcrt

        self._msvcrt = msvcrt
        self._wintypes = wintypes
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._configure_signatures()

    def _configure_signatures(self) -> None:
        wt = self._wintypes
        k32 = self._kernel32

        k32.GetStdHandle.argtypes = [wt.DWORD]
        k32.GetStdHandle.restype = wt.HANDLE

        k32.SetStdHandle.argtypes = [wt.DWORD, wt.HANDLE]
        k32.SetStdHandle.restype = wt.BOOL

        k32.GetCurrentProcess.argtypes = []
        k32.GetCurrentProcess.restype = wt.HANDLE

        k32.DuplicateHandle.argtypes = [
            wt.HANDLE,
            wt.HANDLE,
            wt.HANDLE,
            ctypes.POINTER(wt.HANDLE),
            wt.DWORD,
            wt.BOOL,
            wt.DWORD,
        ]
        k32.DuplicateHandle.restype = wt.BOOL

        k32.CloseHandle.argtypes = [wt.HANDLE]
        k32.CloseHandle.restype = wt.BOOL

        k32.GetFileType.argtypes = [wt.HANDLE]
        k32.GetFileType.restype = wt.DWORD

        k32.GetConsoleMode.argtypes = [wt.HANDLE, ctypes.POINTER(wt.DWORD)]
        k32.GetConsoleMode.restype = wt.BOOL

        k32.PeekNamedPipe.argtypes = [
            wt.HANDLE,
            wt.LPVOID,
            wt.DWORD,
            ctypes.POINTER(wt.DWORD),
            ctypes.POINTER(wt.DWORD),
            ctypes.POINTER(wt.DWORD),
        ]
        k32.PeekNamedPipe.restype = wt.BOOL

        k32.ReadFile.argtypes = [
            wt.HANDLE,
            wt.LPVOID,
            wt.DWORD,
            ctypes.POINTER(wt.DWORD),
            wt.LPVOID,
        ]
        k32.ReadFile.restype = wt.BOOL

        k32.WriteFile.argtypes = [
            wt.HANDLE,
            wt.LPCVOID,
            wt.DWORD,
            ctypes.POINTER(wt.DWORD),
            wt.LPVOID,
        ]
        k32.WriteFile.restype = wt.BOOL

    def get_std_handle(self, std_id: int) -> int | None:
        raw = self._kernel32.GetStdHandle(self._wintypes.DWORD(std_id & 0xFFFFFFFF))
        return int(raw) if raw is not None else None

    def set_std_handle(self, std_id: int, handle: int | None) -> bool:
        target = self._wintypes.HANDLE(0 if handle is None else int(handle))
        return bool(self._kernel32.SetStdHandle(self._wintypes.DWORD(std_id & 0xFFFFFFFF), target))

    def duplicate_handle(self, handle: int, *, inheritable: bool = False) -> int:
        proc = self._kernel32.GetCurrentProcess()
        target = self._wintypes.HANDLE()
        ok = self._kernel32.DuplicateHandle(
            proc,
            self._wintypes.HANDLE(int(handle)),
            proc,
            ctypes.byref(target),
            0,
            bool(inheritable),
            DUPLICATE_SAME_ACCESS,
        )
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())
        if not is_valid_handle(target.value):
            raise OSError("DuplicateHandle returned an invalid handle")
        return int(target.value)

    def close_handle(self, handle: int) -> None:
        if not is_valid_handle(handle):
            return
        self._kernel32.CloseHandle(self._wintypes.HANDLE(int(handle)))

    def get_file_type(self, handle: int) -> tuple[int, int]:
        ctypes.set_last_error(0)
        file_type = int(self._kernel32.GetFileType(self._wintypes.HANDLE(int(handle))))
        return file_type, int(ctypes.get_last_error())

    def get_console_mode(self, handle: int) -> bool:
        mode = self._wintypes.DWORD(0)
        return bool(self._kernel32.GetConsoleMode(self._wintypes.HANDLE(int(handle)), ctypes.byref(mode)))

    def peek_named_pipe(self, handle: int) -> int:
        avail = self._wintypes.DWORD(0)
        ok = self._kernel32.PeekNamedPipe(
            self._wintypes.HANDLE(int(handle)),
            None,
            0,
            None,
            ctypes.byref(avail),
            None,
        )
        if not ok:
            err = int(ctypes.get_last_error())
            if err in _EOF_ERRORS:
                raise EOFError("Named pipe closed")
            raise ctypes.WinError(err)
        return int(avail.value)

    def read_file(self, handle: int, size: int) -> bytes:
        to_read = max(1, int(size))
        buf = ctypes.create_string_buffer(to_read)
        n_read = self._wintypes.DWORD(0)
        ok = self._kernel32.ReadFile(
            self._wintypes.HANDLE(int(handle)),
            buf,
            to_read,
            ctypes.byref(n_read),
            None,
        )
        if not ok:
            err = int(ctypes.get_last_error())
            if err in _EOF_ERRORS:
                return b""
            raise ctypes.WinError(err)
        return buf.raw[: int(n_read.value)]

    def write_file(self, handle: int, data: bytes) -> int:
        chunk = bytes(data)
        if not chunk:
            return 0
        buf = ctypes.create_string_buffer(chunk, len(chunk))
        written = self._wintypes.DWORD(0)
        ok = self._kernel32.WriteFile(
            self._wintypes.HANDLE(int(handle)),
            ctypes.byref(buf),
            len(chunk),
            ctypes.byref(written),
            None,
        )
        if not ok:
            err = int(ctypes.get_last_error())
            if err in _EOF_ERRORS:
                raise BrokenPipeError("Protocol stdout closed")
            raise ctypes.WinError(err)
        count = int(written.value)
        if count <= 0:
            raise BrokenPipeError("Protocol stdout closed")
        return count

    def get_osfhandle(self, fd: int) -> int:
        return int(self._msvcrt.get_osfhandle(int(fd)))

    def open_osfhandle(self, handle: int, flags: int) -> int:
        return int(self._msvcrt.open_osfhandle(int(handle), int(flags)))


class WinPipeReader:
    """Non-blocking-polled Win32 handle reader without busy loops."""

    def __init__(
        self,
        handle: int,
        api: Any,
        *,
        file_type: int | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL_SEC,
        own_handle: bool = False,
    ) -> None:
        interval = float(poll_interval)
        if not (0.0 < interval <= MAX_POLL_INTERVAL_SEC):
            raise ValueError(f"poll_interval must be in (0, {MAX_POLL_INTERVAL_SEC}]")
        if not is_valid_handle(handle):
            raise OSError("Invalid Windows stdin handle")
        self._handle: int | None = int(handle)
        self._api = api
        self._poll_interval = interval
        self._own_handle = bool(own_handle)
        if file_type is None:
            resolved_type, _ = self._api.get_file_type(self._handle)
            file_type = int(resolved_type)
        if file_type == FILE_TYPE_CHAR:
            if self._api.get_console_mode(self._handle):
                raise OSError("Interactive console stdin is not supported")
            raise OSError("Character device stdin is not supported")
        if file_type not in _IN_FILE_TYPES:
            raise OSError(f"Unsupported Windows stdin handle type: {file_type}")
        self._file_type = int(file_type)

    def poll_read(self, stop_event: Event, chunk_size: int = DEFAULT_READ_SIZE) -> bytes | None:
        """Return bytes read, ``b''`` on EOF, or ``None`` on timeout/stop."""
        if stop_event.is_set():
            return None
        handle = self._handle
        if handle is None:
            return b""
        limit = max(1, int(chunk_size))
        if self._file_type == FILE_TYPE_PIPE:
            try:
                avail = self._api.peek_named_pipe(handle)
            except EOFError:
                return b""
            if isinstance(avail, bool) or not isinstance(avail, int) or avail < 0:
                raise OSError("PeekNamedPipe returned invalid byte count")
            if avail > 0:
                return bytes(self._api.read_file(handle, min(limit, avail)))
            stop_event.wait(self._poll_interval)
            return None
        if self._file_type == FILE_TYPE_DISK:
            return bytes(self._api.read_file(handle, limit))
        raise OSError(f"Unsupported Windows stdin handle type: {self._file_type}")

    def close(self) -> None:
        handle = self._handle
        self._handle = None
        if self._own_handle and handle is not None:
            try:
                self._api.close_handle(handle)
            except OSError:
                pass


class WinPipeWriter:
    """Raw binary Win32 handle writer (never applies CRLF translation)."""

    def __init__(self, handle: int, api: Any, *, own_handle: bool = False) -> None:
        if not is_valid_handle(handle):
            raise OSError("Invalid Windows stdout handle")
        self._handle: int | None = int(handle)
        self._api = api
        self._own_handle = bool(own_handle)

    def write_all(self, data: bytes) -> None:
        handle = self._handle
        if handle is None:
            raise BrokenPipeError("Protocol stdout closed")
        view = memoryview(data)
        written = 0
        total = len(view)
        while written < total:
            n = self._api.write_file(handle, view[written:].tobytes())
            if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
                raise BrokenPipeError("Protocol stdout closed")
            written += n

    def close(self) -> None:
        handle = self._handle
        self._handle = None
        if self._own_handle and handle is not None:
            try:
                self._api.close_handle(handle)
            except OSError:
                pass


def reader_from_fd(
    fd: int,
    *,
    api: Any | None = None,
    poll_interval: float = DEFAULT_POLL_INTERVAL_SEC,
) -> WinPipeReader:
    """Wrap an existing CRT fd in a non-owning ``WinPipeReader``."""
    win_api = api if api is not None else Win32PipeAPI()
    handle = win_api.get_osfhandle(fd)
    return WinPipeReader(handle, win_api, poll_interval=poll_interval, own_handle=False)


def writer_from_fd(fd: int, *, api: Any | None = None) -> WinPipeWriter:
    """Wrap an existing CRT fd in a non-owning ``WinPipeWriter``."""
    win_api = api if api is not None else Win32PipeAPI()
    handle = win_api.get_osfhandle(fd)
    return WinPipeWriter(handle, win_api, own_handle=False)


def _safe_flush(stream: Any) -> None:
    if stream is None:
        return
    flush = getattr(stream, "flush", None)
    if callable(flush):
        try:
            flush()
        except (OSError, ValueError, AttributeError):
            pass


def _safe_fileno(stream: Any) -> int | None:
    if stream is None:
        return None
    fileno = getattr(stream, "fileno", None)
    if not callable(fileno):
        return None
    try:
        fd = fileno()
    except (OSError, ValueError, AttributeError):
        return None
    if type(fd) is int and fd >= 0:
        return fd
    return None


def _borrow_handle(
    stream: Any,
    std_id: int,
    api: Any,
    *,
    allowed_types: tuple[int, ...],
    label: str,
    reject_console: bool = False,
) -> tuple[int | None, int | None, str | None]:
    """Return ``(owned_dup_handle, file_type, error_message)``."""
    candidates: list[int] = []
    fd = _safe_fileno(stream)
    if fd is not None:
        try:
            h = api.get_osfhandle(fd)
        except (OSError, ValueError, AttributeError, NotImplementedError):
            h = None
        if is_valid_handle(h):
            candidates.append(int(h))

    try:
        std_h = api.get_std_handle(std_id)
    except (OSError, ValueError, AttributeError, NotImplementedError):
        std_h = None
    if is_valid_handle(std_h) and int(std_h) not in candidates:
        candidates.append(int(std_h))

    if not candidates:
        return None, None, f"缺少有效的{label}管道，启动已中止"

    last_error: str | None = None
    for candidate in candidates:
        try:
            file_type, _ = api.get_file_type(candidate)
        except (OSError, ValueError, AttributeError, NotImplementedError):
            last_error = f"无法校验{label}句柄类型，启动已中止"
            continue
        if file_type == FILE_TYPE_UNKNOWN:
            last_error = f"{label}句柄无效或类型未知，启动已中止"
            continue
        if reject_console and file_type == FILE_TYPE_CHAR:
            try:
                is_console = api.get_console_mode(candidate)
            except (OSError, ValueError, AttributeError, NotImplementedError):
                last_error = f"无法校验{label}句柄模式，启动已中止"
                continue
            if is_console:
                last_error = f"{label}不能是交互式控制台，启动已中止"
            else:
                last_error = f"{label}不是有效的管道或文件，启动已中止"
            continue
        if file_type not in allowed_types:
            last_error = f"{label}句柄类型不受支持，启动已中止"
            continue
        try:
            dup = api.duplicate_handle(candidate, inheritable=False)
        except (OSError, ValueError, AttributeError, NotImplementedError):
            last_error = f"无法复制{label}句柄，启动已中止"
            continue
        if not is_valid_handle(dup):
            last_error = f"复制后的{label}句柄无效，启动已中止"
            continue
        return int(dup), int(file_type), None
    return None, None, last_error or f"缺少有效的{label}管道，启动已中止"


def _open_stderr_wrapper(
    err_handle: int | None,
    api: Any,
) -> tuple[Any, int | None, int | None, bool]:
    """Build a UTF-8 binary-mode text writer for stderr (or ``os.devnull``)."""
    if err_handle is not None:
        err_fd: int | None = None
        try:
            err_fd = api.open_osfhandle(err_handle, os.O_WRONLY | _O_BINARY)
            stream = os.fdopen(err_fd, "w", encoding="utf-8", errors="replace", newline="\n", buffering=1)
            return stream, int(err_fd), int(err_handle), True
        except BaseException:
            if err_fd is not None:
                try:
                    os.close(err_fd)
                except OSError:
                    pass
            else:
                try:
                    api.close_handle(err_handle)
                except OSError:
                    pass
            # Fall through to os.devnull so logs never contaminate protocol stdout.

    devnull_fd = os.open(os.devnull, os.O_WRONLY | _O_BINARY)
    try:
        devnull_h = api.get_osfhandle(devnull_fd)
        if not is_valid_handle(devnull_h):
            raise OSError("Invalid handle for os.devnull")
        stream = os.fdopen(devnull_fd, "w", encoding="utf-8", errors="replace", newline="\n", buffering=1)
        return stream, int(devnull_fd), int(devnull_h), False
    except BaseException:
        try:
            os.close(devnull_fd)
        except OSError:
            pass
        raise


@dataclass
class WindowsStdioSession:
    """Owns duplicated Windows protocol handles and stdio redirection state."""

    api: Any
    in_reader: WinPipeReader | None = None
    out_writer: WinPipeWriter | None = None
    error: str | None = None
    has_stderr: bool = False
    _saved_stdout: Any = None
    _saved_stderr: Any = None
    _redirect_stream: Any = None
    _raw_out_fd: int | None = None
    _saved_out_fd: int | None = None
    _orig_std_out_h: int | None = None
    _std_out_redirected: bool = False
    _std_out_matched_raw_out: bool = False
    _closed: bool = False

    def close(self, *, close_in: bool = True, close_out: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        _safe_flush(sys.stdout)
        _safe_flush(sys.stderr)
        sys.stdout = self._saved_stdout
        sys.stderr = self._saved_stderr

        if self._saved_out_fd is not None and self._raw_out_fd is not None:
            try:
                os.dup2(self._saved_out_fd, self._raw_out_fd)
            except OSError:
                pass
            try:
                os.close(self._saved_out_fd)
            except OSError:
                pass
            if self._std_out_matched_raw_out:
                try:
                    restored_h = self.api.get_osfhandle(self._raw_out_fd)
                    if is_valid_handle(restored_h):
                        self.api.set_std_handle(STD_OUTPUT_HANDLE, int(restored_h))
                except (OSError, ValueError, AttributeError, NotImplementedError):
                    pass
            elif self._std_out_redirected:
                try:
                    self.api.set_std_handle(STD_OUTPUT_HANDLE, 0 if self._orig_std_out_h is None else int(self._orig_std_out_h))
                except (OSError, ValueError, AttributeError, NotImplementedError):
                    pass
            self._saved_out_fd = None
        elif self._std_out_redirected:
            try:
                self.api.set_std_handle(STD_OUTPUT_HANDLE, 0 if self._orig_std_out_h is None else int(self._orig_std_out_h))
            except (OSError, ValueError, AttributeError, NotImplementedError):
                pass
        self._std_out_redirected = False

        if self._redirect_stream is not None:
            try:
                self._redirect_stream.close()
            except (OSError, ValueError):
                pass
            self._redirect_stream = None

        if close_in and self.in_reader is not None:
            self.in_reader.close()
        if close_out and self.out_writer is not None:
            self.out_writer.close()


def acquire_windows_stdio(
    *,
    stdin: Any,
    stdout: Any,
    stderr: Any,
    api: Any | None = None,
    poll_interval: float = DEFAULT_POLL_INTERVAL_SEC,
) -> WindowsStdioSession:
    """Borrow inherited Windows stdio handles safely and divert stdout logs to stderr."""
    win_api = api if api is not None else Win32PipeAPI()
    session = WindowsStdioSession(
        api=win_api,
        _saved_stdout=stdout,
        _saved_stderr=stderr,
    )
    _safe_flush(stdout)
    _safe_flush(stderr)

    try:
        orig_std_out_raw = win_api.get_std_handle(STD_OUTPUT_HANDLE)
    except (OSError, ValueError, AttributeError, NotImplementedError):
        orig_std_out_raw = None
    orig_std_out_h = int(orig_std_out_raw) if is_valid_handle(orig_std_out_raw) else None
    session._orig_std_out_h = orig_std_out_h

    raw_out_fd = _safe_fileno(stdout)
    orig_raw_out_h: int | None = None
    if raw_out_fd is not None:
        try:
            probe_h = win_api.get_osfhandle(raw_out_fd)
            if is_valid_handle(probe_h):
                orig_raw_out_h = int(probe_h)
            else:
                raw_out_fd = None
        except (OSError, ValueError, AttributeError, NotImplementedError):
            raw_out_fd = None
    elif orig_std_out_h is not None:
        try:
            probe_h = win_api.get_osfhandle(1)
            if is_valid_handle(probe_h) and int(probe_h) == orig_std_out_h:
                raw_out_fd = 1
                orig_raw_out_h = int(probe_h)
        except (OSError, ValueError, AttributeError, NotImplementedError):
            pass

    err_h, _err_type, _err_msg = _borrow_handle(
        stderr,
        STD_ERROR_HANDLE,
        win_api,
        allowed_types=_OUT_FILE_TYPES,
        label="标准错误输出",
    )
    redirect_stream: Any = None
    redirect_fd: int | None = None
    redirect_h: int | None = None
    try:
        redirect_stream, redirect_fd, redirect_h, has_stderr = _open_stderr_wrapper(err_h, win_api)
        session._redirect_stream = redirect_stream
        session.has_stderr = has_stderr
    except (OSError, ValueError, AttributeError, NotImplementedError):
        session.error = "无法安全隔离标准输出日志，启动已中止"
        return session

    out_h, _out_type, out_err = _borrow_handle(
        stdout,
        STD_OUTPUT_HANDLE,
        win_api,
        allowed_types=_OUT_FILE_TYPES,
        label="标准输出",
    )
    if out_h is not None:
        try:
            session.out_writer = WinPipeWriter(out_h, win_api, own_handle=True)
        except (OSError, ValueError):
            try:
                win_api.close_handle(out_h)
            except OSError:
                pass
            out_err = "无法初始化协议输出管道，启动已中止"

    in_h, in_type, in_err = _borrow_handle(
        stdin,
        STD_INPUT_HANDLE,
        win_api,
        allowed_types=_IN_FILE_TYPES,
        label="标准输入",
        reject_console=True,
    )
    if in_h is not None:
        try:
            session.in_reader = WinPipeReader(
                in_h,
                win_api,
                file_type=in_type,
                poll_interval=poll_interval,
                own_handle=True,
            )
        except (OSError, ValueError):
            try:
                win_api.close_handle(in_h)
            except OSError:
                pass
            in_err = "无法初始化控制输入管道，启动已中止"

    # Always redirect Python sys.stdout/sys.stderr away from protocol stdout.
    sys.stderr = redirect_stream
    sys.stdout = redirect_stream

    if session.out_writer is not None:
        try:
            if raw_out_fd is not None and redirect_fd is not None and raw_out_fd != redirect_fd:
                session._raw_out_fd = raw_out_fd
                session._saved_out_fd = os.dup(raw_out_fd)
                session._std_out_matched_raw_out = (
                    orig_std_out_h is not None
                    and orig_raw_out_h is not None
                    and orig_std_out_h == orig_raw_out_h
                )
                os.dup2(redirect_fd, raw_out_fd)
            if redirect_h is not None and orig_std_out_h is not None:
                if not win_api.set_std_handle(STD_OUTPUT_HANDLE, redirect_h):
                    session.error = "无法重定向标准输出句柄，启动已中止"
                    return session
                session._std_out_redirected = True
        except (OSError, ValueError, AttributeError, NotImplementedError):
            session.error = "无法将运行日志与协议 stdout 隔离，启动已中止"
            return session

    if session.out_writer is None:
        session.error = out_err or "缺少有效的标准输出管道，启动已中止"
    elif session.in_reader is None:
        session.error = in_err or "缺少有效的标准输入管道，启动已中止"
    return session
