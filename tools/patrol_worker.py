"""Subprocess JSON-lines transport for V0.15 patrol/stationary trials.

Protocol (no Qt, no screen capture, no input injection, no decisions):
- Launch as ``python -u -m tools.patrol_worker <trial_v15 args>``.
- A leading ``--annotate-only`` selects the isolated editor instead of a trial.
- A leading ``--manual-assist`` runs only the attended helpers. The optional
  last pair ``--resume-support JSON`` carries cooldowns and identity, never keys.
- ``stdout`` carries only UTF-8 JSON dict lines with a ``kind`` field; runner
  stdout is redirected to ``stderr`` so diagnostic logs stay visible.
- ``stdin`` carries ASCII commands (one per line): ``ping``, ``pause``,
  ``global_stop``, ``settings <json>``, ``route <json>``, ``takeover``, ``close``.
  POSIX reads use ``os.read`` + ``select`` with a
  self-pipe wakeup; Windows uses ``tools.patrol_winpipe`` (``PeekNamedPipe`` +
  bounded polling and ``GetStdHandle`` + ``DuplicateHandle`` recovery when
  ``console=False`` leaves standard streams as ``None``), never blocking
  ``BufferedReader`` daemon threads.
- Stop reasons are latched and never resume: ``takeover`` -> ``human_required``
  takes priority over ``paused`` and ``interlock``; ``close``, EOF, malformed
  input, broken stdout pipe, or heartbeat silence > 3 s latch ``interlock``.
- At least one ``ping`` is required before ``trial_v15.main(observer=...)`` runs.
"""
from __future__ import annotations

import base64
from collections import deque
from collections.abc import Callable, Mapping
import json
import math
import os
import select
import sys
from threading import Condition, Event, Thread
from time import monotonic
from typing import Any

from tools import patrol_winpipe
from tools.route_channel import MAX_REPLY_BYTES, ROUTE_EVENTS, RouteChannel, bind_channel

HEARTBEAT_TIMEOUT_SEC = 3.0
PREVIEW_MAX_EDGE = 900
PREVIEW_MIN_INTERVAL_SEC = 0.2  # <= 5 Hz
PREVIEW_JPEG_QUALITY = 75
MAX_CMD_LINE_BYTES = MAX_REPLY_BYTES
MAX_DECISIONS = 4
MAX_EXECUTIONS = 16
MAX_EVENTS = 256
MAX_STR_LEN = 512
MAX_CONTAINER_ITEMS = 32
MAX_DEPTH = 4

_DECISION_FIELDS = (
    "frame", "action", "reason", "phase", "side", "stationary", "throw_mode",
    "close_throw", "travel", "supply", "target_species", "hp", "mp", "position",
    "attack_mode", "paired_phase", "paired_travel", "paired_floor", "paired_target",
)
_EXECUTION_EXTRA_FIELDS = ("sent", "jump_press_time", "attack_press_time")
_CRITICAL_EVENTS = frozenset({"final", "error", "recording_error", "stopping", "human_required",
                              "manual", "waiting", "resumed"}) | ROUTE_EVENTS
_DROP = object()


def sanitize_value(value: Any, depth: int = 0) -> Any:
    """Return a finite JSON-safe value, or ``_DROP`` for unsafe/binary items."""
    if depth > MAX_DEPTH:
        return _DROP
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else _DROP
    if isinstance(value, str):
        return value if len(value) <= MAX_STR_LEN else value[:MAX_STR_LEN]
    if type(value).__module__ == "numpy" and getattr(value, "ndim", None) == 0 and hasattr(value, "item"):
        return sanitize_value(value.item(), depth + 1)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if len(out) >= MAX_CONTAINER_ITEMS:
                break
            if not isinstance(k, str):
                continue
            clean = sanitize_value(v, depth + 1)
            if clean is not _DROP:
                out[k] = clean
        return out
    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        for item in value[:MAX_CONTAINER_ITEMS]:
            clean = sanitize_value(item, depth + 1)
            if clean is not _DROP:
                items.append(clean)
        return items
    return _DROP


def filter_row(row: Any, *, execution: bool = False) -> dict[str, Any] | None:
    """Extract only the allowlisted, finite fields from a decision or execution row."""
    if not isinstance(row, Mapping):
        return None
    fields = _DECISION_FIELDS + _EXECUTION_EXTRA_FIELDS if execution else _DECISION_FIELDS
    out: dict[str, Any] = {}
    for key in fields:
        if key not in row:
            continue
        raw = row[key]
        clean = sanitize_value(raw)
        if clean is _DROP:
            continue
        if key == "position" and isinstance(raw, (list, tuple)) and len(raw) == 2 and (
            not isinstance(clean, list) or len(clean) != 2
        ):
            continue
        out[key] = clean
    loot = row.get("stationary_loot")
    if isinstance(loot, Mapping) and "stage" in loot:
        stage = sanitize_value(loot["stage"])
        if stage is not _DROP:
            out["stationary_loot"] = {"stage": stage}
    inference = row.get("inference")
    if isinstance(inference, Mapping) and "evidence" in inference:
        evidence = sanitize_value(inference["evidence"])
        if evidence is not _DROP:
            out["evidence"] = evidence
    return out


def encode_preview(
    frame: Any,
    *,
    max_edge: int = PREVIEW_MAX_EDGE,
    quality: int = PREVIEW_JPEG_QUALITY,
) -> str | None:
    """Resize ``frame`` to at most ``max_edge`` px and return base64 JPEG text."""
    shape = getattr(frame, "shape", None)
    ndim = getattr(frame, "ndim", None)
    size = getattr(frame, "size", 0)
    if shape is None or ndim not in (2, 3) or not size:
        return None
    try:
        import cv2
        img = frame[:, :, :3] if ndim == 3 and shape[2] == 4 else frame
        h, w = img.shape[:2]
        if h <= 0 or w <= 0:
            return None
        longest = max(w, h)
        if longest > max_edge:
            scale = max_edge / float(longest)
            img = cv2.resize(
                img,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            return None
        return base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:
        return None


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        try:
            n = os.write(fd, view[written:])
        except InterruptedError:
            continue
        if n <= 0:
            raise BrokenPipeError("Protocol stdout closed")
        written += n


class PatrolObserver:
    """Thread-safe observer bridging ``trial_v15`` to stdin/stdout JSON lines."""
    supports_handoff = True
    recover_transient = True
    desktop_shortcuts = True

    def __init__(
        self,
        *,
        in_fd: int | None = None,
        out_fd: int | None = None,
        in_reader: Any | None = None,
        out_writer: Any | None = None,
        win_api: Any | None = None,
        emit: Callable[[dict[str, Any]], None] | None = None,
        clock: Callable[[], float] = monotonic,
        heartbeat_timeout: float = HEARTBEAT_TIMEOUT_SEC,
        preview_max_edge: int = PREVIEW_MAX_EDGE,
        preview_interval: float = PREVIEW_MIN_INTERVAL_SEC,
        preview_quality: int = PREVIEW_JPEG_QUALITY,
        encoder: Callable[[Any], str | None] | None = None,
    ) -> None:
        self._in_fd = in_fd
        self._out_fd = out_fd
        self._in_reader = in_reader
        self._out_writer = out_writer
        self._win_api = win_api
        # Only this worker speaks the desktop mode-handoff protocol. Legacy
        # observers still receive the original one-segment stop contract.
        self.resume_support: dict[str, Any] | None = None
        self._emit = emit
        self._clock = clock
        self._heartbeat_timeout = float(heartbeat_timeout)
        self._preview_interval = float(preview_interval)
        self._preview_period = self._preview_interval
        self._map_profile = os.environ.get("MAPLEAP_MAPPING_PROFILE", "")
        self._mapping = os.environ.get("MAPLEAP_MAPPING") == "1"
        self._view = os.environ.get("MAPLEAP_VIEW_TOKEN", "")
        if self._view:
            self._set_view(self._view)
        self._encoder = encoder or (
            lambda frame: encode_preview(frame, max_edge=preview_max_edge, quality=preview_quality)
        )
        # Never nest these three conditions to keep lock ordering trivially deadlock-free.
        self._cmd_cv = Condition()
        self._settings = None
        self._tx_cv = Condition()
        self._preview_cv = Condition()

        self._reason: str | None = None
        self._last_ping: float | None = None
        self._closing = False
        self._pipe_broken = False

        self._events: deque[dict[str, Any]] = deque()
        self._decisions: deque[dict[str, Any]] = deque(maxlen=MAX_DECISIONS)
        self._executions: deque[dict[str, Any]] = deque(maxlen=MAX_EXECUTIONS)
        self._preview_msg: dict[str, Any] | None = None
        self._pending_frame: Any = None
        self._pending_review = None
        self.show_evidence = False
        self._clips = None

        self._stop_event = Event()
        self.route_channel = RouteChannel(
            self._queue_event,
            lambda: "interlock" if self._stop_event.is_set() else self.stop_reason(),
            clock=self._clock,
        )
        self._wake_r: int | None = None
        self._wake_w: int | None = None
        self._reader: Thread | None = None
        self._writer: Thread | None = None
        self._previewer: Thread | None = None

    def start(self) -> None:
        if self._out_writer is not None or self._out_fd is not None or self._emit is not None:
            self._writer = Thread(target=self._writer_loop, name="PatrolWriter", daemon=True)
            self._writer.start()
        self._previewer = Thread(target=self._preview_loop, name="PatrolPreview", daemon=True)
        self._previewer.start()
        if self._in_reader is not None or self._in_fd is not None:
            if self._in_reader is None and sys.platform != "win32":
                self._wake_r, self._wake_w = os.pipe()
            self._reader = Thread(target=self._reader_loop, name="PatrolStdin", daemon=True)
            self._reader.start()

    def is_reader_alive(self) -> bool:
        return self._reader is not None and self._reader.is_alive()

    def is_writer_alive(self) -> bool:
        return self._writer is not None and self._writer.is_alive()

    def wait_for_ping(self, timeout: float | None = None) -> bool:
        """Wait until the first valid ``ping`` arrives before any input runs."""
        limit = self._heartbeat_timeout if timeout is None else float(timeout)
        deadline = self._clock() + limit
        with self._cmd_cv:
            while self._last_ping is None and self._reason is None and not self._closing:
                remaining = deadline - self._clock()
                if remaining <= 0:
                    if self._reason is None:
                        self._reason = "interlock"
                    self._cmd_cv.notify_all()
                    return False
                self._cmd_cv.wait(timeout=min(remaining, 0.25))
            return self._last_ping is not None and self._reason is None and not self._closing

    def stop_reason(self) -> str | None:
        """Return a latched terminal reason, or None while the session is healthy."""
        with self._cmd_cv:
            if self._reason is None and self._last_ping is not None:
                if self._clock() - self._last_ping > self._heartbeat_timeout:
                    self._reason = "interlock"
                    self._cmd_cv.notify_all()
            return self._reason

    def event(self, kind: str, **payload: Any) -> None:
        """Queue a reliable lifecycle/error event without blocking the caller."""
        if kind in ("waiting", "resumed"):
            with self._tx_cv:
                self._decisions.clear()
                self._executions.clear()
        if not isinstance(kind, str) or not kind:
            return
        msg: dict[str, Any] = {"kind": kind}
        for key, value in payload.items():
            if key == "kind" or not isinstance(key, str):
                continue
            if kind == "efficiency" and key == "report":
                # Typed contract has its own limits, including up to 180 trend
                # points. Never raise the general-purpose message limits.
                from src.earnings.report import clean_report
                clean = clean_report(value)
                if clean:
                    msg[key] = clean
                continue
            clean = sanitize_value(value)
            if clean is not _DROP:
                msg[key] = clean
        self._queue_event(msg)

    def _queue_event(self, msg: dict[str, Any]) -> None:
        kind = msg["kind"]
        with self._tx_cv:
            if self._pipe_broken:
                return
            if len(self._events) >= MAX_EVENTS:
                if kind not in _CRITICAL_EVENTS:
                    return
                for idx, existing in enumerate(self._events):
                    if existing.get("kind") not in _CRITICAL_EVENTS:
                        del self._events[idx]
                        break
            self._events.append(msg)
            self._tx_cv.notify()

    def bind_review(self, clips, show=False):
        self._clips = clips
        self.show_evidence = show is True

    def decision(self, row: Any, frame: Any = None) -> None:
        """Publish a filtered decision snapshot and schedule a throttled preview."""
        filtered = filter_row(row, execution=False)
        if filtered is not None:
            with self._tx_cv:
                if not self._pipe_broken:
                    self._decisions.append({"kind": "decision", "row": filtered})
                    self._tx_cv.notify()
        if frame is not None and not self._pipe_broken:
            # Internal timing hints never enter the public decision schema.
            # Slow the JPEG worker only. The latest frame always replaces older work.
            timing = row.get("timing") if isinstance(row, Mapping) else None
            level = timing.get("load_level") if isinstance(timing, Mapping) else None
            factor = 2 ** level if type(level) is int and level in (1, 2) else 1
            with self._preview_cv:
                if not self._closing and not self._pipe_broken:
                    self._preview_period = self._preview_interval * factor
                    self._pending_frame = frame
                    self._pending_review = row.get("_review") if self.show_evidence and isinstance(row, dict) else None
                    self._preview_cv.notify()

    def waiting_frame(self, frame):
        """Refresh the preview without publishing an actionable observation."""
        with self._preview_cv:
            if not self._closing and not self._pipe_broken:
                self._pending_frame = frame
                self._pending_review = None
                self._preview_cv.notify()

    def executed(self, row: Any) -> None:
        """Publish a filtered post-execution feedback row without blocking."""
        filtered = filter_row(row, execution=True)
        if filtered is None:
            return
        with self._tx_cv:
            if not self._pipe_broken:
                self._executions.append({"kind": "execution", "row": filtered})
                self._tx_cv.notify()

    def close(self, timeout: float = 2.0) -> None:
        """Stop threads cleanly and flush queued reliable events."""
        if self._view:
            self._set_view("")
        with self._cmd_cv:
            self._closing = True
            self._cmd_cv.notify_all()
        self._stop_event.set()
        if self._wake_w is not None:
            try:
                os.write(self._wake_w, b"x")
            except OSError:
                pass
        with self._preview_cv:
            self._preview_cv.notify_all()
        with self._tx_cv:
            self._tx_cv.notify_all()
        if self._previewer is not None:
            self._previewer.join(timeout=timeout * 0.5)
        if self._reader is not None:
            self._reader.join(timeout=timeout * 0.5)
        if self._writer is not None:
            self._writer.join(timeout=timeout)
        if self._reader is None or not self._reader.is_alive():
            for attr in ("_wake_r", "_wake_w"):
                fd = getattr(self, attr)
                if fd is not None:
                    setattr(self, attr, None)
                    try:
                        os.close(fd)
                    except OSError:
                        pass

    def _is_closing(self) -> bool:
        with self._cmd_cv:
            return self._closing

    def settings_applied(self, frame, settings):
        self.event("settings_applied", frame=frame, settings=settings)

    def take_settings(self):
        with self._cmd_cv:
            latest, self._settings = self._settings, None
            return latest if self._reason is None else None

    def _latch(self, reason: str) -> None:
        with self._cmd_cv:
            if reason == "human_required":
                self._reason = "human_required"
            elif self._reason is None or (reason == "global_stop" and self._reason == "paused"):
                self._reason = reason
            self._cmd_cv.notify_all()

    def _set_view(self, token):
        from src.core import game_view
        self._view = token
        try:
            game_view.set_view(token, os.environ.get("MAPLEAP_VIEW_PROFILE", ""))
        except Exception:
            self._view = ""

    def _handle_line(self, raw_line: bytes) -> bool:
        if len(raw_line) > MAX_CMD_LINE_BYTES:
            self._latch("interlock")
            return False
        try:
            cmd = raw_line.rstrip(b"\r").decode("ascii")
        except UnicodeDecodeError:
            self._latch("interlock")
            return False
        if not cmd:
            return True
        if cmd.startswith("view "):
            from src.telemetry.schema import RUN_ID
            token = cmd[5:]
            if token == "off" or RUN_ID.fullmatch(token):
                self._set_view("" if token == "off" else token)
                return True
        if cmd in ("mapping_on", "mapping_off"):
            self._mapping = cmd == "mapping_on"
            return True
        if cmd in ("evidence_on", "evidence_off"):
            self.show_evidence = cmd == "evidence_on"
            return True
        if cmd == "review_mark":
            ok = False
            if self._clips is not None and self._reason is None:
                try:
                    ok = self._clips.mark()
                except Exception:
                    pass
            self.event("review_mark", queued=ok is True)
            return True
        if cmd == "ping":
            with self._cmd_cv:
                now = self._clock()
                if self._last_ping is not None and now - self._last_ping > self._heartbeat_timeout:
                    if self._reason is None:
                        self._reason = "interlock"
                    self._cmd_cv.notify_all()
                    return True
                self._last_ping = now
                self._cmd_cv.notify_all()
            return True
        if cmd.startswith("route "):
            if not self.route_channel.receive(cmd[6:]):
                self._latch("interlock")
                return False
            return True
        if cmd.startswith("settings "):
            from src.decision.live_settings import LiveSettings
            try:
                settings = LiveSettings(**json.loads(cmd[9:]))
            except (ValueError, TypeError, RecursionError):
                self._latch("interlock")
                return False
            with self._cmd_cv:
                if self._reason is None:
                    self._settings = settings
            return True
        if cmd == "pause":
            self._latch("paused")
            return True
        if cmd == "global_stop":
            self._latch("global_stop")
            return True
        if cmd == "takeover":
            self._latch("human_required")
            return True
        if cmd == "close":
            self._latch("interlock")
            return True
        try:
            print(f"patrol_worker: ignoring unknown command {cmd[:64]!r}", file=sys.stderr, flush=True)
        except OSError:
            pass
        return True

    def _reader_loop_win(self, reader: Any) -> None:
        buf = b""
        while True:
            if self._is_closing():
                return
            try:
                chunk = reader.poll_read(self._stop_event, 4096)
            except (OSError, ValueError, AttributeError, NotImplementedError):
                if not self._is_closing():
                    self._latch("interlock")
                return
            if self._is_closing():
                return
            if chunk is None:
                self.stop_reason()
                continue
            if not chunk:
                if not self._is_closing():
                    self._latch("interlock")
                return
            buf += chunk
            while b"\n" in buf:
                raw_line, buf = buf.split(b"\n", 1)
                if not self._handle_line(raw_line):
                    return
            if len(buf) > MAX_CMD_LINE_BYTES:
                self._latch("interlock")
                return

    def _reader_loop(self) -> None:
        if self._in_reader is not None:
            self._reader_loop_win(self._in_reader)
            return
        if sys.platform == "win32":
            assert self._in_fd is not None
            try:
                reader = patrol_winpipe.reader_from_fd(self._in_fd, api=self._win_api)
            except (OSError, ValueError, AttributeError, NotImplementedError):
                if not self._is_closing():
                    self._latch("interlock")
                return
            self._reader_loop_win(reader)
            return
        assert self._in_fd is not None and self._wake_r is not None
        buf = b""
        while True:
            try:
                ready, _, _ = select.select([self._in_fd, self._wake_r], [], [], 0.25)
            except (OSError, ValueError):
                if not self._is_closing():
                    self._latch("interlock")
                return
            if self._wake_r in ready or self._is_closing():
                return
            if self._in_fd not in ready:
                self.stop_reason()
                continue
            try:
                chunk = os.read(self._in_fd, 4096)
            except InterruptedError:
                continue
            except OSError:
                if not self._is_closing():
                    self._latch("interlock")
                return
            if not chunk:
                if not self._is_closing():
                    self._latch("interlock")
                return
            buf += chunk
            while b"\n" in buf:
                raw_line, buf = buf.split(b"\n", 1)
                if not self._handle_line(raw_line):
                    return
            if len(buf) > MAX_CMD_LINE_BYTES:
                self._latch("interlock")
                return

    def _preview_loop(self) -> None:
        mapper = None
        last_emit: float | None = None
        while True:
            with self._preview_cv:
                while self._pending_frame is None and not self._closing and not self._pipe_broken:
                    self._preview_cv.wait(timeout=0.25)
                if self._closing or self._pipe_broken:
                    self._pending_frame = None
                    return
                if last_emit is not None:
                    wait_sec = self._preview_period - (self._clock() - last_emit)
                    if wait_sec > 0:
                        self._preview_cv.wait(timeout=wait_sec)
                        continue
                frame = self._pending_frame
                review, self._pending_review = self._pending_review, None
                spare_capacity = self._preview_period == self._preview_interval
                self._pending_frame = None
            if frame is None:
                continue
            try:
                jpeg = self._encoder(frame)
            except Exception:
                jpeg = None
            if not jpeg:
                continue
            last_emit = self._clock()
            # Extract native map pixels on this disposable thread only. Skip
            # optional work while the decision loop reports load pressure.
            survey = None
            if self._mapping and self._map_profile and spare_capacity:
                try:
                    if mapper is None:
                        from src.core.map_frames import PreviewMapper
                        mapper = PreviewMapper(self._map_profile, True)
                    survey = mapper.sample(frame)
                except Exception:
                    self._mapping = False
                    survey = {"error": True}
            with self._tx_cv:
                if self._closing or self._pipe_broken:
                    return
                self._preview_msg = {"kind": "preview", "jpeg": jpeg}
                if survey:
                    self._preview_msg["map_sample"] = survey
                if self.show_evidence and review:
                    self._preview_msg["review"] = review
                self._tx_cv.notify()

    def _fail_pipe(self) -> None:
        with self._tx_cv:
            self._pipe_broken = True
            self._events.clear()
            self._decisions.clear()
            self._executions.clear()
            self._preview_msg = None
            self._tx_cv.notify_all()
        with self._preview_cv:
            self._pending_frame = None
            self._preview_cv.notify_all()
        self._latch("interlock")

    def _writer_loop(self) -> None:
        win_writer: Any = None
        if self._emit is None and self._out_writer is None and self._out_fd is not None and sys.platform == "win32":
            try:
                win_writer = patrol_winpipe.writer_from_fd(self._out_fd, api=self._win_api)
            except (OSError, ValueError, AttributeError, NotImplementedError):
                self._fail_pipe()
                return
        while True:
            with self._tx_cv:
                while (
                    not self._events
                    and not self._decisions
                    and not self._executions
                    and self._preview_msg is None
                    and not self._closing
                    and not self._pipe_broken
                ):
                    self._tx_cv.wait(timeout=0.25)
                if self._pipe_broken:
                    return
                if self._events:
                    msg = self._events.popleft()
                elif self._decisions:
                    msg = self._decisions.popleft()
                elif self._executions:
                    msg = self._executions.popleft()
                elif self._preview_msg is not None:
                    msg = self._preview_msg
                    self._preview_msg = None
                elif self._closing:
                    return
                else:
                    continue
            try:
                payload = json.dumps(msg, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
                if self._emit is not None:
                    self._emit(json.loads(payload.decode("utf-8")))
                elif self._out_writer is not None:
                    self._out_writer.write_all(payload)
                elif win_writer is not None:
                    win_writer.write_all(payload)
                else:
                    assert self._out_fd is not None
                    _write_all(self._out_fd, payload)
            except (BrokenPipeError, OSError, AttributeError, NotImplementedError):
                self._fail_pipe()
                return
            except Exception as exc:
                try:
                    print(f"patrol_worker: failed to encode message {msg.get('kind')!r}: {exc}", file=sys.stderr, flush=True)
                except OSError:
                    pass


def _take_support(argv):
    """Consume the desktop-only suffix before passing any flags to a runner."""
    flag = "--resume-support"
    if flag not in argv:
        return None
    if len(argv) < 3 or argv[-2] != flag or argv.count(flag) != 1 or len(argv[-1]) > MAX_CMD_LINE_BYTES:
        raise ValueError("模式切换参数无效")
    state = json.loads(argv[-1])
    if (not isinstance(state, dict) or state != sanitize_value(state)
            or not all(type(state.get(k)) is int and state[k] > 0 for k in ("window", "pid"))):
        raise ValueError("模式切换缺少有效的游戏窗口信息")
    for key in ("profile", "job", "character"):
        name = "--" + key
        if (argv.count(name) != 1 or argv.index(name) + 1 >= len(argv) - 2
                or not state.get(key) or state[key] != argv[argv.index(name) + 1]):
            raise ValueError("切换前后的配置、职业或角色不一致")
    del argv[-2:]
    return state


def _preview_options():
    from src.core.patrol_performance import preset
    settings = preset(os.environ.get("MAPLEAP_PERFORMANCE"))
    return dict(preview_max_edge=settings.preview_max_edge, preview_interval=settings.preview_interval,
                preview_quality=settings.preview_quality)


def _run_with_observer(observer: PatrolObserver) -> int:
    # Context-local to the runner, never inherited by unrelated GUI sessions.
    with bind_channel(observer.route_channel):
        return _dispatch(observer)


def _dispatch(observer: PatrolObserver) -> int:
    exit_code = 0
    try:
        observer.start()
        if not observer.wait_for_ping():
            reason = observer.stop_reason() or "interlock"
            message = (
                "未收到父进程心跳，启动已中止"
                if reason == "interlock"
                else f"启动前已收到停止指令 ({reason})"
            )
            observer.event("error", reason=reason, message=message)
            return 1
        observer.resume_support = _take_support(sys.argv)
        if sys.platform == "win32" and sys.argv[1:2] != ["--annotate-only"]:
            from src.core.patrol_performance import configure_worker
            configure_worker(os.environ.get("MAPLEAP_PERFORMANCE"))
        if sys.argv[1:2] == ["--manual-assist"]:
            from tools.patrol_assist import run_manual
            run_manual(sys.argv[2:], observer=observer)
        elif sys.argv[1:2] == ["--classic-patrol"]:
            from tools.classic_session import run_classic
            run_classic(sys.argv[2:], observer=observer)
        elif sys.argv[1:2] == ["--annotate-only"]:
            from tools import patrol_annotation
            from tools.patrol_bounds_editor import EditorCancelled
            try:
                patrol_annotation.annotate(sys.argv[2:], observer=observer)
            except EditorCancelled:
                observer.event("annotation_cancelled")
            except (ValueError, RuntimeError, OSError) as exc:
                observer.event("error", reason=observer.stop_reason(), message=str(exc))
                return 1
        else:
            from tools import trial_v15
            trial_v15.main(observer=observer)
    except SystemExit as exc:
        code = exc.code
        if code is None or (type(code) is int and code == 0):
            exit_code = 0
        else:
            exit_code = code if type(code) is int else 1
            message = f"子进程退出 ({exit_code})" if type(code) is int else str(code).strip()
            observer.event("error", code=exit_code, reason=observer.stop_reason(),
                           message=message or f"子进程退出 ({exit_code})")
    except KeyboardInterrupt:
        exit_code = 130
        observer.event("error", message="子进程已中断")
    except BaseException as exc:
        exit_code = 1
        observer.event("error", reason=observer.stop_reason(), message=f"{type(exc).__name__}: {exc}")
    finally:
        observer.close()
    return exit_code


def _main_windows(*, win_api: Any | None = None) -> int:
    session = patrol_winpipe.acquire_windows_stdio(
        stdin=sys.stdin,
        stdout=sys.stdout,
        stderr=sys.stderr,
        api=win_api,
    )
    observer: PatrolObserver | None = None
    try:
        if session.error or session.in_reader is None or session.out_writer is None:
            message = session.error or "缺少有效的标准输入或输出管道，启动已中止"
            if session.out_writer is not None:
                observer = PatrolObserver(out_writer=session.out_writer)
                try:
                    observer.start()
                    observer.event("error", reason="interlock", message=message)
                finally:
                    observer.close()
            if session.has_stderr:
                try:
                    print(f"patrol_worker: {message}", file=sys.stderr, flush=True)
                except OSError:
                    pass
            return 1
        observer = PatrolObserver(
            in_reader=session.in_reader,
            out_writer=session.out_writer,
            **_preview_options(),
        )
        return _run_with_observer(observer)
    finally:
        close_in = observer is None or not observer.is_reader_alive()
        close_out = observer is None or not observer.is_writer_alive()
        session.close(close_in=close_in, close_out=close_out)


def main() -> int:
    """Redirect runner stdout to stderr, require an initial ping, and dispatch the requested task."""
    if sys.platform == "win32":
        return _main_windows()

    sys.stdout.flush()
    sys.stderr.flush()
    raw_out_fd = sys.stdout.fileno()
    proto_fd = os.dup(raw_out_fd)
    saved_out_fd = os.dup(raw_out_fd)
    saved_stdout = sys.stdout
    os.dup2(sys.stderr.fileno(), raw_out_fd)
    sys.stdout = sys.stderr

    observer = PatrolObserver(in_fd=sys.stdin.fileno(), out_fd=proto_fd, **_preview_options())
    try:
        return _run_with_observer(observer)
    finally:
        try:
            sys.stdout.flush()
        except OSError:
            pass
        sys.stdout = saved_stdout
        try:
            os.dup2(saved_out_fd, raw_out_fd)
        finally:
            os.close(saved_out_fd)
            os.close(proto_fd)


if __name__ == "__main__":
    raise SystemExit(main())
