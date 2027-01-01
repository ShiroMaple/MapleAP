"""Single-editor request/reply channel over the existing patrol worker pipes.

The stdin reader only validates envelopes and wakes the runner. The runner owns
all domain validation, cancellation checks and writes. No Qt objects cross here.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
import math
from threading import Condition
from time import monotonic
from typing import Any
from uuid import uuid4


MAX_ROUTE_PACKET_BYTES = 8 * 1024 * 1024
MAX_REPLY_BYTES = 4096
ROUTE_EVENTS = frozenset({"route_open", "route_saved", "route_failed", "route_closed"})
_current = ContextVar("patrol_route_channel", default=None)


def current_channel() -> RouteChannel | None:
    return _current.get()


@contextmanager
def bind_channel(channel):
    token = _current.set(channel)
    try:
        yield channel
    finally:
        _current.reset(token)


def _finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Invalid route number")
    return value


def reply_line(editor: str, payload: dict | None) -> bytes:
    """Only coordinates and user choices travel back, never the model image."""
    reply = {"editor": editor, "op": "cancel" if payload is None else "submit"}
    if payload is not None:
        if not isinstance(payload, dict):
            raise ValueError("无效的巡航标注")
        reply["payload"] = payload
    raw = b"route " + json.dumps(reply, allow_nan=False, separators=(",", ":")).encode("ascii")
    if len(raw) > MAX_REPLY_BYTES:
        raise ValueError("巡航标注数据过大")
    return raw + b"\n"


@dataclass
class _Edit:
    deadline: float
    cancelled: Callable | None
    editor: str = field(default_factory=lambda: uuid4().hex)
    aborted: bool = False
    pending: dict | None = None
    saving: bool = False


class RouteChannel:
    def __init__(self, send: Callable, stop_reason: Callable, clock=monotonic):
        self._send = send
        self._stop_reason = stop_reason
        self._clock = clock
        self._cv = Condition()
        self._edit: _Edit | None = None

    def receive(self, text: str) -> bool:
        """Reject malformed commands and ignore old dialog replies without blocking."""
        try:
            msg = json.loads(text, parse_constant=_finite, parse_float=_finite)
        except (ValueError, RecursionError):
            return False
        if not isinstance(msg, dict) or not isinstance(msg.get("editor"), str):
            return False
        op = msg.get("op")
        if op not in ("submit", "cancel") or (op == "submit" and not isinstance(msg.get("payload"), dict)):
            return False
        with self._cv:
            edit = self._edit
            if edit is None or edit.editor != msg["editor"] or edit.aborted:
                return True
            if op == "cancel":
                edit.aborted = True
            elif not edit.saving and edit.pending is None:
                edit.pending = msg["payload"]
            self._cv.notify_all()
        return True

    def check_active(self) -> None:
        """Call again immediately before committing a validated edit."""
        edit = self._edit
        if edit is None:
            raise RuntimeError("巡航标注已结束")
        try:
            reason = self._stop_reason() or (edit.cancelled and edit.cancelled())
        except Exception as exc:
            # A broken stop guard must not be reported as a retryable form error.
            raise RuntimeError("无法核对巡航标注状态，已中止") from exc
        if reason:
            raise RuntimeError(f"巡航标注已中止 ({reason})")
        if edit.aborted:
            from tools.patrol_bounds_editor import EditorCancelled
            raise EditorCancelled("已取消巡航标注")
        if self._clock() >= edit.deadline:
            raise TimeoutError("巡航标注超时，未保存")

    def edit_route(self, model: dict, submit: Callable[[dict], Any], *, cancelled, timeout: float):
        """Wait for edits on the runner thread with bounded cancellation latency."""
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("无效的巡航标注时限")
        edit = _Edit(self._clock() + timeout, cancelled)
        packet = {"kind": "route_open", "editor": edit.editor, "model": model}
        # Keep the complete native editor image separate from sanitized telemetry.
        size = len(json.dumps(packet, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        if size > MAX_ROUTE_PACKET_BYTES:
            raise ValueError("巡航标注画面过大")
        with self._cv:
            if self._edit is not None:
                raise RuntimeError("巡航标注已打开")
            self._edit = edit
        opened = saved = False
        try:
            self.check_active()
            self._send(packet)
            opened = True
            while True:
                self.check_active()
                with self._cv:
                    if edit.pending is None:
                        self._cv.wait(timeout=min(0.05, edit.deadline - self._clock()))
                        continue
                    payload, edit.pending = edit.pending, None
                    edit.saving = True
                self.check_active()
                try:
                    result = submit(payload)
                except (ValueError, OSError) as exc:
                    self.check_active()
                    with self._cv:
                        edit.saving = False
                    self._send({"kind": "route_failed", "editor": edit.editor, "message": str(exc)[:512]})
                    continue
                saved = True
                return result
        finally:
            with self._cv:
                self._edit = None
            if opened:
                self._send({"kind": "route_saved" if saved else "route_closed", "editor": edit.editor})
