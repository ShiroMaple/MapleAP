"""Local loopback HTTP editor for single-platform minimap patrol bounds.

Serves ``tools/patrol_bounds.html`` on a random ``127.0.0.1`` ephemeral port
protected by a random per-session token, strict Host/Origin/Fetch-Site checks,
bounded JSON body size, atomic save via ``save_bounds``, and reliable shutdown
on save, cancel, tab close, or timeout. Zero external network dependencies.
"""

from __future__ import annotations

import base64
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
import sys
import threading
from time import monotonic
from typing import Any, Mapping, Optional
from urllib.parse import parse_qs, urlsplit
import webbrowser

import cv2

from src.decision.patrol_bounds import (
    Bounds, _DEFAULT_PATROL_INSET_PX, _DEFAULT_IDLE_WIDTH_PX, _DEFAULT_MAX_HEIGHT_TOLERANCE_PX,
    MiniSample,
    load_bounds,
    save_bounds,
    validate_bounds,
)

class EditorCancelled(RuntimeError):
    """The player cancelled or closed the editor before saving."""


_HTML_PATH = Path(__file__).resolve().with_name("patrol_bounds.html")
_MAX_BODY_BYTES = 8192
_DEFAULT_CLOSE_GRACE_SEC = 1.5
_ALLOWED_SAVE_KEYS = frozenset({
    "left",
    "right",
    "tolerance",
    "y",
    "patrol_left",
    "patrol_right",
    "height_tolerance",
    "review",
})
_OPTIONAL_SETTING_DEFAULTS = (
    ("turn_margin_px", None, False),
    ("same_layer_y_px", None, False),
    ("pixels_per_minimap_px", None, True),
    ("patrol_inset_px", _DEFAULT_PATROL_INSET_PX, True),
    ("idle_width_px", _DEFAULT_IDLE_WIDTH_PX, False),
    ("max_height_tolerance_px", _DEFAULT_MAX_HEIGHT_TOLERANCE_PX, False),
)


def _is_finite_number(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _manual_draft(player_x: float, width: int, min_width: float) -> dict[str, float]:
    """Preserve the old editor's centered drag handles. Never a platform estimate."""
    # The initial workspace spans 40 display units or the requested minimum.
    # Keeping the calculation here makes the old client fallback unambiguous.
    half = max(20.0, min_width / 2)
    left = max(0.0, math.floor((player_x - half) * 2 + 0.5) / 2)
    right = min(width, left + 2 * half)
    if right - left < min_width:
        left = max(0.0, right - min_width)
        right = min(width, left + min_width)
    if player_x < left:
        left = math.floor(player_x * 2) / 2
    if player_x > right:
        right = min(width, math.ceil(player_x * 2) / 2)
    return {k: math.floor(v * 100 + 0.5) / 100 for k, v in (("left", left), ("right", right))}


def _require_setting(
    settings: Mapping[str, Any],
    key: str,
    *,
    min_value: float = 0.0,
    strictly_greater: bool = False,
) -> float:
    if not isinstance(settings, Mapping) or key not in settings:
        raise ValueError(f"缺少 patrol_bounds 配置项: {key}")
    raw = settings[key]
    if not _is_finite_number(raw):
        raise ValueError(f"patrol_bounds 配置项 {key} 必须是有限数值")
    val = float(raw)
    if strictly_greater and val <= min_value:
        raise ValueError(f"patrol_bounds 配置项 {key} 必须大于 {min_value}")
    if not strictly_greater and val < min_value:
        raise ValueError(f"patrol_bounds 配置项 {key} 不能小于 {min_value}")
    return val


def _encode_png_data_url(crop) -> str:
    ok, encoded = cv2.imencode(".png", crop)
    if not ok:
        raise ValueError("小地图 PNG 编码失败")
    return "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"不允许的 JSON 常量: {token}")


def _serialize_bounds(bounds: Bounds) -> dict[str, float]:
    out = {
        "left": bounds.left,
        "right": bounds.right,
        "y": bounds.y,
        "tolerance": bounds.tolerance,
    }
    if bounds.patrol_left is not None and bounds.patrol_right is not None:
        out["patrol_left"] = bounds.patrol_left
        out["patrol_right"] = bounds.patrol_right
    if bounds.height_tolerance is not None:
        out["height_tolerance"] = bounds.height_tolerance
    return out


def _build_editor_settings_payload(settings: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {
        "start_y_tolerance_px": _require_setting(settings, "start_y_tolerance_px", min_value=0.0),
        "default_tolerance_px": _require_setting(settings, "default_tolerance_px", min_value=0.0),
        "min_width_px": _require_setting(settings, "min_width_px", min_value=0.0, strictly_greater=True),
        "max_tolerance_px": _require_setting(settings, "max_tolerance_px", min_value=0.0),
        "editor_timeout_sec": _require_setting(settings, "editor_timeout_sec", min_value=0.0, strictly_greater=True),
    }
    if out["default_tolerance_px"] > out["max_tolerance_px"] + 1e-9:
        raise ValueError("default_tolerance_px 不能大于 max_tolerance_px")
    for opt_key, default_val, strictly_greater in _OPTIONAL_SETTING_DEFAULTS:
        raw = settings.get(opt_key)
        if raw is None and default_val is not None:
            out[opt_key] = float(default_val)
        else:
            out[opt_key] = _require_setting(
                settings, opt_key, min_value=0.0, strictly_greater=strictly_greater,
            )
    if out["same_layer_y_px"] > out["max_height_tolerance_px"] + 1e-9:
        raise ValueError("same_layer_y_px 不能大于 max_height_tolerance_px")
    return out


def _build_loopback_handler(session: "LoopbackSessionBase"):
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(5.0)

        def _expected_origin(self) -> str:
            return f"http://127.0.0.1:{session.port}"

        def _send_security_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                "img-src data:; connect-src 'self'; base-uri 'none'; form-action 'none'; "
                "frame-ancestors 'none'",
            )
            self.send_header("Connection", "close")

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self._send_security_headers()
            self.end_headers()
            if body:
                self.wfile.write(body)

        def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def _check_host_and_origin(self) -> bool:
            host = self.headers.get("Host", "")
            if host != f"127.0.0.1:{session.port}":
                self._send_json(403, {"ok": False, "error": "禁止非本机回环 Host 访问"})
                return False
            origin = self.headers.get("Origin")
            if origin is not None and origin != self._expected_origin():
                self._send_json(403, {"ok": False, "error": "禁止跨域请求"})
                return False
            fetch_site = self.headers.get("Sec-Fetch-Site")
            if fetch_site is not None and fetch_site not in ("same-origin", "none"):
                self._send_json(403, {"ok": False, "error": "禁止跨站请求"})
                return False
            return True

        def _check_token(self, provided: str) -> bool:
            if not provided or not hmac.compare_digest(provided, session.token):
                self._send_json(403, {"ok": False, "error": "访问令牌无效"})
                return False
            return True

        def _read_json_body(self) -> Optional[dict[str, Any]]:
            if self.headers.get("Transfer-Encoding"):
                self._send_json(400, {"ok": False, "error": "不支持 chunked 请求体"})
                return None
            content_type = self.headers.get("Content-Type", "")
            if content_type.split(";", 1)[0].strip().lower() != "application/json":
                self._send_json(415, {"ok": False, "error": "仅接受 application/json 请求体"})
                return None
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                self._send_json(411, {"ok": False, "error": "缺少 Content-Length"})
                return None
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json(400, {"ok": False, "error": "无效的 Content-Length"})
                return None
            if length < 0:
                self._send_json(400, {"ok": False, "error": "无效的 Content-Length"})
                return None
            if length > session.max_body_bytes:
                self._send_json(413, {"ok": False, "error": "请求体超过大小限制"})
                return None
            raw = self.rfile.read(length) if length > 0 else b"{}"
            if len(raw) != length:
                self._send_json(400, {"ok": False, "error": "请求体不完整"})
                return None
            try:
                data = json.loads(
                    raw.decode("utf-8"),
                    parse_constant=_reject_non_finite_constant,
                )
            except Exception:
                self._send_json(400, {"ok": False, "error": "JSON 格式无效"})
                return None
            if not isinstance(data, dict):
                self._send_json(400, {"ok": False, "error": "请求体必须是 JSON 对象"})
                return None
            return data

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._send_json(405, {"ok": False, "error": "不支持跨域预检"})

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_host_and_origin():
                return
            parsed = urlsplit(self.path)
            if parsed.path == "/favicon.ico":
                self._send_bytes(204, "image/x-icon", b"")
                return
            if parsed.path == "/":
                query_token = parse_qs(parsed.query).get("token", [""])[0]
                if not self._check_token(query_token):
                    return
                with session._lock:
                    session._cancel_close_timer_locked()
                self._send_bytes(200, "text/html; charset=utf-8", session.html_bytes)
                return
            if parsed.path == "/api/state":
                if not self._check_token(self.headers.get(session.token_header, "")):
                    return
                with session._lock:
                    session._cancel_close_timer_locked()
                    finished = session._status != "pending"
                if finished:
                    self._send_json(409, {"ok": False, "error": "会话已结束"})
                    return
                self._send_json(200, session._build_state_payload())
                return
            self._send_json(404, {"ok": False, "error": "未找到资源"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_host_and_origin():
                return
            if not self._check_token(self.headers.get(session.token_header, "")):
                return
            parsed = urlsplit(self.path)
            if parsed.path not in ("/api/save", "/api/cancel", "/api/close"):
                self._send_json(404, {"ok": False, "error": "未找到接口"})
                return
            data = self._read_json_body()
            if data is None:
                return

            if parsed.path == "/api/cancel":
                if not session._finish("cancelled", signal=False):
                    self._send_json(409, {"ok": False, "error": "会话已结束"})
                    return
                try:
                    self._send_json(200, {"ok": True, "status": "cancelled"})
                finally:
                    session._done.set()
                return

            if parsed.path == "/api/close":
                grace = bool(data.get("grace", False))
                if not session._schedule_close(grace=grace):
                    self._send_json(409, {"ok": False, "error": "会话已结束"})
                    return
                try:
                    self._send_json(200, {"ok": True, "status": "closing" if grace else "closed"})
                finally:
                    if not grace or session.close_grace_sec <= 0.0:
                        session._done.set()
                return

            session._handle_save(self, data)

    return _Handler


class LoopbackSessionBase:
    """Reusable loopback HTTP editor session with token, grace-close, and timeout."""

    token_header: str = "X-Patrol-Token"
    max_body_bytes: int = _MAX_BODY_BYTES

    def __init__(
        self,
        html_path: Path,
        timeout_sec: float,
        *,
        close_grace_sec: float = _DEFAULT_CLOSE_GRACE_SEC,
        token_header: Optional[str] = None,
        max_body_bytes: Optional[int] = None,
    ) -> None:
        self.timeout_sec = float(timeout_sec)
        self.close_grace_sec = max(0.0, float(close_grace_sec))
        if token_header is not None:
            self.token_header = token_header
        if max_body_bytes is not None:
            self.max_body_bytes = int(max_body_bytes)
        self.html_bytes = Path(html_path).read_text(encoding="utf-8").encode("utf-8")
        self.token = secrets.token_urlsafe(32)

        self._lock = threading.Lock()
        self._done = threading.Event()
        self._close_timer: Optional[threading.Timer] = None
        self._status = "pending"
        self._cancel_reason: Any = None
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.port: int = 0
        self.url: str = ""

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _cancel_close_timer_locked(self) -> None:
        if self._close_timer is not None:
            self._close_timer.cancel()
            self._close_timer = None

    def _finish(self, status: str, *, signal: bool = True) -> bool:
        with self._lock:
            self._cancel_close_timer_locked()
            if self._status != "pending":
                return False
            self._status = status
            if signal:
                self._done.set()
            return True

    def _wait_done(
        self,
        timeout: Optional[float] = None,
        *,
        cancelled=None,
        poll_sec: float = 0.05,
    ) -> str:
        limit = self.timeout_sec if timeout is None else float(timeout)
        if cancelled is None:
            if not self._done.wait(timeout=limit):
                self._finish("timeout")
            with self._lock:
                return self._status
        deadline = monotonic() + limit
        while True:
            try:
                reason = cancelled()
            except Exception as exc:
                reason = f"callback_error:{exc!r}"
            if reason:
                # A concurrent save can already have committed the file. Only
                # cancel a pending editor, and report the actual final status.
                if self._finish("cancelled"):
                    self._cancel_reason = reason
                with self._lock:
                    return self._status
            if self._done.is_set():
                with self._lock:
                    return self._status
            remaining = deadline - monotonic()
            if remaining <= 0:
                self._finish("timeout")
                with self._lock:
                    return self._status
            self._done.wait(timeout=min(poll_sec, remaining))

    def _schedule_close(self, *, grace: bool) -> bool:
        with self._lock:
            if self._status != "pending":
                return False
            self._cancel_close_timer_locked()
            if not grace or self.close_grace_sec <= 0.0:
                self._status = "closed"
                return True

            def _expire() -> None:
                self._finish("closed", signal=True)

            timer = threading.Timer(self.close_grace_sec, _expire)
            timer.daemon = True
            self._close_timer = timer
            timer.start()
            return True

    def _build_state_payload(self) -> dict[str, Any]:
        raise NotImplementedError

    def _handle_save(self, handler: BaseHTTPRequestHandler, data: dict[str, Any]) -> None:
        raise NotImplementedError

    def _build_handler(self):
        return _build_loopback_handler(self)

    def start(self) -> str:
        if self._server is not None:
            return self.url
        server = ThreadingHTTPServer(("127.0.0.1", 0), self._build_handler())
        server.daemon_threads = True
        self._server = server
        self.port = int(server.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}/?token={self.token}"
        self._thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        self._thread.start()
        return self.url

    def close(self) -> None:
        with self._lock:
            self._cancel_close_timer_locked()
            server = self._server
            thread = self._thread
            self._server = None
            self._thread = None
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
        if thread is not None:
            thread.join(timeout=2.0)


class BoundsReview:
    """Pure editor payload and endpoint checks shared with the native dialog."""

    def _build_state_payload(self) -> dict[str, Any]:
        # Standalone tools need no GUI configuration. Fall back to browser locale.
        i18n = getattr(sys.modules.get("src.core.i18n"), "i18n", None)
        return {
            "ok": True,
            "language": getattr(i18n, "current_language", None),
            "review_id": self._review_id,
            "draft": dict(self._draft) if self.initial_bounds is None else None,
            "profile": self.profile_name,
            "character": self.character,
            "width": self.width,
            "height": self.height,
            "player": {"x": self.player_x, "y": self.player_y},
            "settings": self.editor_settings,
            "suggestion": self.suggestion,
            "initial_bounds": (
                _serialize_bounds(self.initial_bounds) if self.initial_bounds else None
            ),
            "image_data_url": self.image_data_url,
        }

    def _reviewed(self, data: Mapping[str, Any], height: float) -> bool:
        """Bind each selected endpoint to this edit session and its actual value."""
        if "review" not in data:
            # Legacy callers explicitly supply coordinates. Never accept untouched
            # draft handles, nor an implicit first selection from the new helper.
            if self.initial_bounds is not None:
                return True
            return self.suggestion is None and all(
                data[side] != self._draft[side] for side in ("left", "right")
            )
        review = data["review"]
        if (not isinstance(review, dict) or set(review) != {"id", "left", "right", "y"}
                or review["id"] != self._review_id or not _is_finite_number(review["y"])
                or review["y"] != height):
            return False
        for side in ("left", "right"):
            choice = review[side]
            if (not isinstance(choice, dict) or set(choice) != {"value", "source"}
                    or not _is_finite_number(choice["value"]) or choice["value"] != data[side]):
                return False
            source = choice["source"]
            if source == "manual":
                continue
            if source == "saved" and self.initial_bounds is not None and height == self.platform_y:
                expected = getattr(self.initial_bounds, side)
            elif source == "suggestion" and self.suggestion and self.suggestion["bounds"] and height == self.player_y:
                expected = self.suggestion["bounds"][side]
            else:
                return False
            if data[side] != expected:
                return False
        return True

    def candidate(self, data):
        if not isinstance(data, dict) or "review" not in data or set(data) - _ALLOWED_SAVE_KEYS:
            raise ValueError("请确认两侧的平台边界。")
        height = data.get("y", self.player_y)
        if not _is_finite_number(height) or height not in (self.platform_y, self.player_y):
            raise ValueError("平台高度只能使用已保存的基准或当前黄点高度")
        if not all(_is_finite_number(data.get(k)) for k in ("left", "right", "tolerance")):
            raise ValueError("请检查边界和容差。")
        if not self._reviewed(data, height):
            raise ValueError("请重新核对左右两侧的平台边界")
        candidate = Bounds(data["left"], data["right"], height, data["tolerance"],
                           data.get("patrol_left"), data.get("patrol_right"), data.get("height_tolerance"))
        validate_bounds(self.sample, candidate, self.settings)
        return candidate


class PatrolBoundsEditorSession(BoundsReview, LoopbackSessionBase):
    """Short-lived loopback HTTP server hosting one interactive edit session."""

    def __init__(
        self,
        profile_name: str,
        character: str,
        sample: MiniSample,
        settings: Mapping[str, Any],
        *,
        close_grace_sec: float = _DEFAULT_CLOSE_GRACE_SEC,
    ) -> None:
        self.profile_name = profile_name
        self.character = character
        self.sample = sample
        self.settings = dict(settings) if isinstance(settings, Mapping) else {}
        suggestion_config = self.settings.pop("editor_suggestion", None)
        self.editor_settings = _build_editor_settings_payload(self.settings)

        if sample is None or getattr(sample, "crop", None) is None or sample.crop.ndim != 3:
            raise ValueError("缺少有效的小地图采样")
        self.height, self.width = int(sample.crop.shape[0]), int(sample.crop.shape[1])
        self.player_x = float(sample.xy[0])
        self.player_y = float(sample.xy[1])
        if not (math.isfinite(self.player_x) and math.isfinite(self.player_y)):
            raise ValueError("角色小地图坐标无效")
        if not (0.0 <= self.player_x <= self.width and 0.0 <= self.player_y <= self.height):
            raise ValueError("角色小地图坐标超出范围")

        self.initial_bounds = load_bounds(profile_name, character, sample, self.settings)
        self._review_id = secrets.token_hex(12)
        self._draft = _manual_draft(self.player_x, self.width, self.editor_settings["min_width_px"])
        self.suggestion = None
        if suggestion_config:
            from src.vision.patrol_suggestion import suggest_patrol_bounds
            proposed = suggest_patrol_bounds(profile_name, sample, self.settings, suggestion_config)
            self.suggestion = {
                "reason": proposed.reason, "path": proposed.path,
                "bounds": _serialize_bounds(proposed.bounds) if proposed.bounds else None,
            }
        self.platform_y = self.initial_bounds.y if self.initial_bounds else self.player_y
        self.image_data_url = _encode_png_data_url(sample.crop)
        self._saved_bounds: Optional[Bounds] = None
        self._saved_path: Optional[Path] = None
        super().__init__(
            _HTML_PATH,
            self.editor_settings["editor_timeout_sec"],
            close_grace_sec=close_grace_sec,
            token_header="X-Patrol-Token",
            max_body_bytes=_MAX_BODY_BYTES,
        )

    def _finish(
        self,
        status: str,
        bounds: Optional[Bounds] = None,
        path: Optional[Path] = None,
        *,
        signal: bool = True,
    ) -> bool:
        with self._lock:
            self._cancel_close_timer_locked()
            if self._status != "pending":
                return False
            self._status = status
            self._saved_bounds = bounds
            self._saved_path = path
            if signal:
                self._done.set()
            return True

    def _handle_save(self, handler: BaseHTTPRequestHandler, data: dict[str, Any]) -> None:
        unknown_keys = set(data.keys()) - _ALLOWED_SAVE_KEYS
        if unknown_keys:
            handler._send_json(400, {"ok": False, "error": f"存在未知字段: {sorted(unknown_keys)}"})
            return
        for req in ("left", "right", "tolerance"):
            if req not in data or not _is_finite_number(data[req]):
                handler._send_json(400, {"ok": False, "error": f"字段 {req} 必须是有限数值"})
                return
        height = data.get("y", self.player_y)
        if not _is_finite_number(height) or height not in (self.platform_y, self.player_y):
            handler._send_json(400, {"ok": False, "error": "平台高度只能使用已保存的基准或当前黄点高度"})
            return

        if not self._reviewed(data, height):
            handler._send_json(400, {"ok": False, "error": "请重新核对左右两侧的平台边界"})
            return
        has_pl = "patrol_left" in data and data["patrol_left"] is not None
        has_pr = "patrol_right" in data and data["patrol_right"] is not None
        if has_pl != has_pr:
            handler._send_json(400, {"ok": False, "error": "patrol_left 与 patrol_right 必须同时提供"})
            return
        patrol_left: Optional[float] = None
        patrol_right: Optional[float] = None
        if has_pl:
            if not (_is_finite_number(data["patrol_left"]) and _is_finite_number(data["patrol_right"])):
                handler._send_json(400, {"ok": False, "error": "内圈边界 patrol_left/patrol_right 必须是有限数值"})
                return
            patrol_left = float(data["patrol_left"])
            patrol_right = float(data["patrol_right"])

        height_tolerance: Optional[float] = None
        if "height_tolerance" in data and data["height_tolerance"] is not None:
            if not _is_finite_number(data["height_tolerance"]):
                handler._send_json(400, {"ok": False, "error": "字段 height_tolerance 必须是有限数值"})
                return
            height_tolerance = float(data["height_tolerance"])

        with self._lock:
            if self._status != "pending":
                handler._send_json(409, {"ok": False, "error": "会话已结束"})
                return
            self._cancel_close_timer_locked()

        candidate = Bounds(
            left=float(data["left"]),
            right=float(data["right"]),
            y=float(height),
            tolerance=float(data["tolerance"]),
            patrol_left=patrol_left,
            patrol_right=patrol_right,
            height_tolerance=height_tolerance,
        )
        try:
            validate_bounds(self.sample, candidate, self.settings)
        except ValueError as exc:
            handler._send_json(400, {"ok": False, "error": str(exc)})
            return

        with self._lock:
            if self._status != "pending":
                handler._send_json(409, {"ok": False, "error": "会话已结束"})
                return
            try:
                saved_path = save_bounds(
                    self.profile_name,
                    self.character,
                    self.sample,
                    candidate,
                    self.settings,
                    replace_current=True,
                )
            except ValueError as exc:
                handler._send_json(400, {"ok": False, "error": str(exc)})
                return
            except OSError as exc:
                handler._send_json(500, {"ok": False, "error": f"写入配置失败: {exc}"})
                return
            self._cancel_close_timer_locked()
            self._status = "saved"
            self._saved_bounds = candidate
            self._saved_path = saved_path

        try:
            handler._send_json(
                200,
                {"ok": True, "bounds": _serialize_bounds(candidate), "path": str(saved_path)},
            )
        finally:
            self._done.set()

    def wait(self, timeout: Optional[float] = None, *, cancelled=None) -> Bounds:
        limit = self.timeout_sec if timeout is None else float(timeout)
        status = self._wait_done(limit, cancelled=cancelled)
        with self._lock:
            if status == "saved" and self._saved_bounds is not None:
                return self._saved_bounds
            if status == "cancelled":
                if self._cancel_reason is not None:
                    raise RuntimeError(f"巡航边界标定已中止 ({self._cancel_reason})")
                raise EditorCancelled("用户已取消巡航边界标定")
            if status == "closed":
                raise EditorCancelled("巡航边界编辑器已关闭，未保存")
            if status == "timeout":
                raise TimeoutError(f"巡航边界标定超时（{limit:g} 秒）")
            raise RuntimeError(f"巡航边界编辑器异常结束: {status}")


def edit_bounds(
    profile_name: str,
    character: str,
    sample: MiniSample,
    settings: Mapping[str, Any],
    *,
    cancelled=None,
) -> Bounds:
    """Open the local browser editor, wait for user confirmation, save, and return ``Bounds``."""
    if cancelled is not None:
        try:
            reason = cancelled()
        except Exception as exc:
            raise RuntimeError(f"巡航边界标定已中止 (callback_error:{exc!r})") from exc
        if reason:
            raise RuntimeError(f"巡航边界标定已中止 ({reason})")
    with PatrolBoundsEditorSession(profile_name, character, sample, settings) as session:
        opened = webbrowser.open(session.url, new=2)
        if opened:
            print(
                f"已在浏览器打开单平台巡航边界标定器（超时 {session.timeout_sec:g} 秒）。",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"请手动在浏览器打开以下本地地址完成巡航边界标定：{session.url}",
                file=sys.stderr,
                flush=True,
            )
        return session.wait() if cancelled is None else session.wait(cancelled=cancelled)
