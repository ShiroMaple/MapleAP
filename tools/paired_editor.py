"""Local loopback HTTP editor for annotating a paired upper/lower platform and rope.

Serves ``tools/paired_editor.html`` on a random ``127.0.0.1`` ephemeral port
reusing the token, Host/Origin/Fetch-Site, CSP, bounded JSON body, grace-close,
and timeout guards from ``tools.patrol_bounds_editor``. Zero external network
dependencies.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler
import math
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Optional
import webbrowser

import numpy as np

from tools.patrol_bounds_editor import (
    EditorCancelled,
    LoopbackSessionBase,
    _DEFAULT_CLOSE_GRACE_SEC,
    _MAX_BODY_BYTES,
    _encode_png_data_url,
    _is_finite_number,
    _require_setting,
)

_HTML_PATH = Path(__file__).resolve().with_name("paired_editor.html")
_TOKEN_HEADER = "X-Paired-Token"
_PAIR_TOP_KEYS = frozenset({"upper", "lower", "rope_x"})
_LAYER_KEYS = frozenset({
    "left",
    "right",
    "y",
    "patrol_left",
    "patrol_right",
    "height_tolerance",
    "tolerance",
})


def _is_valid_bgr(image: Any) -> bool:
    return (
        isinstance(image, np.ndarray)
        and image.ndim == 3
        and image.shape[2] == 3
        and image.shape[0] > 0
        and image.shape[1] > 0
    )


def _validate_point(value: Any, label: str) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{label} 必须是长度为 2 的 (x, y) 坐标")
    if not (_is_finite_number(value[0]) and _is_finite_number(value[1])):
        raise ValueError(f"{label} 必须是有限数值")
    return float(value[0]), float(value[1])


def _build_options_payload(options: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(options, Mapping):
        raise ValueError("options 必须是字典对象")
    scale = _require_setting(options, "pixels_per_minimap_px", min_value=0.0, strictly_greater=True)
    if "plate_offset" not in options or not _is_finite_number(options["plate_offset"]):
        raise ValueError("options.plate_offset 必须是有限数值")
    plate_offset = float(options["plate_offset"])
    patrol_inset_px = _require_setting(options, "patrol_inset_px", min_value=0.0, strictly_greater=True)
    same_layer_y_px = _require_setting(options, "same_layer_y_px", min_value=0.0)
    editor_timeout_sec = _require_setting(options, "editor_timeout_sec", min_value=0.0, strictly_greater=True)
    default_tolerance_px = _require_setting(options, "default_tolerance_px", min_value=0.0)
    return {
        "pixels_per_minimap_px": scale,
        "plate_offset": plate_offset,
        "patrol_inset_px": patrol_inset_px,
        "same_layer_y_px": same_layer_y_px,
        "editor_timeout_sec": editor_timeout_sec,
        "default_tolerance_px": default_tolerance_px,
    }


def _validate_layer(raw: Any, label: str, mini_w: int, mini_h: int) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} 必须是对象")
    keys = set(raw.keys())
    missing = _LAYER_KEYS - keys
    extra = keys - _LAYER_KEYS
    if missing:
        raise ValueError(f"{label} 缺少字段: {sorted(missing)}")
    if extra:
        raise ValueError(f"{label} 存在未知字段: {sorted(extra)}")
    parsed: dict[str, float] = {}
    for key in _LAYER_KEYS:
        val = raw[key]
        if not _is_finite_number(val):
            raise ValueError(f"{label}.{key} 必须是有限数值")
        parsed[key] = float(val)

    left = parsed["left"]
    right = parsed["right"]
    y = parsed["y"]
    pl = parsed["patrol_left"]
    pr = parsed["patrol_right"]
    ht = parsed["height_tolerance"]
    tol = parsed["tolerance"]

    if left < 0.0 or right > float(mini_w):
        raise ValueError(f"{label} 左右边界 [{left:.2f}, {right:.2f}] 超出小地图宽度 [0, {mini_w}]")
    if left >= right:
        raise ValueError(f"{label} 左边界 ({left:.2f}) 必须小于右边界 ({right:.2f})")
    if y < 0.0 or y > float(mini_h):
        raise ValueError(f"{label} 高度 y={y:.2f} 超出小地图高度 [0, {mini_h}]")
    if not (pl > left + 1e-9 and pl < pr - 1e-9 and pr < right - 1e-9):
        raise ValueError(
            f"{label} 巡航范围 [{pl:.2f}, {pr:.2f}] 必须严格位于平台边界 [{left:.2f}, {right:.2f}] 内"
        )
    if ht < 0.0:
        raise ValueError(f"{label} 高度容差不能小于 0")
    if tol < 0.0:
        raise ValueError(f"{label} 水平容差不能小于 0")

    return {
        "left": left,
        "right": right,
        "y": y,
        "patrol_left": pl,
        "patrol_right": pr,
        "height_tolerance": ht,
        "tolerance": tol,
    }


def validate_pair_payload(data: Any, mini_w: int, mini_h: int) -> dict[str, Any]:
    """Validate and normalize a paired platform annotation payload in minimap coords."""
    if not isinstance(data, Mapping):
        raise ValueError("标注结果必须是对象")
    keys = set(data.keys())
    missing = _PAIR_TOP_KEYS - keys
    extra = keys - _PAIR_TOP_KEYS
    if missing:
        raise ValueError(f"标注结果缺少字段: {sorted(missing)}")
    if extra:
        raise ValueError(f"标注结果存在未知字段: {sorted(extra)}")

    upper = _validate_layer(data["upper"], "上层 upper", mini_w, mini_h)
    lower = _validate_layer(data["lower"], "下层 lower", mini_w, mini_h)
    if upper["y"] >= lower["y"] - 1e-9:
        raise ValueError(
            f"上层高度 y={upper['y']:.2f} 必须小于下层高度 y={lower['y']:.2f}（小地图 Y 轴向下）"
        )
    raw_rope = data["rope_x"]
    if not _is_finite_number(raw_rope):
        raise ValueError("rope_x 必须是有限数值")
    rope_x = float(raw_rope)
    if rope_x < 0.0 or rope_x > float(mini_w):
        raise ValueError(f"绳索 rope_x={rope_x:.2f} 超出小地图宽度 [0, {mini_w}]")

    return {
        "upper": upper,
        "lower": lower,
        "rope_x": rope_x,
    }


def screen_to_minimap(
    sx: float,
    sy: float,
    player_xy: tuple[float, float],
    plate_xy: tuple[float, float],
    plate_offset: float,
    pixels_per_minimap_px: float,
) -> tuple[float, float]:
    """Convert a full-game screen pixel to native minimap coordinates."""
    anchor_x = float(plate_xy[0])
    anchor_y = float(plate_xy[1]) - float(plate_offset)
    scale = float(pixels_per_minimap_px)
    return (
        float(player_xy[0]) + (float(sx) - anchor_x) / scale,
        float(player_xy[1]) + (float(sy) - anchor_y) / scale,
    )


class PairedEditorSession(LoopbackSessionBase):
    """Short-lived loopback HTTP server hosting one paired-platform annotation session."""

    def __init__(
        self,
        frame: np.ndarray,
        sample: Any,
        plate: Any,
        options: Mapping[str, Any],
        previous: Optional[Mapping[str, Any]] = None,
        save: Optional[Callable[[dict[str, Any]], Any]] = None,
        *,
        close_grace_sec: float = _DEFAULT_CLOSE_GRACE_SEC,
    ) -> None:
        if not _is_valid_bgr(frame):
            raise ValueError("frame 必须是有效的全游戏 BGR 图像")
        crop = getattr(sample, "crop", None) if sample is not None else None
        if not _is_valid_bgr(crop):
            raise ValueError("sample.crop 必须是有效的小地图 BGR 图像")
        self.frame_h, self.frame_w = int(frame.shape[0]), int(frame.shape[1])
        self.mini_h, self.mini_w = int(crop.shape[0]), int(crop.shape[1])

        self.player_x, self.player_y = _validate_point(getattr(sample, "xy", None), "sample.xy")
        if not (0.0 <= self.player_x <= self.mini_w and 0.0 <= self.player_y <= self.mini_h):
            raise ValueError("sample.xy 超出小地图范围")

        self.plate_x, self.plate_y = _validate_point(plate, "plate")
        if not (
            math.isfinite(self.plate_x)
            and math.isfinite(self.plate_y)
            and 0.0 <= self.plate_x <= self.frame_w
            and 0.0 <= self.plate_y <= self.frame_h
        ):
            raise ValueError("plate 超出全游戏画面范围")

        self.options = _build_options_payload(options)
        if not callable(save):
            raise ValueError("save 必须是可调用回调")
        self._save = save

        self.previous: Optional[dict[str, Any]] = None
        if previous is not None:
            self.previous = validate_pair_payload(previous, self.mini_w, self.mini_h)

        self.frame_data_url = _encode_png_data_url(frame)
        self.minimap_data_url = _encode_png_data_url(crop)
        self._saved_payload: Optional[dict[str, Any]] = None

        super().__init__(
            _HTML_PATH,
            self.options["editor_timeout_sec"],
            close_grace_sec=close_grace_sec,
            token_header=_TOKEN_HEADER,
            max_body_bytes=_MAX_BODY_BYTES,
        )

    def _build_state_payload(self) -> dict[str, Any]:
        return {
            "ok": True,
            "frame_width": self.frame_w,
            "frame_height": self.frame_h,
            "minimap_width": self.mini_w,
            "minimap_height": self.mini_h,
            "player": {"x": self.player_x, "y": self.player_y},
            "plate": {"x": self.plate_x, "y": self.plate_y},
            "options": self.options,
            "previous": self.previous,
            "frame_data_url": self.frame_data_url,
            "minimap_data_url": self.minimap_data_url,
        }

    def _handle_save(self, handler: BaseHTTPRequestHandler, data: dict[str, Any]) -> None:
        with self._lock:
            if self._status != "pending":
                handler._send_json(409, {"ok": False, "error": "会话已结束"})
                return
            self._cancel_close_timer_locked()

        try:
            candidate = validate_pair_payload(data, self.mini_w, self.mini_h)
        except ValueError as exc:
            handler._send_json(400, {"ok": False, "error": str(exc)})
            return

        with self._lock:
            if self._status != "pending":
                handler._send_json(409, {"ok": False, "error": "会话已结束"})
                return
            self._cancel_close_timer_locked()
            try:
                self._save(candidate)
            except ValueError as exc:
                handler._send_json(400, {"ok": False, "error": str(exc)})
                return
            except Exception as exc:
                handler._send_json(500, {"ok": False, "error": f"保存失败: {exc}"})
                return
            self._status = "saved"
            self._saved_payload = candidate

        try:
            handler._send_json(200, {"ok": True, "payload": candidate})
        finally:
            self._done.set()

    def wait(self, timeout: Optional[float] = None, *, cancelled=None) -> dict[str, Any]:
        limit = self.timeout_sec if timeout is None else float(timeout)
        status = self._wait_done(limit, cancelled=cancelled)
        with self._lock:
            if status == "saved" and self._saved_payload is not None:
                return self._saved_payload
            if status == "cancelled":
                if self._cancel_reason is not None:
                    raise RuntimeError(f"两层平台标注已中止 ({self._cancel_reason})")
                raise EditorCancelled("用户已取消两层平台标注")
            if status == "closed":
                raise EditorCancelled("两层平台编辑器已关闭，未保存")
            if status == "timeout":
                raise TimeoutError(f"两层平台标注超时（{limit:g} 秒）")
            raise RuntimeError(f"两层平台编辑器异常结束: {status}")


def edit_pair(
    frame: np.ndarray,
    sample: Any,
    plate: Any,
    options: Mapping[str, Any],
    previous: Optional[Mapping[str, Any]] = None,
    save: Optional[Callable[[dict[str, Any]], Any]] = None,
    *,
    cancelled=None,
) -> dict[str, Any]:
    """Open the paired-platform browser editor, invoke ``save(payload)``, and return ``payload``."""
    if cancelled is not None:
        try:
            reason = cancelled()
        except Exception as exc:
            raise RuntimeError(f"两层平台标注已中止 (callback_error:{exc!r})") from exc
        if reason:
            raise RuntimeError(f"两层平台标注已中止 ({reason})")
    with PairedEditorSession(frame, sample, plate, options, previous, save) as session:
        opened = webbrowser.open(session.url, new=2)
        if opened:
            print(
                f"已在浏览器打开两层平台配对标注器（超时 {session.timeout_sec:g} 秒）。",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"请手动在浏览器打开以下本地地址完成两层平台配对标注：{session.url}",
                file=sys.stderr,
                flush=True,
            )
        return session.wait() if cancelled is None else session.wait(cancelled=cancelled)
