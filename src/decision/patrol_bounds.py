"""Profile-, character-, map-, and platform-scoped minimap patrol bounds.

Reuses ``MinimapTracker.locate_minimap``, ``_track_player``,
``_map_header_signature``, and ``_matches_header`` without touching global
map topology caches or mutating shared ``config`` / ``context`` singletons.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import logging
import math
import os
from pathlib import Path
import json
import re
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Mapping, Optional
import zlib

import numpy as np

from src.core.config import ConfigManager
from src.core.paths import get_runtime_root
from src.decision.minimap_scroll import TerrainReference
from src.vision import minimap as _minimap_mod

logger = logging.getLogger("MSAP.Decision.PatrolBounds")

_SCHEMA_VERSION = 1
_LEGACY_HEADER_DIFF_LIMIT = 8.5
_MAX_SIGNATURE_ELEMENTS = 200_000
_MAX_RECORD_BYTES = 512 * 1024
_BOUNDS_DIR_PARTS = ("config", "maps", "patrol_bounds")
_DEFAULT_PATROL_INSET_PX = 200.0
_DEFAULT_IDLE_WIDTH_PX = 400.0
_DEFAULT_MAX_HEIGHT_TOLERANCE_PX = 20.0
_MIN_INNER_WIDTH_PX = 4.0


@dataclass
class MiniSample:
    """Native minimap snapshot returned by ``MinimapReader.read``."""

    crop: np.ndarray
    xy: tuple[float, float]
    signature: np.ndarray


@dataclass(frozen=True)
class Bounds:
    """Single-platform outer and inner patrol bounds in native minimap coordinates.

    ``left``/``right`` preserve the physical platform outer bounds.
    ``patrol_left``/``patrol_right`` are optional inner patrol bounds.
    ``y`` is the native minimap center Y of the player marker at start.
    ``tolerance`` is the horizontal overshoot threshold in native minimap px.
    ``height_tolerance`` is the optional vertical matching half-band in native minimap px.
    """

    left: float
    right: float
    y: float
    tolerance: float
    patrol_left: Optional[float] = None
    patrol_right: Optional[float] = None
    height_tolerance: Optional[float] = None


def _make_null_context() -> SimpleNamespace:
    return SimpleNamespace(
        minimap_rect=None,
        set_minimap_map_state=lambda *args, **kwargs: None,
        set_current_platform_bounds=lambda *args, **kwargs: None,
    )


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _require_setting(
    settings: Mapping[str, Any],
    key: str,
    *,
    min_value: float = 0.0,
    strictly_greater: bool = False,
) -> float:
    if not isinstance(settings, Mapping):
        raise ValueError("patrol_bounds 配置必须是字典对象")
    if key not in settings:
        raise ValueError(f"缺少 patrol_bounds 配置项: {key}")
    raw = settings[key]
    if not _is_real_number(raw):
        raise ValueError(f"patrol_bounds 配置项 {key} 必须是有限数值")
    val = float(raw)
    if strictly_greater:
        if val <= min_value:
            raise ValueError(f"patrol_bounds 配置项 {key} 必须大于 {min_value}")
    elif val < min_value:
        raise ValueError(f"patrol_bounds 配置项 {key} 不能小于 {min_value}")
    return val


def _validate_identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{label} 必须是非空有效名称")
    return value


def _validate_profile_name(profile_name: str) -> str:
    name = _validate_identifier(profile_name, "profile_name")
    if name.strip() != name or "/" in name or "\\" in name or ".." in name:
        raise ValueError(f"非法的 profile_name: {profile_name!r}")
    return name


def _identity_slug(raw: str) -> str:
    prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_-")[:32] or "id"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _is_valid_signature(signature: Any) -> bool:
    if not isinstance(signature, np.ndarray):
        return False
    if signature.ndim != 2 or signature.size == 0 or signature.size > _MAX_SIGNATURE_ELEMENTS:
        return False
    if not np.issubdtype(signature.dtype, np.number):
        return False
    arr = np.asarray(signature, dtype=np.float32)
    return bool(np.all(np.isfinite(arr)) and np.any(arr != 0.0))


def _is_valid_crop(crop: Any) -> bool:
    return (
        isinstance(crop, np.ndarray)
        and crop.ndim == 3
        and crop.shape[2] == 3
        and crop.shape[0] > 0
        and crop.shape[1] > 0
    )


def _validate_sample(sample: Any) -> tuple[int, int, float, float, np.ndarray]:
    if sample is None:
        raise ValueError("缺少有效的小地图采样")
    crop = getattr(sample, "crop", None)
    xy = getattr(sample, "xy", None)
    signature = getattr(sample, "signature", None)
    if not _is_valid_crop(crop):
        raise ValueError("小地图裁剪图像无效")
    if not isinstance(xy, (tuple, list)) or len(xy) != 2:
        raise ValueError("角色小地图坐标无效")
    if not (_is_real_number(xy[0]) and _is_real_number(xy[1])):
        raise ValueError("角色小地图坐标必须是有限数值")
    px, py = float(xy[0]), float(xy[1])
    h, w = int(crop.shape[0]), int(crop.shape[1])
    if not (0.0 <= px <= float(w) and 0.0 <= py <= float(h)):
        raise ValueError(f"角色坐标 ({px:.1f}, {py:.1f}) 超出小地图范围 {w}x{h}")
    if not _is_valid_signature(signature):
        raise ValueError("小地图标题签名无效")
    sig_f32 = np.ascontiguousarray(signature, dtype=np.float32)
    return h, w, px, py, sig_f32


class MinimapReader:
    """Isolated minimap frame reader backed by ``MinimapTracker`` helpers."""

    def __init__(self, profile_name: str) -> None:
        self.profile_name = _validate_profile_name(profile_name)
        cfg = ConfigManager()
        if not cfg.switch_profile(self.profile_name, persist=False):
            raise ValueError(f"未找到配置文件对应的 profile: {self.profile_name!r}")
        self._tracker = _minimap_mod.MinimapTracker(
            profile_config=cfg, runtime_context=_make_null_context()
        )

    def configure_left_edge(self, settings: dict) -> None:
        """Override only this reader's in-memory marker calibration."""
        self._tracker._config.set("vision.minimap.player_left_edge", dict(settings))

    def widget(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """The verified minimap alone, even when the player marker is unavailable."""
        if not _is_valid_crop(frame):
            return None
        fh, fw = int(frame.shape[0]), int(frame.shape[1])
        rect = self._tracker.minimap_rect
        if rect is None or not self._tracker._verify_cached_corners(frame, rect):
            rect = self._tracker.locate_minimap(frame, preserve_on_miss=False)
        if rect is None:
            return None
        rx, ry, rw, rh = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
        if rx < 0 or ry < 0 or rw <= 0 or rh <= 0 or rx + rw > fw or ry + rh > fh:
            return None
        return frame[ry : ry + rh, rx : rx + rw].copy(order="C")

    def read(self, frame: np.ndarray) -> Optional[MiniSample]:
        """Locate the minimap, player marker, and header signature for ``frame``."""
        crop = self.widget(frame)
        if crop is None:
            return None
        rh, rw = crop.shape[:2]
        xy = self._tracker._track_player(crop)
        if xy is None:
            return None
        px, py = float(xy[0]), float(xy[1])
        if not (math.isfinite(px) and math.isfinite(py)):
            return None
        if not (0.0 <= px <= float(rw) and 0.0 <= py <= float(rh)):
            return None
        content_bounds = self._tracker._detect_content_bounds(crop, player_pos=(px, py))
        sig = self._tracker._map_header_signature(crop, content_bounds)
        if not _is_valid_signature(sig):
            return None
        sig_copy = np.ascontiguousarray(sig, dtype=np.float32).copy()
        return MiniSample(crop=crop, xy=(px, py), signature=sig_copy)

    def header_matches(self, frame: np.ndarray, reference: MiniSample) -> Optional[bool]:
        """Check this frame's map identity without requiring a visible marker."""
        rect = self._tracker.minimap_rect
        if (not _is_valid_crop(frame) or rect is None
                or not self._tracker._verify_cached_corners(frame, rect)):
            return None
        x, y, w, h = rect
        crop = frame[y:y+h, x:x+w]
        if not _is_valid_crop(crop) or crop.shape[:2] != reference.crop.shape[:2]:
            return None
        bounds = self._tracker._detect_content_bounds(crop)
        sig = self._tracker._map_header_signature(crop, bounds)
        if not _is_valid_signature(sig):
            return None
        return bool(self._tracker._matches_header(reference.signature, sig, _LEGACY_HEADER_DIFF_LIMIT))

    def same_map(self, sample: MiniSample, other_sample: MiniSample) -> bool:
        """Return True only when both samples share crop size, signature shape, and header."""
        if sample is None or other_sample is None:
            return False
        crop_a = getattr(sample, "crop", None)
        crop_b = getattr(other_sample, "crop", None)
        sig_a = getattr(sample, "signature", None)
        sig_b = getattr(other_sample, "signature", None)
        if not (_is_valid_crop(crop_a) and _is_valid_crop(crop_b)):
            return False
        if crop_a.shape[:2] != crop_b.shape[:2]:
            return False
        if not (_is_valid_signature(sig_a) and _is_valid_signature(sig_b)):
            return False
        arr_a = np.asarray(sig_a, dtype=np.float32)
        arr_b = np.asarray(sig_b, dtype=np.float32)
        if arr_a.shape != arr_b.shape:
            return False
        return bool(self._tracker._matches_header(arr_a, arr_b, _LEGACY_HEADER_DIFF_LIMIT))


def _opt_setting(
    settings: Mapping[str, Any],
    key: str,
    default: float,
    *,
    min_value: float = 0.0,
    strictly_greater: bool = False,
) -> float:
    if not isinstance(settings, Mapping):
        raise ValueError("patrol_bounds 配置必须是字典对象")
    if key not in settings or settings[key] is None:
        return float(default)
    return _require_setting(settings, key, min_value=min_value, strictly_greater=strictly_greater)


def _min_inner_width(width: float, turn_margin: float) -> float:
    twice = 2.0 * turn_margin
    if twice < _MIN_INNER_WIDTH_PX:
        return _MIN_INNER_WIDTH_PX
    step = min(0.5, max(0.0, (width - twice) * 0.25))
    return twice + (step if step > 0.0 else 0.1)


def _validate_bounds_numbers(bounds: Bounds) -> tuple[float, float, float, float, Optional[float], Optional[float], Optional[float]]:
    if not isinstance(bounds, Bounds):
        raise ValueError("边界配置必须是 Bounds 实例")
    for name, value in (
        ("left", bounds.left),
        ("right", bounds.right),
        ("y", bounds.y),
        ("tolerance", bounds.tolerance),
    ):
        if not _is_real_number(value):
            raise ValueError(f"边界字段 {name} 必须是有限数值")
    has_pl = bounds.patrol_left is not None
    has_pr = bounds.patrol_right is not None
    if has_pl != has_pr:
        raise ValueError("patrol_left 与 patrol_right 必须同时指定或同时省略")
    pl: Optional[float] = None
    pr: Optional[float] = None
    if has_pl:
        if not _is_real_number(bounds.patrol_left) or not _is_real_number(bounds.patrol_right):
            raise ValueError("内圈边界 patrol_left/patrol_right 必须是有限数值")
        pl = float(bounds.patrol_left)
        pr = float(bounds.patrol_right)
    ht: Optional[float] = None
    if bounds.height_tolerance is not None:
        if not _is_real_number(bounds.height_tolerance):
            raise ValueError("高度容差 height_tolerance 必须是有限数值")
        ht = float(bounds.height_tolerance)
    return float(bounds.left), float(bounds.right), float(bounds.y), float(bounds.tolerance), pl, pr, ht


def default_patrol_interval(left: float, right: float, settings: Mapping[str, Any]) -> tuple[float, float]:
    """Compute strictly nested default inner patrol bounds in native minimap px."""
    if not (_is_real_number(left) and _is_real_number(right)):
        raise ValueError("外边界 left/right 必须是有限数值")
    lf, rf = float(left), float(right)
    width = rf - lf
    if width <= 0.0:
        raise ValueError(f"左边界 ({lf:.1f}) 必须小于右边界 ({rf:.1f})")

    scale = _require_setting(settings, "pixels_per_minimap_px",
        min_value=0.0, strictly_greater=True,
    )
    inset_game = _opt_setting(
        settings, "patrol_inset_px", _DEFAULT_PATROL_INSET_PX,
        min_value=0.0, strictly_greater=True,
    )
    turn_margin = _require_setting(settings, "turn_margin_px",
        min_value=0.0,
    )

    min_inner = _min_inner_width(width, turn_margin)
    if width <= min_inner:
        raise ValueError(
            f"平台宽度 {width:.2f}px 过窄，无法严格嵌套至少 {min_inner:.2f}px 的内圈巡航范围"
        )

    inset_px = inset_game / scale
    desired_inset = inset_px if width > 2 * inset_px else width / 4.0
    max_inset = (width - min_inner) / 2.0
    inset = min(desired_inset, max_inset)
    pl = lf + inset
    pr = rf - inset
    if not (pl > lf and pl < pr and pr < rf):
        raise ValueError("默认内圈巡航范围无法严格嵌套于外边界内")
    return pl, pr


def resolve_bounds(bounds: Bounds, settings: Mapping[str, Any]) -> Bounds:
    """Fill missing inner patrol bounds and height tolerance using ``settings``."""
    left, right, by, tol, pl, pr, ht = _validate_bounds_numbers(bounds)
    if left >= right:
        raise ValueError(f"左边界 ({left:.1f}) 必须小于右边界 ({right:.1f})")
    max_height_tol = _opt_setting(
        settings, "max_height_tolerance_px", _DEFAULT_MAX_HEIGHT_TOLERANCE_PX, min_value=0.0,
    )
    turn_margin = _require_setting(settings, "turn_margin_px", min_value=0.0,
    )
    if pl is None or pr is None:
        pl, pr = default_patrol_interval(left, right, settings)
    else:
        if not (pl > left + 1e-9 and pl < pr - 1e-9 and pr < right - 1e-9):
            raise ValueError(
                f"内圈巡航边界 [{pl:.2f}, {pr:.2f}] 必须严格嵌套于外边界 [{left:.2f}, {right:.2f}] 内"
            )
        inner_w = pr - pl
        if inner_w < _MIN_INNER_WIDTH_PX - 1e-9 or inner_w <= 2.0 * turn_margin + 1e-9:
            raise ValueError(
                f"内圈巡航宽度 {inner_w:.2f}px 必须不小于 {_MIN_INNER_WIDTH_PX:.1f}px "
                f"且大于 2*turn_margin_px ({2.0 * turn_margin:.2f}px)"
            )
    if ht is None:
        ht = _require_setting(settings, "same_layer_y_px", min_value=0.0)
    if ht < 0.0 or ht > max_height_tol + 1e-9:
        raise ValueError(f"高度容差 {ht:.1f}px 必须在 [0, {max_height_tol:.1f}] 范围内")
    return Bounds(
        left=left,
        right=right,
        y=by,
        tolerance=tol,
        patrol_left=pl,
        patrol_right=pr,
        height_tolerance=ht,
    )


def validate_bounds(sample: MiniSample, bounds: Bounds, settings: Mapping[str, Any]) -> None:
    """Validate ``bounds`` against ``sample`` and ``settings``, raising ``ValueError`` on error."""
    h, w, px, py, _ = _validate_sample(sample)
    left, right, by, tol, pl, pr, ht = _validate_bounds_numbers(bounds)

    min_width = _require_setting(settings, "min_width_px", min_value=0.0, strictly_greater=True)
    max_tolerance = _require_setting(settings, "max_tolerance_px", min_value=0.0)
    start_y_tol = _require_setting(settings, "start_y_tolerance_px", min_value=0.0)
    max_height_tol = _opt_setting(
        settings, "max_height_tolerance_px", _DEFAULT_MAX_HEIGHT_TOLERANCE_PX, min_value=0.0,
    )
    turn_margin = _require_setting(settings, "turn_margin_px", min_value=0.0,
    )

    if left < 0.0 or right > float(w):
        raise ValueError(f"左右边界 [{left:.1f}, {right:.1f}] 超出小地图宽度 [0, {w}]")
    if left >= right:
        raise ValueError(f"左边界 ({left:.1f}) 必须小于右边界 ({right:.1f})")
    if (right - left) < min_width - 1e-9:
        raise ValueError(f"巡航宽度 {right - left:.1f}px 小于最小要求 {min_width:.1f}px")
    if by < 0.0 or by > float(h):
        raise ValueError(f"平台高度 y={by:.1f} 超出小地图高度 [0, {h}]")
    if tol < 0.0 or tol > max_tolerance + 1e-9:
        raise ValueError(f"水平容差 {tol:.1f}px 必须在 [0, {max_tolerance:.1f}] 范围内")

    effective_y_tol = start_y_tol
    if ht is not None:
        if ht < 0.0 or ht > max_height_tol + 1e-9:
            raise ValueError(f"高度容差 {ht:.1f}px 必须在 [0, {max_height_tol:.1f}] 范围内")
        effective_y_tol = ht

    if abs(py - by) > effective_y_tol + 1e-9:
        raise ValueError(
            f"当前黄点高度 y={py:.1f} 与标定高度 y={by:.1f} 差值 {abs(py - by):.1f}px "
            f"超过允许阈值 {effective_y_tol:.1f}px"
        )
    if px < left - 1e-9 or px > right + 1e-9:
        raise ValueError(f"当前角色位置 x={px:.1f} 不在外边界 [{left:.1f}, {right:.1f}] 内")

    if pl is not None and pr is not None:
        if not (pl > left + 1e-9 and pl < pr - 1e-9 and pr < right - 1e-9):
            raise ValueError(
                f"内圈巡航边界 [{pl:.2f}, {pr:.2f}] 必须严格嵌套于外边界 [{left:.2f}, {right:.2f}] 内"
            )
        inner_w = pr - pl
        if inner_w < _MIN_INNER_WIDTH_PX - 1e-9 or inner_w <= 2.0 * turn_margin + 1e-9:
            raise ValueError(
                f"内圈巡航宽度 {inner_w:.2f}px 必须不小于 {_MIN_INNER_WIDTH_PX:.1f}px "
                f"且大于 2*turn_margin_px ({2.0 * turn_margin:.2f}px)"
            )


def _encode_signature(sig: np.ndarray) -> str:
    arr = np.ascontiguousarray(sig, dtype=np.float32)
    return base64.b64encode(zlib.compress(arr.tobytes(), level=6)).decode("ascii")


def _decode_signature(encoded: Any, shape: Any) -> Optional[np.ndarray]:
    if not isinstance(encoded, str) or not isinstance(shape, list) or len(shape) != 2:
        return None
    if not all(type(dim) is int and dim > 0 for dim in shape):
        return None
    if shape[0] * shape[1] > _MAX_SIGNATURE_ELEMENTS:
        return None
    expected = shape[0] * shape[1] * 4
    try:
        compressed = base64.b64decode(encoded.encode("ascii"), validate=True)
        decompressor = zlib.decompressobj()
        raw = decompressor.decompress(compressed, expected + 1)
        if not decompressor.eof or decompressor.unconsumed_tail:
            return None
    except Exception:
        return None
    if len(raw) != expected:
        return None
    arr = np.frombuffer(raw, dtype=np.float32).reshape((shape[0], shape[1])).copy()
    if not _is_valid_signature(arr):
        return None
    return arr


def _storage_dir(profile_name: str, character: str) -> Path:
    root = Path(get_runtime_root()).joinpath(*_BOUNDS_DIR_PARTS)
    return root / _identity_slug(profile_name) / _identity_slug(character)


def _record_filename(width: int, height: int, signature: np.ndarray, y: float) -> str:
    sig_f32 = np.ascontiguousarray(signature, dtype=np.float32)
    sig_hash = hashlib.sha256(sig_f32.tobytes()).hexdigest()[:12]
    y_tenths = int(round(float(y) * 10.0))
    y_tag = f"n{abs(y_tenths)}" if y_tenths < 0 else str(y_tenths)
    return f"map_{int(width)}x{int(height)}_{sig_hash}_y{y_tag}.json"


def _parse_updated_at(raw: Any) -> Optional[float]:
    if not _is_real_number(raw):
        return None
    return float(raw) if raw > 0 else None


def _is_dual_bounds(bounds: Bounds) -> bool:
    return bounds.patrol_left is not None and bounds.patrol_right is not None


def _has_layer_spec(bounds: Bounds) -> bool:
    return _is_dual_bounds(bounds) or bounds.height_tolerance is not None


def _record_sort_key(
    path: Path,
    bounds: Bounds,
    updated_at: Optional[float],
    mtime_ns: int,
) -> tuple[int, float, int, int, str]:
    return (
        1 if updated_at is not None else 0,
        updated_at if updated_at is not None else 0.0,
        1 if _is_dual_bounds(bounds) else 0,
        mtime_ns,
        str(path),
    )


def _same_height_pair(a: Bounds, b: Bounds, start_y_tol: float) -> bool:
    dy = abs(a.y - b.y)
    if dy <= 1e-9:
        return True
    if _has_layer_spec(a) or _has_layer_spec(b):
        return dy <= start_y_tol + 1e-9
    return False


def _overlaps_x(a: Bounds, b: Bounds) -> bool:
    return a.left < b.right - 1e-9 and b.left < a.right - 1e-9


def _parse_record(
    path: Path,
    profile_name: str,
    character: str,
) -> Optional[tuple[MiniSample, Bounds, Optional[float], int, Any]]:
    try:
        stat = path.stat()
        if not path.is_file() or stat.st_size <= 0 or stat.st_size > _MAX_RECORD_BYTES:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("忽略损坏的巡航边界文件 %s: %s", path, exc)
        return None

    if not isinstance(data, dict) or data.get("version") != _SCHEMA_VERSION:
        return None
    if data.get("profile") != profile_name or data.get("character") != character:
        return None

    crop_size = data.get("crop_size")
    if not isinstance(crop_size, list) or len(crop_size) != 2:
        return None
    if not all(type(v) is int and v > 0 for v in crop_size):
        return None
    ch, cw = crop_size[0], crop_size[1]
    if ch > 4096 or cw > 4096:
        return None

    sig = _decode_signature(data.get("signature"), data.get("signature_shape"))
    if sig is None:
        return None

    raw_bounds = data.get("bounds")
    if not isinstance(raw_bounds, dict):
        return None
    vals = []
    for key in ("left", "right", "y", "tolerance"):
        raw = raw_bounds.get(key)
        if not _is_real_number(raw):
            return None
        vals.append(float(raw))
    raw_pl = raw_bounds.get("patrol_left")
    raw_pr = raw_bounds.get("patrol_right")
    if (raw_pl is None) != (raw_pr is None):
        return None
    pl: Optional[float] = None
    pr: Optional[float] = None
    if raw_pl is not None:
        if not (_is_real_number(raw_pl) and _is_real_number(raw_pr)):
            return None
        pl = float(raw_pl)
        pr = float(raw_pr)
    raw_ht = raw_bounds.get("height_tolerance")
    ht: Optional[float] = None
    if raw_ht is not None:
        if not _is_real_number(raw_ht):
            return None
        ht = float(raw_ht)
    bounds = Bounds(
        left=vals[0],
        right=vals[1],
        y=vals[2],
        tolerance=vals[3],
        patrol_left=pl,
        patrol_right=pr,
        height_tolerance=ht,
    )

    dummy_crop = np.empty((ch, cw, 3), dtype=np.uint8)
    stored_sample = MiniSample(crop=dummy_crop, xy=(0.0, bounds.y), signature=sig)
    return stored_sample, bounds, _parse_updated_at(data.get("updated_at")), int(stat.st_mtime_ns), data.get("terrain")


def _load_map_records(
    target_dir: Path,
    profile_name: str,
    character: str,
    reader: MinimapReader,
    sample: MiniSample,
    terrain: Optional[TerrainReference] = None,
) -> list[tuple[Path, Bounds, tuple[int, float, int, int, str]]]:
    records: list[tuple[Path, Bounds, tuple[int, float, int, int, str]]] = []
    for path in sorted(target_dir.iterdir()):
        if path.name.startswith(".") or path.suffix != ".json":
            continue
        parsed = _parse_record(path, profile_name, character)
        if parsed is None:
            continue
        stored_sample, bounds, updated_at, mtime_ns, saved = parsed
        if not reader.same_map(sample, stored_sample):
            continue
        if terrain is not None:
            bounds = terrain.project(saved, sample, bounds)
            if bounds is None:
                continue  # Old records have no trustworthy horizontal origin.
        elif saved is not None:
            continue  # Never reinterpret a scrolling map as a static one.
        records.append((path, bounds, _record_sort_key(path, bounds, updated_at, mtime_ns)))
    records.sort(key=lambda item: item[2], reverse=True)
    return records


def _bounds_matcher(profile_name: str, settings: Mapping[str, Any]):
    # The editor and live patrol must compare the same title masks, including
    # sparse foreground overlap. Avoid initializing a legacy minimap tracker.
    if settings.get("header_reader") == "classic_hud":
        from src.decision.classic_patrol import ClassicRoute
        return ClassicRoute(ConfigManager().profile_data(profile_name))
    return MinimapReader(profile_name)


def has_map_bounds(profile_name: str, character: str, sample: MiniSample, settings: Mapping[str, Any]) -> bool:
    """A saved range on this map forbids silently choosing a different platform."""
    profile = _validate_profile_name(profile_name)
    key = _validate_identifier(character, "character")
    directory = _storage_dir(profile, key)
    return directory.is_dir() and bool(
        _load_map_records(directory, profile, key, _bounds_matcher(profile, settings), sample,
                          TerrainReference.capture(sample, settings.get("horizontal_scroll"))))


def load_bounds(
    profile_name: str,
    character: str,
    sample: MiniSample,
    settings: Mapping[str, Any],
) -> Optional[Bounds]:
    """Load the unique matching patrol bounds for ``(profile_name, character, sample)``."""
    profile_name = _validate_profile_name(profile_name)
    character = _validate_identifier(character, "character")
    _require_setting(settings, "start_y_tolerance_px", min_value=0.0)
    # Validate other thresholds eagerly so misconfigured YAML is never ignored.
    _require_setting(settings, "min_width_px", min_value=0.0, strictly_greater=True)
    _require_setting(settings, "max_tolerance_px", min_value=0.0)

    if sample is None:
        return None
    try:
        _validate_sample(sample)
    except ValueError as exc:
        logger.warning("无法读取巡航边界，采样无效: %s", exc)
        return None

    target_dir = _storage_dir(profile_name, character)
    if not target_dir.is_dir():
        return None

    reader = _bounds_matcher(profile_name, settings)
    terrain = TerrainReference.capture(sample, settings.get("horizontal_scroll"))
    records = _load_map_records(target_dir, profile_name, character, reader, sample, terrain)
    return select_bounds(sample, settings, [bounds for _, bounds, _ in records])


def select_bounds(sample, settings, ordered):
    """Resolve geometry newest-first in either native or registered canvas coordinates."""
    _, _, px, py, _ = _validate_sample(sample)
    start_y_tol = _require_setting(settings, "start_y_tolerance_px", min_value=0.0)
    active: list[Bounds] = []
    for bounds in ordered:
        # Check geometry before letting a damaged revision hide a valid one.
        center = MiniSample(sample.crop, ((bounds.left + bounds.right) / 2, bounds.y), sample.signature)
        try:
            validate_bounds(center, bounds, settings)
        except ValueError:
            continue
        if any(
            _same_height_pair(bounds, kept, start_y_tol) and _overlaps_x(bounds, kept)
            for kept in active
        ):
            continue
        active.append(bounds)

    matches: list[Bounds] = []
    for bounds in active:
        y_tol = bounds.height_tolerance if bounds.height_tolerance is not None else start_y_tol
        if (
            abs(py - bounds.y) <= y_tol + 1e-9
            and bounds.left - 1e-9 <= px <= bounds.right + 1e-9
        ):
            matches.append(bounds)

    if not matches:
        return None
    newest = matches[0]
    if len(matches) == 1:
        return newest
    if not any(_has_layer_spec(b) for b in matches):
        logger.warning("旧版单圈记录跨层，无法确定平台，请重新标注")
        return None

    # Prefer the last explicit revision on a slope. A different level whose
    # centre lies on or beyond the shared vertical band remains independent.
    candidates = [newest]
    for other in matches[1:]:
        if newest.height_tolerance is not None:
            band = newest.height_tolerance
            if other.height_tolerance is not None:
                band = min(band, other.height_tolerance)
            if abs(newest.y - other.y) < band:
                continue
        candidates.append(other)
    candidates.sort(key=lambda b: abs(b.y - py))
    if len(candidates) > 1 and abs(abs(candidates[0].y - py) - abs(candidates[1].y - py)) <= 1e-9:
        return None
    return candidates[0]


def save_bounds(
    profile_name: str,
    character: str,
    sample: MiniSample,
    bounds: Bounds,
    settings: Mapping[str, Any],
    *, replace_current: bool = False, check=None,
) -> Path:
    """Validate and atomically persist patrol bounds scoped by profile/character/map/platform."""
    profile_name = _validate_profile_name(profile_name)
    character = _validate_identifier(character, "character")
    validate_bounds(sample, bounds, settings)
    # Confirm the profile exists and uses the exact reader contract.
    reader = _bounds_matcher(profile_name, settings)

    h, w, px, _, sig_f32 = _validate_sample(sample)
    left, right, by, tol, pl, pr, ht = _validate_bounds_numbers(bounds)
    normalized = Bounds(
        left=left,
        right=right,
        y=by,
        tolerance=tol,
        patrol_left=pl,
        patrol_right=pr,
        height_tolerance=ht,
    )

    target_dir = _storage_dir(profile_name, character)
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = _record_filename(w, h, sig_f32, normalized.y)
    final_path = target_dir / filename
    start_y_tol = float(settings["start_y_tolerance_px"])
    terrain = TerrainReference.capture(sample, settings.get("horizontal_scroll"))
    # Retain disjoint platforms at the same height and never overwrite another layer
    # whose wide height_tolerance happens to cover the current Y.
    if replace_current:
        records = _load_map_records(target_dir, profile_name, character, reader, sample, terrain)
        candidates = [
            path
            for path, old, _ in records
            if (
                abs(old.y - normalized.y) <= start_y_tol + 1e-9
                and old.left - 1e-9 <= px <= old.right + 1e-9
            )
        ]
        if candidates:
            final_path = candidates[0]
        elif final_path.exists():
            stem = final_path.stem
            candidate = target_dir / f"{stem}_x{normalized.left:g}.json"
            idx = 2
            while candidate.exists():
                candidate = target_dir / f"{stem}_x{normalized.left:g}_{idx}.json"
                idx += 1
            final_path = candidate
    if final_path.resolve().parent != target_dir.resolve():
        raise ValueError("非法的巡航边界目标路径")

    bounds_payload: dict[str, float] = {
        "left": normalized.left,
        "right": normalized.right,
        "y": normalized.y,
        "tolerance": normalized.tolerance,
    }
    if normalized.patrol_left is not None and normalized.patrol_right is not None:
        bounds_payload["patrol_left"] = normalized.patrol_left
        bounds_payload["patrol_right"] = normalized.patrol_right
    if normalized.height_tolerance is not None:
        bounds_payload["height_tolerance"] = normalized.height_tolerance

    payload = {
        "version": _SCHEMA_VERSION,
        "profile": profile_name,
        "character": character,
        "crop_size": [h, w],
        "signature_shape": [int(sig_f32.shape[0]), int(sig_f32.shape[1])],
        "signature_dtype": "float32",
        "signature": _encode_signature(sig_f32),
        "signature_sha256": hashlib.sha256(sig_f32.tobytes()).hexdigest(),
        "bounds": bounds_payload,
        "updated_at": time.time(),
    }

    if terrain is not None:
        payload["terrain"] = terrain.pack(sample)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target_dir),
            prefix=f".{filename}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        if check:
            check()
        os.replace(tmp_path, final_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return final_path
