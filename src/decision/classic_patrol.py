"""Pure perception and single-platform yellow-dot patrol decision for classic_cn.

All coordinates, thresholds, and timing parameters come from the ``classic_cn``
profile mapping (``vision.*`` and ``classic_patrol``). No MSCW coordinates,
templates, character names, or real input calls are used here.

"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any, Optional

import cv2
import numpy as np

from src.decision.patrol_bounds import Bounds, MiniSample, resolve_bounds, validate_bounds
from src.vision import classic_hud

_MAX_SIGNATURE_ELEMENTS = 200_000
_EPS = 1e-9

_POSITIVE_OPTION_KEYS = (
    "frame_interval_sec",
    "attack_interval_sec",
    "min_width_px",
    "editor_timeout_sec",
    "recover_timeout_sec",
    "lost_timeout_sec",
    "pixels_per_minimap_px",
    "patrol_inset_px",
)
_NON_NEG_OPTION_KEYS = (
    "record_interval_sec",
    "start_y_tolerance_px",
    "default_tolerance_px",
    "max_tolerance_px",
    "turn_margin_px",
    "same_layer_y_px",
    "idle_width_px",
    "max_height_tolerance_px",
)


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _require_number(
    cfg: Mapping[str, Any],
    key: str,
    *,
    min_value: float = 0.0,
    strictly_greater: bool = False,
) -> float:
    if key not in cfg:
        raise ValueError(f"Missing classic_patrol setting: {key}")
    raw = cfg[key]
    if not _is_finite_number(raw):
        raise ValueError(f"classic_patrol.{key} must be a finite number")
    val = float(raw)
    if strictly_greater and val <= min_value:
        raise ValueError(f"classic_patrol.{key} must be > {min_value}")
    if not strictly_greater and val < min_value:
        raise ValueError(f"classic_patrol.{key} must be >= {min_value}")
    return val


def _is_valid_crop(crop: Any) -> bool:
    return (
        isinstance(crop, np.ndarray)
        and crop.ndim == 3
        and crop.shape[2] == 3
        and crop.shape[0] > 0
        and crop.shape[1] > 0
    )


def _is_valid_signature(signature: Any) -> bool:
    if not isinstance(signature, np.ndarray):
        return False
    if signature.ndim != 2 or signature.size == 0 or signature.size > _MAX_SIGNATURE_ELEMENTS:
        return False
    if not np.issubdtype(signature.dtype, np.number):
        return False
    arr = np.asarray(signature, dtype=np.float32)
    return bool(np.all(np.isfinite(arr)) and np.any(arr != 0.0))


def _signature_metrics(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return ``(mean_abs_diff, foreground_iou)`` for two same-shape float32 masks."""
    arr_a = np.asarray(a, dtype=np.float32)
    arr_b = np.asarray(b, dtype=np.float32)
    diff = float(np.mean(np.abs(arr_a - arr_b)))
    mask_a = arr_a > 0.0
    mask_b = arr_b > 0.0
    union = int(np.count_nonzero(mask_a | mask_b))
    iou = (int(np.count_nonzero(mask_a & mask_b)) / float(union)) if union > 0 else 0.0
    return diff, iou


class ClassicRoute:
    """Pure classic_cn minimap reader, fast HSV vitals reader, and patrol policy."""

    def __init__(self, profile: Mapping[str, Any]) -> None:
        if not isinstance(profile, Mapping):
            raise ValueError("profile must be a mapping")
        vision = profile.get("vision")
        if not isinstance(vision, Mapping):
            raise ValueError("profile.vision must be a mapping")
        patrol_cfg = profile.get("classic_patrol")
        if not isinstance(patrol_cfg, Mapping):
            raise ValueError("profile.classic_patrol must be a mapping")

        enabled = patrol_cfg.get("enabled")
        if type(enabled) is not bool:
            raise ValueError("classic_patrol.enabled must be a bool")

        options: dict[str, Any] = {"enabled": enabled}
        for key in _POSITIVE_OPTION_KEYS:
            options[key] = _require_number(patrol_cfg, key, min_value=0.0, strictly_greater=True)
        for key in _NON_NEG_OPTION_KEYS:
            options[key] = _require_number(patrol_cfg, key, min_value=0.0)

        if options["default_tolerance_px"] > options["max_tolerance_px"] + _EPS:
            raise ValueError("classic_patrol.default_tolerance_px must be <= max_tolerance_px")
        if options["same_layer_y_px"] > options["max_height_tolerance_px"] + _EPS:
            raise ValueError("classic_patrol.same_layer_y_px must be <= max_height_tolerance_px")
        if options["min_width_px"] <= 2.0 * options["turn_margin_px"] + _EPS:
            raise ValueError("classic_patrol.min_width_px must exceed 2 * turn_margin_px")

        header_max_diff = _require_number(patrol_cfg, "header_max_diff", min_value=0.0)
        if header_max_diff >= 100.0:
            raise ValueError("classic_patrol.header_max_diff must be < 100")
        header_min_iou = _require_number(patrol_cfg, "header_min_iou", min_value=0.0, strictly_greater=True)
        if header_min_iou > 1.0:
            raise ValueError("classic_patrol.header_min_iou must be <= 1.0")

        stuck_timeout_sec = _require_number(patrol_cfg, "stuck_timeout_sec", min_value=0.0, strictly_greater=True)
        stuck_min_move_px = _require_number(patrol_cfg, "stuck_min_move_px", min_value=0.0, strictly_greater=True)

        self._profile = profile
        self._enabled = enabled
        self._options = options
        self._header_max_diff = header_max_diff
        self._header_min_iou = header_min_iou
        self._stuck_timeout_sec = stuck_timeout_sec
        self._stuck_min_move_px = stuck_min_move_px

        self._ref_shape: Optional[tuple[int, int]] = None
        self._ref_signature: Optional[np.ndarray] = None
        self._last_bounds: Optional[Bounds] = None
        self._direction: Optional[str] = None
        self._last_at: Optional[float] = None
        self._move_action: Optional[str] = None
        self._move_since: Optional[float] = None
        self._best_x: Optional[float] = None
        self._stuck = False

    @property
    def options(self) -> dict[str, Any]:
        """Return a copy of patrol_bounds / editor-compatible classic_cn settings."""
        return {**self._options, "header_reader": self._profile["vision"]["player_identity"]["reader"]}

    def reset(self, reference: Optional[MiniSample] = None) -> None:
        """Clear latched map identity, patrol direction, and stuck state."""
        self._ref_shape = None
        self._ref_signature = None
        self._last_bounds = None
        self._direction = None
        self._last_at = None
        self._clear_stuck_state()
        if reference is not None:
            crop = getattr(reference, "crop", None)
            sig = getattr(reference, "signature", None)
            if not _is_valid_crop(crop) or not _is_valid_signature(sig):
                raise ValueError("reference must be a valid MiniSample")
            self._ref_shape = (int(crop.shape[0]), int(crop.shape[1]))
            self._ref_signature = np.ascontiguousarray(sig, dtype=np.float32).copy()

    def _clear_stuck_state(self) -> None:
        self._move_action = None
        self._move_since = None
        self._best_x = None
        self._stuck = False

    def suspend_progress(self) -> None:
        """A veto is not walking time. Keep the established heading and map."""
        self._clear_stuck_state()

    def surface_bounds(self, sample: MiniSample) -> Optional[Bounds]:
        """Use only a contiguous, two-stripe ledge underneath the observed dot.

        This is a temporary range for a *new* map. Do not fill gaps (even
        between similar neighbouring ledges), or persist it as a manual edit.
        """
        surface = self._profile["classic_patrol"].get("auto_surface")
        if not surface:
            return None
        x, y = sample.xy
        hsv = cv2.cvtColor(sample.crop, cv2.COLOR_BGR2HSV)
        top = cv2.inRange(hsv, *map(tuple, surface["top_hsv"]))
        base = cv2.inRange(hsv, *map(tuple, surface["base_hsv"]))
        matches = []
        for offset in surface["marker_to_ground_px"]:
            row = round(y + offset)
            if not 0 <= row < len(top) - 1:
                continue
            supported = (top[row] & base[row + 1]) != 0
            edges = np.flatnonzero(np.diff(np.r_[False, supported, False]))
            for a, b in edges.reshape(-1, 2):
                if b - a < surface["min_span_px"] or not a <= x < b:
                    continue
                left = float(a + surface["edge_inset_px"])
                right = float(b - surface["edge_inset_px"])
                if not left <= x <= right:
                    continue
                proposal = Bounds(
                    left, right, y, self._options["default_tolerance_px"],
                    height_tolerance=surface.get("height_tolerance_px"),
                )
                resolved = resolve_bounds(proposal, self._options)
                validate_bounds(sample, resolved, self._options)
                matches.append(resolved)
        return matches[0] if len(matches) == 1 else None

    def same_map(self, sample: Optional[MiniSample], other: Optional[MiniSample]) -> bool:
        """Compare crop size and title ink mask signature using classic_cn thresholds."""
        if sample is None or other is None:
            return False
        crop_a = getattr(sample, "crop", None)
        crop_b = getattr(other, "crop", None)
        sig_a = getattr(sample, "signature", None)
        sig_b = getattr(other, "signature", None)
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
        diff, iou = _signature_metrics(arr_a, arr_b)
        return diff <= self._header_max_diff + _EPS and iou + _EPS >= self._header_min_iou

    def _title_signature(self, client: np.ndarray, mm_cfg: Mapping[str, Any]) -> Optional[np.ndarray]:
        title_cfg = mm_cfg.get("map_title")
        if not isinstance(title_cfg, Mapping):
            return None
        crop = classic_hud._crop(client, classic_hud._as_box(title_cfg.get("box")))
        if crop is None:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        bright_min = _require_number(title_cfg, "brightness_min", min_value=0.0)
        ink = gray >= bright_min
        ink_ratio = float(ink.mean())
        min_ratio = _require_number(title_cfg, "min_ink_ratio", min_value=0.0)
        max_ratio = _require_number(title_cfg, "max_ink_ratio", min_value=0.0)
        if not (min_ratio <= ink_ratio <= max_ratio):
            return None
        sig = np.ascontiguousarray(ink.astype(np.float32) * 100.0)
        return sig if _is_valid_signature(sig) else None

    def header_matches(self, frame, reference):
        """Check a visible native title without manufacturing a player dot."""
        client = classic_hud._normalize_client_frame(frame, self._profile)
        if client is None or reference is None:
            return None
        cfg = self._profile["vision"]["minimap"]
        crop = classic_hud._crop(client, classic_hud._detect_minimap_canvas(client, cfg))
        sig = self._title_signature(client, cfg)
        if crop is None or sig is None or sig.shape != reference.signature.shape:
            return None
        if crop.shape[:2] != reference.crop.shape[:2]:
            return False
        diff, iou = _signature_metrics(sig, reference.signature)
        return bool(diff <= self._header_max_diff + _EPS and iou + _EPS >= self._header_min_iou)

    def read(self, frame: Any) -> Optional[MiniSample]:
        """Preserve the patrol reader contract. No OCR or stale positions."""
        return self.inspect(frame)[0]

    def inspect(self, frame: Any) -> tuple[Optional[MiniSample], str]:
        """Return the first failed precondition without exposing the image or title."""
        client = classic_hud._normalize_client_frame(frame, self._profile)
        if client is None:
            return None, "capture_none" if frame is None else "invalid_frame"
        mm_cfg = self._profile["vision"].get("minimap")
        if not isinstance(mm_cfg, Mapping):
            return None, "canvas_missing"
        canvas_box = classic_hud._detect_minimap_canvas(client, mm_cfg)
        canvas_crop = classic_hud._crop(client, canvas_box)
        if canvas_crop is None:
            return None, "canvas_missing"
        candidates = classic_hud._marker_candidates(canvas_crop, mm_cfg)
        if not candidates:
            return None, "marker_missing"
        if len(candidates) != 1:
            return None, "marker_ambiguous"
        sig = self._title_signature(client, mm_cfg)
        if sig is None:
            return None, "title_missing"

        px, py = map(float, candidates[0])
        ch, cw = canvas_crop.shape[:2]
        if not (0 <= px < cw and 0 <= py < ch):
            return None, "marker_missing"
        return MiniSample(crop=canvas_crop.copy(order="C"), xy=(px, py), signature=sig), "ok"

    def vitals(self, frame: Any) -> tuple[Optional[float], Optional[float]]:
        """Read HP/MP percentages using classic_cn HSV bar thresholds without OCR."""
        client = classic_hud._normalize_client_frame(frame, self._profile)
        if client is None:
            return (None, None)
        vision = self._profile.get("vision")
        bar_cfg = vision.get("health_bar") if isinstance(vision, Mapping) else None
        if not isinstance(bar_cfg, Mapping) or not bool(bar_cfg.get("enabled", True)):
            return (None, None)
        hp_box = classic_hud._as_box(bar_cfg.get("hp_box_px"))
        mp_box = classic_hud._as_box(bar_cfg.get("mp_box_px"))
        hp = classic_hud._measure_bar_pct(client, hp_box, bar_cfg.get("hp_hsv_ranges"), bar_cfg)
        mp = classic_hud._measure_bar_pct(client, mp_box, bar_cfg.get("mp_hsv_ranges"), bar_cfg)
        return (hp, mp)

    def _matches_reference(self, crop: np.ndarray, sig: np.ndarray) -> bool:
        assert self._ref_shape is not None and self._ref_signature is not None
        if (int(crop.shape[0]), int(crop.shape[1])) != self._ref_shape:
            return False
        if sig.shape != self._ref_signature.shape:
            return False
        diff, iou = _signature_metrics(sig, self._ref_signature)
        return diff <= self._header_max_diff + _EPS and iou + _EPS >= self._header_min_iou

    def _pause_and_stop(self, reason: str) -> tuple[str, str]:
        self._move_action = None
        self._move_since = None
        self._best_x = None
        return ("stop", reason)

    def intent(
        self,
        sample: Optional[MiniSample],
        bounds: Optional[Bounds],
        at: float,
        *,
        monitor_motion: bool = True,
    ) -> tuple[str, str]:
        """Decide logical action ``('left'|'right'|'wait'|'stop', reason)`` without sending input."""
        if not self._enabled:
            return self._pause_and_stop("patrol_disabled")
        if not _is_finite_number(at):
            return self._pause_and_stop("invalid_time")
        now = float(at)
        if self._last_at is not None and now < self._last_at:
            return self._pause_and_stop("time_went_backwards")
        self._last_at = now

        if bounds is None:
            return self._pause_and_stop("bounds_missing")
        try:
            resolved = resolve_bounds(bounds, self._options)
        except ValueError:
            return self._pause_and_stop("bounds_invalid")

        if sample is None:
            return self._pause_and_stop("marker_missing")
        crop = getattr(sample, "crop", None)
        xy = getattr(sample, "xy", None)
        sig = getattr(sample, "signature", None)
        if not _is_valid_crop(crop):
            return self._pause_and_stop("sample_invalid")
        if not isinstance(xy, (tuple, list)) or len(xy) != 2:
            return self._pause_and_stop("sample_invalid")
        if not (_is_finite_number(xy[0]) and _is_finite_number(xy[1])):
            return self._pause_and_stop("sample_invalid")
        px, py = float(xy[0]), float(xy[1])
        ch, cw = int(crop.shape[0]), int(crop.shape[1])
        if not (0.0 <= px <= float(cw) and 0.0 <= py <= float(ch)):
            return self._pause_and_stop("sample_invalid")
        if not _is_valid_signature(sig):
            return self._pause_and_stop("title_missing")
        sig_f32 = np.asarray(sig, dtype=np.float32)

        if self._ref_signature is not None and not self._matches_reference(crop, sig_f32):
            return self._pause_and_stop("map_changed")

        if self._stuck:
            return ("stop", "stuck")

        assert resolved.patrol_left is not None and resolved.patrol_right is not None
        assert resolved.height_tolerance is not None
        if abs(py - resolved.y) > resolved.height_tolerance + _EPS:
            return self._pause_and_stop("height_mismatch")
        if px < resolved.left - _EPS:
            return self._pause_and_stop("outside_left")
        if px > resolved.right + _EPS:
            return self._pause_and_stop("outside_right")

        if self._ref_signature is None:
            self._ref_shape = (ch, cw)
            self._ref_signature = np.ascontiguousarray(sig_f32).copy()

        if self._last_bounds != resolved:
            self._last_bounds = resolved
            self._direction = None
            self._move_action = None
            self._move_since = None
            self._best_x = None

        turn_margin = float(self._options["turn_margin_px"])
        turn_left = resolved.patrol_left + turn_margin
        turn_right = resolved.patrol_right - turn_margin

        if px < resolved.patrol_left - _EPS:
            action = "right"
            reason = "return_inner_right"
            self._direction = "right"
        elif px > resolved.patrol_right + _EPS:
            action = "left"
            reason = "return_inner_left"
            self._direction = "left"
        elif self._direction is None:
            mid = 0.5 * (turn_left + turn_right)
            self._direction = "right" if px <= mid else "left"
            action = self._direction
            reason = f"patrol_{action}"
        elif self._direction == "right" and px >= turn_right - _EPS:
            self._direction = "left"
            action = "left"
            reason = "turn_left"
        elif self._direction == "left" and px <= turn_left + _EPS:
            self._direction = "right"
            action = "right"
            reason = "turn_right"
        else:
            action = self._direction
            reason = f"patrol_{action}"

        if monitor_motion and self.stalled(action, px, now):
            return "stop", "stuck"
        return action, reason

    def stalled(self, action: str, px: float, now: float) -> bool:
        """Measure the chosen movement, which can differ from the search heading."""
        if self._move_action != action or self._move_since is None or self._best_x is None:
            self._move_action = action
            self._move_since = now
            self._best_x = px
        elif action == "right" and px >= self._best_x + self._stuck_min_move_px - _EPS:
            self._best_x = px
            self._move_since = now
        elif action == "left" and px <= self._best_x - self._stuck_min_move_px + _EPS:
            self._best_x = px
            self._move_since = now
        elif (now - self._move_since) >= self._stuck_timeout_sec - _EPS:
            self._stuck = True
        return self._stuck
