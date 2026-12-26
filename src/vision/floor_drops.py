from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import cv2
import numpy as np

from src.scene.surface import Surface


def _score_option(options: Mapping[str, Any], key: str) -> float:
    if key not in options:
        raise ValueError(f"Missing required option: {key}")
    raw = options[key]
    if isinstance(raw, bool):
        raise ValueError(f"{key} must be a finite number in [0.0, 1.0]")
    value = float(raw)
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"{key} must be a finite number in [0.0, 1.0]")
    return value


def _positive_int_option(options: Mapping[str, Any], key: str) -> int:
    if key not in options:
        raise ValueError(f"Missing required option: {key}")
    raw = options[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
        raise ValueError(f"{key} must be a positive integer")
    value = int(raw)
    if value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _normalize_template(template: Any) -> np.ndarray | None:
    if template is None:
        return None
    arr = np.asarray(template)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return None
    if arr.dtype not in (np.uint8, np.float32):
        return None
    if arr.dtype == np.float32 and not np.isfinite(arr).all():
        return None
    if arr.min() == arr.max():
        return None
    std = float(np.std(arr, dtype=np.float64))
    if not math.isfinite(std) or std <= 0.0:
        return None
    return np.ascontiguousarray(arr.copy())


def _valid_floor(floor: Surface | None) -> bool:
    if floor is None:
        return False
    fields = (floor.left, floor.right, floor.start, floor.end, floor.top, floor.rise)
    return all(math.isfinite(float(v)) for v in fields) and floor.right >= floor.left


def _floor_y_range(floor: Surface, x0: float, x1: float) -> tuple[float, float] | None:
    xs = [x0, x1]
    for knot in (floor.start, floor.end):
        if x0 < knot < x1:
            xs.append(knot)
    ys = [y for x in xs if (y := floor.height(x)) is not None]
    if not ys:
        return None
    return min(ys), max(ys)


class FloorDrops:
    """Detect template-matched drops resting on a floor surface."""

    def __init__(
        self,
        options: Mapping[str, Any],
        templates: Iterable[np.ndarray | None] | None,
    ) -> None:
        if not isinstance(options, Mapping):
            raise TypeError("options must be a mapping")
        self.score = _score_option(options, "score")
        self.bottom_slop_px = _positive_int_option(options, "bottom_slop_px")
        self.merge_px = _positive_int_option(options, "merge_px")
        self._templates: tuple[np.ndarray, ...] = tuple(
            cleaned
            for tpl in (templates or ())
            if (cleaned := _normalize_template(tpl)) is not None
        )

    def detect(self, frame: np.ndarray | None, floor: Surface | None) -> list[float]:
        if frame is None or not self._templates or not _valid_floor(floor):
            return []
        assert floor is not None

        arr = np.asarray(frame)
        if arr.size == 0 or arr.ndim != 3 or arr.shape[2] != 3:
            return []
        if arr.dtype not in (np.uint8, np.float32):
            return []

        frame_h, frame_w = arr.shape[:2]
        max_th = max(tpl.shape[0] for tpl in self._templates)
        max_tw = max(tpl.shape[1] for tpl in self._templates)

        x0 = max(0, math.floor(floor.left - max_tw / 2.0))
        x1 = min(frame_w, math.ceil(floor.right + max_tw / 2.0))
        if x1 <= x0:
            return []

        hx0 = max(float(floor.left), float(x0))
        hx1 = min(float(floor.right), float(x1))
        if hx0 > hx1:
            return []

        y_range = _floor_y_range(floor, hx0, hx1)
        if y_range is None:
            return []
        y_min, y_max = y_range

        y0 = max(0, math.floor(y_min - self.bottom_slop_px - max_th))
        y1 = min(frame_h, math.ceil(y_max + self.bottom_slop_px))
        if y1 <= y0:
            return []

        gray = cv2.cvtColor(arr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        if gray.size == 0:
            return []

        candidates: list[tuple[float, float]] = []
        for tpl in self._templates:
            th, tw = tpl.shape
            if gray.dtype != tpl.dtype:
                continue

            sub_x0 = max(x0, math.floor(floor.left - tw / 2.0))
            sub_x1 = min(x1, math.ceil(floor.right + tw / 2.0))
            sub_y0 = max(y0, math.floor(y_min - self.bottom_slop_px - th))
            if sub_x1 - sub_x0 < tw or y1 - sub_y0 < th:
                continue

            sub = gray[sub_y0 - y0 :, sub_x0 - x0 : sub_x1 - x0]
            if sub.min() == sub.max():
                continue

            res = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)
            mask = np.isfinite(res) & (res >= self.score)
            ys, xs = np.nonzero(mask)
            for ry, rx in zip(ys.tolist(), xs.tolist()):
                cx = sub_x0 + rx + tw / 2.0
                floor_y = floor.height(cx)
                if floor_y is None:
                    continue
                bottom = sub_y0 + ry + th
                if abs(bottom - floor_y) <= self.bottom_slop_px:
                    candidates.append((float(res[ry, rx]), cx))

        if not candidates:
            return []

        candidates.sort(key=lambda item: (-item[0], item[1]))
        kept: list[float] = []
        for _, cx in candidates:
            if all(abs(cx - existing) > self.merge_px for existing in kept):
                kept.append(cx)
        kept.sort()
        return kept
