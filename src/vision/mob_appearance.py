"""Match sparse foreground colors measured from one game client's monster sprites."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from src.core.context import DetectionBox
from src.core.paths import resolve_resource_path


@dataclass(frozen=True)
class _Pose:
    width: int
    height: int
    x: np.ndarray
    y: np.ndarray
    colors: np.ndarray
    anchors: tuple[int, int, int]


class MobAppearance:
    """Detect calibrated sprites without scaling the original game pixels."""

    def __init__(self, profile: str, settings: dict) -> None:
        width, height = settings["frame_size"]
        self.frame_size = (height, width)
        self.anchor_tolerance = int(settings["anchor_tolerance"])
        self.max_mean_error = float(settings["max_mean_error"])
        if not 0 <= self.anchor_tolerance <= 255 or not 0 < self.max_mean_error < 255:
            raise ValueError("Invalid appearance matching tolerances")
        relative = Path(settings["model"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Appearance model must be relative to the profile template directory")
        path = resolve_resource_path(str(Path("assets/templates/profiles") / profile / relative))
        self.poses: list[_Pose] = []
        for measured in json.loads(Path(path).read_text(encoding="utf-8")):
            self._load_pose(measured)
        if not self.poses:
            raise ValueError("Appearance model contains no poses")

    def _load_pose(self, measured: dict) -> None:
        width, height = measured["size"]
        values = np.asarray(measured["samples"], dtype=np.int64)
        anchors = tuple(measured["anchors"])
        if (
            values.ndim != 2 or values.shape[1] != 5 or len(values) < 3
            or len(anchors) != 3 or len(set(anchors)) != 3
            or any(type(index) is not int or not 0 <= index < len(values) for index in anchors)
            or not 0 < width <= self.frame_size[1] or not 0 < height <= self.frame_size[0]
            or np.any(values < 0) or np.any(values[:, 0] >= width)
            or np.any(values[:, 1] >= height) or np.any(values[:, 2:] > 255)
        ):
            raise ValueError("Invalid appearance pose")
        x, y = values[:, 0], values[:, 1]
        colors = values[:, 2:].astype(np.int16)
        self.poses.append(_Pose(width, height, x, y, colors, anchors))
        self.poses.append(_Pose(width, height, width - 1 - x, y, colors, anchors))

    def detect(
        self, frame: np.ndarray, anchor: tuple[float, float], confidence_threshold: float, iou_threshold: float,
    ) -> list[DetectionBox]:
        if frame.shape != (*self.frame_size, 3) or frame.dtype != np.uint8:
            return []
        height, width = self.frame_size
        anchor_positions: dict[tuple[int, ...], np.ndarray] = {}
        boxes: list[list[int]] = []
        scores: list[float] = []
        for pose in self.poses:
            first, *others = pose.anchors
            color = tuple(map(int, pose.colors[first]))
            if color not in anchor_positions:
                lower = tuple(max(0, channel - self.anchor_tolerance) for channel in color)
                upper = tuple(min(255, channel + self.anchor_tolerance) for channel in color)
                locations = cv2.findNonZero(cv2.inRange(frame, lower, upper))
                anchor_positions[color] = locations.reshape(-1, 2) if locations is not None else np.empty((0, 2), dtype=int)

            top_left = anchor_positions[color] - (pose.x[first], pose.y[first])
            x, y = top_left.T
            valid = (x >= 0) & (x <= width - pose.width) & (y >= 0) & (y <= height - pose.height)
            x, y = x[valid], y[valid]
            for index in others:
                pixels = frame[y + pose.y[index], x + pose.x[index]].astype(np.int16)
                accepted = np.all(np.abs(pixels - pose.colors[index]) <= self.anchor_tolerance, axis=1)
                x, y = x[accepted], y[accepted]

            # Bound the temporary pixel arrays when large areas share the anchor colors.
            for start in range(0, len(x), 128):
                xs, ys = x[start:start + 128], y[start:start + 128]
                pixels = frame[ys[:, None] + pose.y, xs[:, None] + pose.x].astype(np.int16)
                errors = np.abs(pixels - pose.colors).mean(axis=(1, 2))
                for index in np.flatnonzero(errors <= self.max_mean_error):
                    score = float(1 - errors[index] / 255)
                    if score >= confidence_threshold:
                        boxes.append([int(xs[index]), int(ys[index]), pose.width, pose.height])
                        scores.append(score)
        if not boxes:
            return []
        matches = []
        for index in np.asarray(cv2.dnn.NMSBoxes(boxes, scores, 0, iou_threshold)).reshape(-1):
            x, y, w, h = boxes[index]
            center = (x + w // 2, y + h // 2)
            matches.append(DetectionBox(
                "mob", scores[index], (x, y, x + w, y + h), center,
                distance_to_player=float(np.hypot(center[0] - anchor[0], center[1] - anchor[1])),
            ))
        return matches
