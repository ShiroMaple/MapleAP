"""Read-only appearance alert matcher for user-marked profile templates."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import cv2
import numpy as np

from src.core import frame_work
from src.core.image_io import read_image
from src.core.paths import resolve_resource_dirs, resolve_resource_path


def _read_number(settings: Mapping[str, Any], key: str) -> float:
    value = settings.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid appearance parameter: {key}")
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"Invalid appearance parameter: {key}")
    return number


def _resolve_profile_template(profile: Mapping[str, Any], template_name: Any) -> tuple[str, str]:
    profile_name = profile.get("profile_name")
    if (
        not isinstance(profile_name, str)
        or not profile_name
        or profile_name.strip() != profile_name
        or profile_name in (".", "..")
        or "/" in profile_name
        or "\\" in profile_name
        or "\x00" in profile_name
        or Path(profile_name).name != profile_name
    ):
        raise ValueError("Invalid profile_name for appearance watch")

    if not isinstance(template_name, str) or not template_name.strip() or "\x00" in template_name:
        raise ValueError("Missing or invalid appearance template")
    posix = PurePosixPath(template_name)
    windows = PureWindowsPath(template_name)
    relative = Path(template_name)
    if (
        posix.is_absolute()
        or windows.is_absolute()
        or relative.is_absolute()
        or ".." in posix.parts
        or ".." in windows.parts
        or ".." in relative.parts
        or not relative.parts
    ):
        raise ValueError(f"Appearance template must stay inside profile '{profile_name}'")

    profile_rel = Path("assets/templates/profiles") / profile_name
    path = Path(resolve_resource_path(str(profile_rel / relative)))
    if not path.is_file():
        raise ValueError(f"Missing appearance template: {template_name}")

    allowed_roots = [Path(root).resolve() for root in resolve_resource_dirs(str(profile_rel))]
    resolved = path.resolve()
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise ValueError(f"Appearance template escapes profile '{profile_name}': {template_name}")
    return relative.as_posix(), str(resolved)


class AppearanceWatch:
    """Pure appearance detector that latches on the first matching frame."""

    def __init__(self, profile: Mapping[str, Any]) -> None:
        if not isinstance(profile, Mapping):
            raise ValueError("Profile must be a mapping")
        safety = profile.get("safety")
        if safety is not None and not isinstance(safety, Mapping):
            raise ValueError("Invalid safety configuration")
        player_alert = safety.get("player_alert") if safety else None
        if player_alert is not None and not isinstance(player_alert, Mapping):
            raise ValueError("Invalid player_alert configuration")
        settings = player_alert.get("appearance") if player_alert else None

        self.enabled = settings is not None
        self.template_name: str | None = None
        self.min_similarity: float = 0.0
        self.interval_sec: float = 0.0
        self.max_color_error: float = 0.0
        self._last_poll: float | None = None
        self._hit: dict[str, Any] | None = None
        self._height: int = 0
        self._width: int = 0
        self._variants: tuple[tuple[bool, np.ndarray, np.ndarray], ...] = ()

        if settings is None:
            return
        if not isinstance(settings, Mapping):
            raise ValueError("Invalid appearance configuration")

        self.template_name, location = _resolve_profile_template(profile, settings.get("template"))
        self.min_similarity = _read_number(settings, "min_similarity")
        self.interval_sec = _read_number(settings, "interval_sec")
        self.max_color_error = _read_number(settings, "max_color_error")
        if not 0 < self.min_similarity <= 1:
            raise ValueError("min_similarity must be in (0, 1]")
        if self.interval_sec <= 0:
            raise ValueError("interval_sec must be positive")
        if not 0 <= self.max_color_error <= 255:
            raise ValueError("max_color_error must be in [0, 255]")

        bgr = read_image(location, cv2.IMREAD_COLOR)
        if bgr is None or not bgr.size or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f"Invalid appearance template: {self.template_name}")
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if gray.min() == gray.max():
            raise ValueError(f"Flat appearance template: {self.template_name}")

        mirror_bgr = cv2.flip(bgr, 1)
        mirror_gray = cv2.cvtColor(mirror_bgr, cv2.COLOR_BGR2GRAY)
        self._height, self._width = gray.shape
        self._variants = (
            (False, gray, bgr),
            (True, mirror_gray, mirror_bgr),
        )

    @property
    def hit(self) -> dict[str, Any] | None:
        if self._hit is None:
            return None
        return {**self._hit, "box": list(self._hit["box"])}

    def poll(self, frame: np.ndarray | None, at: float) -> bool:
        if not self.enabled:
            return False
        if self._hit is not None:
            return True
        if frame is None or frame.size == 0 or frame.ndim != 3 or frame.shape[2] != 3:
            return False
        if frame.shape[0] < self._height or frame.shape[1] < self._width:
            return False

        now = float(at)
        if self._last_poll is not None and now - self._last_poll < self.interval_sec:
            return False
        self._last_poll = now

        gray = frame_work.grayscale(frame)
        frame_work.prepare_templates(gray, (tpl for _, tpl, _ in self._variants))
        best: dict[str, Any] | None = None
        for mirrored, tpl_gray, tpl_bgr in self._variants:
            _, raw_score, _, (x, y) = frame_work.resolve(
                "appearance_match_max_ms", frame_work.template_peak, gray, tpl_gray)
            score = float(raw_score)
            if not isfinite(score) or score < self.min_similarity:
                continue
            patch = frame[y : y + self._height, x : x + self._width]
            if float(cv2.absdiff(patch, tpl_bgr).mean()) > self.max_color_error:
                continue
            if best is None or score > best["score"]:
                best = {
                    "template": self.template_name,
                    "score": score,
                    "box": [int(x), int(y), int(self._width), int(self._height)],
                    "mirrored": mirrored,
                }

        if best is None:
            return False
        self._hit = best
        return True
