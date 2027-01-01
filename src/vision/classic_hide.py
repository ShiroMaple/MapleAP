"""Local CN Dark Sight calibration. Store only the selected icon and key."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

from src.core.keys import normalize_binding_key
from src.core.paths import get_runtime_root


def _path(profile, job):
    layout = profile.get("keyboard_layout")
    if (profile.get("profile_name") != "classic_cn" or layout not in ("classic", "modern")
            or job not in profile["hide_calibration"]["jobs"] or not job.isidentifier()):
        raise ValueError("Unsupported character or layout")
    return Path(get_runtime_root()) / "config" / "classic_cn" / f"hide_{layout}_{job}.json"


class ClassicHide:
    def __init__(self, profile, job, key, icon):
        self.path = _path(profile, job)
        self.cfg = cfg = profile["hide_calibration"]
        self.size = tuple(profile["classic_controls"]["frame_size"])
        self.key = normalize_binding_key(key, "hide")
        lo, hi = cfg["icon_size"]
        if (icon is None or icon.ndim != 3 or icon.shape[2] != 3 or icon.dtype != np.uint8
                or not all(lo <= n <= hi for n in icon.shape[:2])
                or float(cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY).std()) < cfg["min_contrast"]):
            raise ValueError("Invalid buff icon")
        self.icon = icon.copy()
        self.job, self.layout = job, profile["keyboard_layout"]

    @classmethod
    def sample(cls, profile, job, key, frame, box):
        x, y, w, h = box
        if (frame is None or tuple(frame.shape[1::-1]) != tuple(profile["classic_controls"]["frame_size"])
                or min(x, y, w, h) < 0 or y + h > profile["hide_calibration"]["search_rows"]
                or x + w > frame.shape[1]):
            raise ValueError("Select an icon in the status area of the original PNG")
        return cls(profile, job, key, frame[y:y+h, x:x+w])

    def save(self):
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(profile="classic_cn", layout=self.layout, job=self.job, key=self.key,
                    shape=self.icon.shape, pixels=base64.b64encode(self.icon.tobytes()).decode("ascii"))
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8") as f:
            json.dump(data, f)
        os.replace(f.name, path)

    @classmethod
    def load(cls, profile, job):
        path = _path(profile, job)
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 65536:
            raise ValueError("Missing local Dark Sight calibration")
        return cls.from_data(profile, job, json.loads(path.read_text(encoding="utf8")))

    @classmethod
    def from_data(cls, profile, job, data):
        """Validate a current or incoming private calibration without writing any files."""
        if (not isinstance(data, dict) or set(data) != {"profile", "job", "layout", "key", "shape", "pixels"}
                or not isinstance(data["key"], str) or not isinstance(data["pixels"], str)
                or data.get("profile") != "classic_cn" or data.get("job") != job
                or data.get("layout") != profile["keyboard_layout"]):
            raise ValueError("Incorrect calibration")
        shape = data.get("shape")
        if (not isinstance(shape, list) or len(shape) != 3 or shape[-1] != 3
                or not all(type(n) is int and 0 < n <= profile["hide_calibration"]["icon_size"][1] for n in shape)):
            raise ValueError("Invalid icon shape")
        if len(data["pixels"]) != 4 * shape[0] * shape[1]:
            raise ValueError("Invalid pixel count")
        raw = base64.b64decode(data["pixels"], validate=True)
        return cls(profile, job, data.get("key"), np.frombuffer(raw, dtype=np.uint8).reshape(shape))

    def active(self, frame):
        if frame is None or frame.shape != (self.size[1], self.size[0], 3) or frame.dtype != np.uint8:
            return None
        strip = frame[:self.cfg["search_rows"]]
        if float(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).std()) < self.cfg["min_contrast"]:
            return None
        score = cv2.minMaxLoc(cv2.matchTemplate(strip, self.icon, cv2.TM_CCOEFF_NORMED))[1]
        return True if score >= self.cfg["score"] else False if score < self.cfg["uncertain"] else None
