"""Shared, session-disjoint annotation format for offline replay and optional training."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.core.config import config
from src.vision.mob_samples import validate_objects


@dataclass(frozen=True)
class Frame:
    path: Path
    split: str
    session: str
    digest: str
    objects: list[dict]
    size: tuple[int, int]

    def read(self):
        image = cv2.imread(str(self.path))
        if image is None or sha256(image.tobytes()).hexdigest() != self.digest:
            raise ValueError(f"Changed or missing frame: {self.path}")
        if self.split == "fixture":
            w, h = self.size
            ih, iw = image.shape[:2]
            canvas = np.zeros((h, w, 3), np.uint8)
            x, y = (w - iw) // 2, (h - ih) // 2
            canvas[y:y + ih, x:x + iw] = image
            return canvas
        return image


def load_frames(manifests: list[Path]) -> tuple[str, list[Frame]]:
    frames, sessions, digests = [], {}, set()
    profile = None
    for manifest in manifests:
        data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
        name = data["profile"]
        if not isinstance(name, str) or name not in config.list_profiles() or (profile and name != profile):
            raise ValueError(f"{manifest}: unknown or mixed profile {name}")
        if not profile:
            profile = name
            if not config.switch_profile(profile, persist=False):
                raise ValueError(f"Missing profile {profile}")
            size = config.get("vision.detection.mob_appearance.frame_size")
            if not size or len(size) != 2:
                raise ValueError(f"{name}: missing native frame size")
            w, h = size
        if not data["frames"]:
            raise ValueError(f"{manifest}: no frames")
        for entry in data["frames"]:
            path = (manifest.parent / entry["file"]).resolve()
            split, session = entry["split"], entry["session"]
            if split not in {"train", "val", "test", "fixture", "replay"} or not isinstance(session, str) or not session.strip():
                raise ValueError(f"{path}: invalid split or session")
            group = "calibration" if split in {"fixture", "replay"} else split
            if sessions.setdefault(session, group) != group:
                raise ValueError(f"Session crosses splits: {session}")
            if not path.is_file():
                raise FileNotFoundError(path)
            image = cv2.imread(str(path))
            if image is None or path.suffix.lower() != ".png":
                raise ValueError(f"Expected PNG: {path}")
            ih, iw = image.shape[:2]
            if iw > w or ih > h or (split != "fixture" and (iw, ih) != (w, h)):
                raise ValueError(f"{path}: expected native {w}x{h}, got {iw}x{ih}")
            digest = sha256(image.tobytes()).hexdigest()
            if digest in digests:
                raise ValueError(f"Duplicate image: {path}")
            digests.add(digest)
            dx, dy = (w - iw) // 2, (h - ih) // 2
            objects = []
            try:
                validate_objects(entry["objects"], (iw, ih))
            except ValueError as exc:
                raise ValueError(f"{path}: invalid annotation {exc}") from exc
            for obj in entry["objects"]:
                x1, y1, x2, y2 = obj["box"]
                objects.append(dict(obj, box=[x1 + dx, y1 + dy, x2 + dx, y2 + dy]))
            frames.append(Frame(path, split, session, digest, objects, (w, h)))
    if not frames:
        raise ValueError("No annotations")
    return profile, frames
