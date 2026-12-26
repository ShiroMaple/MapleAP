"""Offline discovery and frame reading for template-manager media sources (no Qt)."""
from __future__ import annotations

from collections.abc import Iterable
import os
from pathlib import Path
import re
import stat

import cv2
import numpy as np

from src.core.paths import get_runtime_root

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})
_VIDEO_EXTS = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"})
_MEDIA_EXTS = _IMAGE_EXTS | _VIDEO_EXTS
_DEFAULT_DIRS = ("build", "screenshots", "captures", "recordings", "videos")
_BUILD_SKIP = frozenset({"macos", "msap", "masp_buffer", "pyinstaller", "dist", "lib", "temp", "wheel"})
_SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", ".pytest_cache", "node_modules"})
_NATURAL_RE = re.compile(r"([0-9]+)")
FILE_FILTER = (
    "Media (*.png *.jpg *.jpeg *.bmp *.webp *.mp4 *.mov *.mkv *.avi *.webm *.m4v);;"
    "Images (*.png *.jpg *.jpeg *.bmp *.webp);;"
    "Videos (*.mp4 *.mov *.mkv *.avi *.webm *.m4v);;"
    "Trial (trial.json);;All Files (*)"
)


def _natural_key(name: str) -> tuple[list[tuple[int, int | str]], str]:
    return ([(0, int(t)) if t.isascii() and t.isdigit() else (1, t.lower())
             for t in _NATURAL_RE.split(name) if t], name)


def _is_skipped_dir(name: str, in_build_root: bool) -> bool:
    low = name.lower()
    return (low in _SKIP_DIRS or low.endswith((".app", ".egg-info", ".dist", ".build"))
            or (in_build_root and (low in _BUILD_SKIP or low.startswith(("bdist.", "temp.", "lib.")))))


def _normalize_frame(frame: np.ndarray | None, source: Path) -> np.ndarray:
    if frame is None or frame.dtype != np.uint8:
        raise ValueError(f"Invalid decoded frame ({None if frame is None else frame.dtype}): {source}")
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 2:
        return cv2.merge((frame[:, :, 0], frame[:, :, 0], frame[:, :, 0], frame[:, :, 1]))
    if frame.ndim == 3 and frame.shape[2] in (3, 4):
        return frame
    raise ValueError(f"Unsupported frame shape {frame.shape}: {source}")


def _read_image(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if not data:
        raise ValueError(f"Empty image file: {path}")
    try:
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise ValueError(f"Failed to decode image: {path}") from exc
    return _normalize_frame(frame, path)


def _media_path(path: Path) -> Path:
    return path.parent if path.name.casefold() == "trial.json" and path.is_file() else path


def discover_sources(roots: Iterable[Path] | None = None) -> list[Path]:
    """Discover actual image folders and videos. Never follow nested directory links."""
    if roots is None:
        runtime = Path(get_runtime_root())
        roots = [runtime / name for name in _DEFAULT_DIRS]
        roots.extend(runtime.glob("capture-*.png"))

    found = {}

    def add(path: Path):
        try:
            found[path] = path.stat().st_mtime_ns
        except OSError:
            pass  # a recording may be removed while refreshing the list

    visited = set()
    stack = [_media_path(Path(raw).absolute()) for raw in roots]
    while stack:
        directory = stack.pop()
        try:
            if directory.is_file():
                if directory.suffix.lower() in _MEDIA_EXTS:
                    add(directory)
                continue
            st = directory.stat()
            key = st.st_dev, st.st_ino
            if not stat.S_ISDIR(st.st_mode) or key in visited:
                continue
            visited.add(key)
            has_image = False
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        if not _is_skipped_dir(entry.name, directory.name.casefold() == "build"):
                            stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        ext = os.path.splitext(entry.name)[1].lower()
                        if ext in _VIDEO_EXTS:
                            add(Path(entry.path))
                        elif ext in _IMAGE_EXTS:
                            has_image = True
            if has_image:
                add(directory)
        except OSError:
            continue
    return sorted(found, key=lambda p: (-found[p], _natural_key(p.name), str(p)))


class MediaSource:
    """Lazy reader for an image, image directory, trial sequence directory, or video."""

    def __init__(self, path: Path) -> None:
        self.path = _media_path(Path(path))
        self._names: list[str] = []
        self._cap = None
        self._next_index = 0
        if not self.path.exists():
            raise FileNotFoundError(f"Source not found: {self.path}")
        if self.path.is_dir():
            self._kind = "dir"
            with os.scandir(self.path) as it:
                self._names = sorted((e.name for e in it if os.path.splitext(e.name)[1].lower() in _IMAGE_EXTS
                                      and e.is_file(follow_symlinks=False)),
                                     key=_natural_key)
            if not self._names:
                raise ValueError(f"No supported images found in: {self.path}")
            self._count = len(self._names)
        elif self.path.is_file() and self.path.suffix.lower() in _IMAGE_EXTS:
            self._kind, self._names, self._count = "image", [self.path.name], 1
        elif self.path.is_file() and self.path.suffix.lower() in _VIDEO_EXTS:
            self._kind, cap = "video", cv2.VideoCapture(str(self.path))
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT) if cap.isOpened() else 0
            if not 1 <= count < 2 ** 31:
                cap.release()
                raise ValueError(f"Failed to open video or empty frame count: {self.path}")
            self._cap, self._count = cap, int(count)
        else:
            raise ValueError(f"Unsupported media path: {self.path}")

    @property
    def count(self) -> int:
        return self._count

    def _check_index(self, index: int) -> int:
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < self._count:
            raise ValueError(f"Invalid frame index {index!r} (count={self._count})")
        return index

    def label(self, index: int) -> str:
        idx = self._check_index(index)
        return f"#{idx+1}" if self._kind == "video" else self._names[idx]

    def read(self, index: int) -> np.ndarray:
        idx = self._check_index(index)
        if self._kind != "video":
            return _read_image(self.path if self._kind == "image" else self.path / self._names[idx])
        if self._cap is None:
            raise ValueError(f"MediaSource is closed: {self.path}")
        if idx != self._next_index and not self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx):
            raise ValueError(f"Video seek failed: {self.path} #{idx + 1}")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._next_index = -1
            raise ValueError(f"Failed to decode frame {idx}: {self.path}")
        self._next_index = idx + 1
        return _normalize_frame(frame, self.path)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> MediaSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
