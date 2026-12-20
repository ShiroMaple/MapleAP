"""Lossless runs of published frames. No polling, deduplication or frame interpolation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import threading
import time
from uuid import uuid4

import cv2
import numpy as np

from src.vision.mob_samples import write_atomic


class Recorder:
    """Non-blocking frame tap. Close on overload rather than hide lost evidence."""

    def __init__(self, root, profile, size, duration=12, max_frames=360):
        self.profile, self.size = profile, tuple(size)
        self.path = root / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
        self.duration, self.limit = duration, max_frames
        self.path.mkdir(parents=True)
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sequence")
        self.slots = threading.BoundedSemaphore(12)
        self.lock = threading.Lock()
        self.pending = []
        self.started = time.monotonic()
        self.last = self.first = self.window = self.reason = None

    def offer(self, frame, seq, at, window):
        with self.lock:
            if self.reason or at < self.started:
                return
            try:
                if not window or (self.window and self.window != window):
                    self.reason = "window"
                elif frame.shape != (self.size[1], self.size[0], 3) or frame.dtype != np.uint8:
                    self.reason = "size"
                elif self.last and (seq != self.last[0]+1 or at <= self.last[1]):
                    self.reason = "gap"
                elif self.first is not None and at-self.first >= self.duration:
                    self.reason = "duration"
                elif not self.slots.acquire(blocking=False):
                    self.reason = "overload"
                else:
                    self.window, self.last = window, (seq, at)
                    if self.first is None:
                        self.first = at
                    self.pending.append(self.pool.submit(self._write, len(self.pending), frame.copy(), seq, at))
                    if len(self.pending) >= self.limit:
                        self.reason = "limit"
            except Exception as exc:
                self.reason = f"capture: {exc}"

    def _write(self, index, frame, seq, at):
        try:
            if shutil.disk_usage(self.path).free < frame.nbytes*16:
                raise OSError("Low disk space")
            ok, data = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise OSError("PNG encode failed")
            file = f"{index:06d}.png"
            write_atomic(self.path/file, data.tobytes())
            return dict(file=file, seq=seq, captured=at, digest=sha256(frame).hexdigest())
        except Exception as exc:
            with self.lock:
                self.reason = f"write: {exc}"
            raise
        finally:
            self.slots.release()

    def status(self, now):
        with self.lock:
            if not self.reason:
                if now-(self.last[1] if self.last else self.started) > 5:
                    self.reason = "stale"
                elif self.first is not None and now-self.first >= self.duration:
                    self.reason = "duration"
            return self.reason, len(self.pending)

    def finish(self, reason="manual"):
        with self.lock:
            self.reason = self.reason or reason
        self.pool.shutdown(wait=True)
        frames = []
        for future in self.pending:
            if future.exception():
                break
            frames.append(future.result())
        info = dict(version=1, profile=self.profile, size=self.size, clock="monotonic_seconds",
                    window=self.window, stop=self.reason, frames=frames)
        write_atomic(self.path/"sequence.json", json.dumps(info, indent=2, allow_nan=False).encode())
        return Sequence(self.path, self.profile, self.size) if frames else None


class Sequence:
    def __init__(self, path: Path, profile, size):
        self.path = path
        raw = (path/"sequence.json").read_bytes()
        self.digest = sha256(raw).hexdigest()
        self.meta = json.loads(raw)
        self.frames = self.meta["frames"]
        self.size = tuple(size)
        if (self.meta["version"] != 1 or self.meta["clock"] != "monotonic_seconds"
                or self.meta["profile"] != profile or tuple(self.meta["size"]) != self.size
                or not self.frames or not self.meta["window"]):
            raise ValueError("Wrong profile, size or sequence format")
        for i, row in enumerate(self.frames):
            if (row["file"] != f"{i:06d}.png" or not math.isfinite(row["captured"])
                    or type(row["seq"]) is not int or row["seq"] < 0
                    or (i and (row["captured"] <= self.frames[i-1]["captured"]
                               or row["seq"] != self.frames[i-1]["seq"]+1))):
                raise ValueError(f"Broken chronology at {i}")

    def read(self, index):
        row = self.frames[index]
        image = cv2.imread(str(self.path/row["file"]))
        if (image is None or image.shape[1::-1] != self.size
                or sha256(image).hexdigest() != row["digest"]):
            raise ValueError(f"Changed or missing frame {index}")
        return image
