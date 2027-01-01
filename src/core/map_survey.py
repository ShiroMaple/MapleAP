"""Collect maps from existing desktop previews, independently of game decisions."""
from __future__ import annotations

from collections import deque
import logging
from threading import Condition, Thread
import time

import numpy as np

from src.core.game_profiles import game_version
from src.core.map_frames import check_id, decode_observation
from src.core.map_store import MapStore
from src.core.paths import get_runtime_root


class MapSurvey:
    """One latest-only inbox for both native idle previews and worker observations."""

    def __init__(self, profile, *, root=None, enabled=False, on_toggle=None, clock=time.monotonic):
        self._profile = profile
        self.client = game_version(profile["profile_name"])
        self._cfg = profile.get("vision", {}).get("minimap", {}).get("mosaic")
        self.available = bool(self._cfg and profile["vision"]["minimap"].get("atlas"))
        self.enabled = bool(enabled and self.available)
        self._store = MapStore(root or get_runtime_root(), self.client, self._cfg)
        self._on_toggle = on_toggle
        self._clock = clock
        self._cv = Condition()
        self._thread = self._reader = self._pending = None
        self._closed = False
        self._namer = None
        self._name_jobs = deque()
        self._naming = {}  # pending/finished per map; retry unreadable titles on next launch
        self.name_revision = 0
        self._generation = 0
        self._next_at = 0.
        self._progress = {}
        self._seen = 0.
        self._loaded = self._atlas = None  # private to the survey thread

    def _invalidate(self):
        with self._cv:
            self._pending = None
            self._progress = {}
            self._next_at = 0.
            self._generation += 1

    def set_enabled(self, enabled):
        if enabled and not self.available:
            raise ValueError("No map calibration for this client")
        self.enabled = bool(enabled)
        self._invalidate()
        if self._on_toggle:
            self._on_toggle(self.enabled)

    def status(self):
        with self._cv:
            if not self.enabled:
                return {"reason": "off"}
            if self._clock() - self._seen > max(3., self._cfg["interval_sec"] * 4):
                return {"reason": "waiting"}
            return dict(self._progress) or {"reason": "waiting"}

    def maps(self):
        rows = self._store.maps() if self.available else []
        for row in rows:
            # Backfill older archives even with collection disabled, without taking a frame.
            row["naming"] = not row["auto_name"] and self._request_name(row["map_id"], row["title"])
        return rows

    def _request_name(self, key, title=None):
        with self._cv:
            if self._closed:
                return False
            if key not in self._naming:
                self._naming[key] = True
                self._name_jobs.append((key, title))
                if self._namer is None:
                    self._namer = Thread(target=self._read_names, name="MapNames", daemon=True)
                    self._namer.start()
            return self._naming[key]

    def _read_names(self):
        # One lazy worker, independent of the latest-frame inbox and the UI.
        while True:
            with self._cv:
                if self._closed or not self._name_jobs:
                    self._namer = None
                    return
                key, title = self._name_jobs.popleft()
            try:
                if title is None:
                    title = self._store.unnamed_title(key)
                if title is not None:
                    from src.vision.map_title_ocr import read_archive_title
                    name = read_archive_title(title, self._profile)
                    if name and not self._closed:
                        self._store.save_name(key, name)
            except Exception:
                logging.getLogger(__name__).warning("Map name unavailable for %s", key[:8], exc_info=True)
            finally:
                with self._cv:
                    self._naming[key] = False
                    self.name_revision += 1

    def preview(self, map_id):
        version, paused, atlas = self._store.read(map_id)
        if atlas is None:
            return None
        shown = self.status()
        if paused or shown.get("map_id") != map_id or shown.get("revision") != version:
            shown = {}
        pixels = np.dstack((atlas.image, atlas.known.astype(np.uint8) * 255))
        return dict(image=pixels, origin=list(atlas.origin), size=list(atlas.viewport),
                    offset=shown.get("offset"), world_xy=shown.get("world_xy"))

    def set_alias(self, map_id, text):
        self._store.change(map_id, "alias", text)

    def set_paused(self, map_id, paused):
        self._store.change(map_id, "paused", paused)
        self._invalidate()

    def rebuild(self, map_id):
        self._store.change(map_id, "rebuild")
        self._invalidate()

    def restore(self, map_id):
        self._store.change(map_id, "restore")
        self._invalidate()

    def submit(self, frame=None, *, packet=None):
        """Retain one reference to the already-published frame. Never wait on I/O or vision."""
        if not self.enabled or self._closed or (frame is None and packet is None):
            return
        at = self._clock()
        with self._cv:
            if not self.enabled or self._closed or at < self._next_at:
                return
            if frame is not None:
                self._next_at = at + self._cfg["interval_sec"]
            self._pending = (self._generation, at, frame, packet)
            if self._thread is None:
                self._thread = Thread(target=self._run, name="MapSurvey", daemon=True)
                self._thread.start()
            self._cv.notify()

    def close(self):
        with self._cv:
            self._closed = True
            self._name_jobs.clear()
            namer = self._namer
            self._pending = None
            self._cv.notify()
        # Share the bounded shutdown wait. Let the survey finish flushing SQLite
        # first, even if OCR finished early or is waiting inside a native call.
        workers = [worker for worker in (self._thread, namer) if worker is not None]
        deadline = time.monotonic() + 0.5 * len(workers)
        for worker in workers:
            worker.join(timeout=max(0., deadline - time.monotonic()))

    def _read(self, frame, packet):
        if packet is not None:
            return decode_observation(self.client, packet, self._cfg)
        if self._reader is None:
            from src.vision.map_observation import MapObserver
            self._reader = MapObserver(self._profile)
        return self._reader.read(frame)

    def _run(self):
        with self._store.collecting():
            self._consume()

    def _consume(self):
        last_key, last_at = None, 0.
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                generation, at, frame, packet = self._pending
                self._pending = None
            try:
                sample = self._read(frame, packet)
                frame = packet = None
                key = (generation, check_id(sample.map_id)) if sample is not None else None
                if not key:
                    progress = dict(reason="waiting")
                elif key != last_key or at - last_at > max(self._cfg["interval_sec"] * 4, 3.):
                    # Do not start a new map from a single transitional title.
                    progress = dict(map_id=sample.map_id, reason="busy")
                else:
                    progress = self._collect(sample, generation)
                last_key, last_at = key, at
            except Exception:
                # Storage, malformed optional observations, or missing template files must
                # never interfere with the run, focus checks, heartbeat or preview.
                progress = dict(reason="error")
                last_key = None
            finally:
                frame = packet = None
            with self._cv:
                if generation == self._generation:
                    self._progress, self._seen = progress, at

    def _collect(self, sample, generation):
        from src.vision.map_mosaic import MapMosaic
        key = sample.map_id
        version, paused = self._store.state(key)
        if paused:
            return dict(map_id=key, reason="paused")
        if not self.enabled or self._closed or generation != self._generation:
            return {}
        identity = (generation, key, version)
        first_observation = version == 0
        newly_loaded = identity != self._loaded
        if newly_loaded:
            version, paused, atlas = self._store.read(key)
            if paused:
                return dict(map_id=key, reason="paused")
            self._atlas = atlas if atlas is not None else MapMosaic(self._cfg)
        atlas = self._atlas
        self._loaded = None  # a failed transaction must not leave an uncommitted canvas cached
        result = atlas.add(sample.image, sample.mask, sample.player)
        if result["reason"] != "ok":
            return dict(map_id=key, reason="uncertain", detail=result["reason"])
        if result["changed"]:
            if not self.enabled or self._closed or generation != self._generation:
                return {}
            if not self._store.save(sample, atlas, version):
                return dict(map_id=key, reason="busy")
            version += 1
        self._loaded = (generation, key, version)
        if newly_loaded:
            # A brand-new map has no cached name. Hand off only the detached
            # title, avoiding a second database connection just to read it back.
            self._request_name(key, sample.title if first_observation else None)
        return dict(result, map_id=key, revision=version)
