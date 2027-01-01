"""Discover visible species asynchronously. Only the foreground localizes combat targets."""
from collections import defaultdict
from math import isfinite
from queue import Empty, Full, Queue, SimpleQueue
from time import perf_counter

from src.core import frame_work


class MapSpeciesProbe:
    def __init__(self, probe, probe_cfg):
        self._probe = probe
        self.poses = tuple(probe.poses)
        self.settings, self.identity, self.iou = probe.settings, probe.identity, probe.iou
        self.poses_by_species = defaultdict(list)
        for pose in self.poses:
            self.poses_by_species[pose[0]].append(pose)
        self.has_candidates = bool(probe.candidates)
        self._verified = tuple(p for p in self.poses if p[0] not in getattr(probe, "rotating_species", probe.candidate_species))
        batch = self.settings.get("candidate_batch", 1)
        self._batches = [tuple(probe.candidates[i:i+batch])
                         for i in range(0, len(probe.candidates), batch)]
        # A user library can rotate verified poses alongside candidate poses.
        # In that case retain the full original schedule for every batch.
        self._optional_rotation = bool(self._batches) and all(
            p[0] in probe.candidate_species for p in probe.candidates)
        self.interval = float(probe_cfg["discovery_interval_sec"])
        self.verified_interval = float(probe_cfg["verified_interval_sec"])
        self.ttl = float(probe_cfg["roster_ttl_sec"])
        if not 0 < self.interval <= self.verified_interval < self.ttl or not isfinite(self.ttl):
            raise ValueError("Invalid map species discovery intervals")
        self._frames = Queue(maxsize=1)
        self._results = SimpleQueue()
        self._seen = {}
        self._at = 0.
        self.active_poses = ()
        self.calls = self.scans = self.candidate_scans = 0
        self.first_discovery = None
        self._start = None
        self._last_scan = self._reported_scan = None
        self._verified_at = float("-inf")
        self._cursor = 0
        self._load_level = 0
        self._foreground_at = self._candidate_at = float("-inf")
        self._candidate_streak = self.candidate_deferrals = 0

    def set_load_level(self, level):
        """Decision thread hint for the next frame. Offline replay defaults to zero."""
        self._load_level = level if type(level) is int and level in (1, 2) else 0

    def _defer_candidate(self, at, level):
        """At most one missed candidate slot. Keep its cursor and all verified slots."""
        cadence = max(self.interval, at - self._candidate_at)
        # Reserve time for verified slots and the complete rotation, even when
        # the actual scanner is slower than the requested sampling interval.
        if (not level or 3 * cadence * len(self._batches) >= self.ttl
                or 3 * cadence >= self.verified_interval
                or at - self._verified_at + cadence >= self.verified_interval):
            self._candidate_streak = 0
        elif self._candidate_streak >= (4 if level == 1 else 2):
            self._candidate_streak = 0
            self.candidate_deferrals += 1
            return True
        else:
            self._candidate_streak += 1
        self._candidate_at = at
        return False

    def worker(self, stopped):
        """One consumer, latest image only. Never publish coordinates across frames."""
        self._verified_at = float("-inf")
        self._cursor = 0
        self._candidate_at = float("-inf")
        self._candidate_streak = 0
        while not stopped.is_set():
            delay = self.scan_one(stopped)
            if delay is not None:
                stopped.wait(delay)

    def scan_one(self, stopped=None):
        """Consume at most one queued frame and return the nominal delay.

        Only one consumer per instance. Offline playback uses a recorded clock
        and no worker thread. Load scheduling may defer this call without
        changing which poses are verified or which frame may publish a result.
        """
        try:
            frame, at, known, level = self._frames.get(timeout=self.interval if stopped is not None else 0)
        except Empty:
            return None
        if stopped is not None and stopped.is_set():
            return None
        verify = not self._batches or at - self._verified_at >= self.verified_interval
        if verify:
            pool = self._verified
            self._verified_at = at
        else:
            pool = self._batches[self._cursor]
        poses = [p for p in pool if p[0] not in known]
        if not verify:
            if self._defer_candidate(at, level if poses else 0):
                return self.interval
            self._cursor = (self._cursor + 1) % len(self._batches)
            self.candidate_scans += 1
        if poses:
            start = perf_counter()
            hits, _ = self._probe.match_poses(frame, poses, self.settings["min_fraction"])
            self._last_scan = (at, frame_work.elapsed(start))
            self.scans += 1
            if hits and (stopped is None or not stopped.is_set()):
                self._results.put((at, frozenset(h["species"] for h in hits)))
        return self.interval if self._batches else self.verified_interval

    def begin_frame(self, frame, at):
        """Apply discoveries only between decisions, so all crops see the same roster."""
        completed = self._last_scan
        if completed is not None and completed is not self._reported_scan:
            self._reported_scan = completed
            frame_work.note("background_scan_ms", completed[1])
            frame_work.note("background_scan_at", completed[0])
        self._at = at
        if self._start is None:
            self._start = at
        previous = self._seen.keys()
        current = {s: t for s, t in self._seen.items() if at - t < self.ttl}
        while True:
            try:
                captured, species = self._results.get_nowait()
            except Empty:
                break
            if at - captured < self.ttl:
                for name in species:
                    current[name] = max(captured, current.get(name, captured))
        if previous != current.keys():
            if current and self.first_discovery is None:
                self.first_discovery = round(at - self._start, 3)
            self.active_poses = tuple(p for name in self.poses_by_species if name in current
                                      for p in self.poses_by_species[name])
        self._seen = current
        # A background discovery alone is not evidence that the roster is
        # useful now. Require a recent direct match from the foreground.
        level = (self._load_level if self._optional_rotation and current
                 and 0 <= at - self._foreground_at <= self.verified_interval else 0)
        item = (frame, at, frozenset(current), level)
        # Captured frames are immutable for the duration of processing. Drop older
        # references instead of copying or waiting for the scanner.
        try:
            self._frames.put_nowait(item)
        except Full:
            try:
                self._frames.get_nowait()
            except Empty:
                pass
            self._frames.put_nowait(item)

    def detect(self, image):
        return self.detect_with_support(image, self.settings["min_fraction"])[0]

    def prepare_match(self, image, minimum, **bounds):
        # No scan accounting, roster refresh or coordinates are published by
        # this job. A changed roster or crop causes a fresh synchronous match.
        if self.active_poses:
            frame_work.prefetch(self._probe.match_poses, image, self.active_poses, minimum, **bounds)

    def detect_with_support(self, image, minimum, **bounds):
        self.calls += 1
        if not self.active_poses:
            return [], []
        strong, weak = frame_work.resolve("pose_match_ms", self._probe.match_poses,
                                          image, self.active_poses, minimum, **bounds)
        if strong:
            self._foreground_at = self._at
        for hit in strong:
            self._seen[hit["species"]] = self._at
        return strong, weak

    def stats(self):
        stats = dict(calls=self.calls, full_scans=0, background_scans=self.scans,
                     candidate_batches=self.candidate_scans, first_discovery_sec=self.first_discovery,
                     active_species=sorted(self._seen))
        if self.candidate_deferrals:
            stats["candidate_deferrals"] = self.candidate_deferrals
        return stats
