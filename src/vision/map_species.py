"""Discover visible species asynchronously. Only the foreground localizes combat targets."""
from collections import defaultdict
from math import isfinite
from queue import Empty, Full, Queue, SimpleQueue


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

    def worker(self, stopped):
        """One consumer, latest image only. Never publish coordinates across frames."""
        verified_at = float("-inf")
        cursor = 0
        while not stopped.is_set():
            try:
                frame, at, known = self._frames.get(timeout=self.interval)
            except Empty:
                continue
            if stopped.is_set():
                return
            if not self._batches or at - verified_at >= self.verified_interval:
                pool = self._verified
                verified_at = at
            else:
                pool = self._batches[cursor]
                cursor = (cursor + 1) % len(self._batches)
                self.candidate_scans += 1
            poses = [p for p in pool if p[0] not in known]
            if poses:
                hits, _ = self._probe.match_poses(frame, poses, self.settings["min_fraction"])
                self.scans += 1
                if hits and not stopped.is_set():
                    self._results.put((at, frozenset(h["species"] for h in hits)))
            stopped.wait(self.interval if self._batches else self.verified_interval)

    def begin_frame(self, frame, at):
        """Apply discoveries only between decisions, so all crops see the same roster."""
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
        # Captured frames are immutable for the duration of processing. Drop older
        # references instead of copying or waiting for the scanner.
        try:
            self._frames.put_nowait((frame, at, frozenset(current)))
        except Full:
            try:
                self._frames.get_nowait()
            except Empty:
                pass
            self._frames.put_nowait((frame, at, frozenset(current)))

    def detect(self, image):
        return self.detect_with_support(image, self.settings["min_fraction"])[0]

    def detect_with_support(self, image, minimum, **bounds):
        self.calls += 1
        if not self.active_poses:
            return [], []
        strong, weak = self._probe.match_poses(image, self.active_poses, minimum, **bounds)
        for hit in strong:
            self._seen[hit["species"]] = self._at
        return strong, weak

    def stats(self):
        return dict(calls=self.calls, full_scans=0, background_scans=self.scans,
                    candidate_batches=self.candidate_scans, first_discovery_sec=self.first_discovery,
                    active_species=sorted(self._seen))
