"""Isolated replay: two independent input streams, no shared tracks or game actions."""
from __future__ import annotations

from dataclasses import asdict
import json
from time import perf_counter

import cv2
import numpy as np

from src.core.config import config
from src.scene.aggregate import DensitySettings, aggregate
from src.scene.tracker import Observation, SceneTracker, Settings
from src.vision.mob_comparison import Comparison
from src.vision.mob_samples import write_atomic
from src.vision.mob_templates import TemplateProbe
from src.vision.potion_stock import Calibration


class FixedView:
    """Compare static structure to a reference. Break history on camera drift, never compensate."""

    def __init__(self, settings, limit):
        self.settings, self.limit = settings, limit
        self.ref = self.points = None

    def inspect(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self.ref is None:
            mask = np.zeros_like(gray)
            l, t, r, b = self.settings["area"]
            mask[t:b, l:r] = 255
            for x, y, x2, y2 in self.settings.get("ignore_rects", []):
                mask[y:y2, x:x2] = 0
            self.points = cv2.goodFeaturesToTrack(gray, 160, .02, 12, mask=mask)
            if self.points is None or len(self.points) < 12:
                return "uncertain"
            self.ref = gray
            return "reference"
        tracked, found, error = cv2.calcOpticalFlowPyrLK(self.ref, gray, self.points, None)
        good = (found.ravel() == 1) & (error.ravel() < 20)
        shifts = (tracked-self.points).reshape(-1, 2)[good]
        state = "uncertain"
        if len(shifts) >= max(12, len(self.points)*.35):
            median = np.median(shifts, axis=0)
            if np.mean(np.linalg.norm(shifts-median, axis=1) <= self.limit) >= .55:
                state = "shift" if np.linalg.norm(median) > self.limit else "stable"
        if state != "stable":
            self.ref = None
        return state


def analyze(sequence, templates=None, progress=None, cancelled=None):
    profile = sequence.meta["profile"]
    if config.get("active_profile") != profile:
        raise ValueError("Active profile does not match recording")
    cfg = Settings(**config.get("vision.detection.scene"))
    density = DensitySettings.from_config(config)
    studio = config.get("vision.detection.sample_studio")
    camera = FixedView(studio, cfg.camera_shift_px)
    baseline = Comparison(profile, None, None)
    detectors = {"v0.3": lambda image: (baseline.detect(image, "v0.3"), [])}
    warnings = []
    marker, covers = None, []
    stock = config.get("vision.potion_stock")
    if stock:
        try:
            calibration = Calibration.from_profile(profile, stock, ("", ""))
            if calibration.size != sequence.size:
                raise ValueError("HUD calibration size mismatch")
            marker = calibration.layout
            roi = marker.region
            covers = [(l, t, r, b) for l, t, r, b in studio.get("ignore_rects", [])
                      if l <= roi.left and t <= roi.top and r >= roi.left+roi.width and b >= roi.top+roi.height]
        except (ValueError, OSError, KeyError, TypeError) as exc:
            warnings.append(f"HUD unavailable: {exc}")
    if templates:
        try:
            probe = TemplateProbe(templates, config.get("vision.detection.template_benchmark"),
                                  baseline.net.iou_threshold)
            threshold = min(cfg.partial_fraction, probe.settings["min_fraction"])
            if probe.settings["min_fraction"] <= cfg.partial_fraction:
                warnings.append("Partial template support disabled: overlapping score thresholds")
            detectors["external"] = lambda image: probe.detect_with_support(image, threshold)
            baseline.identity["external"] = probe.identity
        except (ValueError, OSError, KeyError, cv2.error) as exc:
            warnings.append(str(exc))
    trackers = {name: SceneTracker(cfg) for name in detectors}
    rows = []
    for i, frame in enumerate(sequence.frames):
        if cancelled is not None and cancelled.is_set():
            return None
        if config.get("active_profile") != profile:
            raise ValueError("Profile changed")
        image = sequence.read(i)
        view = camera.inspect(image)
        overlays = covers if marker and marker.matches(image) else []
        streams = {}
        for name, detect in detectors.items():
            start = perf_counter()
            raw, partial = detect(image)
            obs = [Observation(tuple(x["box"]), x["score"], x.get("species", "mob")) for x in raw]
            weak = [Observation(tuple(x["box"]), x["score"], x["species"]) for x in partial]
            middle = perf_counter()
            snapshot = trackers[name].step(frame["seq"], frame["captured"], obs, reset=view != "stable",
                                            overlays=overlays, weak=weak)
            streams[name] = dict(direct=raw, partial_candidates=partial, **snapshot, detect_ms=round((middle-start)*1000, 3),
                                 track_ms=round((perf_counter()-middle)*1000, 3))
            streams[name]["density"] = aggregate(snapshot["tracks"], density)
        row = dict(seq=frame["seq"], captured=frame["captured"], view=view, overlays=overlays, streams=streams)
        rows.append(row)
        if progress:
            progress(i, row)
    stats = {}
    for name in detectors:
        snapshots = [row["streams"][name] for row in rows]
        stats[name] = dict(direct=sum(len(x["direct"]) for x in snapshots),
                           inferred=sum(not t["observed"] for x in snapshots for t in x["tracks"]),
                           recovered=sum(len(x["recovered"]) for x in snapshots),
                           resets=sum(x["reset"] for x in snapshots[1:]),
                           median_track_ms=float(np.median([x["track_ms"] for x in snapshots])))
    report = dict(version="0.5", profile=profile, sequence_sha256=sequence.digest,
                  settings=asdict(cfg), density_settings=asdict(density), detectors=baseline.identity, warnings=warnings, stats=stats, frames=rows)
    if cancelled is not None and cancelled.is_set():
        return None
    write_atomic(sequence.path/"scene.json", json.dumps(report, allow_nan=False, ensure_ascii=False).encode())
    return report
