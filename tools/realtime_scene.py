"""V0.8 read-only latency probe. Uses original recording times or a live window."""
import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import tempfile
from time import monotonic, sleep

import numpy as np
import yaml

from src.capture.scene_sequence import Sequence
from src.core.config import config
from src.decision.realtime import Realtime
from src.safety.lie_detector import ProfileWarningStrategy


def paced(sequence):
    images = [sequence.read(i) for i in range(len(sequence.frames))]
    offsets = [r["captured"]-sequence.frames[0]["captured"] for r in sequence.frames]
    start = monotonic()
    i = 0
    while i < len(images):
        delay = start+offsets[i]-monotonic()
        if delay > 0:
            sleep(delay)
        i = max(i, bisect_right(offsets, monotonic()-start)-1)
        yield i+1, start+offsets[i], images[i]
        i += 1


def live(seconds):
    from src.capture.macos import MacOSCapturer
    from src.core.context import context
    cap = MacOSCapturer()
    window = cap.find_window()
    if not window:
        raise RuntimeError("Profile window unavailable")
    deadline = monotonic()+seconds
    i = 0
    while monotonic() < deadline:
        if context.is_running:
            raise RuntimeError("Stop other automation before recording")
        at = monotonic()
        image = cap.grab_frame()
        i += 1
        yield i, at, image if window == cap.hwnd else None


def summary(rows):
    results = dict(frames=len(rows), actions=dict(Counter(r["action"] for r in rows)),
                   reasons=dict(Counter(r["reason"] for r in rows)))
    if len(rows) > 1:
        results["fps"] = round((len(rows)-1)/(rows[-1]["time"]-rows[0]["time"]), 2)
    for key in ("capture_ms", "warning_ms", "detect_ms", "process_ms", "age_ms"):
        values = [r[key] for r in rows if key in r]
        if values:
            results[key] = dict(zip(("median", "p95", "max"), np.percentile(values, [50, 95, 100]).round(2)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sequence", type=Path)
    source.add_argument("--live-seconds", type=float)
    parser.add_argument("--plate", type=int, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = yaml.safe_load(args.profile.read_text())
    name = profile["profile_name"]
    if name not in config.list_profiles() or not config.switch_profile(name, persist=False):
        parser.error("Unknown profile")
    guard = ProfileWarningStrategy(profile["safety"]["lie_detector"])
    pipeline = Realtime(profile, tuple(args.plate), guard)
    if args.sequence:
        seq = Sequence(args.sequence, name, pipeline.size)
        frames = paced(seq)
    else:
        if not 0 < args.live_seconds < float("inf"):
            parser.error("Invalid duration")
        frames = live(args.live_seconds)
    rows = []
    try:
        for i, at, frame in frames:
            start = monotonic()
            decision = pipeline.step(frame, at)
            rows.append(dict(frame=i, time=at, capture_ms=(start-at)*1000, **decision))
            if pipeline.stop_reason:
                break
    except KeyboardInterrupt:
        pipeline.stop("manual")
    finally:
        stats = summary(rows)
        stats.update(stop=pipeline.stop_reason, mode="paced" if args.sequence else "live",
                     profile=name, plate=args.plate)
        if args.sequence:
            stats.update(sequence=seq.digest, skipped=len(seq.frames)-len(rows))
        args.output.write_text(json.dumps(dict(stats=stats, rows=rows), allow_nan=False))
        print(json.dumps(stats, ensure_ascii=False))
    if pipeline.stop_reason:
        raise SystemExit(2)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        config.user_path = str(Path(tmp)/"unused.yaml")
        main()
