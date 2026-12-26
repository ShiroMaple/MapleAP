"""Replay recorded combat observations until the first new travel decision. No inputs."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import cv2
import yaml

from src.core.config import config
from src.decision.v09 import ROOT, command
from src.decision.v112 import trial_profile
from tools.trial_v13 import ExploreTrip, variant


def replay(directory, start_frame=0, *, v131=False, v132=False):
    if v132:
        from tools.trial_v132 import PassageTrip as trip_type, variant as factory
    elif v131:
        from tools.trial_v131 import DropExploreTrip as trip_type, variant as factory
    else:
        trip_type, factory = ExploreTrip, variant
    log = json.loads((directory/"trial.json").read_text())
    profile = yaml.safe_load((ROOT/"config/profiles"/(log["profile"]+".yaml")).read_text())
    pipe = factory()[0](trial_profile(profile), log["plate"], None, executing=False)
    summary = dict(sample=directory.name, rows=0, scans=0, candidates=0, max_scan_ms=0, events=[])
    trip = None
    for original in log["rows"]:
        row = original.copy()
        at, ref = row["time"], row.get("platform")
        if row["frame"] < start_frame or row.get("phase") != "combat":
            continue
        if ref and row.get("world_feet") is not None and row.get("world_x") is not None:
            pipe.scene.offset = ref["x"]-row["world_x"], ref["feet"]-row["world_feet"]
            if trip is None:
                trip = trip_type(pipe.cfg, pipe.v10_cfg, log["start"] if v131 or v132 else at, log["seconds"])
                trip.phase, trip.home, trip.until = "combat", row["world_feet"], trip.deadline
        if not trip:
            continue
        # Undo only the old horizontal explorer's rewrite of an empty decision.
        if v131 or v132:
            # A recorded scan also establishes the input was empty before the
            # old pipeline applied its processing deadline. Remove old outputs.
            if ("connections" in row or "lower_floors" in row) and row["reason"] == "late_scan":
                row.update(command("wait", "empty"))
            for key in ("connections", "candidate_count", "candidate_feet", "lower_floors"):
                row.pop(key, None)
        if row["reason"] in ("explore", "covered", "sweep"):
            row.update(command("wait", "empty"))
        path = directory/f"{row['frame']}.jpg"
        if not path.is_file():
            raise ValueError(f"Missing recording frame: {path}")
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Invalid frame: {path}")
        summary["rows"] += 1
        pipe.scene.pending_since = at if row["reason"] == "camera_recovery" else None
        was_switching = trip.phase == "switch"
        start = perf_counter()
        trip.step(pipe, row, frame, at)
        ms = round((perf_counter()-start)*1000, 1)
        if "connections" in row or "lower_floors" in row:
            summary["scans"] += 1
            summary["candidates"] += int(bool(row.get("connections") or row.get("lower_floors")))
            summary["max_scan_ms"] = max(summary["max_scan_ms"], ms)
        if row.get("travel") or "landed_feet" in row:
            summary["events"].append({k: row[k] for k in (
                "frame", "reason", "action", "switch_dest", "switch_direction",
                "rope", "passage", "ladder_step", "candidate_count", "landed_feet",
                "drop_dest", "drop_overlap") if k in row})
        if was_switching or trip.phase in ("hop", "drop") or pipe.stop_reason:
            break
    return summary


def replay_images(directory, start_frame=0, limit=220):
    """Rebuild perception after a single recorded seed. No executor or OS capture."""
    log = json.loads((directory/"trial.json").read_text())
    name = log["profile"]
    if not config.switch_profile(name, persist=False):
        raise ValueError("Unknown recording profile")
    profile = trial_profile(yaml.safe_load((ROOT/"config/profiles"/(name+".yaml")).read_text()))
    jpeg = yaml.safe_load((ROOT/"benchmarks/mobs/v13"/(name+".yaml")).read_text())
    profile["vision"]["detection"]["motion"]["support"]["contrast"] = jpeg["support_contrast"]
    rows = log["rows"]
    first = next(i for i, r in enumerate(rows) if r["frame"] >= start_frame
                 and r.get("phase") == "combat" and r.get("platform") and r.get("position"))
    warning = Mock(waiting=False)
    warning.poll.return_value = (False, 0)
    pipe = variant()[0](profile, rows[first]["position"], warning, executing=False)
    events = []
    for n, r in enumerate(rows[first:first+limit], 1):
        frame = cv2.imread(str(directory/f"{r['frame']}.jpg"))
        if frame is None:
            raise ValueError(f"Missing frame {r['frame']}")
        at = r["time"]
        pipe.probe._clock = lambda: at
        row = pipe.step(frame, at, clock=lambda: at)
        if row.get("travel") or "landed_feet" in row:
            events.append(dict(frame=r["frame"], reason=row["reason"], action=row["action"],
                               direction=row.get("switch_direction"), rope=row.get("rope")))
        if pipe.stop_reason or row.get("travel"):
            break
    return dict(sample=directory.name, first=rows[first]["frame"], rows=n,
                stop=pipe.stop_reason, events=events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path, nargs="+")
    parser.add_argument("--start-frame", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--v131", action="store_true", help="Replay V0.13.1 on recorded platform observations")
    mode.add_argument("--v132", action="store_true", help="Replay V0.13.2 on recorded platform observations")
    mode.add_argument("--jpeg", action="store_true", help="Recompute scene from a seeded JPEG segment")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        config.user_path = str(Path(tmp)/"unused.yaml")
        for directory in args.recordings:
            result = (replay_images(directory, args.start_frame) if args.jpeg else
                      replay(directory, args.start_frame, v131=args.v131, v132=args.v132))
            print(json.dumps(result), flush=True)
