"""Simulate both V0.6 observation streams without opening a game window."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import yaml

from src.decision.scene_policy import simulate
from src.vision.mob_samples import write_atomic


def replay(directory, profile_path, *, recover_gaps=False):
    raw = (directory/"scene-v06.json").read_bytes()
    report = json.loads(raw)
    meta = (directory/"sequence.json").read_bytes()
    if report["sequence_sha256"] != sha256(meta).hexdigest():
        raise ValueError("Recording mismatch")
    original = json.loads(meta)
    if original["profile"] != report["profile"] or not report["frames"]:
        raise ValueError("Invalid replay")
    for row, source in zip(report["frames"], original["frames"], strict=True):
        if any(row[key] != source[key] for key in ("captured", "seq")):
            raise ValueError("Timeline mismatch")
    profile_bytes = profile_path.read_bytes()
    profile = yaml.safe_load(profile_bytes)
    stem = "decision-v07"
    recovery = {}
    if recover_gaps:
        from src.decision.recovery import recover
        raw_control = (directory/"scene.json").read_bytes()
        report, starts = recover(directory, report, json.loads(raw_control), profile)
        recovery = dict(restart_frames=starts, control_sha256=sha256(raw_control).hexdigest())
        stem += "-recovered"
    streams = {key: simulate(report, profile, key) for key in report["frames"][0]["streams"]}
    out = dict(version="0.7", sequence_sha256=report["sequence_sha256"], source_sha256=sha256(raw).hexdigest(),
               profile_sha256=sha256(profile_bytes).hexdigest(), streams=streams, **recovery)
    write_atomic(directory/(stem+".json"), json.dumps(out, allow_nan=False).encode())
    viewer = Path(__file__).with_name("decision_viewer.html").read_text()
    payload = json.dumps(streams, allow_nan=False).replace("<", r"\u003c")
    write_atomic(directory/(stem+".html"), viewer.replace("__DATA__", payload).encode())
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--recover-gaps", action="store_true", help="Reacquire the original nameplate after a time gap")
    args = parser.parse_args()
    for directory in args.directories:
        for name, rows in replay(directory, args.profile, recover_gaps=args.recover_gaps)["streams"].items():
            print(directory.name, name, dict(Counter(r["action"] for r in rows)))
