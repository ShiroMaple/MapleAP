"""File-only patrol review and repeatable comparisons. Never launches a worker."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from src.replay.compare import compare, pixel_changed
from src.replay.records import summarize


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline MapleAP run review")
    commands = parser.add_subparsers(dest="operation", required=True)
    logs = commands.add_parser("summary", help="Inspect MSCW or classic rows, without any game assets")
    logs.add_argument("directory", type=Path)
    pixels = commands.add_parser("pixels", help="Recompute the MSCW or classic CN planner from local frames")
    pixels.add_argument("directory", type=Path)
    pixels.add_argument("--limit", type=int)
    pixels.add_argument("--published-only", action="store_true",
                        help="For tails, use only frames that produced a historical decision, preserving gaps")
    pixels.add_argument("--samples-root", type=Path, help="Portable root containing matching local calibration")
    diff = commands.add_parser("compare", help="Compare two recordings or two saved reports of the same type")
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    diff.add_argument("--require-identical", action="store_true",
                      help="Exit 1 on a changed pixel-replay decision, stop or calibration")
    suite = commands.add_parser("suite", help="Run a local list of isolated pixel replays")
    suite.add_argument("manifest", type=Path, help="Local JSON fixture list, version 1")
    suite.add_argument("--out", required=True, type=Path, help="New directory for reports")
    suite.add_argument("--baseline", type=Path, help="Compare all cases with a prior successful suite")
    for sub in (logs, pixels, diff):
        sub.add_argument("--out", type=Path, help="Write the full report to a new file (never overwrite)")
    args = parser.parse_args(argv)
    changed = False
    try:
        if args.operation == "suite":
            from src.replay.suite import run_suite
            report = run_suite(args.manifest, args.out, baseline=args.baseline)
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            return 2 if report["failed"] else int(bool(report["changed"]))
        if args.operation == "pixels":
            from src.replay.pixels import replay_pixels
            report = dict(format=1, kind="pixels", **replay_pixels(
                args.directory, limit=args.limit, samples_root=args.samples_root, published_only=args.published_only))
        elif args.operation == "compare":
            report = compare(args.before, args.after)
            if args.require_identical:
                changed = pixel_changed(report)
        else:
            report = summarize(args.directory)
        if args.out:
            payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
            with args.out.open("x", encoding="utf8") as handle:
                handle.write(payload + "\n")
        # Keep detailed traces on disk. No actuator, title, key or player data.
        public = {k: v for k, v in report.items() if k not in ("events", "rows")}
        if "total" in public:
            stages = public["total"]["stages"]
            public["total"] = dict(public["total"], stages={
                key: stages[key] for key in ("capture_ms", "wait_ms", "decision_work_ms",
                                             "decision_ms", "apply_ms") if key in stages})
        print(json.dumps(public, ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
        print(f"Replay failed ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 2
    return int(bool(changed))


if __name__ == "__main__":
    raise SystemExit(main())
