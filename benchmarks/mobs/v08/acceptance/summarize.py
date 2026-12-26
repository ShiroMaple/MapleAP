"""Summarize V0.8 trial.json files. Hits and EXP require separate visual review."""
from itertools import groupby
import json
from pathlib import Path
import sys


def summarize(path):
    data = json.loads(path.read_text())
    stats, start, rows = data["stats"], data["start"], data["rows"]
    empty = lambda row: row["reason"] == "empty"
    bouts = []
    for is_empty, group in groupby(rows, empty):
        if not is_empty:
            continue
        segment = list(group)
        first, last = segment[0], segment[-1]
        seconds = last["time"] - first["time"]
        if seconds >= 1:
            bouts.append([first["frame"], last["frame"], round(seconds, 3)])
    gaps = [b["time"] - a["time"] for a, b in zip(rows, rows[1:])]
    presses = [r for r in rows if r.get("press_time") is not None]
    return dict(
        run=path.parent.name, stats=stats, errors=data["errors"],
        last_decision_sec=round(rows[-1]["decided"] - start, 3) if rows else None,
        longest_capture_interval_ms=round(max(gaps, default=0)*1000, 2),
        empty_seconds=round(sum(dt for r, dt in zip(rows, gaps) if empty(r)), 3),
        empty_bouts=bouts, empty_presses=sum(empty(r) for r in presses),
        attacks=[[r["frame"], round(r["press_time"] - start, 3), r["side"]]
                 for r in presses if r["sent"] == "attack"],
        interrupted_presses=[r["frame"] for r in presses
                             if r["sent"] not in ("attack", "left", "right")])


if __name__ == "__main__":
    print(json.dumps([summarize(Path(name)/"trial.json") for name in sys.argv[1:]],
                     ensure_ascii=False, indent=2))
