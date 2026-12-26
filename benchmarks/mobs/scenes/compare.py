"""Recompute group metrics for a labelled replay. Run as python -m benchmarks.mobs.scenes.compare."""
import argparse
from collections import Counter
import json
from pathlib import Path

from src.scene.aggregate import DensitySettings, Platform, aggregate
from tools.score_scene import score


def compare(report, labels, stream):
    metrics = score(report, labels, stream)
    cfg = DensitySettings(**report["density_settings"])
    ref = Platform(**labels["platform"])
    rows = report["frames"]
    truth = {i: (span["count"], span["occupied"]) for span in labels["spans"]
             for i in range(span["first"], span["last"]+1)}
    groups = {r["seq"]: aggregate(r["streams"][stream]["tracks"], cfg, ref)["platform"]
              for r in rows if r["seq"] in truth}
    # A labelled appearance is anchored to the first reviewable frame, not server spawn time.
    times = {r["seq"]: r["captured"] for r in rows}
    appearances = []
    for event in labels.get("appearances", []):
        start, stop = event["first"], event["last"]
        if start > stop or any(i not in truth or truth[i][0] != truth[start][0]
                               for i in range(start, stop+1)):
            raise ValueError("Appearance must be within a constant-count labelled span")
        first = next((i for i in range(start, stop+1)
                      if groups[i]["observed"] == truth[start][0]), None)
        elapsed = None if first is None else round(1000*(times[first]-times[start]), 1)
        appearances.append(dict(first_reviewable=start, first_exact_count=first, elapsed_ms=elapsed))
    counts = Counter()
    forecast = Counter()
    for row in rows:
        i = row["seq"]
        if i not in truth:
            continue
        n, occupied = truth[i]
        group = groups[i]
        seen = group["observed"]
        counts["exact"] += seen == n
        counts["over"] += seen > n
        counts["upper_above_truth"] += seen+group["inferred"] > n
        counts["inferred_covers_shortfall"] += seen < n <= seen+group["inferred"]
        counts["below_even_with_memory"] += seen+group["inferred"] < n
        counts["range_misses"] += occupied and not group["in_range"]
        counts["range_false_positives"] += not occupied and bool(group["in_range"])
        counts["range_hits"] += occupied and bool(group["in_range"])
        counts["empty_with_memory"] += not n and bool(group["inferred"])
        # Project only direct observations. Compare the horizontal center zone
        # with the same zone held fixed. Labels here describe flat standing spans.
        target = row["captured"] + cfg.horizon_sec
        if target > rows[-1]["captured"]:
            continue
        other = min(rows, key=lambda r: abs(r["captured"]-target))
        if other["seq"] not in truth:
            continue
        expected = truth[other["seq"]][1]
        forecast["pairs"] += 1
        forecast["hold_misses"] += bool(group["zones"]["range"]["observed"]) != expected
        forecast["projection_misses"] += bool(group["forecast"]["range"]["observed"]) != expected
    return dict(metrics=metrics, counts=dict(counts), horizontal_forecast=dict(forecast),
                appearances=appearances)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    args = parser.parse_args()
    report = json.loads(args.scene.read_text())
    directory = Path(__file__).parent / args.scene.parent.name
    if not directory.is_dir():
        parser.error("No review directory for this recording")
    result = {}
    for path in sorted(directory.glob("*.json")):
        labels = json.loads(path.read_text())
        result[path.stem] = {key: compare(report, labels, key) for key in report["stats"]}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
