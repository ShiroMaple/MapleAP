"""Score a labelled, stationary segment of a scene.json without matching track identities."""
import argparse
import json
from pathlib import Path

from src.scene.aggregate import DensitySettings, Platform, aggregate, fixed_segment


def score(report, labels, stream):
    if labels["sequence_sha256"] != report["sequence_sha256"]:
        raise ValueError("Labels belong to a different recording")
    rows = report["frames"]
    cfg = DensitySettings(**report["density_settings"])
    platform = Platform(**labels["platform"])
    indices = {row["seq"]: i for i, row in enumerate(rows)}
    truth = {}
    for span in labels["spans"]:
        n, occupied = span["count"], span["occupied"]
        first, last = indices[span["first"]], indices[span["last"]]
        if (type(n) is not int or n < 0 or type(occupied) is not bool or (not n and occupied)
                or first > last or any(i in truth for i in range(first, last+1))):
            raise ValueError("Invalid or overlapping label spans")
        for i in range(first, last+1):
            truth[i] = n, occupied
    if not truth:
        raise ValueError("No labelled frames")
    segment = fixed_segment(rows, min(truth))
    if not segment or max(truth) >= segment[1]:
        raise ValueError("Labels must share one stable camera segment")

    errors, empty, false_empty, covered = [], 0, 0, 0
    correct, false_range, negatives = 0, 0, 0
    tails, active = [], None
    # Only measure a disappearance with an immediately preceding labelled nonempty frame.
    for i, (n, occupied) in sorted(truth.items()):
        row = rows[i]
        group = aggregate(row["streams"][stream]["tracks"], cfg, platform)["platform"]
        seen, inferred = group["observed"], group["inferred"]
        errors.append(abs(seen-n))
        covered += seen <= n <= seen+inferred
        detected = bool(group["in_range"])
        correct += detected == occupied
        negatives += not occupied
        false_range += detected and not occupied
        if n == 0:
            empty += 1
            false_empty += seen > 0
            if i-1 in truth and truth[i-1][0] > 0:
                active = dict(first_empty_seq=row["seq"], cleared_after_sec=None)
                tails.append(active)
                start = row["captured"]
            if active and not (seen or inferred):
                active["cleared_after_sec"] = round(row["captured"]-start, 4)
                active = None
        # A gap or a new target censors an unfinished residual, never bridge it.
        if active and truth.get(i+1, (None,))[0] != 0:
            active["censored"] = True
            active = None
    size = len(errors)
    return dict(frames=size, count_mae=sum(errors)/size, count_accuracy=errors.count(0)/size,
                interval_coverage=covered/size, range_accuracy=correct/size, range_negative_frames=negatives,
                range_false_positive_rate=false_range/negatives if negatives else None,
                empty_frames=empty, empty_false_positive_rate=false_empty/empty if empty else None,
                disappearance=tails)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    report = json.loads(args.scene.read_text())
    labels = json.loads(args.labels.read_text())
    print(json.dumps({s: score(report, labels, s) for s in report["stats"]}, indent=2))


if __name__ == "__main__":
    main()
