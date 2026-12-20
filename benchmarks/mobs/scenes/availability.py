"""Check platform recovery and direct reach evidence on annotated intervals."""
import argparse
import json
from pathlib import Path


def score(report, labels):
    if (report["sequence_sha256"] != labels["sha256"] or not report["seed"]["auto_floor"]
            or report["version"] != "0.6"):
        raise ValueError("Expected matching V0.6 automatic replay")
    rows = report["frames"]

    def indices(key):
        for start, end in labels[key]:
            if not 1 <= start <= end <= len(rows):
                raise ValueError("Invalid inclusive frame interval")
            yield from range(start-1, end)

    delays = []
    for first, last in labels["ground"]:
        start = rows[first-1]["captured"]
        delay = next((round((row["captured"]-start)*1000)
                      for row in rows[first-1:last] if row["reference"]), None)
        delays.append(delay)
    off = list(indices("off"))
    empty = list(indices("empty"))
    result = dict(off_frames=len(off), false_support=[i+1 for i in off if rows[i]["reference"]],
                  recovery_ms=delays, empty_frames=len(empty), streams={})
    for name in rows[0]["streams"]:
        floors = [r["streams"][name]["density"]["platform"] for r in rows]
        result["streams"][name] = dict(
            off_in_range=[i+1 for i in off if floors[i] and floors[i]["in_range"]],
            empty_abstain=[i+1 for i in empty if floors[i] is None],
            empty_false_positive=[i+1 for i in empty if floors[i] and floors[i]["in_range"]])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    labels = json.loads(Path(__file__).with_suffix(".json").read_text())
    for directory, truth in labels.items():
        report = json.loads((args.root / directory / "scene-v06.json").read_text())
        print(directory, json.dumps(score(report, truth)))
