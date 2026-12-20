"""Score independent frame annotations. Missing platforms are abstentions."""
import argparse
import json
from pathlib import Path

from src.scene.aggregate import DensitySettings, Platform, aggregate


def score(report, labels):
    if (report["sequence_sha256"] != labels["sequence_sha256"]
            or not report["seed"]["auto_floor"]
            or report["seed"]["plate"] != labels["plate"]
            or any(report["density_settings"][k] != v for k, v in labels["criteria"].items())):
        raise ValueError("Recording, calibration or geometry mismatch")
    cfg = DensitySettings(**report["density_settings"])
    result = {}
    for name in report["frames"][0]["streams"]:
        counts, reach, skipped, changed = [], [], [], []
        for i, count, present in labels["samples"]:
            if not 1 <= i <= len(report["frames"]):
                raise ValueError("Invalid frame")
            if count is None and present is None:
                continue
            data = report["frames"][i-1]["streams"][name]["density"]["platform"]
            if data is None:
                skipped.append(i)
                continue
            row = report["frames"][i-1]
            dx, dy = row["offset"]
            left, right, feet = next(span[2:] for span in labels["world_spans"] if span[0] <= i <= span[1])
            manual = Platform(left+dx, right+dx, row["player"]["screen"][0], feet+dy)
            check = aggregate(row["streams"][name]["tracks"], cfg, manual)["platform"]
            if any(check[key] != data[key] for key in ("observed", "in_range")):
                changed.append(i)
            if count is not None:
                counts.append((count, data["observed"], data["inferred"]))
            if present is not None:
                reach.append((i, present, bool(data["in_range"])))
        result[name] = dict(
            manual_disagreement=changed, skipped=skipped, counts=len(counts), exact=sum(t == o for t, o, _ in counts),
            under=sum(o < t for t, o, _ in counts), over=sum(o > t for t, o, _ in counts),
            absolute_error=sum(abs(o-t) for t, o, _ in counts),
            interval_hits=sum(o <= t <= o+m for t, o, m in counts),
            positives=sum(t for _, t, _ in reach), negatives=sum(not t for _, t, _ in reach),
            misses=[i for i, t, p in reach if t and not p],
            false_positives=[i for i, t, p in reach if p and not t])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    truth = Path(__file__).parent / args.directory.name / "dynamic.json"
    report = args.directory / "scene-v06.json"
    print(json.dumps(score(json.loads(report.read_text()), json.loads(truth.read_text())), indent=2))
