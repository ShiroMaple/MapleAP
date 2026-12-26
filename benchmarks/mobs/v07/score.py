"""Audit frozen V0.6 traces and V0.7 output using one-based manual review labels."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def audit(rows, review, samples):
    def expand(key):
        return {i for start, end in review.get(key, []) for i in range(start, end+1)}

    empty, off = expand("empty"), expand("off")
    sides = {int(i): v for i, v in review.get("sides", {}).items()}
    present = set(review.get("present", [])) | set(sides)
    if empty & present:
        raise ValueError("Conflicting labels")

    def classify(i):
        if i in off:
            return "off"
        if i in empty:
            return "empty"
        if i in present:
            return "present"
        if i in review.get("ambiguous", []):
            return "ambiguous"
        return "unchecked"

    attacks = [r for r in rows if r["action"] == "attack"]
    moves = [r for r in rows if r["action"] in ("left", "right")]
    delays = []
    for first, last in review.get("opportunities", []):
        start = rows[first-1]["seconds"]
        delays.append(next((round(1000*(r["seconds"]-start)) for r in attacks
                            if first <= r["frame"] <= last), None))
    return dict(
        actions=dict(Counter(r["action"] for r in rows)),
        attack_frames=[r["frame"] for r in attacks],
        attacks=dict(Counter(classify(r["frame"]) for r in attacks)),
        side_verified=sum(sides.get(r["frame"]) in ("both", r["side"]) for r in attacks),
        platform_timer=dict(Counter(classify(r["frame"]) for r in rows if r["platform_timer"])),
        eligible_on_positive=sum(rows[i-1]["eligible"] for i, _, label in samples if label is True),
        eligible_on_negative=sum(rows[i-1]["eligible"] for i, _, label in samples if label is False),
        positives=sum(label is True for _, _, label in samples),
        negatives=sum(label is False for _, _, label in samples),
        first_attack_ms=delays,
        off_actions=[r["frame"] for r in attacks+moves if r["frame"] in off],
        direction_checks=[dict(first=l, last=h, expected=side,
                               matched=sum(r["action"] == side for r in rows[l-1:h]))
                          for l, h, side in review.get("approach", [])],
        transition_moves=[r["frame"] for r in moves if r["frame"] in review.get("ambiguous", [])])


def evaluate(root):
    hashes = {Path(p).parent.name: digest for digest, p in
              (line.split() for line in (HERE.parent/"v06/reports.sha256").read_text().splitlines())}
    result = {}
    for name, review in json.loads((HERE/"review.json").read_text()).items():
        directory = root/name
        report = json.loads((directory/"decision-v07.json").read_text())
        if (report["version"] != "0.7" or report["source_sha256"] != hashes[name]
                or sha256((directory/"scene-v06.json").read_bytes()).hexdigest() != hashes[name]
                or report["profile_sha256"] != sha256((HERE.parent/"v06/profile.yaml").read_bytes()).hexdigest()):
            raise ValueError("Not the frozen comparison")
        truth = HERE.parent/"scenes"/name/"dynamic.json"
        samples = json.loads(truth.read_text())["samples"] if truth.is_file() else []
        result[name] = {stream: audit(rows, review, samples) for stream, rows in report["streams"].items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(evaluate(parser.parse_args().root), indent=2))
