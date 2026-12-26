"""Recheck MSCW species promotions on visually reviewed still frames. No game input."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import yaml

from src.vision.mob_templates import TemplateProbe, with_candidate_templates

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "config/profiles"
EVIDENCE = PROFILES / "mscw_classic/monster_evidence.json"


def load_detection(profiles=PROFILES):
    """Use the renamed MSCW config, never the historical Worlds placeholder."""
    for filename in ("mscw.yaml", "mscw_classic.yaml"):
        path = profiles / filename
        if path.is_file():
            cfg = yaml.safe_load(path.read_text(encoding="utf8"))
            if cfg.get("game_version", cfg.get("profile_name")) in {"mscw", "mscw_classic"}:
                if "template_benchmark" in cfg["vision"]["detection"]:
                    return with_candidate_templates(cfg)["vision"]["detection"]
    raise ValueError("No calibrated MSCW profile")


def audit(probe, evidence, fixtures):
    species = set(evidence["verified"])
    if (evidence["version"] != 1 or evidence["profile"] != "mscw"
            or not species or species != set(evidence["keep_strict_threshold"])):
        raise ValueError("Invalid MSCW review or missing strict thresholds")
    poses = [p for p in probe.poses if p[0] in species]
    if {pose[0] for pose in poses} != species:
        raise ValueError("Incomplete reviewed pose set")

    matched = {key: [] for key in species}
    misses, false_hits = [], []
    frames = evidence["frames"]
    for name, marks in frames.items():
        path = (fixtures / name).resolve()
        if not path.is_relative_to(fixtures.resolve()) or not path.is_file():
            raise FileNotFoundError(name)
        image = cv2.imread(str(path))
        if image is None or not species.issuperset(marks):
            raise ValueError(f"Invalid frame or species: {name}")
        # Run the same live matcher and cutoffs. Do not hardwire the candidate
        # floor as input: promoting a species must not silently weaken its gate.
        hits, _ = probe.match_poses(image, poses, probe.settings["min_fraction"])
        remaining = {key: list(points) for key, points in marks.items()}
        for hit in hits:
            key, score = hit["species"], float(hit["score"])
            l, t, r, b = hit["box"]
            inside = [(x, y) for x, y in remaining.get(key, []) if l <= x < r and t <= y < b]
            if not inside or score < probe.settings["candidate_min_fraction"]:
                false_hits.append((name, key, hit["box"], round(score, 4)))
                continue
            x, y = min(inside, key=lambda pt: (2*pt[0] - l - r)**2 + (2*pt[1] - t - b)**2)
            remaining[key].remove([x, y])
            matched[key].append((name, score))
        misses.extend((name, key, pt) for key, pts in remaining.items() for pt in pts)

    summary = {}
    for key, hits in sorted(matched.items()):
        summary[key] = {
            "captures": len({Path(name).parent for name, _ in hits}),
            "matches": len(hits),
            "min_score": round(min((score for _, score in hits), default=0), 3),
        }
    controls = sum(not m for m in frames.values())
    return {
        "passed": bool(controls and not false_hits and all(s["captures"] >= 2 for s in summary.values())),
        "frames": len(frames), "negative_controls": controls, "poses": len(poses),
        "species": summary, "unmatched_marks": misses, "unexpected_hits": false_hits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=ROOT / "tests/fixtures")
    parser.add_argument("--library", action="store_true", help="Audit the installed V0.17 asset library")
    args = parser.parse_args()
    detection = load_detection()
    if args.library:
        detection["library_profile"] = "mscw"
        if not hasattr(TemplateProbe, "from_library"):
            parser.error("This version has no external library support")
    try:
        evidence = json.loads(EVIDENCE.read_text(encoding="utf8"))
        result = audit(TemplateProbe.for_live(detection), evidence, args.fixtures)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
