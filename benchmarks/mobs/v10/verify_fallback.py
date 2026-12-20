"""Compare top-down and fallback rope detections on local saved frames, without OS input."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import yaml

from src.decision.rope_trip import RopeVision
from src.decision.v09 import settings
from src.decision.v10 import V10RopeVision
from src.scene.support import Support


def score(gray, left, top, templates):
    h, w = templates[0].shape
    patch = gray[top:top+h, left:left+w]
    if patch.shape != (h, w):
        return None
    return round(max(float(cv2.matchTemplate(patch, t, cv2.TM_CCOEFF_NORMED)[0, 0])
                     for t in templates), 4)


def compare(profile, paths):
    cfg = settings(profile)
    det = profile["vision"]["detection"]
    support = Support(det["motion"]["support"], det["sample_studio"]["ignore_rects"])
    original, current = RopeVision(cfg), V10RopeVision(cfg)
    c = cfg["rope"]
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        normal = original.find(image, support)
        added = []
        for rope in current.find(image, support):
            if rope in normal:
                continue
            added.append(dict(**asdict(rope),
                              tail_score=score(gray, rope.x-c["tail_axis"], rope.end-c["tail_end"], current.tails),
                              knot_at_inferred_top=score(gray, rope.x-c["knot_axis"], rope.top-c["knot_floor"],
                                                         current.knots)))
        yield dict(source=str(path), normal=[asdict(r) for r in normal], fallback=added)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("frames", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(list(compare(yaml.safe_load(args.profile.read_text()), args.frames)), indent=2))
