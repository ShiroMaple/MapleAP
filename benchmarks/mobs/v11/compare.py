"""Aggregate independent trials without pooling unlike scenes or settings."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .protocol import SECONDS


def compare(reports):
    groups = defaultdict(list)
    seen = set()
    for report in reports:
        if report["trial"] in seen:
            raise ValueError("Repeated recording")
        seen.add(report["trial"])
        if report["mode"] == "execute":
            groups[report["settings"], report["scene"]].append(report)
    results = []
    for (settings, scene), runs in groups.items():
        clean = [r for r in runs if r["clean_round"]]
        exp = [r["exp_min"] for r in clean if r["exp_min"] is not None]
        attacks = sum(r["attacks"] for r in clean)
        unresolved = sum(r["unresolved"] for r in clean)
        def seconds(label):
            return round(sum(r["seconds"][label] for r in clean), 3)
        missed, effective = seconds("missed"), seconds("effective")
        results.append(dict(
            scene=scene, settings=settings, attempts=len(runs), clean=len(clean),
            excluded=[dict(trial=r["trial"], stop=r["stop"]) for r in runs if not r["clean_round"]],
            exp_min=round(mean(exp), 2) if exp and len(exp) == len(clean) else None,
            exp_samples=exp, attacks=attacks, unresolved=unresolved,
            air_pct=round(100*sum(r["air"] for r in clean)/attacks, 2) if attacks and not unresolved else None,
            reviewed_sec=round(len(clean)*SECONDS-seconds("unknown"), 3),
            unknown_sec=seconds("unknown"), empty_sec=seconds("empty"), missed_sec=missed,
            effective_sec=effective, blocked_sec=seconds("blocked"),
            missed_pct_of_reviewed_opportunities=round(100*missed/(missed+effective), 2)
            if missed+effective else None,
            potion_keys_min={k: round(mean(r["potion_keys_min"][k] for r in clean), 2)
                             for k in clean[0]["potion_keys_min"]} if clean else None))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(p.read_text()) for p in args.scores), indent=2, ensure_ascii=False))
