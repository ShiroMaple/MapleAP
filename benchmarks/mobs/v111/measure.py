"""Same-platform coverage and target reacquisition. No EXP or input-count proxies."""
import argparse
import json
from pathlib import Path

import yaml

from src.decision.v09 import ROOT, settings


def measure(data, delay):
    rows = data["rows"]
    xs, camera, scans, events = [], [], [], []
    candidate = active = last = observed = None
    start_index = 0
    turns = []
    pending = None
    gap = data["gap_sec"]

    def close(at, why):
        if active is not None:
            events.append(dict(world_span_px=max(xs[start_index:])-min(xs[start_index:]),
                               camera_span_px=max(camera[start_index:])-min(camera[start_index:]),
                               start=round(active-data["start"], 3), observed_sec=round(at-active, 3),
                               found_sec=round(at-active, 3) if why == "target" else None, end=why))

    for r in rows:
        t = r["time"]
        if last is not None and t <= last:
            raise ValueError("Unordered frames")
        if last is not None and t-last > gap:
            close(observed, "gap")
            candidate = active = pending = None
        last = t
        ref = r.get("platform")
        if not ref or r.get("world_x") is None or r["reason"] in ("unavailable", "late_scan", "gap"):
            continue
        if observed is not None and t-observed > gap:
            close(observed, "lost_platform")
            candidate = active = pending = None
        observed = t
        x = r["world_x"]
        offset = x-ref["x"]
        xs.append(x)
        camera.append(offset)
        if r.get("scan_x") is not None:
            scans.append((ref["left"]+offset, ref["right"]+offset))
        if r.get("edge_reached"):
            pending = dict(side=r["edge_reached"], x=x, frame=r["frame"], reverse_px=0)
            turns.append(pending)
        elif pending:
            sign = 1 if pending["side"] == "left" else -1
            pending["reverse_px"] = max(pending["reverse_px"], sign*(x-pending["x"]))
        if r.get("eligible") or r["reason"] in ("approach", "direct", "distant", "confirm_direction"):
            close(t, "target")
            active = candidate = None
        elif r["reason"] in ("empty", "sweep", "explore", "covered", "edge_guard") and not r.get("scan_x"):
            if candidate is None:
                candidate = t
                start_index = len(xs)-1
            if active is None and t-candidate >= delay:
                active = candidate
        elif active is None:
            candidate = None
    tail_loss = observed is not None and last-observed > gap
    close(observed, "lost_platform" if tail_loss else data["stats"]["stop"])
    total = 0
    end = float("-inf")
    for left, right in sorted(scans):
        total += max(0, right-max(left, end))
        end = max(end, right)
    return dict(duration_sec=round(last-data["start"], 3) if last is not None else 0,
                terminal_loss_sec=round(last-observed, 3) if tail_loss else 0,
                scene=data["scene"], version=data["version"], mode=data["stats"]["mode"],
                stop=data["stats"]["stop"], base=data.get("base_sha256", data["settings_sha256"]),
                world_span_px=max(xs)-min(xs) if xs else None,
                camera_span_px=max(camera)-min(camera) if camera else None,
                scan_union_px=total, turns=turns, searches=events)


def report(path):
    data = json.loads((path/"trial.json").read_text())
    profile = yaml.safe_load((ROOT/"config/profiles"/(data["profile"]+".yaml")).read_text())
    return measure(data, settings(profile)["search"]["patrol_delay"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    print(json.dumps([report(p) for p in parser.parse_args().directories], indent=2))
