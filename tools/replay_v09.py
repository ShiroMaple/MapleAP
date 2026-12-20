"""Causal recheck of V0.8 trial rows and selected image windows. No input backend."""
import argparse
import json
from pathlib import Path
import tempfile
from unittest.mock import Mock

import cv2
import yaml

from src.core.config import config
from src.decision.v09 import Pipeline, Executor, Search, locate
from src.decision.rope_trip import RopeVision


def replay(root, profile):
    def read(path):
        image = cv2.imread(str(root/path))
        if image is None:
            raise ValueError(f"Missing capture {path}")
        return image

    def rows(run):
        return json.loads((root/run/"trial.json").read_text())["rows"]

    anchor = read("wait3.png")
    seed = locate(anchor, profile)
    pipe = Pipeline(profile, seed, Mock(waiting=False))
    cfg, policy = pipe.cfg, pipe.policy.cfg
    vision = RopeVision(cfg)
    ropes = vision.find(anchor, pipe.scene.support)
    rope = min(ropes, key=lambda r: abs(r.x-seed[0]))
    feet = seed[1]-pipe.scene.support.cfg.plate_offset
    data = dict(hanging=dict(pose=pipe.pose.read(anchor, seed), plate=seed, knot=rope.x,
                             destination=vision.destination(pipe, anchor, rope, feet)),
                expiry=[], strikes=[], scans=[])

    def executor(now):
        return Executor(Mock(), profile["keybindings"], config.get("input.humanizer"), policy,
                        lambda: None, now+policy.gap, config.get("safety.health_monitor.hp_threshold"),
                        clock=lambda: now, cfg=cfg)

    for name in ("one", "oneb"):
        row = next(r for r in rows(name) if r["sent"] == "expired")
        # The V0.8 trace does not contain the rejected key's timestamp.
        e = executor(row["time"]+policy.grace+1e-6)
        result = e.apply(row, row["time"], row["hp"])
        e.keys.key_down.assert_not_called()
        data["expiry"].append(dict(run=name, frame=row["frame"], result=result, stopped=e.stopped.is_set()))

    for name in ("onec", "twoc", "three"):
        trace = rows(name)
        for row in trace:
            if row["sent"] != "attack":
                continue
            image = read(f"{name}/{row['frame']}.jpg")
            face = pipe.pose.read(image, row["position"])
            turn = next(r for r in reversed(trace[:trace.index(row)]) if r["sent"] == row["side"])
            e = executor(row["press_time"])
            e.pending = (turn["side"], turn["time"])
            result = e.apply(dict(row, facing=face), row["time"], row["hp"])
            data["strikes"].append(dict(run=name, frame=row["frame"], requested=row["side"],
                                        observed=face, result=result))
        last = trace[-1]
        image = read(f"{name}/{last['frame']}.jpg")
        found = vision.find(image, pipe.scene.support)
        nearest = vision.nearest(found, last["platform"], policy.margin)
        search = Search(cfg, profile, policy)
        # Replay only the stationary closing window. Its camera offset is constant.
        pipe.probe.settings.update(cfg["jpeg"])
        scans = []
        for r in trace:
            if r["time"] < last["time"]-cfg["search"]["patrol_delay"]:
                continue
            def scan(ref):
                points = pipe.targets(read(f"{name}/{r['frame']}.jpg"), ref)
                scans.append([r["frame"], points])
                return points
            trial = dict(r)
            search.step(trial, r["time"], (0, 0), scan)
            if trial["action"] != "wait":
                break
        data["scans"].append(dict(run=name, windows=scans, reason=trial["reason"],
                                  action=trial["action"], eligible=trial["eligible"],
                                  return_x=nearest.x if nearest else None))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--profile", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        config.user_path = str(Path(tmp)/"unused.yaml")
        if not config.switch_profile(args.profile, persist=False):
            parser.error("Unknown profile")
        profile = yaml.safe_load(Path(config._find_profile_path(args.profile)).read_text())
        print(json.dumps(replay(args.directory, profile), indent=2))
