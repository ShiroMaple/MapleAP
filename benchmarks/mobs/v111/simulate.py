"""Deterministic synthetic scrolling fixture, independent of the live controller."""
import json
import sys

import yaml

from src.decision.v09 import ROOT, Search, command, settings
from src.decision.v111 import Explore, settings as options
from src.decision.scene_policy import Policy
from benchmarks.mobs.v111.measure import measure


def simulate(profile, version, target):
    cfg = settings(profile)
    local = profile["navigation"]["local_target"]
    combat = profile["combat"]
    policy = Policy.from_profile(profile, dict(version="0.6", profile=profile["profile_name"],
        density_settings=dict(reach=combat["attack_reach_x"], up=combat["attack_reach_up"],
                              down=combat["attack_reach_down"], feet_offset=local["feet_offset_px"],
                              floor_tolerance=local["floor_tolerance_px"])))
    if version == "0.11":
        search = Search(cfg, profile, policy)
    else:
        search = Explore(cfg, profile, policy, options(profile))
    width = profile["vision"]["detection"]["mob_appearance"]["frame_size"][0]
    length = 2*width
    world = length-2*policy.margin
    rows = []
    for i in range(1200):
        camera = max(0, min(world-width//2, length-width))
        ref = dict(x=world-camera, feet=0, left=0, right=width)
        row = dict(command("wait", "empty"), platform=ref, world_x=world, frame=i, time=i/10,
                   scan_x=None)

        def scan(_):
            points = [width//4-camera] if target and camera < width//4 else []
            row["scan_x"] = points
            return points

        search.step(row, i/10, (-camera, 0), scan)
        rows.append(row)
        if row["reason"] == "distant":
            break
        if row["action"] in ("left", "right"):
            world += (1 if row["action"] == "right" else -1) * int(policy.step_px/2)
            assert 0 < world < length
    data = dict(rows=rows, start=0, gap_sec=policy.gap, scene="hidden" if target else "empty",
                version=version, stats=dict(mode="simulation", stop="end"), settings_sha256=None)
    return measure(data, cfg["search"]["patrol_delay"])


if __name__ == "__main__":
    profile = yaml.safe_load((ROOT/"config/profiles"/(sys.argv[1]+".yaml")).read_text())
    print(json.dumps([simulate(profile, v, t) for t in (True, False)
                      for v in ("0.11", "0.11.1")], indent=2))
