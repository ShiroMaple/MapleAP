"""Optional recorded-decision checks. These replay geometry, never keyboard input or hits."""
from collections import Counter
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from src.decision.loadout import resolve
from src.decision.patrol_options import configure_run
from src.decision.v09 import ROOT
from tools.trial_v15 import variant


def recording(path):
    # Recordings are private ignored inputs. A source-only checkout still runs test_v15.py.
    folder = "recordings_assassin" if path.parent.name == "assassin" else "recordings"
    for base in (ROOT / "tests/fixtures" / folder / path.name, ROOT / "build" / path):
        log = base / "trial.json"
        if log.is_file():
            return json.loads(log.read_text())
    pytest.skip(f"Local recording absent: {path.name}")


@pytest.mark.parametrize("path,expected,expected_modes", [
    ("v14/manual_20261221_193535", 119, {}),
    ("assassin/norecord_20261225_163051", 341, {"normal": 76}),
    ("assassin/norecord_20261225_164731", 491, {"normal": 145, "high": 7}),
])
def test_recorded_aim_geometry(path, expected, expected_modes):
    log = recording(Path(path))
    raw = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    assert log["profile"] == raw["profile_name"]
    job = log.get("job", "magician")
    profile = resolve(raw, job, attack_key="jump+a" if job == "assassin" else None)
    init, _, _ = variant()
    opts = configure_run(profile, predict_attacks=job == "assassin", one_shot=log.get("one_shot", False))
    shots = [r for r in log["rows"] if r["action"] == "attack"]
    assert len(shots) == expected
    pipe = init(opts, tuple(shots[0]["position"]), Mock(waiting=False), executing=False,
                floor_strategy=log["floor_strategy"])
    policy = pipe.policy
    area = policy.attack_range
    assert area.reach == log["attack_reach_px"]
    modes = Counter()
    for r in shots:
        dx, dy = r["target_dx"], r.get("target_dy")
        assert area.in_horizontal(dx), r["frame"]
        # The historic Mage log has horizontal distance only. Never invent target heights.
        if job == "magician":
            continue
        assert dy is not None
        if r.get("throw_mode") == "high":
            assert area.contains_apex(dx, dy), r["frame"]
        else:
            assert area.contains(dx, dy, bool(r.get("platform"))), r["frame"]
        if r["reason"] != "direct" or not r.get("aim") or not r.get("platform"):
            continue
        ref = r["platform"]
        offset = (ref["x"] - r["world_x"], ref["feet"] - r["world_feet"])
        species, world_x, world_feet = r["aim"]
        player_x, plate_y = r["position"]
        origin = plate_y - area.origin_offset
        feet = plate_y - area.plate_offset
        target = dict(x=world_x + offset[0], feet=world_feet + offset[1], center_y=origin + dy)
        assert target["x"] - player_x == pytest.approx(dx)
        assert area.allows_floor(feet, target["feet"])
        upper = policy.upper_step(target, origin, feet)
        assert policy.terrain_mode(target, species, dx, dy, offset, True, upper=upper)
        chosen = policy.modes[dx, dy][0]
        assert chosen == r["throw_mode"], r["frame"]
        modes[chosen] += 1
    assert modes == expected_modes
