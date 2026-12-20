"""Paced replay with real pulse timing and a no-op keyboard. No OS input."""
import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path
from time import monotonic
from unittest.mock import Mock

import yaml

from src.core.config import config
from src.decision.realtime import Realtime
from src.decision.scene_execution import SceneExecution
from src.decision.scene_loop import SceneLoop
from src.capture.scene_sequence import Sequence
from src.safety.lie_detector import ProfileWarningStrategy
from tools.realtime_scene import paced, summary


def bench(directory, serial):
    control = json.loads((directory/"scene-v06.json").read_text())
    assert config.switch_profile(control["profile"], persist=False)
    profile = yaml.safe_load(Path(config._find_profile_path(control["profile"])).read_text())
    rt = Realtime(profile, tuple(control["seed"]["plate"]), ProfileWarningStrategy(profile["safety"]["lie_detector"]))
    seq = Sequence(directory, control["profile"], rt.size)
    assert seq.digest == control["sequence_sha256"]
    keys = Mock()
    e = SceneExecution(keys, profile["keybindings"], config.get("input.humanizer"), rt.policy.cfg,
                       lambda: None, float("inf"), config.get("safety.health_monitor.hp_threshold"))
    if serial:
        rows = []
        for i, at, image in paced(seq):
            choice = rt.step(image, at)
            if rt.stop_reason:
                e.halt(rt.stop_reason)
                break
            rows.append(dict(choice, frame=i, time=at, sent=e.apply(choice, at, 100)))
    else:
        loop = SceneLoop(e, rt, lambda image: 100, lambda index, image: None)
        rows = loop.run(paced(seq))
    stats = summary(rows)
    stats.update(total=len(seq.frames), stop=e.reason, sent=dict(Counter(r["sent"] for r in rows)))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--serial", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        config.user_path = str(Path(tmp)/"unused.yaml")
        print(json.dumps(bench(args.directory, args.serial)))
