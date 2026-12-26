"""Run V0.6 from a local sequence and a manually verified first-frame nameplate center."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

from src.capture.scene_sequence import Sequence
from src.core.config import config
from src.scene.dynamic import Seed, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--templates", type=Path)
    parser.add_argument("--plate", type=int, nargs=2, required=True, metavar=("X", "Y"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--auto-floor", action="store_true")
    mode.add_argument("--floor", type=int, nargs=3, metavar=("LEFT", "RIGHT", "FEET"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        config.user_path = str(Path(tmp)/"unused.yaml")
        profile = json.loads((args.directory/"sequence.json").read_text())["profile"]
        if profile not in config.list_profiles() or not config.switch_profile(profile, persist=False):
            parser.error("Unknown profile")
        seq = Sequence(args.directory, profile, config.get("vision.detection.mob_appearance.frame_size"))
        result = replay(seq, Seed(tuple(args.plate), tuple(args.floor) if args.floor else None, args.auto_floor), args.templates)
        print(json.dumps(dict(camera=Counter(f["view"] for f in result["frames"]),
                              player=Counter(f["player"]["state"] for f in result["frames"]),
                              warnings=result["warnings"], stats=result["stats"]), indent=2))


if __name__ == "__main__":
    main()
