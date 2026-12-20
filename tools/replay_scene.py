"""Recompute a read-only scene trace without a game process."""
import argparse
import json
from pathlib import Path
import tempfile

from src.capture.scene_sequence import Sequence
from src.core.config import config
from src.scene.replay import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--templates", type=Path, help="Add a separate external-template control")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        config.user_path = str(Path(tmp)/"unused.yaml")
        profile = json.loads((args.directory/"sequence.json").read_text())["profile"]
        if profile not in config.list_profiles() or not config.switch_profile(profile, persist=False):
            parser.error("Unknown profile")
        source = Sequence(args.directory, profile, config.get("vision.detection.mob_appearance.frame_size"))
        result = analyze(source, args.templates)
        print(json.dumps(dict(frames=len(source.frames), stop=source.meta["stop"],
                              warnings=result["warnings"], stats=result["stats"]), indent=2))


if __name__ == "__main__":
    main()
