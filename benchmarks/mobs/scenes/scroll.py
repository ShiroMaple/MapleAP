"""Inject known integer pans into stationary recordings without altering either replay."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from src.capture.scene_sequence import Sequence
from src.core.config import config
from src.scene.motion import Camera, MotionSettings
from src.scene.replay import FixedView


def measure(path, limit):
    report = json.loads((path / "scene.json").read_text())
    profile = report["profile"]
    if profile not in config.list_profiles() or not config.switch_profile(profile, persist=False):
        raise ValueError("Unknown profile")
    seq = Sequence(path, profile, config.get("vision.detection.mob_appearance.frame_size"))
    if (report["version"] != "0.5" or report["sequence_sha256"] != seq.digest
            or len(seq.frames) != len(report["frames"]) or not 1 <= limit <= len(seq.frames)):
        raise ValueError("Expected a matching V0.5 replay with enough frames")
    cfg = MotionSettings(**config.get("vision.detection.motion"))
    studio = config.get("vision.detection.sample_studio")
    camera = Camera(cfg, studio)
    control = FixedView(studio, report["settings"]["camera_shift_px"])
    offset = np.zeros(2, dtype=int)
    states = Counter()
    breaks = 0
    peak = 0.0
    for i, row in enumerate(report["frames"][:limit]):
        image = seq.read(i)
        h, w = image.shape[:2]
        # Synthetic test signal, unrelated to client motion parameters.
        x = int(round(68 * np.sin(i / 11)))
        y = int(round(32 * (np.cos(i / 9) - 1)))
        shifted = cv2.warpAffine(image, np.float32([[1, 0, x], [0, 1, y]]),
                                 (w, h), borderMode=cv2.BORDER_REFLECT)
        for left, top, right, bottom in cfg.ignore_rects + studio["ignore_rects"]:
            shifted[top:bottom, left:right] = image[top:bottom, left:right]
        shifted[:studio["area"][1]] = image[:studio["area"][1]]
        boxes = [(np.array(obj["box"]) + [x, y, x, y]).tolist()
                 for stream in row["streams"].values() for obj in stream["direct"]]
        view, delta, _ = camera.inspect(cv2.cvtColor(shifted, cv2.COLOR_BGR2GRAY), boxes)
        states[view] += 1
        offset += delta
        peak = max(peak, float(np.linalg.norm(offset - [x, y])))
        if control.inspect(shifted) != "stable" and i:
            breaks += 1
    return dict(sequence=path.name, frames=limit, max_error_px=peak, views=states,
                v05_unstable_frames=breaks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--frames", type=int, default=100)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        config.user_path = str(Path(tmp) / "unused.yaml")
        for directory in args.directories:
            print(json.dumps(measure(directory, args.frames)), flush=True)
