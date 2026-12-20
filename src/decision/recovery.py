"""Offline replay only. Start an independent camera segment after a capture gap."""
import cv2

from src.capture.scene_sequence import Sequence
from src.scene.aggregate import DensitySettings
from src.scene.dynamic import DynamicScene, Seed
from src.scene.motion import MotionSettings, Nameplate
from src.scene.tracker import Settings


def recover(directory, report, baseline, profile):
    if (baseline["version"] != "0.5" or report["version"] != "0.6"
            or not report["seed"]["auto_floor"] or report["seed"]["floor"]
            or baseline["profile"] != report["profile"] or profile["profile_name"] != report["profile"]
            or baseline["sequence_sha256"] != report["sequence_sha256"]
            or baseline["density_settings"] != report["density_settings"]):
        raise ValueError("Expected matching automatic scene reports")
    vision = profile["vision"]
    detection = vision["detection"]
    seq = Sequence(directory, report["profile"], detection["mob_appearance"]["frame_size"])
    if seq.digest != report["sequence_sha256"] or detection["motion"] != report["motion_settings"]:
        raise ValueError("Recording or motion settings changed")
    cfg = MotionSettings(**report["motion_settings"])
    tracker = Settings(**baseline["settings"])
    density = DensitySettings(**report["density_settings"])
    glyph = vision["player_tracker"]["glyph_min_gray"]
    anchor = Nameplate(cv2.cvtColor(seq.read(0), cv2.COLOR_BGR2GRAY),
                       report["seed"]["plate"], cfg, glyph)
    previous = None
    scene = None
    seeking = False
    starts, frames = [], []
    for i, (original, raw, frozen) in enumerate(zip(seq.frames, baseline["frames"], report["frames"], strict=True)):
        if any(original[k] != raw[k] or original[k] != frozen[k] for k in ("seq", "captured")):
            raise ValueError("Timeline mismatch")
        if previous is not None and original["captured"]-previous > tracker.max_gap_sec:
            scene = None
            seeking = True
            if frames[-1]["player"]["screen"]:
                anchor.center = tuple(frames[-1]["player"]["screen"])
        previous = original["captured"]
        if not seeking and scene is None:
            frames.append(frozen)
            continue
        image = seq.read(i)
        if seeking:
            center, _ = anchor.locate(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (0, 0))
            if not center:
                if frozen["registered"]:
                    raise ValueError("Unexpected active reference after gap")
                frames.append(frozen)
                continue
            scene = DynamicScene(cfg, tracker, density, detection["sample_studio"], glyph,
                                 Seed(center, auto_floor=True))
            starts.append(i+1)
            seeking = False
        row = scene.step(image, raw)
        # Never permanently learn a partly occluded glyph from a restart.
        scene.plate.template = anchor.template
        frames.append(row)
    return dict(report, frames=frames), starts
