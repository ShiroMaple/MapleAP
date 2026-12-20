"""Prepare a local, single-class detector dataset. Training requires explicit --train."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

import cv2
import yaml

from src.core.config import config
from tools.mob_dataset import load_frames


def prepare(frames, out):
    # Include evaluation entries in the leakage check at load time, never in the training folders.
    selected = [f for f in frames if f.split in {"train", "val"}]
    for split in ("train", "val"):
        if not any(f.objects and f.split == split for f in selected):
            raise ValueError(f"Need native annotated positives for {split}, from separate sessions")
    out.mkdir(parents=True, exist_ok=False)
    index = []
    for frame in selected:
        for sub in ("images", "labels"):
            (out / sub / frame.split).mkdir(exist_ok=True, parents=True)
        name = frame.digest
        w, h = frame.size
        lines = []
        for obj in frame.objects:
            x1, y1, x2, y2 = obj["box"]
            xywh = ((x1 + x2) / (2 * w), (y1 + y2) / (2 * h), (x2 - x1) / w, (y2 - y1) / h)
            lines.append("0 " + " ".join(f"{v:.9f}" for v in xywh) + "\n")
        if not cv2.imwrite(str(out / "images" / frame.split / f"{name}.png"), frame.read()):
            raise OSError(f"Failed to save {frame.path}")
        (out / "labels" / frame.split / f"{name}.txt").write_text("".join(lines), encoding="utf8")
        index.append(dict(sha256=name, session=frame.session, split=frame.split, objects=frame.objects))
    (out / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf8")
    data = out / "data.yaml"
    data.write_text(yaml.safe_dump(dict(path=str(out.resolve()), train="images/train",
                                        val="images/val", names={0: "mob"})), encoding="utf8")
    return data


def train(data, args):
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(args.out / "settings"),
                      MPLCONFIGDIR=str(args.out / "matplotlib"))
    from ultralytics import YOLO, settings

    settings.update({"sync": False, "wandb": False, "comet": False, "mlflow": False, "clearml": False})
    # Use a bundled architecture from scratch, or an explicit local detection checkpoint.
    model = YOLO(str(args.weights.resolve()) if args.weights else "yolov8n.yaml")
    if model.task != "detect":
        raise ValueError("Expected detector weights")
    model.train(data=str(data), project=str(args.out), name="run", epochs=args.epochs, batch=args.batch,
                imgsz=args.imgsz, device=args.device, workers=0, plots=False, amp=False, seed=args.seed,
                pretrained=bool(args.weights), translate=0.0, mosaic=0.0, scale=0.0, hsv_h=0, hsv_s=0, hsv_v=0)
    best = model.trainer.best
    exported = YOLO(str(best)).export(format="onnx", imgsz=args.imgsz, batch=1, device="cpu", dynamic=False,
                                      simplify=False, nms=False, opset=17)
    print(f"Candidate ONNX: {exported}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True, help="New directory only")
    parser.add_argument("--train", action="store_true", help="Also train, validate and export a candidate")
    parser.add_argument("--weights", type=Path, help="Optional trusted local YOLOv8 detection .pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.weights and (not args.weights.is_file() or args.weights.suffix != ".pt"):
        parser.error("Supply a local training checkpoint (.pt), not an exported ONNX file")
    if min(args.epochs, args.batch, args.imgsz) <= 0 or args.imgsz % 32:
        parser.error("Expected positive counts and an image size divisible by 32")
    with tempfile.TemporaryDirectory() as tmp:
        config.user_path = str(Path(tmp) / "unused.yaml")
        profile, frames = load_frames(args.manifests)
    data = prepare(frames, args.out)
    print(f"{profile}: {data}", flush=True)
    if args.train:
        train(data, args)


if __name__ == "__main__":
    main()
