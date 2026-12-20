"""Profile-scoped sprite matching for live detection and offline review."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from src.core.paths import get_bundle_root


def pose_directory(directory):
    """Bind profile-relative assets to the project or bundle, independent of cwd."""
    if not directory:
        raise ValueError("No monster template directory configured")
    return Path(get_bundle_root()) / Path(directory).expanduser()


class TemplateProbe:
    @classmethod
    def for_live(cls, detection):
        root = pose_directory(detection["sample_studio"]["directory"])
        settings = detection["template_benchmark"]
        missing = [folder for folder in settings["folders"].values()
                   if not any((root / folder).glob("*.png"))]
        if missing:
            raise ValueError(f"Missing monster templates under {root}: {', '.join(missing)}")
        return cls(root, settings, detection["iou_threshold"])

    def __init__(self, root, settings, iou):
        self.settings, self.iou = settings, iou
        if not settings:
            raise ValueError("No template benchmark settings for this profile")
        files = sorted(root.glob("*/*.png"))
        if not files:
            raise ValueError(f"No candidate PNGs under {root}")
        self.poses = []
        folders = {v: k for k, v in settings["folders"].items()}
        inventory = Counter()
        unique, tested, catalog = set(), set(), sha256()
        # Folder renames must not change which equal-score box survives NMS.
        priority = {folder: i for i, folder in enumerate(folders)}
        files.sort(key=lambda path: priority.get(path.parent.name, len(priority)))
        for path in files:
            digest = sha256(path.read_bytes()).hexdigest()
            catalog.update(f"{path.parent.name}/{path.name}:{digest}\n".encode())
            unique.add(digest)
            inventory[path.parent.name] += 1
            species = folders.get(path.parent.name)
            if not species or (species, digest) in tested:
                continue
            tested.add((species, digest))
            sprite = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if sprite is None or sprite.ndim != 3 or sprite.shape[2] != 4 or not sprite.dtype == np.uint8:
                raise ValueError(f"Expected RGBA template: {path}")
            self._add(sprite, species, path.name)
        if not self.poses:
            raise ValueError("No compatible candidate folders")
        self.identity = dict(inventory=dict(inventory), files=len(files), unique_files=len(unique),
                             tested_unique=len(tested), catalog_sha256=catalog.hexdigest(), settings=settings)

    def _add(self, sprite, species, filename):
        bgr = sprite[:, :, :3]
        key = self.settings["background_bgr"]
        if not np.array_equal(bgr[0, 0], key):
            raise ValueError(f"Unexpected background in {filename}")
        y, x = np.nonzero((sprite[:, :, 3] > 0) & np.any(bgr != key, axis=2))
        if not len(x):
            raise ValueError(f"Empty foreground in {filename}")
        pixels = bgr[y, x]
        # Use colored landmarks for proposals, then verify independent foreground samples.
        palette = Counter(map(tuple, pixels.tolist())).most_common(12)
        colors = sorted((color for color, _ in palette), key=lambda c: max(c) - min(c), reverse=True)
        seeds = []
        for color in colors[:3]:
            indices = np.flatnonzero(np.all(pixels == color, axis=1))
            seeds.extend((color, x[i], y[i]) for i in {indices[0], indices[-1]})
        idx = np.linspace(0, len(x) - 1, min(192, len(x)), dtype=int)
        h, w = bgr.shape[:2]
        for flip in (False, True):
            anchors = [(c, w - 1 - sx if flip else sx, sy) for c, sx, sy in seeds]
            offsets = w - 1 - x[idx] if flip else x[idx]
            self.poses.append((species, filename, flip, w, h, anchors, offsets, y[idx], pixels[idx].astype(np.int16)))

    def detect(self, image):
        return self.detect_with_support(image, self.settings["min_fraction"])[0]

    def detect_with_support(self, image, minimum):
        """Lower-scoring hypotheses are returned separately, never as detections."""
        if not 0 < minimum <= self.settings["min_fraction"]:
            raise ValueError("Invalid partial template threshold")
        h, w = image.shape[:2]
        cache, predictions, boxes, scores = {}, [], [], []
        tol = self.settings["anchor_tolerance"]
        pixel_tol = self.settings["pixel_tolerance"]
        threshold = self.settings["min_fraction"]
        for species, name, flip, tw, th, anchors, dx, dy, colors in self.poses:
            proposals = []
            for color, ax, ay in anchors:
                if color not in cache:
                    low = tuple(max(0, v - tol) for v in color)
                    high = tuple(min(255, v + tol) for v in color)
                    cache[color] = np.nonzero(cv2.inRange(image, low, high))
                ys, xs = cache[color]
                x, y = xs - ax, ys - ay
                valid = (x >= 0) & (y >= 0) & (x + tw <= w) & (y + th <= h)
                proposals.append(y[valid] * w + x[valid])
            ids, counts = np.unique(np.concatenate(proposals), return_counts=True)
            positions = ids[counts >= 2]
            for start in range(0, len(positions), 512):
                yy, xx = np.divmod(positions[start:start + 512], w)
                sampled = image[yy[:, None] + dy, xx[:, None] + dx]
                ratio = (np.abs(sampled - colors).max(axis=2) <= pixel_tol).mean(axis=1)
                for i in np.flatnonzero(ratio >= minimum):
                    l, t, score = int(xx[i]), int(yy[i]), float(ratio[i])
                    boxes.append([l, t, tw, th])
                    scores.append(score)
                    predictions.append(dict(box=[l, t, l + tw, t + th], score=score, source="external",
                                            species=species, pose=name, mirrored=flip))
        keep = cv2.dnn.NMSBoxes(boxes, scores, 0.0, self.iou) if boxes else []
        strong, weak = [], []
        # NMS processes higher scores first, so weak proposals cannot suppress a strong one.
        for i in np.asarray(keep).reshape(-1):
            (strong if scores[i] >= threshold else weak).append(predictions[i])
        return strong, weak
