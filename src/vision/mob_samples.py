"""Local, profile-scoped review sessions. No capture or input dependencies."""
from __future__ import annotations

import json
from datetime import datetime
from hashlib import sha256
from uuid import uuid4

import cv2
import yaml


SPLITS = ("train", "val", "test", "replay")


def write_atomic(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def validate_objects(objects, size):
    width, height = size
    for obj in objects:
        left, top, right, bottom = obj["box"]
        if (not all(type(x) is int for x in obj["box"])
                or not 0 <= left < right <= width or not 0 <= top < bottom <= height
                or not isinstance(obj["species"], str) or not obj["species"].strip()
                or type(obj["occluded"]) is not bool):
            raise ValueError(f"Invalid annotation: {obj}")


class ReviewSession:
    """One collection, one split. Only explicit approvals enter reviewed.yaml."""

    def __init__(self, directory, profile, size, split):
        if split not in SPLITS:
            raise ValueError(split)
        self.path = directory
        self.profile, self.size, self.split = profile, tuple(size), split
        self.frames = []
        self.digests = set()

    @classmethod
    def create(cls, root, profile, size, split):
        name = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
        session = cls(root / name, profile, size, split)
        (session.path / "frames").mkdir(parents=True)
        session.save()
        return session

    @classmethod
    def open(cls, directory, profile, size):
        data = json.loads((directory / "draft.json").read_text(encoding="utf-8"))
        if (data["profile"] != profile or tuple(data["size"]) != tuple(size)
                or data["session"] != directory.name):
            raise ValueError("Session name, profile or frame size mismatch")
        session = cls(directory, profile, size, data["split"])
        for i, record in enumerate(data["frames"]):
            if (record["file"] != f"frames/{i:05d}.png" or type(record["approved"]) is not bool
                    or record["digest"] in session.digests):
                raise ValueError("Invalid sample record")
            validate_objects(record["objects"], size)
            session.frames.append(record)
            session.digests.add(record["digest"])
        return session

    def read(self, index):
        record = self.frames[index]
        image = cv2.imread(str(self.path / record["file"]))
        if (image is None or image.shape[1::-1] != self.size
                or sha256(image.tobytes()).hexdigest() != record["digest"]):
            raise ValueError(f"Missing or changed image: {record['file']}")
        return image

    def append(self, sample):
        digest, png, objects = sample
        if digest in self.digests:
            return False
        validate_objects(objects, self.size)
        filename = f"frames/{len(self.frames):05d}.png"
        write_atomic(self.path / filename, png)
        self.frames.append(dict(file=filename, digest=digest, objects=objects, approved=False))
        self.digests.add(digest)
        self.save()
        return True

    def update(self, index, objects, *, approve=False, empty=False):
        validate_objects(objects, self.size)
        if approve and bool(objects) == empty:
            raise ValueError("Confirm empty frames separately")
        if approve:
            self.read(index)
        self.frames[index].update(objects=objects, approved=approve)
        self.save()

    def save(self):
        draft = dict(profile=self.profile, size=self.size, split=self.split,
                     session=self.path.name, frames=self.frames)
        export = self.path / "reviewed.yaml"
        reviewed = [dict(file=f["file"], objects=f["objects"], split=self.split,
                         session=self.path.name) for f in self.frames if f["approved"]]
        # Fail closed on an interrupted edit. A stale approval must not survive.
        export.unlink(missing_ok=True)
        write_atomic(self.path / "draft.json", json.dumps(draft, ensure_ascii=False).encode())
        if reviewed:
            data = yaml.safe_dump(dict(profile=self.profile, frames=reviewed),
                                  allow_unicode=True, sort_keys=False)
            write_atomic(export, data.encode())


class Sampler:
    """Run serially on a worker. Discard similar live frames before proposing boxes."""

    def __init__(self, size, settings, probe=None):
        self.size, self.settings, self.probe = tuple(size), settings, probe
        self.thumbnails = []
        self.seen = set()

    def prepare(self, source, live=True):
        image = source if live else cv2.imread(str(source))
        if image is None or image.shape[1::-1] != self.size or image.shape[2:] != (3,):
            actual = None if image is None else image.shape[1::-1]
            raise ValueError(f"Expected BGR {self.size}, got {actual}")
        digest = sha256(image.tobytes()).hexdigest()
        if digest in self.seen:
            return None
        if live:
            l, t, r, b = self.settings["area"]
            gray = cv2.cvtColor(image[t:b, l:r], cv2.COLOR_BGR2GRAY)
            # The HUD only covers part of the lower play area. Mask the comparison
            # image, keeping native pixels intact for annotation and inference.
            for x1, y1, x2, y2 in self.settings.get("ignore_rects", []):
                gray[max(0, y1-t):max(0, y2-t), max(0, x1-l):max(0, x2-l)] = 0
            thumb = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            # A small monster can move an entire body length while the full-frame
            # mean barely changes. Require similarity in all four quadrants.
            if any(cv2.resize(cv2.absdiff(thumb, old).astype("float32"), (2, 2),
                              interpolation=cv2.INTER_AREA).max() < self.settings["min_change"] * 255
                   for old in self.thumbnails):
                return None
            self.thumbnails.append(thumb)
        self.seen.add(digest)
        predictions = self.probe.detect(image) if self.probe else []
        objects = []
        # Exclude the native title bar from proposed visible boxes.
        top = self.settings["area"][1]
        for candidate in predictions:
            l, t, r, b = candidate["box"]
            if b > top:
                objects.append(dict(box=[l, max(t, top), r, b], species=candidate["species"],
                                    occluded=t < top))
        ok, buffer = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        if not ok:
            raise OSError("PNG encoding failed")
        return digest, buffer.tobytes(), objects


def reuse_boxes(previous, image, approved, existing, threshold):
    """Find matching poses for each clear reference crop. Never copy coordinates blindly."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    source = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    additions = []
    for obj in approved:
        if obj["occluded"]:
            continue
        l, t, r, b = obj["box"]
        crop = source[t:b, l:r]
        if crop.min() == crop.max():
            continue
        scores = cv2.matchTemplate(gray, crop, cv2.TM_CCOEFF_NORMED)
        # Support repeated instances of the same pose without stacking duplicate boxes.
        for _ in range(12):
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score < threshold:
                break
            w, h = r - l, b - t
            scores[max(0, y-h//2):y+h//2+1, max(0, x-w//2):x+w//2+1] = -1
            if any(a <= x+w/2 < c and d <= y+h/2 < e
                   for a, d, c, e in (o["box"] for o in existing + additions)):
                continue
            additions.append(dict(species=obj["species"], box=[x, y, x+w, y+h], occluded=False))
    return additions
