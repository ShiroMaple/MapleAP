"""Versioned, local-only clip storage. The index is the only publication point."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re

from src.telemetry.schema import TOKENS, clean_row, code, number

SCHEMA = 1
MAX_CLIPS = 64
MAX_FRAMES = 256
MAX_TRIGGERS = 24
MAX_DIM = 16384
MAX_ID = 2**53 - 1
MAX_JPEG = 4 * 1024**2
MAX_INDEX = 256 * 1024
MAX_MANIFEST = 1024**2
KINDS = frozenset(("late_scan", "hp_rejected", "health_low", "health_unreadable",
                   "position_lost", "attack_idle", "floor_drop", "user_mark", "stop"))
FLOOR = frozenset(("bounds_off_layer", "patrol_bounds_off_layer", "off_layer", "platform_changed",
                   "unexpected_landing", "drop_unexpected_landing", "ledge_unexpected_landing",
                   "home_return_unexpected_landing", "floor_drop"))
REASONS = TOKENS | FLOOR
_MISSING = frozenset(("capture", "decision", "execution", "image", "time"))
_IMAGE_FLAGS = frozenset(("disabled", "budget", "missing", "encode_error", "memory", "invalid"))
_IMAGE_NAME = re.compile(r"[0-9]{6}_[1-9][0-9]{0,15}\.jpg")


def valid_id(value):
    return type(value) is int and 0 < value <= MAX_ID


def _vector(value, limits, *, strict=False):
    if not isinstance(value, (list, tuple)) or len(value) != len(limits):
        return False
    return all(number(x, high=limit) is not None and (not strict or x < limit)
               for x, limit in zip(value, limits))


def overlay(value, size):
    """Use only landmarks provided by the caller, never estimate or fill a box."""
    result = {}
    if not isinstance(value, dict):
        return result
    for key, allowed in (("facing", ("left", "right", "back", "unknown")),
                         ("planned_side", ("left", "right", "unknown"))):
        side = value.get(key)
        if type(side) is str and side in allowed:
            result[key] = side
    if not size:
        return result
    w, h = size
    for key in ("position", "target", "origin"):
        if _vector(value.get(key), (w, h), strict=True):
            result[key] = list(value[key])
    if _vector(value.get("reach"), (w, h, h)):
        result["reach"] = list(value["reach"])
    floor = value.get("floor")
    if (_vector(floor, (w, w, w, h)) and floor[0] < floor[1]
            and floor[2] < w and floor[3] < h):
        result["floor"] = list(floor)
    boxes = value.get("targets")
    if isinstance(boxes, (tuple, list)):
        result["targets"] = [list(box) for box in boxes[:24]
                             if _vector(box, (w, h, w, h)) and box[0] < box[2] and box[1] < box[3]]
    return result


def project(row, *, decision=False, landmarks=None, size=(MAX_DIM, MAX_DIM)):
    """Detach mutable values before returning control to the planner or executor."""
    if not isinstance(row, dict):
        return {}
    data = clean_row(row, internal=True)
    if "reason" in row:
        data["reason"] = code(row["reason"], REASONS)
    if decision:
        # SceneLoop initializes sent with a placeholder before dispatch.
        for key in ("sent", "press_time", "attack_press_time", "jump_press_time", "attack_pressed",
                    "jump_pressed", "execute_at", "execute_done", "queue_ms"):
            data.pop(key, None)
        if "localization" not in data and "position" in row:
            data["has_position"] = "position" in data
        marks = overlay(row.get("overlay") if landmarks is None else landmarks, size)
        if marks:
            data["overlay"] = marks
    return data


def _plain(path):
    # Junctions, like symlinks, can redirect reads or writes on Windows.
    return not path.is_symlink() and not getattr(os.path, "isjunction", lambda _: False)(path)


def _directory(output):
    root = Path(output)
    folder = root / "incidents"
    if not root.is_dir() or not _plain(root) or not _plain(folder):
        raise ValueError("Unavailable incident directory")
    return folder


def _read(output, name, limit):
    try:
        path = _directory(output) / name
        if not _plain(path) or not path.is_file() or path.stat().st_size > limit:
            return None
        with path.open("rb") as stream:
            value = stream.read(limit + 1)
        return value if len(value) <= limit else None
    except (OSError, TypeError, ValueError):
        return None


def read_image_bytes(output, name):
    """Only allow an incident JPEG basename. No paths, remote URLs or symlinks."""
    if type(name) is not str or not _IMAGE_NAME.fullmatch(name):
        return None
    raw = _read(output, name, MAX_JPEG)
    return raw if raw and raw.startswith(b"\xff\xd8") and raw.endswith(b"\xff\xd9") else None


def _load(output, name, limit):
    raw = _read(output, name, limit)
    try:
        data = json.loads(raw) if raw else None
    except (ValueError, RecursionError):
        return {}
    if isinstance(data, dict) and type(data.get("schema")) is int and data["schema"] == SCHEMA:
        return data
    return {}


def _triggers(values, first, last):
    if not isinstance(values, list):
        return []
    return [dict(frame=t["frame"], time=number(t.get("time")), kind=t["kind"])
            for t in values[:MAX_TRIGGERS] if isinstance(t, dict) and valid_id(t.get("frame"))
            and first <= t["frame"] <= last and type(t.get("kind")) is str and t["kind"] in KINDS]


def read_index(output):
    """Return a projected list even when a run ended before its first clip."""
    clips = []
    data = _load(output, "index.json", MAX_INDEX).get("clips")
    if isinstance(data, list):
        for raw in data[:MAX_CLIPS]:
            if not isinstance(raw, dict):
                continue
            uid, count = raw.get("id"), raw.get("count")
            first, last = raw.get("start_frame"), raw.get("end_frame")
            if (not all(valid_id(i) for i in (uid, count, first, last)) or uid > MAX_CLIPS
                    or count > MAX_FRAMES or last < first or raw.get("file") != f"{uid:06}.json"):
                continue
            clips.append(dict(id=uid, count=count, file=raw["file"], start_frame=first, end_frame=last,
                              start_time=number(raw.get("start_time")), end_time=number(raw.get("end_time")),
                              triggers=_triggers(raw.get("triggers"), first, last)))
    return dict(schema=SCHEMA, clips=clips)


def _project_frame(item, uid):
    n = item["frame"]
    size = item.get("size")
    if not (_vector(size, (MAX_DIM, MAX_DIM)) and all(valid_id(v) for v in size)):
        size = None
    expected = f"{uid:06}_{n}.jpg"
    image = expected if item.get("image") == expected else None
    missing = item.get("missing")
    if not isinstance(missing, list):
        missing = []
    out = dict(frame=n, time=number(item.get("time")), image=image,
               missing=[k for k in sorted(_MISSING) if k in missing],
               decision=project(item.get("decision"), decision=True, size=size),
               execution=project(item.get("execution")))
    if size:
        out["size"] = list(size)
    if "stop" in item:
        out["stop"] = project(item["stop"])
    if not image:
        out["image_status"] = code(item.get("image_status"), _IMAGE_FLAGS)
    for key in ("image", "time", "decision", "execution"):
        if (out[key] is None or out[key] == {}) and key not in out["missing"]:
            out["missing"].append(key)
    return out


def read_clip(output, clip_id):
    """Revalidate scalar projections, frame ordering and image references at read time."""
    empty = dict(schema=SCHEMA, id=0, triggers=[], frames=[], gaps=[])
    if not valid_id(clip_id) or clip_id > MAX_CLIPS:
        return empty
    data = _load(output, f"{clip_id:06}.json", MAX_MANIFEST)
    raw = data.get("frames")
    if (not valid_id(data.get("id")) or data["id"] != clip_id
            or not isinstance(raw, list) or not 0 < len(raw) <= MAX_FRAMES):
        return empty
    frames, previous = [], 0
    for item in raw:
        if not isinstance(item, dict) or not valid_id(item.get("frame")) or item["frame"] <= previous:
            return empty
        frames.append(_project_frame(item, clip_id))
        previous = item["frame"]
    return dict(schema=SCHEMA, id=clip_id, frames=frames, gaps=_gaps(frames),
                triggers=_triggers(data.get("triggers"), frames[0]["frame"], previous))


def _gaps(frames):
    return [dict(first=a["frame"] + 1, last=b["frame"] - 1)
            for a, b in zip(frames, frames[1:]) if b["frame"] > a["frame"] + 1]


def _pack(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode("ascii")


def _jpeg(image, quality):
    # Import on the background thread only when an image is actually requested.
    import cv2

    success, encoded = cv2.imencode(".jpg", image, (cv2.IMWRITE_JPEG_QUALITY, quality))
    if success and encoded.nbytes <= MAX_JPEG:
        return encoded.tobytes()
    return None


class Archive:
    """One writer, one run. Never replace a pre-existing recording directory."""

    def __init__(self, output, max_bytes, max_clips, jpeg_quality):
        self.output = output
        self.limit = max_bytes
        self.max_clips = max_clips
        self.quality = jpeg_quality
        self.folder = None
        self.clips = []
        self.size = self._index_bytes = self.images = self.frames = 0
        self.full = False
        self.errors = 0

    def encode(self, image):
        if type(image) is bytes:
            return image
        try:
            data = _jpeg(image, self.quality)
        except Exception:
            data = None
        if data is None:
            self.errors += 1
        return data

    def save(self, cells, triggers):
        if self.full:
            return False
        uid = len(self.clips) + 1
        entries = [c.record() for c in cells]
        meta = dict(id=uid, file=f"{uid:06}.json", count=len(entries), triggers=triggers,
                    start_frame=entries[0]["frame"], end_frame=entries[-1]["frame"],
                    start_time=entries[0]["time"], end_time=entries[-1]["time"])
        index = _pack(dict(schema=SCHEMA, clips=[*self.clips, meta]))
        payload = dict(schema=SCHEMA, id=uid, triggers=triggers, frames=entries, gaps=_gaps(entries))
        # Allow for longer filenames and error labels. Include both old and
        # temporary index bytes when calculating the peak disk footprint.
        reserve = len(_pack(payload)) + sum(48 for c in cells if c.image is not None)
        remaining = self.limit - self.size - len(index) - reserve
        if reserve > MAX_MANIFEST or len(index) > MAX_INDEX or remaining < 0:
            self.full = True
            return False
        created = []

        def write(name, data):
            dest = self.folder / name
            with dest.open("xb") as stream:
                created.append(dest)
                if stream.write(data) != len(data):
                    raise OSError("Incomplete incident write")
            return dest

        image_bytes = image_count = 0
        try:
            folder = _directory(self.output)
            if self.folder is None:
                folder.mkdir(mode=0o700)
                self.folder = folder
            elif folder != self.folder or not folder.is_dir():
                raise OSError("Incident directory changed")
            important = {event["frame"] for event in triggers}
            order = sorted(range(len(cells)), key=lambda i: cells[i].frame not in important)
            for i in order:
                cell, entry = cells[i], entries[i]
                if cell.image is None or not remaining:
                    continue
                data = self.encode(cell.image)
                if not data:
                    entry["image_status"] = "encode_error"
                    continue
                if len(data) > remaining:
                    continue
                name = f"{uid:06}_{cell.frame}.jpg"
                write(name, data)
                entry.update(image=name)
                entry.pop("image_status", None)
                entry["missing"].remove("image")
                remaining -= len(data)
                image_bytes += len(data)
                image_count += 1
            raw = _pack(payload)
            if len(raw) > reserve:
                raise ValueError("Incident metadata budget exceeded")
            write(meta["file"], raw)
            stage = write("index.tmp", index)
            os.replace(stage, self.folder / "index.json")
        except Exception:
            self.errors += 1
            self.full = True
            for path in reversed(created):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            return False
        self.clips.append(meta)
        self.size += image_bytes + len(raw) + len(index) - self._index_bytes
        self._index_bytes = len(index)
        self.images += image_count
        self.frames += len(cells)
        self.full = uid >= self.max_clips
        return True
