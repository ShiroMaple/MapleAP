"""Bounded local playback of indexed incidents and earlier patrol recordings.

Construct a source on the selected run directory. Only the chapter being
viewed is unpacked and only the requested JPEG is read. No active profile,
planner, capture, input system or persistent application settings are used.
"""
from __future__ import annotations

from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat

from src.telemetry.schema import code, number
from src.telemetry.intent import has_receipt, recorded_intent

from . import incidents_archive as archive
from .incidents import _Cell, _events

_CHAPTER = 120
_MAX_FRAMES = 8192
_MAX_MANIFEST = 12 * 1024**2
_MAX_JOURNAL = 48 * 1024**2
_MAX_LINE = 256 * 1024
_MAX_LINES = 32768
_MAX_SHARDS = 4096
_MAX_PIXELS = 12 * 1024**2
_SHARD = re.compile(r"rows/part-[0-9]{6}\.jsonl")
_STRIKE = re.compile(r"strike_([1-9][0-9]{0,15})_([1-9][0-9]{0,15})\.jpg")


def _strike_image(name, frame):
    match = _STRIKE.fullmatch(name) if isinstance(name, str) else None
    return bool(match and archive.valid_id(int(match[1])) and int(match[2]) == frame)


def _regular(path, *, directory=False):
    """Do not open special files, links, or Windows junctions (including pre-3.12)."""
    try:
        info = path.lstat()
        test = stat.S_ISDIR if directory else stat.S_ISREG
        return test(info.st_mode) and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    except (OSError, ValueError):
        return False


def _folder(output):
    value = os.fspath(output)
    if not isinstance(value, str) or value.startswith(("//", "\\\\")) or "://" in value:
        return None
    path = Path(value)
    if ".." in path.parts or (path.drive and not path.is_absolute()):
        return None
    root = path.absolute()
    if not all(_regular(item, directory=True) for item in (*reversed(root.parents), root)):
        return None
    return root


def _bounded(path, limit):
    if not _regular(path) or path.stat().st_size > limit:
        raise ValueError("Invalid recording file")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Recording file exceeds budget")
    return raw


def _object(raw):
    # Limit object expansion as well as the byte size of inline recordings.
    if raw.count(b"[") + raw.count(b"{") > 160000 or raw.count(b",") > 600000:
        raise ValueError("Recording exceeds object budget")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Invalid recording object")
    return data


def _jpeg(raw):
    if not raw or not raw.startswith(b"\xff\xd8") or not raw.endswith(b"\xff\xd9"):
        return None
    # Read only JPEG headers. Reject implausible dimensions before the GUI
    # allocates a display buffer, even for a tiny compressed file.
    from PIL import Image

    try:
        with Image.open(BytesIO(raw), formats=("JPEG",)) as header:
            if max(header.size) <= archive.MAX_DIM and header.width * header.height <= _MAX_PIXELS:
                return raw
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        pass
    return None


def _decision(row):
    """Preserve recorded landmarks only. Do not infer boxes or use today's profile."""
    landmarks = dict(position=row.get("position"), facing=row.get("facing"), planned_side=row.get("side"))
    floor, inference = row.get("platform"), row.get("inference")
    if isinstance(floor, dict):
        landmarks["floor"] = [floor.get(k) for k in ("left", "right", "x", "feet")]
    if isinstance(inference, dict):
        landmarks["target"] = inference.get("target_pos")
    review = row.get("_review")
    if isinstance(review, dict) and isinstance(review.get("decision"), dict):
        captured = review["decision"].get("overlay")
        if isinstance(captured, dict):
            landmarks.update(captured)
    if isinstance(row.get("overlay"), dict):
        landmarks.update(row["overlay"])
    return archive.project(row, decision=True, landmarks=landmarks)


def _classic(raw):
    row = dict(raw, position=raw.get("player"), minimap=raw.get("xy"), mobs=raw.get("detected"))
    # CN decision times are relative to the session. Keep older elapsed
    # values in the same origin. Neither is a wall clock timestamp.
    stamp = number(raw.get("frame_time"))
    row["time"] = number(raw.get("elapsed")) if stamp is None else stamp
    if raw.get("detected") is None:
        row.pop("position")
    if isinstance(raw.get("timing"), dict):
        timing = row["timing"]
        row["decision_ms"] = timing.get("frame_age_ms")
        if "decision_ms" in timing:
            timing["combat_ms"] = timing.pop("decision_ms")
        timing["apply_ms"] = timing.get("actuator_ms")
    if row.get("action") in ("potion_hp", "potion_mp"):
        row["supply"] = row["action"]
    return row


def _frame(cell):
    # Historical journals did not reliably store the original dimensions.
    # Leave size absent instead of substituting the current game window size.
    out = dict(frame=cell.frame, time=cell.time, image=cell.image,
               decision=cell.decision or {}, execution=cell.execution or {})
    out["missing"] = [key for key in ("time", "image", "decision", "execution")
                      if out[key] is None or out[key] == {}]
    if not cell.image:
        out["image_status"] = "missing"
    if cell.stop:
        out["stop"] = cell.stop
    return out


class ReviewSource:
    """Run-local chapter catalogue. Incident IDs are stable, recording IDs start at 65."""

    def __init__(self, output: Path):
        self.clips = []
        self.truncated = False
        self._catalog = {}
        self._pages = {}
        self._images = set()
        # CN journals have a decision per frame but deliberately save fewer
        # photos. A referenced missing file must still break replay continuity.
        self.unsampled = set()
        self._remaining = _MAX_JOURNAL
        self._lines_left = _MAX_LINES
        self._root = None
        try:
            self._root = _folder(output)
            if self._root is None:
                return
            folder = self._root / "incidents"
            if _regular(folder, directory=True) and _regular(folder / "index.json"):
                for part, entry in enumerate(archive.read_index(self._root)["clips"], start=1):
                    if entry["id"] not in self._catalog:
                        self._add(dict(entry, kind="incident", part=part))
            self._load()
        except (TypeError, OSError, ValueError, RecursionError):
            self.truncated = True

    def _add(self, entry):
        self._catalog[entry["id"]] = dict(entry)
        self.clips.append(entry)

    def _manifest(self):
        filename = self._root / "trial.json"
        if _regular(filename):
            try:
                return _object(_bounded(filename, _MAX_MANIFEST))
            except (OSError, ValueError, RecursionError):
                self.truncated = True
        return None

    def _lines(self, path):
        if not _regular(path):
            self.truncated = True
            return
        try:
            with path.open("rb") as stream:
                while self._remaining and self._lines_left:
                    raw = stream.readline(min(_MAX_LINE, self._remaining) + 1)
                    if not raw:
                        return
                    if len(raw) > min(self._remaining, _MAX_LINE):
                        self.truncated = True
                        return
                    self._remaining -= len(raw)
                    self._lines_left -= 1
                    if raw.isspace():
                        continue
                    try:
                        yield _object(raw)
                    except (ValueError, RecursionError):
                        self.truncated = True
                self.truncated = True
        except OSError:
            self.truncated = True

    def _rows(self, log, tail_range):
        if log is None:
            for row in self._lines(self._root / "trial.jsonl"):
                yield _classic(row)
            return
        shards = log.get("row_shards", [])
        if not isinstance(shards, list):
            self.truncated = True
            shards = []
        if len(shards) > _MAX_SHARDS:
            self.truncated = True
        seen = set()
        for shard in shards[:_MAX_SHARDS]:
            name = shard.get("file") if isinstance(shard, dict) else None
            if (type(name) is not str or not _SHARD.fullmatch(name) or name in seen
                    or not _regular(self._root / "rows", directory=True)):
                self.truncated = True
                continue
            seen.add(name)
            first, last = shard.get("first_frame"), shard.get("last_frame")
            if (tail_range and archive.valid_id(first) and archive.valid_id(last)
                    and first <= last and (last < tail_range[0] or first > tail_range[1])):
                continue  # Unrelated shards in an unlimited tail-only recording.
            count = 0
            for row in self._lines(self._root / name):
                yield row
                count += 1
            if count != shard.get("count", count):
                self.truncated = True
            if not self._remaining or not self._lines_left:
                break
        rows = log.get("rows", [])
        if isinstance(rows, list):
            yield from rows
        else:
            self.truncated = True

    def _tail(self, log, stats):
        cells = {}
        tail = log.get("tail", [])
        if not isinstance(tail, list):
            self.truncated = True
            tail = []
        if len(tail) > _MAX_FRAMES:
            self.truncated = True
        for item in tail[-_MAX_FRAMES:]:
            idx = item.get("frame") if isinstance(item, dict) else None
            if not archive.valid_id(idx) or idx in cells:
                self.truncated = True
                continue
            cell = cells[idx] = _Cell(idx, number(item.get("time")))
            name = item.get("file")
            if name not in (f"{idx}.jpg", f"tail_{idx}.jpg") and not _strike_image(name, idx):
                self.truncated = True
            elif _regular(self._root / name):
                cell.image = name
        final = stats.get("final_frame")
        if archive.valid_id(final) and (final in cells or len(cells) < _MAX_FRAMES):
            cell = cells.setdefault(final, _Cell(final, None))
            if not cell.image and _regular(self._root / "final.jpg"):
                cell.image = "final.jpg"
        samples = log.get("samples", [])
        if not isinstance(samples, list) or len(samples) > _MAX_FRAMES-len(cells):
            self.truncated = True
            return cells
        last, prior = 0, -1
        for item in samples:
            idx = item.get("frame") if isinstance(item, dict) else None
            if not archive.valid_id(idx) or idx in cells or idx <= last:
                self.truncated = True
                continue
            stamp, name = number(item.get("time")), item.get("file")
            if stamp is None or stamp <= prior or not _strike_image(name, idx):
                self.truncated = True
                continue
            cell = cells[idx] = _Cell(idx, stamp)
            if _regular(self._root / name):
                cell.image = name
            last, prior = idx, stamp
        return cells

    def _load(self):
        log = self._manifest()
        if log is None and not _regular(self._root / "trial.jsonl"):
            return
        header = log or {}
        if log is None:
            summary = self._root / "summary.json"
            if _regular(summary):
                try:
                    metadata = _object(_bounded(summary, _MAX_MANIFEST))
                    # Keep the JSONL path for CN. A summary may describe the final
                    # frame, tail and sample IDs, but cannot supply rows or arbitrary paths.
                    if metadata.get("record_mode") in ("final_only", "final_tail", "strikes"):
                        header = dict(tail=metadata.get("tail", []),
                                      stats=dict(final_only=True, final_frame=metadata.get("final_frame")))
                        if metadata["record_mode"] == "strikes":
                            header["samples"] = metadata.get("samples", [])
                except (OSError, ValueError, RecursionError):
                    self.truncated = True
        stats = header.get("stats")
        stats = stats if isinstance(stats, dict) else {}
        cells = self._tail(header, stats)
        tail_only = bool(cells) and stats.get("final_only") is True
        limits = (min(cells), max(cells)) if tail_only else None
        for row in self._rows(log, limits):
            idx = row.get("frame") if isinstance(row, dict) else None
            if not archive.valid_id(idx):
                self.truncated = True
                continue
            if tail_only and idx not in cells:
                continue
            if idx not in cells and len(cells) >= _MAX_FRAMES:
                self.truncated = True
                break
            stamp = number(row.get("time"))
            cell = cells.setdefault(idx, _Cell(idx, stamp))
            if cell.decision or (cell.time is not None and stamp is not None and cell.time != stamp):
                self.truncated = True
                continue
            if cell.time is None:
                cell.time = stamp
            cell.decision = _decision(recorded_intent(row))
            if has_receipt(row, preserve_legacy=True):
                cell.execution = archive.project(row)
            if log is None:
                name = f"frame_{idx:06d}.jpg"
                if row.get("image") == name and _regular(self._root / name):
                    cell.image = name
                elif not tail_only and "image" not in row and not row.get("waiting") and not row.get("stop"):
                    self.unsampled.add(idx)
                elif row.get("image") and row["image"] != name:
                    self.truncated = True
                if row.get("stop"):
                    cell.stop = dict(frame=idx, time=stamp, reason=code(row["stop"], archive.REASONS))
            elif not tail_only and _regular(self._root / f"{idx}.jpg"):
                cell.image = f"{idx}.jpg"
        stop = header.get("incident")
        if isinstance(stop, dict) and archive.valid_id(stop.get("frame")):
            idx = stop["frame"]
            if idx in cells or len(cells) < _MAX_FRAMES:
                cell = cells.setdefault(idx, _Cell(idx, number(stop.get("time"))))
                cell.stop = archive.project(dict(stop, reason=stop.get("stop", stop.get("reason"))))
        self._chapters([cells[key] for key in sorted(cells)], number(header.get("hp_stop_pct"), high=100),
                       "trial.jsonl" if log is None else "trial.json")

    def _chapters(self, ordered, hp_stop, filename):
        events = {}
        for cell, kind in _events(ordered, hp_stop, None, .4):
            events.setdefault(cell.frame, []).append(dict(kind=kind, frame=cell.frame, time=cell.time))
        for part, at in enumerate(range(0, len(ordered), _CHAPTER), start=1):
            chunk = ordered[at:at+_CHAPTER]
            uid = archive.MAX_CLIPS + part
            frames = [_frame(cell) for cell in chunk]
            triggers = [item for cell in chunk for item in events.get(cell.frame, ())]
            gaps = archive._gaps(frames)
            if at and chunk[0].frame > ordered[at-1].frame + 1:
                gaps.insert(0, dict(first=ordered[at-1].frame+1, last=chunk[0].frame-1))
            self._pages[uid] = archive._pack(dict(id=uid, schema=archive.SCHEMA, frames=frames,
                                                 triggers=triggers, gaps=gaps))
            self._add(dict(id=uid, kind="recording", part=part, count=len(chunk),
                           file=filename,
                           start_frame=chunk[0].frame, end_frame=chunk[-1].frame,
                           start_time=chunk[0].time, end_time=chunk[-1].time, triggers=triggers))

    def read_clip(self, clip_id):
        empty = dict(schema=archive.SCHEMA, id=0, triggers=[], frames=[], gaps=[])
        if (not archive.valid_id(clip_id) or clip_id not in self._catalog
                or _folder(self._root) is None):
            return empty
        entry = self._catalog[clip_id]
        if entry["kind"] == "recording":
            folder = self._root
            data = json.loads(self._pages[clip_id])
        else:
            folder = self._root / "incidents"
            if not _regular(folder, directory=True) or not _regular(folder / entry["file"]):
                return empty
            data = archive.read_clip(self._root, clip_id)
            frames = data["frames"]
            if (len(frames) != entry["count"] or frames[0]["frame"] != entry["start_frame"]
                    or frames[-1]["frame"] != entry["end_frame"]):
                return empty
        for frame in data["frames"]:
            name = frame["image"]
            if name and _regular(folder / name):
                self._images.add((frame["frame"], name))
            elif name:
                frame.update(image=None, image_status="missing")
                if "image" not in frame["missing"]:
                    frame["missing"].append("image")
        return data

    def read_image_bytes(self, frame_dict):
        """The caller cannot select an arbitrary file, even inside a run."""
        if not isinstance(frame_dict, dict):
            return None
        idx, name = frame_dict.get("frame"), frame_dict.get("image")
        if not archive.valid_id(idx) or type(name) is not str or (idx, name) not in self._images:
            return None
        try:
            if _folder(self._root) is None:
                return None
            if (name in (f"{idx}.jpg", f"frame_{idx:06d}.jpg", f"tail_{idx}.jpg", "final.jpg")
                    or _strike_image(name, idx)):
                return _jpeg(_bounded(self._root / name, archive.MAX_JPEG))
            folder = self._root / "incidents"
            if _regular(folder, directory=True) and _regular(folder / name):
                return _jpeg(archive.read_image_bytes(self._root, name))
        except (OSError, ValueError):
            pass
        return None
