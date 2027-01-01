"""Local, cancellable accounting of a completed patrol's original images.

No game or active session is consulted. The recording supplies the
monotonic observation times. Wall time dates the offline analysis only.
Results are returned to the caller and never saved or published here.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from time import perf_counter, time

import cv2
import numpy as np
from PIL import Image

from src.core.game_profiles import game_version, layout_for, selection_id
from src.core.image_io import decode_image
from src.replay import review_source as recording
from src.replay.incidents_archive import MAX_DIM
from src.telemetry.combat_review import review_recording
from src.telemetry.schema import RUN_ID, VERSION, number
from .ledger import EarningsLedger
from .report import clean_report
from .session import reader_for

# One normal accounting interval. Never bridge a missing capture sequence
# or infer a rate from a few isolated adjacent screenshots.
_INTERVAL = 2.


class AnalysisError(ValueError):
    """Stable UI reason code. Never expose a path or a raw journal error."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise AnalysisError("cancelled")


def _calibration(selection, profile):
    if type(selection) is not str or not isinstance(profile, dict):
        raise AnalysisError("profile")
    reader = reader_for(selection, profile)
    if not reader.enabled:
        raise AnalysisError("profile")
    size = tuple(profile["earnings"]["frame_size"])
    if size[0] * size[1] > recording._MAX_PIXELS or max(size) > MAX_DIM:
        raise AnalysisError("profile")
    return reader


def _mode(log):
    stats = log.get("stats")
    if not isinstance(stats, dict) or stats.get("mode") not in ("execute", "read_only"):
        raise AnalysisError("mode")
    execute = stats["mode"] == "execute"
    if log.get("execute", execute) is not execute:
        raise AnalysisError("mode")
    if log.get("manual") is True and log.get("floor_strategy") == "manual":
        if any(k in log for k in ("mode", "stationary")):
            raise AnalysisError("mode")
        return "manual", execute
    modes = set()
    if "floor_strategy" in log:
        kind = log["floor_strategy"]
        if kind not in ("auto", "same", "paired", "stationary"):
            raise AnalysisError("mode")
        modes.add("stationary" if kind == "stationary" else "patrol")
    if "stationary" in log:
        if type(log["stationary"]) is not bool:
            raise AnalysisError("mode")
        modes.add("stationary" if log["stationary"] else "patrol")
    if "mode" in log:
        if log["mode"] not in ("patrol", "stationary"):
            raise AnalysisError("mode")
        modes.add(log["mode"])
    if len(modes) != 1:
        raise AnalysisError("mode")
    return modes.pop(), execute


def _journal(root, names):
    if (recording._folder(root) is None
            or names[0] == "trial.json" and len(names) > 1 and not recording._regular(root / "rows", directory=True)):
        raise AnalysisError("recording")
    result = []
    for name in names:
        path = root / name
        if not recording._regular(path):
            raise AnalysisError("recording")
        info = path.lstat()
        result.append((info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size))
    return result


def _location(output):
    name = os.fspath(output)
    if (type(name) is not str or not name or name.replace("\\", "/").startswith("//")
            or "://" in name or "\0" in name or ":" in name[2:]):
        raise AnalysisError("recording")
    root = recording._folder(output)
    if root is None:
        raise AnalysisError("recording")
    return root


def _classic_header(root, selection, profile):
    names = ["summary.json", "trial.jsonl"]
    if os.path.lexists(root / "trial.json"):
        raise AnalysisError("profile")
    stamp = _journal(root, names)
    raw = recording._bounded(root / names[0], recording._MAX_MANIFEST)
    log = recording._object(raw)
    if (any(log.get(k, selection) != selection for k in ("profile", "profile_name", "game_version"))
            or log.get("keyboard_layout", "classic") not in profile["earnings"]["key_presets"]):
        raise AnalysisError("profile")
    route = log.get("route_mode")
    execute = log.get("execute")
    if route not in ("auto", "same", "paired", "stationary", "manual") or type(execute) is not bool:
        raise AnalysisError("mode")
    mode = route if route in ("manual", "stationary") else "patrol"
    version = log.get("version")
    if type(version) is not str or not VERSION.fullmatch(version):
        raise AnalysisError("recording")
    # Legacy CN summaries may be identical across sessions. Include their
    # bounded, timestamped journal so those imports cannot overwrite one another.
    digest = sha256(b"MapleAP/offline/cn/1\0"+raw)
    if stamp[1][-1] > recording._MAX_JOURNAL:
        raise AnalysisError("recording")
    with (root / names[1]).open("rb") as stream:
        remaining = stamp[1][-1]
        while remaining:
            chunk = stream.read(min(65536, remaining))
            if not chunk:
                raise AnalysisError("recording")
            digest.update(chunk)
            remaining -= len(chunk)
    identity = dict(schema=1, id=digest.hexdigest()[:32],
                    profile=selection, version=version, mode=mode, execute=execute, final=True, offline=True)
    if type(log.get("role_key")) is str and RUN_ID.fullmatch(log["role_key"]):
        identity["role_key"] = log["role_key"]
    return identity, names, stamp, log.get("record_mode") != "full"


def _header(root, selection, profile):
    if selection == "classic_cn":
        return _classic_header(root, selection, profile)
    first = _journal(root, ["trial.json"])
    raw = recording._bounded(root / "trial.json", recording._MAX_MANIFEST)
    log = recording._object(raw)
    original = log.get("profile")
    # Historic selection IDs already identify their layout. Explicit metadata
    # must agree with that ID and with the caller's calibrated profile.
    if (type(original) is not str or selection_id(original) != selection_id(selection)
            or log.get("game_version", game_version(original)) != profile["game_version"]
            or log.get("keyboard_layout", layout_for(original)) != profile["keyboard_layout"]
            or log.get("profile_name", profile["profile_name"]) != profile["profile_name"]):
        raise AnalysisError("profile")
    mode, execute = _mode(log)
    previous = log.get("efficiency")
    if previous is not None:
        previous = clean_report(previous)
        if not previous:
            raise AnalysisError("recording")
        if selection_id(previous["profile"]) != selection_id(selection):
            raise AnalysisError("profile")
        if previous["mode"] != mode or previous["execute"] is not execute:
            raise AnalysisError("mode")
    version = log.get("version")
    if type(version) is not str or not VERSION.fullmatch(version):
        raise AnalysisError("recording")
    shards = log.get("row_shards", [])
    if not isinstance(shards, list) or len(shards) > recording._MAX_SHARDS:
        raise AnalysisError("recording")
    names = ["trial.json"]
    for item in shards:
        name = item.get("file") if isinstance(item, dict) else None
        if type(name) is not str or not recording._SHARD.fullmatch(name):
            raise AnalysisError("recording")
        names.append(name)
    stamp = _journal(root, names)
    if first[0] != stamp[0]:
        raise AnalysisError("recording")
    # The same manifest cannot create multiple history rows on repeated imports.
    digest = sha256(b"MapleAP/offline/1\0")
    digest.update(raw)
    identity = dict(schema=1, id=digest.hexdigest()[:32], profile=selection, version=version,
                    mode=mode, execute=execute, final=True, offline=True)
    from .report import role_key
    identity["role_key"] = role_key(selection, log.get("character"))
    if previous and previous.get("role_key"):
        if identity["role_key"] and identity["role_key"] != previous["role_key"]:
            raise AnalysisError("recording")
        identity["role_key"] = previous["role_key"]
    return identity, names, stamp, log["stats"].get("final_only") is True


@dataclass(frozen=True, slots=True)
class _Sample:
    frame: int
    at: float | None
    image: str | None
    full: bool


def _timeline(source, sizes, cancel):
    if source.truncated:
        raise AnalysisError("recording")
    indexed = {}
    for chapter in source.clips:
        _check(cancel)
        frames = source.read_clip(chapter["id"])["frames"]
        if len(frames) != chapter["count"]:
            raise AnalysisError("recording")
        for f in frames:
            idx, at = f["frame"], number(f["time"])
            image = f["image"] if "size" not in f or tuple(f["size"]) in sizes else None
            sample = _Sample(idx, at, image, chapter["kind"] == "recording")
            previous = indexed.get(idx)
            if previous:
                if previous.at is not None and at is not None and previous.at != at:
                    raise AnalysisError("timeline")
                # Never borrow a timestamp from another image. Prefer a
                # time-stamped full-quality JPEG when both sources exist.
                if (previous.at is not None, bool(previous.image), previous.full) >= (
                        at is not None, bool(sample.image), sample.full):
                    continue
            indexed[idx] = sample
    ordered = [indexed[n] for n in sorted(indexed)]
    if not any(item.image for item in ordered):
        raise AnalysisError("frames")
    times = [item.at for item in ordered if item.at is not None]
    if not times or any(a >= b for a, b in zip(times, times[1:])):
        raise AnalysisError("timeline")
    return ordered, times[0], times[-1]


def _crop(source, item, reader):
    """At most one decoded frame. Do not resize or reinterpret another layout."""
    raw = source.read_image_bytes({"frame": item.frame, "image": item.image})
    if raw is None:
        raise ValueError("Unreadable frame")
    with Image.open(BytesIO(raw), formats=("JPEG",)) as header:
        if header.size not in reader.sizes:
            return None
    frame = decode_image(raw, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if frame is None:
        raise ValueError("Unreadable frame")
    return reader.prepare(frame)


class _Pass:
    def __init__(self, reader, start):
        self.reader = reader
        self.ledger = EarningsLedger(max_gap_sec=_INTERVAL)
        self.ledger.resume(start)
        self.previous = self.last_crops = self.values = None
        self.segment = self.last = start
        self.longest = self.prepare_ms = self.read_ms = 0.
        self.missing = 0
        self.stats = dict(enabled=True, prepared=0, reads=0, reused=0, skipped_busy=0, skipped_load=0,
                          skipped_shape=0, errors=0, bytes_copied=0, report_count=1,
                          prepare_max_ms=0., read_max_ms=0.)

    def _cut(self):
        self.ledger.pause(self.last)
        self.previous = self.last_crops = self.values = None

    def add(self, source, item):
        at = item.at
        if (at is not None and not item.image and item.frame in source.unsampled
                and self.previous is not None and item.frame == self.previous + 1
                and at - self.last < _INTERVAL):
            self.previous = item.frame
            return  # Advance only the journal index, never time or credit.
        if at is None or not item.image:
            self.missing += 1
            self._cut()
            return
        if self.previous is not None and (item.frame != self.previous + 1 or at - self.last > _INTERVAL):
            self._cut()
        stats = self.stats
        try:
            begin = perf_counter()
            fields = _crop(source, item, self.reader)
            if fields is None:
                stats["skipped_shape"] += 1
                self.missing += 1
                self._cut()
                return
            cost = (perf_counter() - begin) * 1000
            self.prepare_ms += cost
            stats["prepare_max_ms"] = max(cost, stats["prepare_max_ms"])
            stats["prepared"] += 1
            stats["bytes_copied"] += sum(f.nbytes for f in fields)
            begin = perf_counter()
            if self.last_crops is not None and all(np.array_equal(a, b) for a, b in zip(fields, self.last_crops)):
                stats["reused"] += 1
            else:
                self.values = self.reader.read(fields)
                self.last_crops = fields
                stats["reads"] += 1
            cost = (perf_counter() - begin) * 1000
            self.read_ms += cost
            stats["read_max_ms"] = max(cost, stats["read_max_ms"])
        except (OSError, ValueError, SyntaxError, cv2.error, Image.DecompressionBombError):
            stats["errors"] += 1
            self.values = None
        if not self.values:
            self.missing += 1
            self._cut()
            return
        if self.previous is None:
            self.segment = at
            self.ledger.resume(at)
        self.ledger.observe(at, **self.values)
        self.longest = max(self.longest, at - self.segment)
        self.last, self.previous = at, item.frame

    def finish(self, end, tail):
        stats = self.stats
        if not stats["prepared"]:
            raise AnalysisError("frames")
        self.ledger.resume(end)
        earnings = self.ledger.snapshot(end)
        q = earnings["quality"]
        if (self.longest < _INTERVAL or
                max(q["exp_coverage_sec"], q["percent_coverage_sec"], q["meso_coverage_sec"]) < _INTERVAL):
            raise AnalysisError("coverage")
        q["samples"] += self.missing
        q["missing"] += self.missing
        q["partial"] = bool(q["partial"] or self.missing or q["pauses"] or tail)
        if earnings.get("meso") is not None and (tail or self.missing or q["pauses"]):
            q["meso_partial"] = True
        stats["prepare_mean_ms"] = self.prepare_ms / stats["prepared"]
        stats["read_mean_ms"] = self.read_ms / max(1, stats["reads"] + stats["reused"])
        stats["wallet_status"] = self.reader.wallet_status
        return earnings, stats


def analyze_recording(output: Path, *, selection: str, profile: dict, cancel=None, progress=None):
    """Return a final, unsaved clean_report. Run on a background worker.

    cancel is a threading.Event and progress(done, total) counts distinct
    captured frame IDs. AnalysisError.reason is a path-free UI error key.
    """
    started = time()
    _check(cancel)
    try:
        root = _location(output)
        reader = _calibration(selection, profile)
        identity, names, stamp, tail = _header(root, selection, profile)
        _check(cancel)
        combat = review_recording(root, capacity=0)
        _check(cancel)
        from .activity import review_activity
        try:
            activity = review_activity(root, execute=identity["execute"], cancel=cancel)
        except ValueError:
            _check(cancel)
            raise
        source = recording.ReviewSource(root)
        ordered, start, end = _timeline(source, reader.sizes, cancel)
        run = _Pass(reader, start)
        if progress is not None:
            progress(0, len(ordered))
        for done, item in enumerate(ordered, start=1):
            _check(cancel)
            run.add(source, item)
            if progress is not None:
                progress(done, len(ordered))
        _check(cancel)
        if _journal(root, names) != stamp:
            raise AnalysisError("recording")
        earnings, stats = run.finish(end, tail)
        result = clean_report(dict(**identity, earnings=earnings, reader=stats, started_at=started,
                                   combat=combat["summary"], activity=activity))
        if result is None:
            raise AnalysisError("recording")
        return result
    except AnalysisError:
        raise
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        raise AnalysisError("recording") from None
