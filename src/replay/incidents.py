"""Optional, non-authorizing incident clips for the live SceneLoop.

Call capture() with an immutable BGR frame and its monotonic request time.
decision() and execution() may run on different threads in either order.
Only the worker joins frames, decides what to retain, encodes and writes.
Nothing here replaces the independent trial journal or abnormal-stop tail.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import Condition, Thread, current_thread

from src.telemetry.effectiveness import _review_wait
from src.telemetry.schema import code, number

from .incidents_archive import (
    Archive, FLOOR, MAX_CLIPS, MAX_DIM, MAX_FRAMES, MAX_TRIGGERS, REASONS, overlay as clean_overlay,
    project, read_clip, read_image_bytes, read_index, valid_id,
)

__all__ = ("IncidentRecorder", "read_clip", "read_image_bytes", "read_index")

# These are recording windows, not game or input limits.
_JOIN_SEC = .45
_CLIP_SEC = 6.
_MARK_RESERVE = 8
_NORMAL = frozenset(("finished", "completed", "deadline", "global_stop", "manual", "pause",
                     "paused", "cancelled", "closed", "close", "focus"))
_LOST = frozenset(("position_lost", "position_recovery", "position_timeout", "lost_position",
                   "plate_lost", "player_missing", "lost_player"))
_SLOW = frozenset(("late_scan", "stale_result", "stale_capture", "stale_frame", "expired"))


@dataclass(slots=True)
class _Cell:
    frame: int
    time: float | None
    captured: bool = False
    size: tuple | None = None
    image: object = None
    cost: int = 0
    image_status: str = "missing"
    decision: dict | None = None
    execution: dict | None = None
    stop: dict | None = None
    marked: bool = False

    def record(self):
        missing = ["image"]
        if not self.captured:
            missing.append("capture")
        if self.time is None:
            missing.append("time")
        if self.decision is None:
            missing.append("decision")
        if self.execution is None:
            missing.append("execution")
        decision = dict(self.decision or {})
        if "overlay" in decision:
            valid = clean_overlay(decision.pop("overlay"), self.size)
            if valid:
                decision["overlay"] = valid
        data = dict(frame=self.frame, time=self.time, image=None, image_status=self.image_status,
                    missing=missing, decision=decision, execution=self.execution or {})
        if self.size:
            data["size"] = self.size
        if self.stop:
            data["stop"] = self.stop
        return data


def _events(cells, hp_stop_pct, grace_ms, idle_sec):
    """Classify joined observations. Never infer a press or a failure from a missing receipt."""
    lost = False
    idle_count = rejected = 0
    idle_since = previous = None
    for cell in cells:
        d, r, stop = cell.decision or {}, cell.execution or {}, cell.stop or {}
        reason, end = d.get("reason"), stop.get("reason")
        if cell.marked:
            yield cell, "user_mark"
        if end and end not in _NORMAL:
            yield cell, "stop"
        age = d.get("decision_ms", d.get("timing", {}).get("decision_age_ms"))
        if (reason in _SLOW or end in _SLOW
                or (age is not None and grace_ms is not None and age > grace_ms)):
            yield cell, "late_scan"
        if (reason in FLOOR or end in FLOOR
                or d.get("player_evidence", {}).get("marker") == "off_layer"):
            yield cell, "floor_drop"
        hp = stop.get("hp", d.get("hp"))
        if (stop.get("status") == "health_low" or (end == "health" and hp is not None)
                or (hp_stop_pct is not None and hp is not None and hp <= hp_stop_pct)):
            yield cell, "health_low"
        elif end == "health" or stop.get("status") == "health_unreadable":
            yield cell, "health_unreadable"
        absent = reason in _LOST or end in _LOST or (
            d.get("has_position") is False and reason != "warning_startup")
        if absent and not lost:
            yield cell, "position_lost"
        if absent or d.get("has_position") is True:
            lost = absent
        if not d and not r:
            # An unprocessed capture is not a negative decision.
            continue
        stamp = cell.time
        if previous is None or stamp is None or not 0 < stamp - previous <= 1.:
            idle_count = rejected = 0
        previous = stamp
        sent = r.get("sent")
        if ((d.get("supply") or d.get("action")) == "potion_hp" and stamp is not None
                and sent in ("discarded", "supply_discarded", "superseded", "rejected", "supply_cooldown")
                and "press_time" not in r):
            rejected += 1
            if rejected == 2:
                yield cell, "hp_rejected"
        else:
            rejected = 0
        if (stamp is not None and d.get("eligible") is True and not d.get("travel")
                and not r.get("attack_pressed") and not r.get("jump_pressed")
                and _review_wait(d, r) in ("idle", "attack_idle", "discarded", "superseded", "await_fresh")):
            if not idle_count:
                idle_since = stamp
            idle_count += 1
            if idle_count >= 3 and stamp - idle_since >= idle_sec:
                yield cell, "attack_idle"
        else:
            idle_count = 0


def _image_info(image, enabled):
    """Account for the backing allocation of crops. Never sample or copy pixels here."""
    shape = getattr(image, "shape", None)
    if (not isinstance(shape, tuple) or len(shape) != 3 or shape[2] != 3
            or not all(valid_id(v) and v <= MAX_DIM for v in shape[:2])):
        return None, None, 0, "invalid" if enabled else "disabled"
    size = shape[1], shape[0]
    if not enabled:
        return size, None, 0, "disabled"
    import numpy as np

    if type(image) is not np.ndarray or image.dtype != np.uint8:
        return size, None, 0, "invalid"
    owner = image
    while type(owner.base) is np.ndarray:
        owner = owner.base
    if owner.base is not None:
        # Treat an unknown backing buffer as unbounded rather than pinning it.
        return size, None, 0, "invalid"
    return size, image, max(image.nbytes, owner.nbytes), "budget"


class IncidentRecorder:
    """One instance per run, disabled by default. Timings are monotonic seconds.

    max_memory_bytes bounds backing pixel references across queue, history and
    current clip together. Metadata and temporary JPEG buffers are separately
    bounded. A stalled writer can only cost optional observations.
    """

    def __init__(self, output, *, enabled=False, images=False, hp_stop_pct=None, grace_ms=None,
                 pre_sec=1.5, post_sec=1., idle_sec=.4, max_clips=8, max_bytes=32 * 1024**2,
                 max_memory_bytes=96 * 1024**2, max_frames=144, queue_size=128, jpeg_quality=82):
        self.enabled = enabled is True
        self.images = self.enabled and images is True
        self._hp_stop = number(hp_stop_pct, high=100)
        self._grace = number(grace_ms, low=.001)
        if (any(number(v, high=_CLIP_SEC) is None for v in (pre_sec, post_sec, idle_sec))
                or pre_sec + post_sec > _CLIP_SEC
                or any(not valid_id(v) for v in (max_clips, max_bytes, max_frames, queue_size))
                or max_clips > MAX_CLIPS or max_frames > MAX_FRAMES or queue_size > 1024
                or not valid_id(jpeg_quality) or jpeg_quality > 100
                or type(max_memory_bytes) is not int or max_memory_bytes < 0):
            raise ValueError("Invalid recording limits")
        self._pre, self._post, self._idle = pre_sec, post_sec, idle_sec
        self._max_frames = max_frames
        self._max_memory = max_memory_bytes
        self._queue_size = queue_size
        self._cv = Condition()
        self._queue = deque()
        self._latest = None
        self._mark_first = self._closing = False
        self._reserved = self._peak = self._queue_peak = 0
        self._dropped = self._shed = self._errors = self._late = 0
        self._cells = {}
        self._committed = 0
        self._edge = self._checked = -1.
        self._archive = Archive(output, max_bytes, max_clips, jpeg_quality)
        self._thread = None
        if self.enabled:
            try:
                self._thread = Thread(target=self._run, name="IncidentWriter", daemon=True)
                self._thread.start()
            except Exception:
                self._thread = None
                self.enabled = False
                self._errors += 1

    def _push(self, kind, frame, stamp, payload):
        if not valid_id(frame):
            return False
        with self._cv:
            if self._closing or self._archive.full:
                return False
            if self._latest is None or frame > self._latest[0] or (
                    frame == self._latest[0] and self._latest[1] is None):
                self._latest = frame, stamp
            if self._mark_first:
                self._queue.append(("mark", frame, stamp, None))
                self._mark_first = False
            if len(self._queue) >= self._queue_size:
                self._dropped += 1
                self._cv.notify()
                return False
            if kind == "capture":
                size, image, charge, status = payload
                if charge > self._max_memory - self._reserved:
                    payload = size, None, 0, "memory"
                    self._shed += 1
                else:
                    self._reserved += charge
                    self._peak = max(self._peak, self._reserved)
            self._queue.append((kind, frame, stamp, payload))
            self._queue_peak = max(self._queue_peak, len(self._queue))
            self._cv.notify()
            return True

    def capture(self, index, at, frame):
        if not self.enabled or self._archive.full or self._closing:
            return False
        try:
            if number(at) is None:
                return False
            return self._push("capture", index, at, _image_info(frame, self.images))
        except Exception:
            self._errors += 1
            return False

    def decision(self, row, overlay=None):
        return self._row("decision", row, overlay)

    def execution(self, row):
        return self._row("execution", row)

    def _row(self, kind, row, overlay=None):
        if not self.enabled or self._archive.full or self._closing:
            return False
        try:
            data = project(row, decision=kind == "decision", landmarks=overlay)
            return self._push(kind, data.get("frame"), data.get("time"), data)
        except Exception:
            self._errors += 1
            return False

    def mark(self):
        """Mark the latest frame, or the first future frame. Never accepts user text."""
        with self._cv:
            if not self.enabled or self._closing or self._archive.full:
                return False
            if self._latest is None:
                self._mark_first = True
                return True
            if len(self._queue) >= self._queue_size + _MARK_RESERVE:
                self._dropped += 1
                return False
            self._queue.append(("mark", *self._latest, None))
            self._cv.notify()
            return True

    def finish(self, reason="finished", *, stop_timing=None, timeout=1.5):
        """Queue the terminal evidence outside the ordinary limit, then wait at most timeout."""
        with self._cv:
            if not self._closing:
                self._closing = True
                if self.enabled and not self._archive.full:
                    try:
                        data = project(stop_timing)
                        data["reason"] = code(reason, REASONS | _NORMAL)
                        last_frame, last_time = self._latest or (None, None)
                        frame = data.get("frame", last_frame)
                        if valid_id(frame):
                            stamp = data.get("time", last_time if frame == last_frame else None)
                            self._queue.append(("stop", frame, stamp, data))
                    except Exception:
                        self._errors += 1
                self._cv.notify()
        if self._thread is not None and self._thread is not current_thread():
            self._thread.join(timeout=number(timeout, high=60) or 0)
        return self.stats()

    def stats(self):
        a = self._archive
        return dict(enabled=self.enabled, images_enabled=self.images, clips=len(a.clips), frames=a.frames,
                    images=a.images, bytes=a.size, full=a.full, dropped=self._dropped, late=self._late,
                    shed_images=self._shed, errors=self._errors + a.errors,
                    peak_image_bytes=self._peak, queue_peak=self._queue_peak,
                    pending=self._thread is not None and self._thread.is_alive())

    def _release(self, cell):
        if cell.cost:
            cell.image = None
            with self._cv:
                self._reserved -= cell.cost
            cell.cost = 0

    def _remove(self, cells):
        for cell in cells:
            self._release(cell)
            self._committed = max(self._committed, cell.frame)
            del self._cells[cell.frame]

    def _accept(self, kind, index, stamp, payload):
        if index <= self._committed:
            if kind == "capture":
                with self._cv:
                    self._reserved -= payload[2]
            self._late += 1
            return
        cell = self._cells.get(index)
        if cell is None:
            # The previous newest capture may still be waiting for its row.
            # Reserve space only when another frame actually needs a cell.
            if len(self._cells) >= self._max_frames:
                self._sweep(False, pressure=True)
                if index <= self._committed or self._archive.full:
                    if kind == "capture":
                        with self._cv:
                            self._reserved -= payload[2]
                    self._late += 1
                    return
            cell = self._cells[index] = _Cell(index, stamp)
        if kind == "capture":
            if cell.captured:
                self._release(cell)
            cell.captured = True
            cell.size, cell.image, cell.cost, cell.image_status = payload
            cell.time = stamp
        elif kind == "mark":
            cell.marked = True
        elif getattr(cell, kind) is None:
            setattr(cell, kind, payload)
        if cell.time is None:
            cell.time = stamp
        if stamp is not None:
            self._edge = max(self._edge, stamp)

    def _trim_images(self, cells, important, end=None):
        # Preserve the newest pixels and the trigger. Thin older context only
        # under memory pressure, leaving all timestamps and scalars intact.
        if end is not None:
            # Once a trigger is established, compact its older frames while
            # waiting for post-roll or a neighbouring event. Never encode
            # untriggered history just to maintain the ring.
            for cell in cells:
                if self._reserved <= self._max_memory * .64:
                    break
                if (not cell.cost or type(cell.image) is bytes
                        or cell.time is None or cell.time > end):
                    continue
                data = self._archive.encode(cell.image)
                if data is None:
                    self._release(cell)
                    cell.image_status = "encode_error"
                elif len(data) < cell.cost:
                    cell.image = data
                    with self._cv:
                        self._reserved -= cell.cost - len(data)
                    cell.cost = len(data)
        if self._reserved <= self._max_memory * .8:
            return
        spare = [c for c in cells if c.cost and c.frame not in important and not c.marked]
        for cell in spare[:-1:2]:
            if self._reserved <= self._max_memory * .65:
                break
            self._release(cell)
            self._shed += 1
            cell.image_status = "memory"

    def _sweep(self, final, *, pressure=False):
        self._checked = self._edge
        while self._cells and not self._archive.full:
            cells = sorted(self._cells.values(), key=lambda c: c.frame)
            hits = list(_events(cells, self._hp_stop, self._grace, self._idle))
            capacity = pressure and len(cells) >= self._max_frames
            if not hits:
                if final:
                    self._remove(cells)
                    break
                cutoff = self._edge - max(self._pre + _JOIN_SEC, self._idle + 1., 2.)
                discard = 0
                for c in cells:
                    if c.time is None or c.time >= cutoff:
                        break
                    discard += 1
                discard = max(int(capacity), discard)
                self._remove(cells[:discard])
                self._trim_images(cells[discard:], set())
                break
            first = hits[0][0]
            at = first.time if first.time is not None else self._edge
            start = at - self._pre
            cap = start + _CLIP_SEC
            end = min(cap, at + self._post)
            triggers = {}
            for cell, kind in hits:
                stamp = cell.time if cell.time is not None else self._edge
                if stamp > min(cap, end + self._pre):
                    break
                end = min(cap, max(end, stamp + self._post))
                # Repeated automatic events extend the same clip. Keep distinct
                # human bookmarks without allowing them to crowd out stop data.
                token = (kind, cell.frame if kind == "user_mark" else 0)
                if kind != "user_mark" or len(triggers) < MAX_TRIGGERS - 8:
                    triggers.setdefault(token, dict(kind=kind, frame=cell.frame, time=cell.time))
            important = {t["frame"] for t in triggers.values()}
            before = 0
            for c in cells:
                if c.time is None or c.time >= start or c.frame in important:
                    break
                before += 1
            self._remove(cells[:before])
            cells = cells[before:]
            if (not final and not (pressure and len(cells) >= self._max_frames)
                    and self._edge <= min(cap, end + self._pre) + _JOIN_SEC):
                self._trim_images(cells, important, end)
                break
            count = 0
            for c in cells:
                if c.time is not None and c.time > end and c.frame > max(important):
                    break
                count += 1
            selected = cells[:count]
            self._archive.save(selected, list(triggers.values()))
            self._remove(selected)

    def _run(self):
        try:
            while not self._archive.full:
                with self._cv:
                    while not self._queue and not self._closing:
                        self._cv.wait()
                    if not self._queue:
                        break
                    event = self._queue.popleft()
                self._accept(*event)
                del event
                if self._edge - self._checked >= .2:
                    self._sweep(False)
            self._sweep(True)
        except Exception:
            # A storage or observation failure must never halt control.
            self._errors += 1
            self._archive.full = True
        finally:
            self._cells.clear()
            with self._cv:
                self._queue.clear()
                self._reserved = 0
