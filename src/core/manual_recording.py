"""Offline-compatible, bounded recording of safe frames from manual assist."""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
from queue import Queue
from shutil import disk_usage
from threading import Lock, Thread

from src.core.patrol_images import TailImages, TrialImages
from src.version import __version__
from tools.patrol_journal import PatrolJournal, ROWS_STORAGE_FORMAT


class _ManualImages(TailImages):
    """Use the existing tail and strike selector, deferring all JPEG work."""

    def __init__(self, output, mode, cfg, enqueue):
        super().__init__(output, mode != "full", cfg)
        self.enqueue = enqueue

    def write(self, name, image):
        # Non-contiguous frames need an explicit index for the chapter viewer.
        meta = None
        if name.startswith(("strike_", "tail_")):
            index = int(name.rsplit("_", 1)[1].split(".")[0])
            at = next(t for i, t, _ in self.tail if i == index)
            meta = dict(frame=index, time=at, file=name)
        self.enqueue(name, image, meta)


class ManualRecording:
    """One capture producer and one JPEG writer. No input or window access.

    The capture owner must hand off completed, immutable frame buffers. The
    journal retains timestamps and receipts even if a JPEG has to be dropped.
    """

    def __init__(self, output: Path, *, mode: str, profile: str, job: str,
                 character: str, execute: bool, started: float, image_cfg=None,
                 on_error=None, queue_size=8):
        if mode not in ("full", "final_only", "final_tail", "strikes"):
            raise ValueError("Invalid manual recording mode")
        if mode == "strikes" and not execute:
            raise ValueError("Strike samples require execution")
        if type(queue_size) is not int or queue_size < 1:
            raise ValueError("Invalid manual recording queue size")
        if mode in ("full", "final_only"):
            image_cfg = dict(tail_frames=0, tail_sec=0)
        elif image_cfg is None:
            from src.core.config import config
            from src.decision.v112 import settings
            image_cfg = settings(config.profile_data(profile))

        self.output = Path(output)
        self.mode = mode
        self._header = dict(version=__version__, profile=profile, job=job, character=character,
                            scene="manual", manual=True, floor_strategy="manual",
                            record_mode=mode, strike_samples=mode == "strikes", start=started)
        self._permission = "execute" if execute else "read_only"
        self._on_error = on_error
        self._error_lock = Lock()
        self._errors = []
        self._captured = self._saved = self._dropped = self._write_failures = 0
        self._index = OrderedDict()
        self._final = None
        self._result = None
        self._queue = Queue(queue_size + 1)  # Reserve one slot for the end marker.
        self._images = _ManualImages(self.output, mode, image_cfg, self._enqueue)
        self._journal = PatrolJournal(
            self.output, include_jump_combo=True, on_error=self._error,
            strike_samples=self._images.strikes if mode == "strikes" else None,
        )
        self.output.mkdir(parents=True, exist_ok=False)
        self._worker = Thread(target=self._write_loop, name="ManualRecording", daemon=True)
        self._worker.start()

    def _error(self, exc):
        message = str(exc) or type(exc).__name__
        with self._error_lock:
            first = not self._errors
            if len(self._errors) < 4 and message not in self._errors:
                self._errors.append(message)
        if first and self._on_error:
            try:
                self._on_error(message)
            except Exception:
                pass  # A broken feedback channel must not affect input.

    def _enqueue(self, name, image, meta):
        # One producer. Between qsize and put only the consumer can remove work.
        if self._queue.qsize() >= self._queue.maxsize - 1:
            self._dropped += 1
        else:
            self._queue.put_nowait((name, image, meta))

    def _save(self, name, image, meta=None):
        # After a disk failure retain the lightweight journal but stop spending
        # time encoding and retrying every incoming frame.
        if self._write_failures:
            self._write_failures += 1
            return
        try:
            if self._saved % 8 == 0 and disk_usage(self.output).free < image.nbytes * 16:
                raise OSError("Low disk space")
            TrialImages.write(self._images, name, image)
            self._saved += 1
            if meta:
                self._index[meta["frame"]] = meta
                if len(self._index) > 8191:  # Reserve one of 8192 slots for final.jpg.
                    self._index.popitem(last=False)
            if name == "final.jpg":
                self._final = self._images.latest[0]
        except Exception as exc:
            self._write_failures += 1
            self._error(exc)

    def _write_loop(self):
        while True:
            item = self._queue.get()
            if item is None:
                break
            self._save(*item)
        # No more offers. Flush late strike evidence and the final frame on
        # this same worker without routing a long shutdown tail into the queue.
        self._images.enqueue = self._save
        try:
            self._images.finish()
            if self.mode in ("final_tail", "strikes") and self._reason not in (
                    "global_stop", "paused", "closed", "requested"):
                self._images.dump(self._reason)
        except Exception as exc:
            self._error(exc)

    def offer(self, row: dict, frame):
        """Enqueue no more than queue_size outstanding frames. Never wait on disk."""
        if self._result is not None:
            return
        try:
            row = dict(row)
            idx, at = row["frame"], row["time"]
            if type(idx) is not int or idx < 1:
                raise ValueError("Invalid manual frame index")
            self._captured += 1
            self._images.capture(idx, frame, at)
            if self.mode == "strikes":
                actions = row.get("actions") or [row]
                attack = next((a for a in reversed(actions)
                               if a.get("sent") in ("macro_normal", "macro_high", "attack")), None)
                if attack:
                    press = attack.get("press_time")
                    self._images.strikes.append((row, at if press is None else press))
            self._images.record(idx, frame)
            self._journal.append(row)
        except Exception as exc:
            self._error(exc)

    def finish(self, reason: str, ended: float, *, pending_actions=()) -> dict:
        """Call after releasing input. Preserve unpaired receipts without making up frames."""
        if self._result is not None:
            return dict(self._result)
        self._reason = reason
        self._queue.put_nowait(None)
        self._worker.join(timeout=10)
        if self._worker.is_alive():
            self._error("Manual recording writer timed out")
        dropped = self._dropped + self._write_failures
        rows = 0
        try:
            journal = self._journal.finish()
            rows = journal["persisted_rows"]
            for error in journal["errors"]:
                self._error(error)
            stats = dict(self._journal.stats, sent=self._journal.sent, mode=self._permission,
                         captured=self._captured, saved=self._saved, unsaved=dropped,
                         stop=reason, final_frame=self._final, final_only=self.mode != "full")
            tail = [self._index[i] for i in sorted(self._index) if i != self._final]
            manifest = dict(self._header, stats=stats, end=ended, errors=self._errors, tail=tail,
                            rows=[], row_shards=self._journal.shards, rows_storage=ROWS_STORAGE_FORMAT,
                            row_count=rows, journal=journal, unlimited=True,
                            pending_actions=list(pending_actions))
            path = self.output / "trial.json"
            temp = path.with_suffix(".json.tmp")
            temp.write_text(json.dumps(manifest, allow_nan=False), encoding="utf-8")
            temp.replace(path)
        except Exception as exc:
            self._error(exc)
        self._result = dict(mode=self.mode, captured=self._captured, saved=self._saved,
                            dropped=dropped, failed=bool(self._errors),
                            errors=list(self._errors), final_frame=self._final, rows=rows)
        return dict(self._result)
