"""Best-effort producer, deliberately independent of the GUI interlock."""
from __future__ import annotations

import os
from queue import Empty, Queue
from threading import Thread
from time import monotonic, sleep, time
from uuid import uuid4

from . import storage
from .model import RunModel
from .schema import RUN_ID, clean_row, clean_timing


class Observation:
    """Observe a run without allowing disk, monitor or protocol errors to stop it."""

    def __init__(self, *, profile, mode, execute, enabled=True, capacity=1024):
        self.enabled = enabled and os.environ.get("MAPLEAP_TELEMETRY", "1") != "0"
        self._settings = profile, mode, execute
        self._thread = None
        self._queue = Queue(maxsize=capacity)
        self._terminal = None
        self.dropped = 0
        self.retries = 0
        self.run_id = None
        self.notice = None
        self.accounting = None

    def prepare_accounting(self, profile, *, requested=False):
        """Load the optional reader before acquiring the first actionable frame."""
        flag = os.environ.get("MAPLEAP_EFFICIENCY")
        if flag != "0" and (flag == "1" or requested):
            try:
                from src.earnings.session import reader_for
                return reader_for(self._settings[0], profile)
            except Exception:
                return None

    def start_accounting(self, profile, observer, *, started=None, requested=False,
                         reader=None, character_id=None):
        """Optional HUD accounting has independent lifetime and permissions."""
        flag = os.environ.get("MAPLEAP_EFFICIENCY")
        if flag == "0" or not (flag == "1" or requested) or self.accounting is not None:
            return
        try:
            from src.earnings.session import RunAccounting
            from src.earnings.history import directory
            selection, mode, execute = self._settings
            self.accounting = RunAccounting(selection, profile, mode, execute, observer=observer,
                                            started=started, run_id=self.run_id, root=directory(),
                                            reader=reader, character_id=character_id)
            return self.accounting
        except Exception:
            self.accounting = None

    def end_accounting(self, at=None):
        if self.accounting is not None:
            try:
                return self.accounting.finish(at)
            except Exception:
                return None

    def __enter__(self):
        if self.enabled:
            try:
                self.run_id = uuid4().hex
                parent = os.environ.get("MAPLEAP_CONSOLE_ID", "")
                segment = os.environ.get("MAPLEAP_SEGMENT_ID", "")
                self._console = parent if RUN_ID.fullmatch(parent) else self.run_id
                self._segment = int(segment) if segment.isdecimal() and len(segment) < 10 else 1
                self._started = monotonic()
                self._thread = Thread(target=self._worker, daemon=True, name="MapleAP-Observer")
                self._thread.start()
            except Exception:
                self._thread = None
                self.enabled = False
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._terminal is None:
            # Never copy error text, launch arguments or character identity.
            self.finish("error" if exc_type else "finished")
        if self._thread is not None:
            try:
                # Only after the run has released input and returned control.
                self._thread.join(timeout=.25)
            except RuntimeError:
                pass

    def _send(self, kind, values=None):
        if not self.enabled or self._terminal is not None:
            return
        try:
            at = monotonic()
            # Values are copied before returning to the producer. A mutable
            # executor row, image or screenshot handle never enters the queue.
            row = None if values is None else clean_row(values, internal=True)
            if row is not None and "position" in values and "position" not in row:
                row["position"] = None
            self._queue.put_nowait((kind, at, row))
        except Exception:
            self.dropped += 1

    def capture(self):
        self._send("capture")

    def decision(self, row):
        if self.accounting is not None:
            self.accounting.accept("decision", row)
        self._send("decision", row)

    def execution(self, row):
        if self.accounting is not None:
            self.accounting.accept("execution", row)
        self._send("execution", row)

    def sample(self, row):
        self._send("sample", row)

    def event(self, kind, **fields):
        self._send(kind, fields)

    def finish(self, reason, *, stop_timing=None):
        if self._terminal is not None:
            return
        self.end_accounting()
        if not self.enabled:
            self._terminal = (reason, monotonic(), {})
            return
        try:
            details = clean_row(stop_timing)
            if isinstance(stop_timing, dict) and "timing" not in details:
                details["timing"] = clean_timing(stop_timing)
        except Exception:
            details = {}
        # Reserve a slot outside the bounded queue for the terminal packet.
        self._terminal = (reason, monotonic(), details)
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass

    def _worker(self):
        try:
            directory = storage.observation_dir()
            storage.prepare(directory)
            profile, mode, execute = self._settings
            model = RunModel(run_id=self.run_id, console_id=self._console, segment_id=self._segment,
                             profile=profile, mode=mode, execute=execute, started=self._started)
            self._consume(model, directory)
        except Exception:
            # Even an unusable directory or a model fault cannot trip the
            # actuator. Readers see the previous snapshot become stale.
            self.enabled = False

    def _consume(self, model, directory):
        last_write = 0.0
        last_seq = -1
        while True:
            now = monotonic()
            model.dropped_observations(self.dropped, now)
            final = self._terminal is not None and self._queue.empty()
            if final:
                model.stop(*self._terminal)
            # Coalesce bursts. A quiet run publishes twice per second, even
            # while waiting for focus. New events need not wait half a second.
            interval = .08 if model.seq != last_seq else .5
            if final or now >= last_write + interval:
                attempts = 3 if final else 1
                for attempt in range(attempts):
                    try:
                        snapshot = model.snapshot(now, time())
                        if self.accounting is not None and self.accounting.report is not None:
                            from src.earnings.report import clean_report
                            snapshot["efficiency"] = clean_report(self.accounting.report, public=True)
                        storage.write(directory, snapshot)
                        last_seq = model.seq
                        break
                    except OSError:
                        self.retries += 1
                        if attempt + 1 < attempts:
                            sleep(.015 * (attempt + 1))
                last_write = now
                if final:
                    return
            try:
                item = self._queue.get(timeout=min(.15, max(.001, last_write + interval - now)))
            except Empty:
                continue
            if item is not None:
                try:
                    model.notice = self.notice
                    model.accept(*item)
                except Exception:
                    self.dropped += 1


def observe_run(*, profile, mode, execute, enabled=True):
    return Observation(profile=profile, mode=mode, execute=execute, enabled=enabled)
