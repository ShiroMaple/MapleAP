"""Non-authoritative run accounting with one replaceable slot of native HUD crops."""
from __future__ import annotations

from collections import deque
from threading import Condition, Thread
from time import monotonic, perf_counter, time
from uuid import uuid4

import numpy as np

from src.telemetry.combat_review import CombatReview
from src.version import __version__
from . import earnings_config
from .activity import Activity
from .history import save_report
from .ledger import EarningsLedger
from .reader import EarningsReader
from .report import clean_report, role_key


def reader_for(selection, profile):
    cfg = earnings_config(selection, profile)
    if cfg is None:
        return EarningsReader(None)
    from .wallet import load_wallet
    return EarningsReader(cfg, wallet=load_wallet(profile))


class RunAccounting:
    """The main loop never waits for image reading, formatting, GUI or disk."""

    def __init__(self, selection, profile, mode, execute, *, observer=None, run_id=None,
                 root=None, clock=monotonic, started=None, interval=2., reader=None, character_id=None):
        self.identity = dict(schema=1, id=run_id or uuid4().hex, profile=selection, mode=mode,
                             version=__version__, execute=execute is True, started_at=time())
        loadout = profile.get("loadout")
        character = loadout.get("character") if isinstance(loadout, dict) else None
        if character_id is None and isinstance(character, dict):
            character_id = character.get("character")
        self.identity["role_key"] = role_key(selection, character_id)
        self.reader = reader if reader is not None else reader_for(selection, profile)
        self.combat = CombatReview.from_profile(profile, execute=execute, capacity=0)
        self.activity = Activity(execute=execute)
        self.clock = clock
        self.started = clock() if started is None else started
        self.root = root
        self.ledger = EarningsLedger()
        self.ledger.resume(self.started)
        if mode == "manual":
            self.ledger.pause(self.started)
        self.interval = max(.2, float(interval))
        self.observer = observer
        self.stats = dict(enabled=self.reader.enabled, prepared=0, reads=0, reused=0, skipped_busy=0,
                          skipped_load=0, skipped_shape=0, errors=0, bytes_copied=0, report_count=0,
                          prepare_max_ms=0., read_max_ms=0.)
        self._prepare_ms = self._read_ms = 0.
        self._last_crops = self._values = None
        self._next = 0.
        self._slot = None
        self._focus = deque(maxlen=32)
        self._condition = Condition()
        self._closing = None
        self.report = None
        self.saved = False
        self._worker = Thread(target=self._run, name="MapleAP-Efficiency", daemon=True)
        self._worker.start()

    def accept(self, kind, row):
        if self._closing is None:
            try:
                self.combat.accept(kind, row)
                self.activity.accept(kind, row)
            except Exception:
                self.stats["errors"] += 1

    def focus(self, focused, at):
        if self._closing is not None:
            return
        if not focused:
            self.activity.accept("observation_gap", {})
        with self._condition:
            self._focus.append((max(self.started, at), focused))
            if not focused:
                self._slot = None
            self._next = 0.
            self._condition.notify()

    def offer(self, frame, at, load=0):
        if self._closing is not None or not self.reader.enabled or at < self._next:
            return
        if load >= 2:
            self._next = at+self.interval
            self.stats["skipped_load"] += 1
            return
        self._next = at + self.interval*(2 if load else 1)
        try:
            tick = perf_counter()
            fields = self.reader.prepare(frame)
            if fields is None:
                self.stats["skipped_shape"] += 1
                return
            if not self._condition.acquire(False):
                self.stats["skipped_busy"] += 1
                return
            try:
                if self._closing is not None:
                    return
                if self._slot is not None:
                    self.stats["skipped_busy"] += 1
                self._slot = max(self.started, at), fields
                self.stats["prepared"] += 1
                self.stats["bytes_copied"] += sum(field.nbytes for field in fields)
                cost = (perf_counter()-tick)*1000
                self._prepare_ms += cost
                self.stats["prepare_max_ms"] = max(self.stats["prepare_max_ms"], cost)
                self._condition.notify()
            finally:
                self._condition.release()
        except Exception:
            self.stats["errors"] += 1

    def _observe(self, at, fields):
        tick = perf_counter()
        if (self._last_crops is not None
                and all(np.array_equal(a, b) for a, b in zip(fields, self._last_crops))):
            self.stats["reused"] += 1
        else:
            self._values = self.reader.read(fields)
            self._last_crops = fields
            self.stats["reads"] += 1
        cost = (perf_counter()-tick)*1000
        self._read_ms += cost
        self.stats["read_max_ms"] = max(self.stats["read_max_ms"], cost)
        # A different acquisition with identical pixels can confirm a reading.
        # Rendering a snapshot cannot.
        self.ledger.observe(at, **self._values)

    def _publish(self, now, *, final=False):
        info = self.combat.finish() if final else self.combat.snapshot()
        self.stats["report_count"] += 1
        metrics = dict(self.stats, prepare_mean_ms=self._prepare_ms / max(1, self.stats["prepared"]),
                       read_mean_ms=self._read_ms / max(1, self.stats["reads"] + self.stats["reused"]))
        metrics["wallet_status"] = getattr(self.reader, "wallet_status", None)
        raw = dict(**self.identity, earnings=self.ledger.snapshot(now), final=final,
                   combat=info["summary"], reader=metrics, activity=self.activity.snapshot())
        report = clean_report(raw)
        if not report:
            return
        self.report = report
        useful = self.identity["mode"] != "preview" or bool(report["earnings"]["quality"]["confirmed"])
        if final and self.root is not None and useful:
            try:
                save_report(self.root, report)
                self.saved = True
            except (OSError, ValueError, TypeError):
                self.stats["errors"] += 1
        if self.observer is not None:
            try:
                self.observer.event("efficiency", report=report, saved=self.saved)
            except Exception:
                self.stats["errors"] += 1

    def _run(self):
        next_publish = self.started
        while True:
            with self._condition:
                if self._closing is None and not self._focus and self._slot is None:
                    self._condition.wait(timeout=min(1., max(.05, next_publish - self.clock())))
                final = self._closing
                slot, self._slot = self._slot, None
                changes = list(self._focus)
                self._focus.clear()
            try:
                for at, active in changes:
                    if active:
                        self.ledger.resume(at)
                    else:
                        self.ledger.pause(at)
                    self._values = self._last_crops = None
                if slot:
                    self._observe(*slot)
                now = self.clock() if final is None else final
                if final is not None or changes or now >= next_publish:
                    next_publish = now + 1.
                    self._publish(now, final=final is not None)
            except Exception:
                self.stats["errors"] += 1
            if final is not None:
                return

    def finish(self, at=None, timeout=.65):
        with self._condition:
            if self._closing is None:
                self._closing = max(self.started, self.clock() if at is None else at)
                self._condition.notify()
        self._worker.join(timeout=timeout)
        return self.report
