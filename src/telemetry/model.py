"""One event model for a live worker and an offline sequence of frozen rows."""
from __future__ import annotations

from collections import deque

from src.version import __version__
from .metrics import Metrics, WINDOWS
from .supply_watch import SupplyWatch
from .schema import (EVENTS, MODES, PROFILES, SCHEMA, STATES, clean_row,
                     clean_timing, code, number)

EVENT_LIMIT = 96
CONTEXT_FRAMES = 24


def _detail(row):
    return clean_row(row, detail=True)


class RunModel:
    """Single writer. The observer never borrows the actuator's mutable row."""

    def __init__(self, *, run_id, console_id, segment_id, profile, mode, execute,
                 started, version=__version__):
        self.identity = dict(schema=SCHEMA, run_id=run_id, console_id=console_id,
                             segment_id=segment_id, profile=code(profile, PROFILES),
                             mode=code(mode, MODES), execute=execute is True, version=version)
        self.started = started
        self.metrics = Metrics(started=started, execute=execute)
        self.seq = 0
        self.events = deque(maxlen=EVENT_LIMIT)
        self.history = deque(maxlen=CONTEXT_FRAMES)
        self.last = {}
        self.last_at = {}
        self.state = "starting"
        self._metrics_end = None
        self.stop_reason = None
        self.wait_reason = None
        self.last_frame_at = None
        self.last_capture_at = None
        self.dropped = 0
        self._late = False
        self._focused = None
        self._has_position = None
        self._thresholds = {}
        self._last_vital_frame = -1
        self.notice = None
        self._reset_vitals()
        self._record("starting", started, {})

    def _record(self, kind, at, row):
        self.seq += 1
        item = dict(seq=self.seq, kind=kind, elapsed_sec=round(max(0, at - self.started), 4),
                    **_detail(row))
        # Stop frames can be rejected before an intent exists. Do not borrow
        # the preceding decision's HP, position or action to fill in that gap.
        self.events.append(item)

    def _latest(self, kind, at, row):
        if at >= self.last_at.get(kind, -1):
            self.last[kind] = _detail(row)
            self.last_at[kind] = at

    def _reset_vitals(self):
        self._watch = SupplyWatch()
        self._low = None
        self._continuous = False
        self._requested = None

    def _configure_vitals(self, kind, row):
        if kind in ("manual", "observation_gap", "await_focus", "waiting"):
            self._reset_vitals()
            self._has_position = None
            if kind == "observation_gap":
                self._thresholds.clear()
        if kind in ("running", "settings_applied"):
            for key in ("hp_pct", "mp_pct"):
                if key in row:
                    value = number(row[key], high=100)
                    if value != self._thresholds.get(key):
                        self._watch = SupplyWatch()
                        if key == "hp_pct":
                            # A threshold edit cannot establish a recovery.
                            self._low = None
                        if value is None:
                            self._thresholds.pop(key, None)
                        else:
                            self._thresholds[key] = value

    def _vitals(self, kind, at, row):
        if self._focused is False or self.state in ("stopping", "waiting"):
            return
        frame = row.get("frame")
        if frame is not None:
            if frame <= self._last_vital_frame:
                return
            self._last_vital_frame = frame
        hp, threshold = row.get("hp"), self._thresholds.get("hp_pct")
        self._notices(self._watch.observe(row, at, self._thresholds), at)
        if hp is None or threshold is None:
            self._continuous = False
        else:
            low = hp < threshold
            if low and self._low is not True:
                self._record("health_low", at, {**row, **self._thresholds})
            elif not low and self._low and self._continuous:
                self._record("health_recovered", at, {**row, **self._thresholds})
            self._low, self._continuous = low, True
        if kind == "decision":
            request = row.get("supply") or row.get("action")
            if request not in ("potion_hp", "potion_mp"):
                request = None
            if request and request != self._requested:
                self._record("supply_requested", at, {**row, **self._thresholds, "supply": request})
            self._requested = request

    def _notices(self, items, at):
        for kind, fields in items:
            self._record(kind, at, fields)
            if self.notice:
                try:
                    self.notice("supply_notice", code=kind, **_detail(fields))
                except Exception:
                    self.notice = None

    def accept(self, kind, at, values=None):
        if self.state == "stopped" or (self.state == "stopping" and kind != "stopped"):
            return
        if kind == "capture":
            self.metrics.capture(at)
            self.last_capture_at = max(at, self.last_capture_at or 0)
            return
        row = clean_row(values, internal=True)
        if kind in ("decision", "sample"):
            frame_at = row.get("time", at)
            self.last_frame_at = max(frame_at, self.last_frame_at or 0)
            # A finalized journal row can also contain the later receipt.
            # In particular a supply_requested event cannot attest to a press.
            for key in ("sent", "execute_at", "execute_done", "press_time", "attack_press_time",
                        "jump_press_time", "attack_pressed", "jump_pressed", "supply_pressed", "supply_press_time"):
                row.pop(key, None)
            if "localization" not in row and isinstance(values, dict) and "position" in values:
                row["has_position"] = "position" in row
            self._vitals(kind, at, row)
            if kind == "decision":
                self.metrics.decision(row, at)
                late = row.get("reason") == "late_scan"
                if late != self._late:
                    self._record("late_scan" if late else "scan_recovered", at, row)
                    self._late = late
                # Keep the original intent separate even when the receipt
                # beats its notification across the two producer threads.
                self.history.append(dict(kind=kind, elapsed_sec=round(max(0, at-self.started), 4),
                                         **_detail(row)))
            else:
                self.metrics.effectiveness.accept(kind, at, row)
            if "has_position" in row:
                found = row["has_position"]
                if self._has_position is not None and self._has_position != found:
                    self._record("position_recovered" if found else "position_lost", at, row)
                self._has_position = found
            self._latest(kind, at, row)
        elif kind == "execution":
            self.metrics.execution(row, at)
            self._latest(kind, at, row)
            sent = row.get("sent", "")
            outcome = sent.removeprefix("dry_")
            if outcome in ("supply_discarded", "supply_cooldown", "discarded", "potion_hp", "potion_mp", "await_fresh"):
                self._record(outcome, at, row)
            if self.identity["execute"] and self._focused is not False:
                self._notices(self._watch.execution(row, at), at)
            self.history.append(dict(kind=kind, elapsed_sec=round(max(0, at-self.started), 4),
                                     **_detail(row)))
        elif kind in EVENTS:
            if kind == "waiting":
                self.wait_reason = row.get("reason", "unknown")
                self.last_frame_at = None
                self.last.clear()
                self.last_at.clear()
            if kind == "resumed" and self.state == "waiting":
                self.wait_reason = None
                self.state = "running"
                self.last_frame_at = None
                self.last.clear()
                self.last_at.clear()
            if kind in STATES:
                if self.state == "stopping" and kind != "stopped":
                    return
                if kind == "running" and self.state != "running" and not self.last:
                    self.metrics = Metrics(started=at, execute=self.identity["execute"])
                self.state = kind
                if kind in ("stopping", "stopped"):
                    if self._metrics_end is None:
                        self._metrics_end = at
                    self.stop_reason = row.get("reason", self.stop_reason or "unknown")
            if kind == "manual" and "focused" in row:
                if self._focused == row["focused"]:
                    return
                self._focused = row["focused"]
                if not self._focused:
                    self.last_frame_at = None
            self._configure_vitals(kind, row)
            self.metrics.effectiveness.accept(kind, at, row)
            self._record(kind, at, row)

    def dropped_observations(self, count, at):
        if count > self.dropped:
            self.dropped = count
            if self.state != "stopped":
                self.accept("observation_gap", at)

    def stop(self, reason, at, stop_timing=None):
        fields = {}
        if isinstance(stop_timing, dict):
            fields.update(clean_row(stop_timing))
            if "timing" not in fields:
                fields["timing"] = clean_timing(stop_timing)
        fields["reason"] = reason
        self.accept("stopped", at, fields)

    def snapshot(self, now, wall_time):
        def age(t):
            return None if t is None else round(max(0, now - t) * 1000, 2)

        # Archiving the recording can take longer than the shortest window.
        # Keep status age live, but freeze both metrics streams at loop exit.
        end = now if self._metrics_end is None else self._metrics_end
        return dict(**self.identity, state=self.state, reason=self.wait_reason if self.state == "waiting" else self.stop_reason,
                    written_at=wall_time, elapsed_sec=round(max(0, now - self.started), 4),
                    frame_age_ms=age(self.last_frame_at), capture_age_ms=age(self.last_capture_at),
                    decision_age_ms=age(self.last_at.get("decision")),
                    execution_age_ms=age(self.last_at.get("execution")),
                    focused=self._focused, last=dict(self.last), seq=self.seq, dropped=self.dropped,
                    metrics={str(w): self.metrics.summary(end, w) for w in WINDOWS},
                    total=self.metrics.summary(end), events=list(self.events), history=list(self.history))
