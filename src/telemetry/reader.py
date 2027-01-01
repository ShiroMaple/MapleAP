"""Read-only monitoring API. The MCP boundary accepts opaque ids, never paths."""
from __future__ import annotations

import asyncio
from time import time

from . import storage
from .effectiveness import clean_effectiveness
from .metrics import COUNTERS, STAGES, WINDOWS
from .model import EVENT_LIMIT, CONTEXT_FRAMES
from .schema import (EVENTS, MODES, PROFILES, RUN_ID, STATES, VERSION, clean_row,
                     code, number)

# Observation freshness only. The game uses its own independent safety checks.
STALE_SEC = 2.0
DISCONNECTED_SEC = 8.0


def _natural(value):
    return value if type(value) is int and 0 <= value <= 2**53-1 else 0


def _dict(obj):
    return obj if isinstance(obj, dict) else {}


def _id(value):
    return value if type(value) is str and RUN_ID.fullmatch(value) else None


def _summary(data):
    # Re-apply a positive schema at the read boundary as well. A local file
    # must not become a way to inject text, a URI, or an instruction into an agent.
    data = _dict(data)
    result = {key: _natural(data.get(key)) for key in COUNTERS}
    for key in ("coverage_sec", "capture_hz", "decision_hz", "window_sec"):
        result[key] = number(data.get(key))
    result["truncated"] = data.get("truncated") is True
    result["effectiveness"] = clean_effectiveness(data.get("effectiveness"))
    result["stages"] = {
        key: {field: number(stage.get(field)) for field in ("n", "sampled", "p50", "p95", "p99", "max")}
        for key, stage in _dict(data.get("stages")).items() if key in STAGES and isinstance(stage, dict)
    }
    return result


def _context(blob, key):
    history = key == "history"
    allowed = {"decision", "execution"} if history else EVENTS
    limit = CONTEXT_FRAMES if history else EVENT_LIMIT
    items = blob.get(key)
    result = []
    if isinstance(items, list):
        for item in items[-limit:]:
            if not isinstance(item, dict):
                continue
            event = clean_row(item, detail=True)
            event["kind"] = code(item.get("kind"), allowed)
            event["elapsed_sec"] = number(item.get("elapsed_sec"))
            if not history:
                event["seq"] = _natural(item.get("seq"))
            result.append(event)
    return result


def _status(blob, now):
    timestamp = number(blob.get("written_at"))
    if timestamp is None or now - timestamp > storage.RETENTION_SEC:
        return None
    state = code(blob.get("state"), STATES)
    age = now - timestamp
    status = state
    if state != "stopped":
        if age < -1 or age > DISCONNECTED_SEC or state == "unknown":
            status = "disconnected"
        elif age > STALE_SEC:
            status = "stale"
    version = blob.get("version")
    out = dict(status=status, state=state, run_id=_id(blob.get("run_id")),
               console_id=_id(blob.get("console_id")), segment_id=_natural(blob.get("segment_id")),
               version=version if isinstance(version, str) and VERSION.fullmatch(version) else "unknown",
               profile=code(blob.get("profile"), PROFILES), mode=code(blob.get("mode"), MODES),
               execute=blob.get("execute") is True, reason=code(blob["reason"]) if blob.get("reason") else None,
               elapsed_sec=number(blob.get("elapsed_sec")), snapshot_age_ms=round(1000 * max(0, age)),
               seq=_natural(blob.get("seq")), dropped=_natural(blob.get("dropped")),
               focused=blob.get("focused") if type(blob.get("focused")) is bool else None)
    for key in ("capture_age_ms", "frame_age_ms", "decision_age_ms", "execution_age_ms"):
        value = number(blob.get(key))
        out[key] = None if value is None else round(value + (0 if state == "stopped" else max(0, age)*1000), 2)
    for kind in ("sample", "decision", "execution"):
        row = _dict(blob.get("last")).get(kind)
        out[kind] = clean_row(row, detail=True) if isinstance(row, dict) else None
    latest = out["sample"] or out["decision"] or {}
    out["hp"] = latest.get("hp")
    out["mp"] = latest.get("mp")
    out["terminal"] = None
    if state in ("stopping", "stopped"):
        terminal = next((event for event in reversed(_context(blob, "events"))
                         if event["kind"] in ("stopping", "stopped")), None)
        out["terminal"] = terminal
        if terminal and terminal.get("status") in ("health_low", "health_unreadable"):
            # The stop frame may never have produced a decision. Keep the
            # last successful decision intact, but do not call its HP current.
            out["hp"] = terminal.get("hp") if terminal["status"] == "health_low" else None
    out["hp_valid"] = out["hp"] is not None
    out["mp_valid"] = out["mp"] is not None
    out["readings_current"] = (status == "running" and out["focused"] is not False
                               and out["frame_age_ms"] is not None
                               and out["frame_age_ms"] <= STALE_SEC * 1000)
    return out


class Monitor:
    """Instances have no global cursor. Parallel consumers cannot drain each other."""

    def __init__(self, directory=None, *, clock=time):
        self.directory = directory if directory is not None else storage.observation_dir()
        self.clock = clock

    def _read(self, run_id):
        now = self.clock()
        blob = storage.read(self.directory, run_id)
        status = _status(blob, now) if blob else None
        return (status, blob) if status else ({"status": "not_found"}, None)

    def _select(self, run_id):
        if run_id is not None:
            return self._read(run_id)
        # File modification time can lag the handoff. A previous observer
        # may flush after the new segment, or crash before publishing a stop.
        # Order only within the same console. Missing or equal ordinals
        # cannot establish that a different run has actually ended.
        candidates = []
        newest = {}
        recent = storage.recent(self.directory, self.clock())
        cutoff = None
        for stamp, uid in recent:
            if cutoff is not None and stamp < cutoff:
                break
            state, data = self._read(uid)
            if data is None:
                continue
            if cutoff is None:
                # Also resolve the last handoff after all workers are gone.
                cutoff = min(stamp, self.clock()) - DISCONNECTED_SEC
            console, segment = state["console_id"], state["segment_id"]
            if console and segment:
                newest[console] = max(newest.get(console, 0), segment)
            candidates.append((state, data))
            if len(candidates) >= 64:
                break
        current = [(state, data) for state, data in candidates
                   if not state["segment_id"]
                   or state["segment_id"] >= newest.get(state["console_id"], 0)]
        choices = [(state, data) for state, data in current
                   if state["status"] not in ("disconnected", "stopped")][:20]
        if len(choices) == 1:
            return choices[0]
        if len(choices) > 1:
            visible = ("run_id", "console_id", "segment_id", "mode", "profile", "status", "version", "execute")
            return dict(status="select_run", runs=[{k: item[k] for k in visible}
                                                    for item, _ in choices]), None
        return current[0] if current else ({"status": "idle"}, None)

    def get_status(self, run_id=None):
        return self._select(run_id)[0]

    def get_metrics(self, run_id=None, window_sec=30):
        if type(window_sec) is not int or window_sec not in WINDOWS:
            return {"status": "invalid_window"}
        state, data = self._select(run_id)
        if not data:
            return state
        window = _dict(data.get("metrics")).get(str(window_sec))
        result = dict(status=state["status"], run_id=state["run_id"], seq=state["seq"],
                      dropped=state["dropped"], snapshot_age_ms=state["snapshot_age_ms"],
                      window=_summary(window), total=_summary(data.get("total")))
        if "efficiency" in data:
            from src.earnings.report import clean_report
            report = clean_report(data["efficiency"], public=True)
            if (report and report["id"] == state["run_id"] and report["profile"] == state["profile"]
                    and report["mode"] == state["mode"] and report["execute"] is state["execute"]):
                result["efficiency"] = report
        return result

    def explain_event(self, run_id, seq):
        state, data = self._read(run_id)
        if not data:
            return state
        if not _natural(seq):
            return {"status": "invalid_seq"}
        events = _context(data, "events")
        index = next((i for i, event in enumerate(events) if event["seq"] == seq), None)
        if index is None:
            return dict(status="event_expired" if seq <= state["seq"] else "not_yet",
                        run_id=run_id, latest_seq=state["seq"])
        event = events[index]
        at = event["elapsed_sec"]
        context = [point for point in _context(data, "history")
                   if at is not None and point["elapsed_sec"] is not None
                   and abs(point["elapsed_sec"] - at) <= 1]
        return dict(status=state["status"], run_id=run_id, segment_id=state["segment_id"],
                    execute=state["execute"], event=event, before=events[max(0, index-2):index],
                    after=events[index+1:index+3], nearby_rows=context, dropped=state["dropped"],
                    context_available=bool(context))

    def _events(self, run_id, after_seq, limit):
        state, data = self._read(run_id)
        if not data:
            return state
        latest = state["seq"]
        events = _context(data, "events")
        first = events[0]["seq"] if events else latest + 1
        if after_seq > latest:
            return dict(status="invalid_cursor", latest_seq=latest, run_id=run_id)
        records = [item for item in events if item["seq"] > after_seq][:limit]
        cursor = records[-1]["seq"] if records else after_seq
        return dict(status=state["status"], run_id=run_id, events=records, next_seq=cursor,
                    latest_seq=latest, more=cursor < latest, dropped=state["dropped"],
                    gap=max(0, first - after_seq - 1), timed_out=False)

    async def wait_events(self, run_id, after_seq=0, timeout_sec=10.0, limit=20):
        if (type(after_seq) is not int or not 0 <= after_seq <= 2**53-1
                or type(limit) is not int or not 1 <= limit <= 50 or number(timeout_sec, high=30) is None):
            return {"status": "invalid_arguments"}
        loop = asyncio.get_running_loop()
        until = loop.time() + timeout_sec
        while True:
            batch = await asyncio.to_thread(self._events, run_id, after_seq, limit)
            if (batch.get("events") or batch.get("gap")
                    or batch["status"] not in ("starting", "await_focus", "warmup", "bounds", "running", "waiting", "stopping")):
                return batch
            remaining = until - loop.time()
            if remaining <= 0:
                batch["timed_out"] = True
                return batch
            await asyncio.sleep(min(.1, remaining))
