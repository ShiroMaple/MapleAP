"""Per-run, read-only activity accounting. No images, control or timing calls.

Time is charged to the preceding decision only between consecutive, timed
observations. The mutually exclusive labels, in priority order, are supply,
recovery, attack, travel, waiting and other. They describe the decision,
including a confirmed attack during a planned wait, not time holding a key.
Target wait is a separate overlapping metric. It uses the monitor's review
labels over eligible intervals with a known non-dry receipt.

Inventory is a later *reported* stock reading. The journal does not store
its OCR timestamp, so a decrease cannot prove who consumed an item.
"""
from __future__ import annotations

from collections import Counter
from copy import copy
from pathlib import Path
from threading import Lock

from src.decision.position_fusion import LOCATED, STATES
from src.telemetry.combat_review import _receipt
from src.telemetry.intent import has_receipt, recorded_intent
from src.telemetry.effectiveness import FOLLOWUP_SEC, JOIN_FRAMES, _review_wait, _stamp
from src.telemetry.metrics import _Reservoir, _SAMPLE_LIMIT, _percentiles, _supply, dose_receipt
from src.telemetry.schema import code, number


_MAX = 2**53 - 1
_RESOURCES = ("hp", "mp")
_BINS = ("combat", "patrol", "supply", "recovery", "wait", "other")
_LATENCY = ("first_press", "hp_request_to_press", "mp_request_to_press")
_RATES = ("located_pct", "late_scan_pct", "wait_pct")
_TOTALS = (
    "decisions", "executions", "duplicates", "late_packets", "interruptions", "missing_frames",
    "unpaired_decisions", "unpaired_receipts", "invalid_time", "conflicts", "unframed",
)
_COUNTS = (
    *_TOTALS, "eligible_frames", "eligible_episodes", "wait_frames", "wait_assessed_frames",
    "position_frames", "located_frames", "scan_frames", "late_scans",
    *(k + "_" + key for k in _RESOURCES
      for key in ("requests", "sent", "stock_compared", "stock_decreased", "consumed")),
    *(k + suffix for k in _LATENCY for suffix in ("_n", "_sampled")),
)
_DURATIONS = (
    "observed_sec", "wait_assessed_sec", "target_wait_sec", *(k + "_sec" for k in _BINS),
    *(k + suffix for k in _LATENCY for suffix in ("_p50_ms", "_p95_ms")),
)
_RECOVERY = frozenset("""
    position_recovery camera_recovery minimap_recovery recovery lost_player lost_position
    position_lost player_missing marker_missing camera_lost plate_pending plate_lost
""".split())
_TRAVEL = frozenset("""
    left right up down move hold_left hold_right hold_up hold_down jump_left jump_right
    grab grab_rope climb climbing patrol explore approach reposition
""".split())


def _natural(value):
    return value if type(value) is int and 0 <= value <= _MAX else None


def clean_activity(data):
    """Projection for untrusted snapshots. No free-form fields or dependencies."""
    if not isinstance(data, dict) or _natural(data.get("version")) != 1:
        return None
    result = {"version": 1}
    result.update((k, _natural(data.get(k))) for k in _COUNTS)
    result.update((k, number(data.get(k))) for k in _DURATIONS)
    result.update((k, number(data.get(k), high=100)) for k in _RATES)
    return result


def _stock(row, key):
    stock = row.get("stock")
    field = "stock_" + key
    if isinstance(stock, dict) and key in stock:
        value = _natural(stock[key])
        if field in row and _natural(row[field]) != value:
            return None
        return value
    return _natural(row.get(field))


def _located(row):
    fix = row.get("localization")
    if isinstance(fix, dict) and isinstance(fix.get("state"), str) and fix["state"] in STATES:
        return fix["state"] in LOCATED
    if "position" not in row:
        flag = row.get("has_position")
        return flag if type(flag) is bool else None
    point = row["position"]
    if point is None:
        return False
    if (isinstance(point, (list, tuple)) and len(point) == 2
            and all(number(v, low=-1e6, high=1e6) is not None for v in point)):
        return True
    return None


def _intent(row):
    """Keep bounded facts only. Ignore finalized or placeholder receipt fields."""
    timing = row.get("timing")
    supply = row.get("supply")
    result = dict(time=number(row.get("time")), action=code(row.get("action")),
                  reason=code(row.get("reason")), supply=code(supply) if type(supply) is str and supply else None,
                  supply_checked="supply" in row, located=_located(row),
                  eligible=row["eligible"] if type(row.get("eligible")) is bool else None,
                  hp=_stock(row, "hp"), mp=_stock(row, "mp"),
                  skipped=(_natural(timing.get("skipped")) or 0) if isinstance(timing, dict) else 0)
    if "decided" in row:
        result["decided"] = number(row["decided"])
    return result


def _execution(row):
    row = dose_receipt(row)
    sent = code(row.get("sent"))
    result = {"sent": sent}
    for key in ("time", "decided", "execute_at", "execute_done", "press_time",
                "jump_press_time", "attack_press_time"):
        if key in row:
            result[key] = number(row[key])
    # Never substitute an earlier jump press for an undocumented attack.
    attack = _receipt(row) if sent != "unknown" and not sent.startswith("dry_") else None
    if attack:
        result["attack"] = attack.time
    return result


def _bin(row, receipt, request):
    action, reason = row["action"], row["reason"]
    if request or receipt.get("sent") in ("potion_hp", "potion_mp"):
        return "supply"
    if reason in _RECOVERY or action in _RECOVERY:
        return "recovery"
    if action == "attack" or "attack" in receipt:
        return "combat"
    if action in _TRAVEL:
        return "patrol"
    if action in ("pause", "wait", "idle", "waiting"):
        return "wait"
    return "other"


def _ratio(count, total):
    return round(100 * count / total, 4) if total else None


class _State:
    def __init__(self, execute):
        self.execute = execute
        self.n = Counter()
        self.samples = {}
        self._reset()

    def _reset(self):
        self.previous_frame = self.previous = self.bucket = self.wait = None
        self.eligible = self.last_attack = None
        self.first_seen = False
        self.doses = {}

    def interrupt(self):
        self.n["interruptions"] += 1
        self._reset()

    def clone(self):
        # Only immutable scalars and tuples are shared with the producer.
        state = copy(self)
        state.n, state.doses, state.samples = self.n.copy(), self.doses.copy(), {}
        for key, old in self.samples.items():
            r = state.samples[key] = copy(old)
            r.sample, r.ordered = old.sample.copy(), old.ordered.copy()
            if old.count + JOIN_FRAMES > _SAMPLE_LIMIT:
                r.random = copy(old.random)
        return state

    def delay(self, key, begin, end):
        if begin is None or end is None or end < begin:
            return
        if key not in self.samples:
            self.samples[key] = _Reservoir()
        self.samples[key].add(round((end - begin) * 1000, 3))

    def _elapsed(self, frame, row):
        """Never bridge a dropped screenshot, clock discontinuity or long silence."""
        n, at = self.n, row["time"]
        missing = max(row["skipped"], frame-self.previous_frame-1 if self.previous_frame else 0)
        invalid = (at is None or self.previous is not None and at <= self.previous
                   or "decided" in row and (row["decided"] is None or at > row["decided"]))
        if invalid:
            n["invalid_time"] += 1
            at = None
        if missing or invalid or self.previous is not None and at - self.previous > FOLLOWUP_SEC:
            n["missing_frames"] += missing
            self.interrupt()
        elif self.previous is not None:
            dt = at - self.previous
            n["observed_sec"] += dt
            n[self.bucket + "_sec"] += dt
            if self.wait is not None:
                n["wait_assessed_sec"] += dt
                if self.wait:
                    n["target_wait_sec"] += dt
        self.previous_frame, self.previous = frame, at
        return at

    def _supply(self, row, receipt, at, request, pressed):
        # One outstanding comparison per resource. A later dose, a restock,
        # or the first decrease closes it. Repeated displays count only once.
        n = self.n
        if row["supply_checked"] or request:
            n["supply_checked"] += 1
        if request:
            n[request + "_requests"] += 1
        for key in _RESOURCES:
            stock = row[key]
            dose = self.doses.get(key)
            if dose and at is not None and at > dose[0]:
                start, baseline, compared = dose
                if at - start > FOLLOWUP_SEC:
                    del self.doses[key]
                elif stock is not None:
                    if not compared:
                        n[key + "_stock_compared"] += 1
                        self.doses[key] = (start, baseline, True)
                    if stock < baseline:
                        n[key + "_stock_decreased"] += 1
                        n[key + "_consumed"] += baseline - stock
                    if stock != baseline:
                        del self.doses[key]
            if receipt.get("sent") != "potion_" + key:
                if request == key and not receipt:
                    # Another request with a missing receipt may have changed
                    # this stock. Do not assign its change to an earlier dose.
                    self.doses.pop(key, None)
                continue
            n[key + "_sent"] += 1
            self.doses.pop(key, None)
            if at is None or pressed is None:
                continue
            if request == key:
                self.delay(key + "_request_to_press", row.get("decided"), pressed)
            if stock is not None and (not dose or at > dose[0]):
                self.doses[key] = (pressed, stock, False)

    def _target(self, row, receipt, at, pressed):
        n = self.n
        if row["eligible"] is not None:
            n["eligible_assessed"] += 1
        self.wait = None
        if row["eligible"]:
            n["eligible_frames"] += 1
            if at is not None and self.eligible is None:
                self.eligible, self.first_seen = at, False
                n["eligible_episodes"] += 1
            if receipt:
                self.wait = _review_wait(row, receipt) not in (None, "unknown")
                n["wait_assessed_frames"] += 1
                if self.wait:
                    n["wait_frames"] += 1
            else:
                # An earlier press during this opportunity cannot be excluded.
                self.first_seen = True
        else:
            self.eligible = None
        if "attack" in receipt:
            if pressed is not None and self.last_attack is not None and pressed <= self.last_attack:
                pressed = None
            self.last_attack = pressed
            if self.eligible is not None and not self.first_seen:
                self.delay("first_press", self.eligible, pressed)
                self.first_seen = True

    def frame(self, frame, pair):
        row, result = pair
        n = self.n
        if result:
            n["executions"] += 1
        receipt = result if (self.execute and result and result["sent"] != "unknown"
                             and not result["sent"].startswith("dry_")) else {}
        if not row:
            if result:
                n["unpaired_receipts"] += 1
            if receipt and row is None:
                # A standalone receipt proves a key, never the request time,
                # an eligible opportunity or the baseline inventory.
                n["actual_receipts"] += 1
                if receipt["sent"] in ("potion_hp", "potion_mp"):
                    n[receipt["sent"][-2:] + "_sent"] += 1
            self.interrupt()
            return
        n["decisions"] += 1
        if not result:
            n["unpaired_decisions"] += 1
        if receipt and any(k in row and k in receipt and row[k] != receipt[k] for k in ("time", "decided")):
            receipt = {}
            n["conflicts"] += 1
        if receipt:
            n["actual_receipts"] += 1
        at = self._elapsed(frame, row)
        if row["located"] is not None:
            n["position_frames"] += 1
            n["located_frames"] += int(row["located"])
        if row["reason"] != "unknown":
            n["scan_frames"] += 1
            n["late_scans"] += int(row["reason"] == "late_scan")
        request = _supply(row)
        self.bucket = _bin(row, receipt, request)
        pressed = None
        key = "attack" if "attack" in receipt else "press_time"
        if at is not None and receipt.get(key) is not None:
            pressed = _stamp({**row, **receipt}, _MAX, key)
        self._supply(row, receipt, at, request, pressed)
        self._target(row, receipt, at, pressed)

    def result(self):
        n = self.n
        result = dict(version=1, **{key: n[key] for key in _TOTALS})
        for group, fields in (
            ("position_frames", ("position_frames", "located_frames")),
            ("scan_frames", ("scan_frames", "late_scans")),
            ("eligible_assessed", ("eligible_frames", "eligible_episodes")),
            ("wait_assessed_frames", ("wait_assessed_frames", "wait_frames")),
        ):
            if n[group]:
                result.update((key, n[key]) for key in fields)
        result["located_pct"] = _ratio(n["located_frames"], n["position_frames"])
        result["late_scan_pct"] = _ratio(n["late_scans"], n["scan_frames"])
        result["wait_pct"] = _ratio(n["target_wait_sec"], n["wait_assessed_sec"])
        for key in _DURATIONS:
            if key.endswith("_sec"):
                base = "wait_assessed_sec" if key in ("wait_assessed_sec", "target_wait_sec") else "observed_sec"
                if n[base]:
                    result[key] = round(n[key], 6)
        for key in _RESOURCES:
            if n["supply_checked"]:
                result[key + "_requests"] = n[key + "_requests"]
            if n["actual_receipts"]:
                result[key + "_sent"] = n[key + "_sent"]
            if n[key + "_stock_compared"]:
                for suffix in ("_stock_compared", "_stock_decreased", "_consumed"):
                    result[key + suffix] = n[key + suffix]
        for key, reservoir in self.samples.items():
            stats = _percentiles(reservoir.ordered, reservoir.count, reservoir.maximum)
            for field in ("n", "sampled", "p50", "p95"):
                result[key + "_" + field + ("_ms" if field.startswith("p") else "")] = stats[field]
        return clean_activity(result)


class Activity:
    """Thread-safe bounded join. Only small, detached facts enter the lock.

    Each accept commits at most one ordered pair during regular operation.
    Snapshot replays the last JOIN_FRAMES entries outside the producer lock,
    so polling cannot freeze a late receipt or change a sampled percentile.
    """

    def __init__(self, *, execute: bool):
        self._lock = Lock()
        self._state = _State(execute is True)
        self._tail = {}
        self._committed = 0

    def _commit(self):
        self._committed = min(self._tail)
        self._state.frame(self._committed, self._tail.pop(self._committed))

    def accept(self, kind, row):
        if kind in ("observation_gap", "manual", "await_focus"):
            if kind == "manual" and isinstance(row, dict) and row.get("focused") is True:
                return
            with self._lock:
                while self._tail:
                    self._commit()
                self._state.interrupt()
            return
        if kind not in ("decision", "execution") or not isinstance(row, dict):
            return
        frame = _natural(row.get("frame"))
        if not frame:
            with self._lock:
                self._state.n["unframed"] += 1
            return
        is_decision = kind == "decision"
        if not is_decision and (type(row.get("sent")) is not str or not row["sent"]):
            return
        packet = _intent(row) if is_decision else _execution(row)
        with self._lock:
            if frame <= self._committed:
                self._state.n["late_packets"] += 1
                return
            previous = self._tail.get(frame, (None, None))
            duplicate = previous[0 if is_decision else 1]
            if duplicate is not None:
                self._state.n["duplicates"] += 1
                if duplicate == packet:
                    return
                self._state.n["conflicts"] += 1
                packet = {}  # Conflicting packets never establish a real press.
            self._tail[frame] = (packet, previous[1]) if is_decision else (previous[0], packet)
            if len(self._tail) > JOIN_FRAMES:
                self._commit()

    def snapshot(self):
        with self._lock:
            state, tail = self._state.clone(), self._tail.copy()
        for frame in sorted(tail):
            state.frame(frame, tail[frame])
        return state.result()


class _Cancelled(ValueError):
    pass


def review_activity(path: Path, *, execute: bool, cancel=None):
    """Stream a bounded local journal without pixels. Never upgrade recording mode.

    Accept the same folder, trial.json or trial.jsonl as combat review. A
    cancellation event or invalid recording raises a path-free ValueError.
    """
    from src.replay import review_source as source
    from src.telemetry.combat_review import _header, _location, _stream

    def check():
        if cancel is not None and cancel.is_set():
            raise _Cancelled("cancelled")

    check()
    try:
        root, name = _location(source, path)
        log, stats, _, recorded = _header(source, root, name)
        expected = stats.get("frames")
        if expected is not None and (not _natural(expected) or expected > source._MAX_FRAMES):
            raise ValueError
        act = Activity(execute=execute is True and recorded)
        previous = count = 0
        check()
        for row in _stream(source, root, log):
            check()
            frame = _natural(row.get("frame")) if isinstance(row, dict) else None
            if not frame or frame <= previous or count >= source._MAX_FRAMES:
                raise ValueError
            act.accept("decision", recorded_intent(row))
            # A pending decision is initialized with this placeholder. Without
            # explicit execution evidence there is no historical receipt.
            if has_receipt(row):
                act.accept("execution", row)
            previous, count = frame, count + 1
        if not count or expected is not None and expected != count:
            raise ValueError
        check()
        return act.snapshot()
    except _Cancelled:
        raise
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        raise ValueError("recording") from None
