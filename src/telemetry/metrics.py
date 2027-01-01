"""Single-consumer statistics for the read-only patrol monitor.

Callers submit one sample per completed operation. Capture, decision and
execution have independent event clocks. In particular a newer decision can
arrive before an older command finishes, and a command may never be executed.
No input rows or user-defined keys are retained.
"""
from __future__ import annotations

from bisect import bisect_left, insort
from heapq import heappop, heappush
from random import Random
from sys import float_info


WINDOWS = (10, 30, 60)
_MAX_EVENTS = 16384  # All three streams combined, per window.
_SAMPLE_LIMIT = 4096
COUNTERS = frozenset((
    "captures", "decisions", "executions", "skipped_frames", "late_scans",
    "hp_requests", "hp_discarded", "hp_sent", "mp_requests", "mp_discarded", "mp_sent",
    "attack_planned", "attack_sent", "discarded", "superseded", "supply_discarded", "supply_cooldown",
    "dry_attack", "dry_potion_hp", "dry_potion_mp",
))

# An execution record can repeat all the fields from its decision. Each
# duration belongs to only one stream, even in a replay of finalized rows.
DECISION_STAGES = frozenset((
    "lookup_ms", "grab_ms", "verify_ms", "normalize_ms", "capture_ms", "request_interval_ms",
    "gap_ms", "handoff_ms", "wait_ms", "health_ms", "prepare_ms", "appearance_match_max_ms",
    "appearance_ms", "discovery_ms", "background_scan_ms", "precheck_ms", "input_age_ms",
    "title_match_max_ms", "ocr_age_ms", "ocr_ms", "warning_ms", "detect_ms", "pose_match_ms",
    "marker_ms", "features_ms", "flow_ms", "camera_ms", "plate_ms", "contour_ms", "slope_ms",
    "support_ms", "scene_ms", "policy_ms", "check_age_ms", "combat_ms", "pipeline_ms",
    "return_ms", "return_ground_ms",
    "decision_work_ms", "decision_age_ms", "frame_age_ms", "prior_walk_age_ms", "facing_ms",
    "bounds_ms", "bounds_check_ms", "route_ms", "search_ms", "stock_ms", "supply_ms",
    "supply_check_age_ms", "supply_to_decision_ms", "supply_yield_ms", "publish_ms", "settings_notify_ms",
    "reference_features_ms", "tracking_ms", "grade_ms",
    "decision_ms", "age_ms", "process_ms", "post_scan_ms",
))
EXECUTION_STAGES = frozenset(("queue_ms", "dispatch_ms", "apply_ms", "actuator_ms",
                              "supply_dispatch_age_ms", "supply_press_age_ms"))
STAGES = DECISION_STAGES | EXECUTION_STAGES


def _number(value):
    # Reject bool, NaN, infinities and oversized integers before float conversion.
    return type(value) in (float, int) and 0 <= value <= float_info.max


def _timings(row, timing, fields):
    result = {}
    for name in fields:
        value = timing.get(name, row.get(name))
        if _number(value):
            result[name] = float(value)
    return result


def _percentiles(ordered, count, maximum):
    """Nearest rank for all quantiles. Count and maximum are always exact."""
    n = len(ordered)
    return dict(n=count, sampled=n, p50=ordered[(50 * n - 1) // 100],
                p95=ordered[(95 * n - 1) // 100], p99=ordered[(99 * n - 1) // 100],
                max=maximum)


class _Reservoir:
    """Keep a deterministic uniform sample and its sorted index for cheap polls."""

    def __init__(self):
        self.random = Random(0)
        self.count = 0
        self.maximum = 0.0
        self.sample = []
        self.ordered = []

    def add(self, value):
        self.count += 1
        self.maximum = max(self.maximum, value)
        if self.count <= _SAMPLE_LIMIT:
            self.sample.append(value)
        else:
            index = self.random.randrange(self.count)
            if index >= _SAMPLE_LIMIT:
                return
            self.ordered.pop(bisect_left(self.ordered, self.sample[index]))
            self.sample[index] = value
        insort(self.ordered, value)


class _Window:
    """Exact (now - seconds, now] statistics with a hard event count cap."""

    def __init__(self, seconds, *, counts=None):
        self.seconds = seconds
        self.events = []
        self.counts = dict.fromkeys(COUNTERS, 0) if counts is None else counts
        self.values = {}
        self.evicted_at = None

    def _remove(self):
        at, _, counts, timings = heappop(self.events)
        for key, count in counts.items():
            self.counts[key] -= count
        for key, duration in timings.items():
            ordered = self.values[key]
            ordered.pop(bisect_left(ordered, duration))
        return at

    def expire(self, now):
        while self.events and self.events[0][0] <= now - self.seconds:
            self._remove()

    def add(self, sample, now):
        self.expire(now)
        at, _, counts, timings = sample
        if at <= now - self.seconds:
            return
        heappush(self.events, sample)
        for key, count in counts.items():
            self.counts[key] += count
        for key, duration in timings.items():
            insort(self.values.setdefault(key, []), duration)
        if len(self.events) > _MAX_EVENTS:
            # An out-of-order sample can be even older than a previous eviction.
            self.evicted_at = max(self.evicted_at or 0, self._remove())


def _supply(row):
    value = row.get("supply") or row.get("action")
    if value == "potion_hp":
        return "hp"
    if value == "potion_mp":
        return "mp"
    return None


def dose_receipt(row):
    """Project a proven key-down for accounting only. Keep the actual stop reason in the journal."""
    if "supply_pressed" not in row:
        return row
    key, stamp = row["supply_pressed"], row.get("supply_press_time")
    sent = row.get("sent")
    if (key not in ("potion_hp", "potion_mp") or (row.get("supply") or row.get("action")) != key
            or not isinstance(sent, str) or not sent or sent.startswith("dry_")
            or sent in ("discarded", "supply_discarded", "supply_cooldown", "superseded",
                        "attack", "potion_mp" if key == "potion_hp" else "potion_hp")
            or not all(_number(t) for t in (stamp, row.get("execute_at"), row.get("execute_done"), row.get("time")))
            or not row["time"] <= row["execute_at"] <= stamp <= row["execute_done"]
            or row.get("press_time", stamp) != stamp):
        return row
    return dict(row, sent=key, press_time=stamp)


class Metrics:
    """Bounded statistics for one run segment on a monotonic seconds clock.

    Call summary with the current time or a later one. Reports never rewind.
    Delayed samples count toward the total and any still applicable window.
    No callback is made and no game, OS or disk state is accessed here.
    """

    def __init__(self, *, started: float, execute: bool):
        # The evidence reducer shares the rolling window and quantile
        # primitives here. Load it after these definitions are available.
        from .effectiveness import Effectiveness

        if not _number(started):
            raise ValueError("Invalid start time")
        self.started = self.now = float(started)
        self.execute = execute is True
        self._seq = 0
        self._counts = dict.fromkeys(COUNTERS, 0)
        self._stages = {}
        self._windows = {seconds: _Window(seconds) for seconds in WINDOWS}
        self.effectiveness = Effectiveness(started=started, execute=execute)

    def _add(self, at, counts, timings):
        if not _number(at):
            return
        self.now = max(self.now, at)
        for key, count in counts.items():
            self._counts[key] += count
        for key, duration in timings.items():
            if key not in self._stages:
                self._stages[key] = _Reservoir()
            self._stages[key].add(duration)
        # A numeric tie-breaker keeps heap operations independent of row contents.
        self._seq += 1
        sample = (at, self._seq, counts, timings)
        for window in self._windows.values():
            window.add(sample, self.now)

    def capture(self, at: float):
        self._add(at, {"captures": 1}, {})

    def decision(self, row: dict, at: float):
        if not isinstance(row, dict):
            return
        self.effectiveness.accept("decision", at, row)
        counts = {"decisions": 1}
        if row.get("reason") == "late_scan":
            counts["late_scans"] = 1
        if row.get("action") == "attack":
            counts["attack_planned"] = 1
        supply = _supply(row)
        if supply:
            counts[supply + "_requests"] = 1
        timing = row["timing"] if isinstance(row.get("timing"), dict) else {}
        skipped = timing.get("skipped")
        if type(skipped) is int and 0 < skipped <= 2**63 - 1:
            counts["skipped_frames"] = skipped
        self._add(at, counts, _timings(row, timing, DECISION_STAGES))

    def execution(self, row: dict, at: float):
        if self.execute and isinstance(row, dict):
            row = dose_receipt(row)
        sent = row.get("sent") if isinstance(row, dict) else None
        if not isinstance(sent, str) or not sent:
            return
        self.effectiveness.accept("execution", at, row)
        counts = {"executions": 1}
        dry = not self.execute or sent.startswith("dry_")
        outcome = sent.removeprefix("dry_")
        if outcome in ("discarded", "superseded", "supply_discarded", "supply_cooldown"):
            counts[outcome] = 1
            supply = _supply(row)
            if outcome == "supply_discarded" and supply:
                counts[supply + "_discarded"] = 1
        if outcome == "potion_hp":
            counts["dry_potion_hp" if dry else "hp_sent"] = 1
        elif outcome == "potion_mp":
            counts["dry_potion_mp" if dry else "mp_sent"] = 1
        elif outcome == "attack" or _number(row.get("attack_press_time")):
            # A completed jump or manual macro can include an actual attack.
            # A jump timestamp or the planner's intent alone cannot prove one.
            counts["dry_attack" if dry else "attack_sent"] = 1
        timing = row["timing"] if isinstance(row.get("timing"), dict) else {}
        self._add(at, counts, _timings(row, timing, EXECUTION_STAGES))

    def summary(self, now: float, window_sec: int | None = None) -> dict:
        if window_sec is not None and (type(window_sec) is not int or window_sec not in WINDOWS):
            raise ValueError("Unsupported metrics window")
        if _number(now):
            self.now = max(self.now, now)
        start = self.started
        truncated = False
        if window_sec is None:
            counts = self._counts
            stages = {name: _percentiles(s.ordered, s.count, s.maximum)
                      for name, s in self._stages.items()}
        else:
            window = self._windows[window_sec]
            window.expire(self.now)
            cutoff = self.now - window_sec
            start = max(start, cutoff)
            if window.evicted_at is not None and window.evicted_at > cutoff:
                start = max(start, window.evicted_at)
                truncated = True
            counts = window.counts
            stages = {name: _percentiles(values, len(values), values[-1])
                      for name, values in window.values.items() if values}
        coverage = round(self.now - start, 6)

        def rate(key):
            if not coverage or truncated or not self._counts[key]:
                return None
            return round(counts[key] / coverage, 3)

        return dict(counts, window_sec=window_sec, coverage_sec=coverage, truncated=truncated,
                    capture_hz=rate("captures"), decision_hz=rate("decisions"), stages=stages,
                    effectiveness=self.effectiveness.summary(self.now, window_sec))
