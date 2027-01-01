"""Observational combat and supply evidence. No policy or game dependencies.

The command and vision threads can report the same frame in either order.
Join a bounded tail by frame number, replay it for provisional snapshots and
commit each frame once. Observation time selects a rolling window. Only the
capture/decision/actuator stamps inside a packet can establish a duration.
Supply outcomes belong to the original receipt's window, even when resolved
later. A rise is a subsequent reading above the observed pre-press value.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import copy, deepcopy
from dataclasses import dataclass

from .metrics import WINDOWS, _Reservoir, _Window, _percentiles, dose_receipt
from .schema import clean_row, number


# Analysis horizon only. It neither models potion animation nor authorizes input.
FOLLOWUP_SEC = 2.0
JOIN_FRAMES = 32
_RESOURCES = ("hp", "mp")
_UNAVAILABLE = ("hits", "kills", "experience", "empty_attacks")
_COOLDOWN = ("cooldown", "cooldown_wait", "attack_cooldown")
_FACING = ("confirm_crowd_side", "confirm_direction", "face_unconfirmed")
_BUFF_WAIT = ("buff_recovery", "buff_wait", "buff_wait_ready", "buff_wait_attack",
              "buff_wait_ground", "buff_lockout")
_REVIEW = ("idle", "attack_idle", "aligned", "await_fresh", "support", "edge", "buff",
           "discarded", "superseded", "late_scan")
_NO_PRESS = _COOLDOWN + _FACING + _BUFF_WAIT + _REVIEW + (
    "pause", "wait", "await_support", "await_landing", "supply_cooldown", "supply_discarded",
)
_SUPPLY = """
    readings threshold_readings below_frames below_episodes requests discarded
    cooldown superseded sent pending observed_rise no_rise_observed unknown
    unknown_time unknown_baseline unknown_interrupted unknown_replaced unknown_no_sample
    stock_compared stock_decreased below_to_request_ms below_to_press_ms
    request_to_rejection_ms rejection_to_press_ms press_to_rise_ms
""".split()
_FIELDS = {
    "attack": """
        assessed_frames eligible_frames eligible_episodes eligibility_unknown
        planned sent sent_while_waiting untimed_sent first_press_ms interval_ms
        cooldown_frames cooldown_ms facing_wait_frames facing_wait_ms
        eligible_ms supply_preemptions review_wait_frames review_wait_ms wait_unknown_frames
        turn_sent turn_left turn_right turn_pairs same_side_turns turn_unknown
    """.split(),
    "wait_reasons": [key+suffix for key in _REVIEW for suffix in ("_frames", "_ms")],
    "position": "assessed_frames absent_frames lost recovered recovery_ms".split(),
    "hp": _SUPPLY, "mp": _SUPPLY,
    "integrity": """
        duplicates late_packets unframed invalid_time unpaired_decisions
        unpaired_receipts interruptions
    """.split(),
}
_SIZE_KEYS = ("n", "sampled")
_TIME_KEYS = ("p50", "p95", "p99", "max", "sum")
_TIMES = ("time", "decided", "execute_at", "press_time", "attack_press_time", "jump_press_time", "execute_done")
_SCALARS = _TIMES + ("action", "reason", "eligible", "supply", "sent", "side", "has_position",
                     "hp", "mp", "hp_pct", "mp_pct", "stock_hp", "stock_mp")


def _natural(v):
    return v if type(v) is int and 0 <= v <= 2**53-1 else None


def clean_effectiveness(data):
    """Re-project an untrusted snapshot. Old snapshots have no evidence."""
    if not isinstance(data, dict) or _natural(data.get("version")) != 1:
        return None
    result = dict(version=1, followup_sec=number(data.get("followup_sec")),
                  window_sec=number(data.get("window_sec")), coverage_sec=number(data.get("coverage_sec")),
                  truncated=data.get("truncated") is True)
    for group, fields in _FIELDS.items():
        source = data.get(group)
        source = source if isinstance(source, dict) else {}
        target = result[group] = {}
        for name in fields:
            value = source.get(name)
            if name.endswith("_ms"):
                target[name] = None
                if isinstance(value, dict) and _natural(value.get("n")):
                    target[name] = {k: _natural(value.get(k)) for k in _SIZE_KEYS}
                    target[name].update({k: number(value.get(k)) for k in _TIME_KEYS})
            else:
                target[name] = _natural(value)
    result["attack"].update(dict.fromkeys(_UNAVAILABLE, "unavailable"))
    return result


class _Series:
    """Use the same bounded rolling windows and quantile policy as Metrics."""

    def __init__(self):
        self.counts = Counter()
        self.durations = {}
        self.windows = {sec: _Window(sec, counts=Counter()) for sec in WINDOWS}
        self.seq = 0

    def commit(self, events, now):
        # Evict whole decision/receipt packets, not the individual fields of
        # their evidence. A high frame rate must not split one packet in two.
        packets = {}
        for at, key, value in events:
            self.counts[key] += value
            counts, times = packets.setdefault(at, (Counter(), {}))
            counts[key] += value
            if key.endswith("_ms"):
                if key not in self.durations:
                    self.durations[key] = _Reservoir()
                self.durations[key].add(value)
                if key in times:
                    # Distinct durations can share a coarse clock tick.
                    counts[key] -= value
                    self._append(at, {key: value}, {key: value}, now)
                    continue
                times[key] = value
        for at, (counts, times) in packets.items():
            self._append(at, counts, times, now)

    def _append(self, at, counts, times, now):
        self.seq += 1
        sample = (at, self.seq, counts, times)
        for window in self.windows.values():
            window.add(sample, now)

    def summary(self, started, now, width, tail):
        window = self.windows.get(width)
        cutoff = now - width if width else None
        start = started
        truncated = False
        if window is not None:
            window.expire(now)
            start = max(start, cutoff)
            if window.evicted_at is not None and window.evicted_at > cutoff:
                start = max(start, window.evicted_at)
                truncated = True
        counts = (window.counts if window else self.counts).copy()
        pending = defaultdict(list)
        for at, key, value in tail:
            if cutoff is None or at > cutoff:
                counts[key] += value
                if key.endswith("_ms"):
                    pending[key].append(value)

        def duration(key):
            extra = pending.get(key, ())
            if window is not None:
                base = window.values.get(key, [])
                ordered = sorted([*base, *extra]) if extra else base
                if not ordered:
                    return None
                stage = _percentiles(ordered, len(ordered), ordered[-1])
            else:
                sample = self.durations.get(key)
                if not sample and not extra:
                    return None
                if extra:
                    # Polling a provisional tail must never mutate the reservoir.
                    if sample is None:
                        sample = _Reservoir()
                    else:
                        sample = copy(sample)
                        sample.random = copy(sample.random)
                        sample.sample = sample.sample.copy()
                        sample.ordered = sample.ordered.copy()
                    for value in extra:
                        sample.add(value)
                stage = _percentiles(sample.ordered, sample.count, sample.maximum)
            stage["sum"] = round(counts[key], 3)
            return stage

        result = dict(version=1, followup_sec=FOLLOWUP_SEC, window_sec=width,
                      coverage_sec=round(now-start, 6), truncated=truncated)
        for group, fields in _FIELDS.items():
            result[group] = {name: duration(group+"."+name) if name.endswith("_ms")
                             else counts[group+"."+name] for name in fields}
        result["attack"].update(dict.fromkeys(_UNAVAILABLE, "unavailable"))
        return result


def _duration(events, at, key, start, end):
    if start is not None and end is not None and start <= end:
        events.append((at, key, round(1000 * (end-start), 3)))


def _stamp(row, at, key):
    """A missing actuator timestamp must not be guessed from notification time."""
    stamp = row.get(key)
    if stamp is None:
        return None
    previous = 0
    for field in ("time", "decided", "execute_at", key, "execute_done"):
        if field in row:
            current = row[field]
            if current is None or current < previous or current > at:
                return None
            previous = current
    return stamp


def _review_wait(intent, receipt):
    """A labelled non-press worth reviewing, never a claim of wasted time."""
    if intent.get("reason") in _COOLDOWN + _FACING:
        return None
    if (intent.get("supply") or intent.get("action")) in ("potion_hp", "potion_mp"):
        return None
    sent = receipt.get("sent", "")
    if not sent or sent == "unknown" or sent.startswith("dry_"):
        return "unknown"
    if sent not in _NO_PRESS or sent in _COOLDOWN + _FACING + ("supply_discarded", "supply_cooldown"):
        return None
    if any(receipt.get(k) is not None for k in ("press_time", "attack_press_time", "jump_press_time")):
        return None
    if sent in _BUFF_WAIT:
        return "buff"
    if sent in ("await_support", "await_landing"):
        return "support"
    if sent not in ("idle", "pause", "wait"):
        return sent
    if intent.get("reason") in ("await_support", "await_landing", "support"):
        return "support"
    if intent.get("reason") == "late_scan":
        return "late_scan"
    return "attack_idle" if intent.get("action") == "attack" else "idle"


@dataclass
class _Dose:
    receipt: float
    pressed: float
    baseline: float
    stock: int | None
    sampled: bool = False
    rose: float | None = None
    compared: bool = False
    decreased: bool = False


@dataclass
class _Supply:
    name: str
    threshold: float | None = None
    below: float | None = None
    requested: bool = False
    pressed: bool = False
    rejected: float | None = None
    dose: _Dose | None = None

    def configure(self, row):
        key = self.name + "_pct"
        if key in row:
            value = number(row[key], high=100)
            if value != self.threshold:
                self.threshold = value
                self.below = self.rejected = None

    def close(self, out, reason):
        d, self.dose = self.dose, None
        if d is None:
            return
        key = self.name + "."
        if d.compared:
            out.append((d.receipt, key+"stock_compared", 1))
            if d.decreased:
                out.append((d.receipt, key+"stock_decreased", 1))
        if d.rose is not None:
            out.append((d.receipt, key+"observed_rise", 1))
            _duration(out, d.receipt, key+"press_to_rise_ms", d.pressed, d.rose)
        elif reason == "pending":
            out.append((d.receipt, key+"pending", 1))
        elif reason == "elapsed" and d.sampled:
            out.append((d.receipt, key+"no_rise_observed", 1))
        else:
            out.append((d.receipt, key+"unknown", 1))
            out.append((d.receipt, key+"unknown_"+("no_sample" if reason == "elapsed" else reason), 1))

    def observe(self, out, row, at, t, requested):
        key = self.name + "."
        value = row.get(self.name)
        self.configure(row)
        if value is not None:
            out.append((at, key+"readings", 1))
        if value is not None and self.threshold is not None:
            out.append((at, key+"threshold_readings", 1))
            if value < self.threshold:
                out.append((at, key+"below_frames", 1))
                if self.below is None and t is not None:
                    self.below = t
                    self.requested = self.pressed = False
                    out.append((at, key+"below_episodes", 1))
            else:
                self.below = self.rejected = None
        else:
            self.below = self.rejected = None
        if requested:
            out.append((at, key+"requests", 1))
            if self.below is not None and not self.requested:
                _duration(out, at, key+"below_to_request_ms", self.below, row.get("decided"))
                self.requested = True
        d = self.dose
        if d is None or t is None or t <= d.pressed:
            return
        if t > d.pressed + FOLLOWUP_SEC:
            self.close(out, "elapsed")
            return
        if value is not None:
            d.sampled = True
            if value > d.baseline and d.rose is None:
                d.rose = t
        stock = _natural(row.get("stock_"+self.name))
        if d.stock is not None and stock is not None:
            d.compared = True
            d.decreased |= stock < d.stock

    def receipt(self, out, row, at, sent, requested):
        key = self.name + "."
        if requested and sent in ("supply_discarded", "discarded", "supply_cooldown", "superseded"):
            label = {"supply_cooldown": "cooldown", "superseded": "superseded"}.get(sent, "discarded")
            out.append((at, key+label, 1))
            if label != "superseded":
                end = _stamp(row, at, "execute_done")
                _duration(out, at, key+"request_to_rejection_ms", row.get("decided"), end)
                if self.below is not None and self.rejected is None:
                    self.rejected = end
        if sent != "potion_"+self.name:
            return
        out.append((at, key+"sent", 1))
        press = _stamp(row, at, "press_time")
        if self.dose and press is not None and press <= self.dose.pressed:
            press = None
        if self.dose:
            self.close(out, "elapsed" if press is not None and press > self.dose.pressed + FOLLOWUP_SEC
                       else "replaced")
        if self.below is not None and not self.pressed:
            _duration(out, at, key+"below_to_press_ms", self.below, press)
            self.pressed = True
        _duration(out, at, key+"rejection_to_press_ms", self.rejected, press)
        self.rejected = None
        if press is None or row.get("time") is None or row.get(self.name) is None:
            out.append((at, key+"unknown", 1))
            out.append((at, key+("unknown_time" if press is None else "unknown_baseline"), 1))
        else:
            self.dose = _Dose(at, press, row[self.name], _natural(row.get("stock_"+self.name)))


class _Segment:
    """Only continuity within one uninterrupted sequence can establish delays."""

    def __init__(self, settings=None):
        self.supply = [_Supply(k) for k in _RESOURCES]
        self.configure(settings or {})
        self.previous = self.eligible = self.last_attack = None
        self.last_turn = None
        self.first_sent = False
        self.waiting = ()
        self.located = self.lost = None

    def configure(self, row):
        for supply in self.supply:
            supply.configure(row)

    def finish(self, out, at, reason):
        for supply in self.supply:
            if supply.dose:
                supply.close(out, "elapsed" if at >= supply.dose.pressed + FOLLOWUP_SEC else reason)

    def cut(self, out, at):
        self.finish(out, at, "interrupted")
        self.__init__({s.name+"_pct": s.threshold for s in self.supply})

    def _observe(self, out, row, at, decision, receipt):
        t = row.get("time")
        if (t is None or t > at or self.previous is not None and t <= self.previous
                or "decided" in row and _stamp(row, at, "decided") is None):
            out.append((at, "integrity.invalid_time", 1))
            self.cut(out, 0)
            t = None
        if t is not None:
            # These are intervals from the previous labelled decision to the
            # next observation, never an extrapolation through silence or stop.
            for name in self.waiting:
                _duration(out, at, name+"_ms", self.previous, t)
        self.previous = t
        waiting = []
        if decision:
            if row.get("action") == "attack":
                out.append((at, "attack.planned", 1))
            if "eligible" in row:
                out.append((at, "attack.assessed_frames", 1))
            else:
                out.append((at, "attack.eligibility_unknown", 1))
            if row.get("eligible") is True:
                out.append((at, "attack.eligible_frames", 1))
                waiting.append("attack.eligible")
                label = _review_wait(row, receipt)
                if label == "unknown":
                    out.append((at, "attack.wait_unknown_frames", 1))
                elif label:
                    waiting.extend(("attack.review_wait", "wait_reasons."+label))
                    out.append((at, "attack.review_wait_frames", 1))
                    out.append((at, "wait_reasons."+label+"_frames", 1))
                if self.eligible is None and t is not None:
                    out.append((at, "attack.eligible_episodes", 1))
                    self.eligible, self.first_sent = t, False
            else:
                self.eligible = None
            reason = row.get("reason")
            if reason in _COOLDOWN:
                waiting.append("attack.cooldown")
                out.append((at, "attack.cooldown_frames", 1))
            elif reason in _FACING:
                waiting.append("attack.facing_wait")
                out.append((at, "attack.facing_wait_frames", 1))
        self.waiting = waiting
        found = row.get("has_position")
        if found is not None:
            out.append((at, "position.assessed_frames", 1))
            if not found:
                out.append((at, "position.absent_frames", 1))
            if self.located is True and not found:
                out.append((at, "position.lost", 1))
                self.lost = t
            elif self.located is False and found and self.lost is not None:
                out.append((at, "position.recovered", 1))
                _duration(out, at, "position.recovery_ms", self.lost, t)
                self.lost = None
            self.located = found
        for supply in self.supply:
            requested = decision and (row.get("supply") or row.get("action")) == "potion_"+supply.name
            supply.observe(out, row, at, t, requested)

    def _turn(self, out, row, at, intent):
        # A plain direction is normally walking. Only a turn/face receipt or
        # the explicit side of an attack can disambiguate the same key.
        sent = row.get("sent")
        action = intent.get("action", row.get("action"))
        side = intent.get("side", row.get("side"))
        if sent in ("turn_left", "turn_right", "face_left", "face_right"):
            side = sent.split("_")[1]
        elif sent in ("left", "right"):
            if action in ("left", "right", "move"):
                self.last_turn = None
                return
            if not (action == "turn" and side in (None, sent) or action == "attack" and side == sent
                    or action in ("turn_"+sent, "face_"+sent)):
                side = None
            else:
                side = sent
        elif sent != "turn":
            if sent not in _NO_PRESS or any(row.get(k) is not None for k in (
                    "press_time", "attack_press_time", "jump_press_time")):
                self.last_turn = None
            return
        if side not in ("left", "right"):
            self.last_turn = None
            out.append((at, "attack.turn_unknown", 1))
            return
        out.append((at, "attack.turn_sent", 1))
        out.append((at, "attack.turn_"+side, 1))
        if self.last_turn:
            out.append((at, "attack.turn_pairs", 1))
            if self.last_turn == side:
                out.append((at, "attack.same_side_turns", 1))
        self.last_turn = side

    def _execute(self, out, row, at, intent):
        sent = row.get("sent", "")
        if not sent or sent.startswith("dry_"):
            self.last_turn = None
            return
        self._turn(out, row, at, intent)
        for supply in self.supply:
            requested = (row.get("supply") or row.get("action")) == "potion_"+supply.name
            supply.receipt(out, row, at, sent, requested)
        if sent in ("potion_hp", "potion_mp"):
            if intent.get("action") == "attack":
                out.append((at, "attack.supply_preemptions", 1))
            return
        if sent != "attack" and row.get("attack_press_time") is None:
            return
        out.append((at, "attack.sent", 1))
        if intent.get("action") == "wait":
            out.append((at, "attack.sent_while_waiting", 1))
        press = _stamp(row, at, "attack_press_time" if "attack_press_time" in row else "press_time")
        if press is None or self.last_attack is not None and press <= self.last_attack:
            out.append((at, "attack.untimed_sent", 1))
            press = None
        _duration(out, at, "attack.interval_ms", self.last_attack, press)
        self.last_attack = press
        if self.eligible is not None and not self.first_sent and intent.get("eligible") is True:
            _duration(out, at, "attack.first_press_ms", self.eligible, press)
            self.first_sent = True

    def frame(self, out, packets, execute):
        if "settings_applied" in packets:
            self.configure(packets["settings_applied"][1])
        observation = packets.get("decision") or packets.get("sample")
        receipt = packets.get("execution")
        if observation:
            self._observe(out, observation[1], observation[0], "decision" in packets,
                          receipt[1] if receipt and execute else {})
        if receipt:
            at, row = receipt
            intent = observation[1] if observation else {}
            if not observation:
                out.append((at, "integrity.unpaired_receipts", 1))
                # A missing decision breaks candidate continuity. Independent
                # dated receipts still establish an actual attack interval.
                self.eligible = self.lost = self.located = None
                self.waiting = ()
                for supply in self.supply:
                    supply.below = supply.rejected = None
            if execute:
                self._execute(out, {**intent, **row}, at, intent)
        elif "decision" in packets:
            self.last_turn = None
            out.append((observation[0], "integrity.unpaired_decisions", 1))


def _project(row, kind):
    """Retain only bounded, reviewed scalars. Never cache positions or names."""
    if kind == "execution":
        row = dose_receipt(row)
    clean = clean_row(row, internal=True)
    result = {k: clean[k] for k in _SCALARS if k in clean}
    if "localization" not in clean and ("position" in clean or "position" in row and row["position"] is None):
        result["has_position"] = "position" in clean
    for key in _TIMES:
        if key in row and key not in clean:
            result[key] = None
    if kind != "execution":
        # A replay decision often carries the later, finalized receipt.
        for key in _TIMES[2:] + ("sent",):
            result.pop(key, None)
    return result


class Effectiveness:
    """Single-consumer, per-run reducer for a live stream or a recorded trial."""

    def __init__(self, *, started, execute):
        if number(started) is None:
            raise ValueError("Invalid start time")
        self.started = self.now = started
        self.execute = execute is True
        self._series = _Series()
        self._state = _Segment()
        self._tail = {}
        self._committed = -1
        self._fence = started
        self._paused = self._closed = False
        self._preview = None

    def _flush(self, keep=0):
        events = []
        while len(self._tail) > keep:
            self._committed = min(self._tail)
            self._state.frame(events, self._tail.pop(self._committed), self.execute)
        self._series.commit(events, self.now)

    def accept(self, kind, at, row=None):
        if self._closed or number(at) is None:
            return
        row = row if isinstance(row, dict) else {}
        self.now = max(at, self.now)
        self._preview = None
        if kind in ("stopping", "stopped", "observation_gap", "manual", "await_focus", "waiting"):
            if kind == "manual" and row.get("focused") is True:
                self._paused = False
                return
            self._flush()
            events = []
            self._state.cut(events, at)
            self._closed = kind in ("stopping", "stopped")
            self._fence = max(self._fence, at)
            if not self._closed:
                if kind == "observation_gap" or self._committed >= 0:
                    events.append((at, "integrity.interruptions", 1))
                if kind == "observation_gap":
                    # The omitted data may include an applied threshold change.
                    self._state = _Segment()
                else:
                    self._paused = True
            self._series.commit(events, self.now)
            return
        if kind == "running" or kind == "settings_applied" and "frame" not in row:
            self._flush()
            self._state.configure(row)
            if kind == "running":
                self._paused = False
            return
        if self._paused or kind not in ("decision", "sample", "execution", "settings_applied"):
            return
        frame = _natural(row.get("frame"))
        if frame is None:
            issue = "unframed"
        elif frame <= self._committed or at < self._fence:
            issue = "late_packets"
        elif kind in self._tail.get(frame, {}):
            issue = "duplicates"
        else:
            self._tail.setdefault(frame, {})[kind] = at, _project(row, kind)
            if len(self._tail) > JOIN_FRAMES:
                self._flush(JOIN_FRAMES)
            return
        self._series.commit([(at, "integrity."+issue, 1)], self.now)

    def summary(self, now, window_sec=None):
        if window_sec is not None and (type(window_sec) is not int or window_sec not in WINDOWS):
            raise ValueError("Unsupported effectiveness window")
        if number(now) is not None and now > self.now and not self._closed:
            self.now = now
            self._preview = None
        if self._preview is None:
            state = deepcopy(self._state)
            events = []
            for frame in sorted(self._tail):
                state.frame(events, self._tail[frame], self.execute)
            state.finish(events, self.now, "pending")
            self._preview = events
        return self._series.summary(self.started, self.now, window_sec, self._preview)
