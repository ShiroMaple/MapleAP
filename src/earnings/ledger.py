"""Bounded, in-memory earnings observations. No clock, storage or game access.

Times are monotonic seconds from the caller. Rates use the time between
comparable readings, excluding pauses and unobserved transitions. A five-minute
rate never prorates an interval across the cut-off. Percentage gains are
percentage points, not relative changes in the displayed percentage.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from math import isfinite


RECENT_SEC = 300
TREND_LIMIT = 180
_CURVE_SEC = 60
_INTERVAL_LIMIT = 4096
_MAX_INTEGER = 2**53 - 1  # Keep JSON numbers exact in desktop clients.
_KEYS = ("exp", "level", "exp_percent", "exp_max", "meso")


def _number(value, maximum=_MAX_INTEGER):
    return type(value) in (int, float) and 0 <= value <= maximum and isfinite(value)


def _integer(value, minimum=0):
    return type(value) is int and minimum <= value <= _MAX_INTEGER


def _rate(delta, seconds):
    if delta is None or seconds <= 0:
        return None
    value = 3600 * delta / seconds
    return round(value, 6) if isfinite(value) else None


def _insufficient_coverage(active, covered, gap):
    """Comparable readings may miss at most 10% and 30s of active time."""
    return (not _number(active) or not _number(covered) or not active or not covered
            or covered > active + 1e-6
            or active - covered > min(30., gap, active * .1) + 1e-6)


def _wallet_incomplete(active, covered, gap=30.):
    """Gate whole-run estimates, keeping observed-interval rates independent."""
    return _insufficient_coverage(active, covered, gap)


def _thin(points):
    """Keep endpoints. Pass any omitted break to the next retained point."""
    kept = []
    gap = False
    for index, (at, gain, broken, rate) in enumerate(points):
        gap |= broken
        if index % 2 == 0 or index == len(points)-1:
            kept.append((at, gain, gap, rate))
            gap = False
    return kept


class _Curve:
    """Per-channel minute rates computed before downsampling.

    Repeated readings anchor a real flat interval. Other channels never
    extend it. Doubling the stride avoids sampling almost exclusively from
    the end of a long session when the retained list fills repeatedly.
    """

    def __init__(self):
        self.window = deque(maxlen=_INTERVAL_LIMIT)
        self.evicted = None
        self.points = []
        self.count, self.stride = 0, 1

    def copy(self):
        # Only the latest distinct XP value can be retracted. One bounded
        # checkpoint restores its entire minute, including any discarded spike.
        other = _Curve()
        other.window, other.evicted = self.window.copy(), self.evicted
        other.points = self.points.copy()
        other.count, other.stride = self.count, self.stride
        return other

    def add(self, at, gain, gap=False):
        if gap:
            self.window.clear()
            self.evicted = None
        cutoff = at - _CURVE_SEC
        while self.window and self.window[0][0] < cutoff:
            self.window.popleft()
        rate = None
        if self.window and (self.evicted is None or self.evicted < cutoff):
            first, baseline = self.window[0]
            rate = _rate(gain - baseline, at - first)
        if len(self.window) == self.window.maxlen:
            self.evicted = self.window[0][0]
        self.window.append((at, gain))
        gap |= bool(self.count and rate is None)
        # The last point always represents the latest real observation.
        # Replace it only when it was outside the persistent sample stride.
        if self.count and (self.count - 1) % self.stride:
            gap |= self.points.pop()[2]
        self.points.append((at, gain, gap, rate))
        self.count += 1
        if len(self.points) > TREND_LIMIT:
            self.points = _thin(self.points)
            self.stride *= 2


@dataclass(frozen=True)
class _Point:
    value: int | float
    level: int | None = None
    maximum: int | None = None


@dataclass
class _Reading:
    point: _Point
    first: float
    at: float
    manual: bool = False
    epoch: int = 0


class _Track:
    """One independent channel. The latest distinct OCR reading is reversible.

    If a repeatedly misread high value is followed by a stable correction,
    we can discard the spike before it enters totals, trend or rate history.
    Wallet changes can be negative, so they never use this XP correction.
    """

    def __init__(self, kind, max_gap):
        self.kind = kind
        self.max_gap = max_gap
        self.previous = self.current = self.latest = None
        self.pending = []
        self.gain = self.seconds = 0
        self.epoch = 0
        self._base_gain = self._base_seconds = 0
        self.intervals = deque(maxlen=_INTERVAL_LIMIT)
        self.checks = deque(maxlen=_INTERVAL_LIMIT)
        self.evicted = None
        self._curve = _Curve()
        self._before = None
        self.gaps = self.rejected = self.corrections = self.confirmed = 0
        self.break_before = False

    def _delta(self, a, b):
        if self.kind == "meso":
            return b.value - a.value
        if (a.level is None) != (b.level is None):
            # Do not connect two known, different levels through a reading
            # whose level was obscured.
            return None
        if a.level is not None and b.level is not None and a.level != b.level:
            # No table of presumed experience requirements. Even a known
            # rollover cannot recover the intervening levels' missing maxima.
            limit = 100 if self.kind == "percent" else a.maximum
            if b.level == a.level + 1 and limit is not None:
                return limit - a.value + b.value
            return None
        if a.maximum is not None and b.maximum is not None and a.maximum != b.maximum:
            return None
        if self.kind == "exp" and a.maximum is not None and b.value > a.maximum:
            return None
        if b.value < a.value:
            return None
        return b.value - a.value

    def _pieces(self):
        """Return (unknown transition, complete intervals) for the mutable tail."""
        item, previous = self.current, self.previous
        pieces = []
        gap = False
        if item and previous:
            delta = self._delta(previous.point, item.point)
            # Retracting a stable OCR error can expose a long interval even
            # if the original input had no gap between consecutive polls.
            if delta is None or not item.manual and item.first-previous.at > self.max_gap:
                gap = True
            elif item.first > previous.at:
                pieces.append((previous.at, item.first, delta))
        if item:
            previous_at = item.first
            for check in self.checks:
                pieces.append((previous_at, check, 0))
                previous_at = check
        return gap, pieces

    @property
    def trend(self):
        return self._curve.points

    def _commit(self):
        if not self.current:
            return
        gap, pieces = self._pieces()
        self.gaps += int(gap)
        if gap or self.break_before:
            self._base_gain, self._base_seconds = self.gain, self.seconds
        self._before = None
        for start, end, delta in pieces:
            self.gain += delta
            self.seconds += end-start
            if len(self.intervals) == self.intervals.maxlen:
                self.evicted = max(self.evicted or 0, self.intervals[0][1])
            self.intervals.append((start, end, delta))
        self.previous, self.current = self.current, None
        self.checks.clear()
        self.break_before = False

    def cut(self):
        self._commit()
        if self.previous:
            self.break_before = True
        self.previous = None
        self.pending.clear()

    def _accept(self, point, first, at, manual):
        self.confirmed += 1
        if self.current and self.current.point == point:
            self.current.at = at
            self.current.manual |= manual
            if len(self.checks) == self.checks.maxlen:
                self.evicted = self.checks[0]
            self.checks.append(at)
            self._curve.add(at, self.trend[-1][1])
            return
        prior, middle = self.previous, self.current
        if (prior and middle and not middle.manual and self.kind != "meso"
                and self._delta(prior.point, point) is not None
                and (self._delta(prior.point, middle.point) is None
                     or self._delta(middle.point, point) is None)):
            self.corrections += 1
            self.checks.clear()
            self._curve = self._before
        else:
            self._commit()
        if self.break_before and self.current is None:
            self.gaps += 1
        self._before = self._curve.copy() if self.previous and not manual and self.kind != "meso" else None
        self.current = self.latest = _Reading(point, first, at, manual, self.epoch)
        gap, pieces = self._pieces()
        gain = self.gain + sum(p[2] for p in pieces)
        self._curve.add(first, gain, gap or self.break_before)
        if at > first:
            self.checks.append(at)
            self._curve.add(at, gain)

    def _ordered(self, a, b, c):
        left, right = self._delta(a, b), self._delta(b, c)
        if left is None or right is None:
            return False
        return left * right >= 0

    def observe(self, at, point, manual):
        last = self.pending[-1][0] if self.pending else self.current.at if self.current else None
        if last is not None:
            if at <= last:
                return False
            if not manual and (at-last > self.max_gap or self.current and self.pending
                               and self.pending[0][0]-self.current.at > self.max_gap):
                self.cut()
        if manual or self.current and point == self.current.point:
            self.rejected += len(self.pending)
            self.pending.clear()
            self._accept(point, at, at, manual)
            return True
        if self.pending:
            first, candidate = self.pending[-1]
            if candidate == point:
                self.rejected += len(self.pending)-1
                self.pending.clear()
                self._accept(point, first, at, False)
                return True
            # Continuous gains can change at every poll. Require a third
            # reading in the same direction and keep the newest provisional.
            continuous = self.current and self._ordered(self.current.point, candidate, point)
            if continuous or len(self.pending) == 2 and self._ordered(self.pending[0][1], candidate, point):
                if continuous:
                    self.rejected += len(self.pending)-1
                else:
                    # A fresh, consistent sequence can recover from a bad
                    # plateau even when no subsequent two readings are equal.
                    start, anchor = self.pending[0]
                    self._accept(anchor, start, start, False)
                self._accept(candidate, first, first, False)
                self.pending[:] = [(at, point)]
                return True
            if len(self.pending) == 2:
                self.pending.pop(0)
                self.rejected += 1
        self.pending.append((at, point))
        return False

    def summary(self, now):
        gap, pieces = self._pieces()
        seconds = self.seconds + sum(end-start for start, end, _ in pieces)
        gain = self.gain + sum(p[2] for p in pieces) if seconds > 0 else None
        if self.kind == "percent" and gain is not None:
            gain = round(gain, 8)
        cutoff = now - RECENT_SEC
        recent = recent_time = 0
        for start, end, delta in reversed(pieces):
            if start >= cutoff:
                recent += delta
                recent_time += end-start
        for start, end, delta in reversed(self.intervals):
            if start < cutoff:
                break
            recent += delta
            recent_time += end-start
        # Aggregate rates may sum separate comparable intervals. ETA may
        # only use gains since the last break, including a reversible gap.
        base_gain, base_seconds = ((self.gain, self.seconds) if gap or self.break_before
                                   else (self._base_gain, self._base_seconds))
        segment_rate = _rate(gain - base_gain, seconds - base_seconds) if gain is not None else None
        truncated = self.evicted is not None and self.evicted > cutoff
        return dict(gain=gain, coverage=round(seconds, 6), hourly=_rate(gain, seconds),
                    recent=None if truncated else _rate(recent, recent_time),
                    recent_coverage=round(recent_time, 6), truncated=truncated,
                    segment_rate=segment_rate,
                    gaps=self.gaps + int(gap),
                    points=self.trend)


def _valuation(drop_value, consumables, drops_in_wallet):
    """Only unsold items and costs not already in the balance adjust the net."""
    if drop_value is not None and not _integer(drop_value):
        raise ValueError("Invalid drop value")
    if type(drops_in_wallet) is not bool:
        raise ValueError("Expected a wallet flag")
    quantity = unknown = deducted = paid = 0
    outside_known = consumables is not None
    if consumables is not None:
        for i, entry in enumerate(consumables):
            if i >= 256 or not isinstance(entry, dict):
                raise ValueError("Invalid consumable entries")
            count, price = entry.get("quantity"), entry.get("unit_price")
            in_wallet = entry.get("in_wallet", False)
            if not _integer(count) or type(in_wallet) is not bool:
                raise ValueError("Invalid quantity or wallet flag")
            quantity += count
            if price is None:
                unknown += count
                if not in_wallet and count:
                    outside_known = False
            elif not _integer(price):
                raise ValueError("Invalid unit price")
            elif in_wallet:
                paid += count * price
            else:
                deducted += count * price
            if not _integer(quantity) or not _integer(paid+deducted):
                raise ValueError("Valuation out of range")
    return dict(drop_value=drop_value, drops_in_wallet=drops_in_wallet,
                added_drop_value=0 if drops_in_wallet else drop_value,
                consumption_cost=paid+deducted if consumables is not None and not unknown else None,
                consumption_quantity=quantity if consumables is not None else None,
                unpriced_quantity=unknown if consumables is not None else None,
                deducted_cost=deducted if outside_known else None)


def _trend(start, summaries):
    """Merge timestamps only. Missing rate keys mean no sample on that channel."""
    names = {"exp_gain": "exp", "exp_percent_gain": "percent", "meso_change": "meso"}
    channels = {key: summary["points"] for key, summary in summaries.items()}
    # Preserve both endpoints of a sparse channel even if another is dense.
    while len({p[0] for points in channels.values() for p in points}) > TREND_LIMIT:
        key = max(channels, key=lambda k: len(channels[k]))
        if len(channels[key]) <= 2:
            break
        channels[key] = _thin(channels[key])
    updates = {}
    for key, points in channels.items():
        name = names[key]
        for at, gain, gap, rate in points:
            stamp = round(at - start, 6)
            if stamp not in updates:
                updates[stamp] = dict(t=stamp, gap=False, **dict.fromkeys(summaries))
            point = updates[stamp]
            point[key] = round(gain, 8)
            point[name + "_rate"] = rate
            if gap:
                point["gap"] = point[name + "_gap"] = True
    return [updates[t] for t in sorted(updates)][:TREND_LIMIT]


class EarningsLedger:
    """Single-owner ledger. Share fresh JSON snapshots, not this mutable object.

    Use observe(..., source="manual") for a verified checkpoint. set_manual()
    temporarily displays a separate two-checkpoint period without changing
    ongoing observations. Explicit pause/resume delimit disconnected segments.
    The optional max_gap_sec applies only to automatic sampling.
    """

    def __init__(self, *, max_gap_sec=30.0):
        if not _number(max_gap_sec) or max_gap_sec == 0:
            raise ValueError("Expected a positive observation gap")
        self._gap = max_gap_sec
        self._start = self._last = self._paused_at = None
        self._paused_sec = 0
        self._xp, self._pct, self._wallet = (_Track(k, self._gap) for k in ("exp", "percent", "meso"))
        self._tracks = (self._xp, self._pct, self._wallet)
        self._samples = self._confirmed = self._rejected = self._missing = self._cuts = 0
        self._manual = None
        self._has_manual = False
        self._prices = _valuation(None, None, False)

    def _advance(self, at):
        if not _number(at) or self._last is not None and at < self._last:
            self._rejected += 1
            return False
        if self._start is None:
            self._start = at
        self._last = at
        return True

    def pause(self, at):
        """Freeze active time, drop provisional OCR and prevent cross-gap credit."""
        if self._advance(at) and self._paused_at is None:
            self._paused_at = at
            self._cuts += 1
            for track in self._tracks:
                track.cut()
                track.epoch = self._cuts

    def resume(self, at):
        if self._advance(at) and self._paused_at is not None:
            self._paused_sec += at-self._paused_at
            self._paused_at = None

    def _experience(self, at, exp, level, pct, maximum, manual):
        if (exp is not None and not _integer(exp)
                or level is not None and not _integer(level, 1)
                or maximum is not None and not _integer(maximum, 1)
                or pct is not None and not _number(pct, 100)):
            self._rejected += 1
            return False
        prior = self._xp.current
        if (prior and level is not None and level == prior.point.level
                and maximum is None and at-prior.at <= self._gap):
            maximum = prior.point.maximum
        if exp is not None and maximum is not None:
            derived = 100 * exp / maximum
            if exp > maximum or pct is not None and abs(derived-pct) >= 1:
                # Reject a contradictory reading, including OCR accidentally
                # concatenating the absolute XP with the percentage digits.
                self._rejected += 1
                return False
            if pct is None:
                pct = round(derived, 8)
        accepted = False
        for track, value in ((self._xp, exp), (self._pct, pct)):
            if value is not None:
                accepted |= track.observe(at, _Point(value, level, maximum), manual)
        return accepted

    def observe(self, at, *, exp=None, level=None, exp_percent=None, exp_max=None,
                meso=None, source="ocr"):
        """Return whether a channel confirmed a reading. Missing values are unknown."""
        if source not in ("ocr", "manual"):
            self._rejected += 1
            return False
        if not self._advance(at) or self._paused_at is not None:
            return False
        self._samples += 1
        manual = source == "manual"
        if exp is None and exp_percent is None and meso is None:
            self._missing += 1
            return False
        accepted = self._experience(at, exp, level, exp_percent, exp_max, manual)
        if meso is not None:
            if _integer(meso):
                accepted |= self._wallet.observe(at, _Point(meso), manual)
            else:
                self._rejected += 1
        if accepted:
            self._confirmed += 1
            self._has_manual |= manual
        return accepted

    def set_manual(self, start_at, end_at, *, start, end):
        """Replace the displayed period with two explicitly supplied readings."""
        if not _number(start_at) or not _number(end_at) or end_at <= start_at:
            raise ValueError("Expected two increasing checkpoint times")
        pair = EarningsLedger(max_gap_sec=self._gap)
        for at, reading in ((start_at, start), (end_at, end)):
            if not isinstance(reading, dict):
                raise ValueError("Expected a checkpoint object")
            fields = {k: reading.get(k) for k in _KEYS}
            if not pair.observe(at, source="manual", **fields) or pair._rejected:
                raise ValueError("Invalid checkpoint")
        self._manual = pair

    def clear_manual(self):
        self._manual = None

    def set_valuation(self, *, drop_value=None, consumables=None, drops_in_wallet=False):
        """Set period totals, never append. A missing cost or price is not zero.

        Pass [] for known zero consumption and 0 for no unsold items. Each
        consumption line has quantity, unit_price and optionally in_wallet.
        Lines already paid from the tracked wallet are not deducted again.
        """
        self._prices = _valuation(drop_value, consumables, drops_in_wallet)

    def snapshot(self, at):
        """Build a detached, JSON-safe view. Polling cannot confirm OCR."""
        if not _number(at):
            raise ValueError("Invalid snapshot time")
        source = self._manual or self
        now = source._last if self._manual else max(at, self._last or 0)
        return source._snapshot(now, self._prices)

    def _snapshot(self, now, prices):
        start = now if self._start is None else self._start
        elapsed = now-start
        paused = self._paused_at is not None
        active = elapsed-self._paused_sec-(now-self._paused_at if paused else 0)
        xp, pct, wallet = (track.summary(now) for track in self._tracks)
        absolute, percent, balance = (track.latest for track in self._tracks)
        latest = max((r for r in (absolute, percent) if r), key=lambda r: (r.epoch, r.at), default=None)
        level = latest.point.level if latest else None
        maximum = latest.point.maximum if latest else None

        def current(reading):
            # Keep the last known display when it merely ages out. A new
            # reading must not be paired with a different run segment or
            # a pre-gap percentage, even if the same level is visible.
            if (not reading or reading.point.level != level or reading.epoch != latest.epoch
                    or latest.at - reading.at > self._gap):
                return None
            return reading.point.value

        exp, progress = current(absolute), current(percent)
        remaining = maximum-exp if maximum is not None and exp is not None and exp <= maximum else None
        percent_left = round(100-progress, 8) if progress is not None else None
        eta = basis = None
        for kind, reading, left, hourly in (
                ("exp", self._xp.current, remaining, xp["segment_rate"]),
                ("percent", self._pct.current, percent_left, pct["segment_rate"])):
            if (not paused and reading and reading.at == latest.at and left is not None
                    and (reading.manual or now-reading.at <= self._gap)
                    and (left == 0 or hourly and hourly > 0)):
                eta, basis = (round(3600*left/hourly, 3) if left else 0), kind
                break
        wallet_age = now-balance.at if balance else None
        wallet_stale = bool(balance and (not self._wallet.current or not balance.manual and wallet_age > self._gap))
        # A wallet first opened late in a run can still produce valid changes
        # for its observed intervals. Those do not settle the whole run.
        wallet_partial = bool(balance and (wallet_stale or wallet["gaps"]
                              or active-wallet_age-wallet["coverage"] > self._gap
                              or not balance.manual and _wallet_incomplete(active, wallet["coverage"], self._gap)))
        net = None
        if (wallet["gain"] is not None and not wallet_partial
                and prices["added_drop_value"] is not None and prices["deducted_cost"] is not None):
            net = wallet["gain"] + prices["added_drop_value"] - prices["deducted_cost"]
        coverage = min((s["coverage"] for track, s in zip(self._tracks, (xp, pct, wallet))
                        if track.latest), default=0)
        exp_partial = any(track.latest and not track.latest.manual
                          and _insufficient_coverage(active, s["coverage"], self._gap)
                          for track, s in ((self._xp, xp), (self._pct, pct)))
        gaps = max(xp["gaps"], pct["gaps"], wallet["gaps"])
        stale = any(t.latest and (not t.current or not t.latest.manual and now-t.latest.at > self._gap)
                    for t in self._tracks)
        quality = dict(
            samples=self._samples, confirmed=self._confirmed, missing=self._missing,
            rejected=self._rejected + sum(t.rejected for t in self._tracks),
            corrections=sum(t.corrections for t in self._tracks),
            pending=sum(bool(t.pending) for t in self._tracks), manual=self._has_manual,
            gaps=gaps, pauses=self._cuts, stale=stale, small_sample=coverage < 60,
            partial=bool(gaps or stale or exp_partial or wallet_partial or not coverage),
            exp_samples=self._xp.confirmed, percent_samples=self._pct.confirmed,
            meso_samples=self._wallet.confirmed,
            exp_age_sec=round(now-absolute.at, 6) if absolute else None,
            percent_age_sec=round(now-percent.at, 6) if percent else None,
            meso_age_sec=round(wallet_age, 6) if balance else None,
            exp_coverage_sec=xp["coverage"], percent_coverage_sec=pct["coverage"],
            meso_gaps=wallet["gaps"], meso_stale=wallet_stale, meso_partial=wallet_partial,
            meso_coverage_sec=wallet["coverage"], recent_coverage_sec=xp["recent_coverage"],
            recent_percent_coverage_sec=pct["recent_coverage"],
            recent_meso_coverage_sec=wallet["recent_coverage"],
            recent_truncated=any(s["truncated"] for s in (xp, pct, wallet)),
        )
        return dict(
            elapsed_sec=round(elapsed, 6), active_sec=round(max(0, active), 6), paused=paused,
            exp=exp, level=level, exp_percent=progress, exp_max=maximum,
            exp_gain=xp["gain"], exp_percent_gain=pct["gain"],
            exp_per_hour=xp["hourly"], exp_percent_per_hour=pct["hourly"],
            exp_per_hour_5m=xp["recent"], exp_percent_per_hour_5m=pct["recent"],
            exp_remaining=remaining, exp_percent_remaining=percent_left, eta_sec=eta, eta_basis=basis,
            meso=balance.point.value if balance else None, meso_change=wallet["gain"],
            meso_per_hour=wallet["hourly"], meso_per_hour_5m=wallet["recent"],
            net_estimate=net, net_per_hour=_rate(net, active), **prices,
            trend=_trend(start, {"exp_gain": xp, "exp_percent_gain": pct, "meso_change": wallet}),
            quality=quality)
