"""Advisory, one-shot supply warnings. This observer cannot request input."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .effectiveness import FOLLOWUP_SEC
from .metrics import dose_receipt

NOTICES = frozenset(("health_falling", "supply_blocked", "supply_no_rise",
                     "supply_stock_used", "supply_stock_unchanged"))


@dataclass
class _Press:
    stamp: float
    before: float
    stock: int | None
    compared: bool = False
    decreased: bool = False
    sampled: bool = False


class SupplyWatch:
    """Retain only uninterrupted, ordered evidence. Unknown is not a failure."""

    def __init__(self):
        self.history = deque(maxlen=4)
        self.falling = False
        self.rejections = {}
        self.pending = {}
        self.receipts = {}

    def observe(self, row, at, thresholds):
        now = row.get("time")
        if now is None or now > at:
            self.__init__()
            return
        hp = row.get("hp")
        threshold = thresholds.get("hp_pct")
        if self.history and not self.history[-1][0] < now <= self.history[-1][0] + FOLLOWUP_SEC:
            self.__init__()
        if hp is None or threshold is None:
            self.history.clear()
            self.falling = False
        else:
            self.history.append((now, hp))
            falling = (hp < threshold and len(self.history) == self.history.maxlen
                       and now - self.history[0][0] <= FOLLOWUP_SEC
                       and all(a[1] > b[1] for a, b in zip(self.history, list(self.history)[1:])))
            if falling and not self.falling:
                yield "health_falling", dict(hp_pct=threshold, hp=hp, supply="potion_hp",
                                             frame=row.get("frame"), hp_before=self.history[0][1])
            self.falling = falling
        for name in ("hp", "mp"):
            value = row.get(name)
            if value is None or value >= thresholds.get(name+"_pct", 0):
                self.rejections.pop(name, None)
            dose = self.pending.get(name)
            if not dose or now <= dose.stamp:
                continue
            if now > dose.stamp + FOLLOWUP_SEC:
                self.pending.pop(name)
                if (dose.sampled and value is not None and value <= dose.before
                        and now <= dose.stamp + 2 * FOLLOWUP_SEC):
                    kind = ("supply_stock_used" if dose.decreased else "supply_stock_unchanged"
                            if dose.compared else "supply_no_rise")
                    yield kind, dict(supply="potion_"+name, frame=row.get("frame"),
                                     **{name+"_before": dose.before, name: value})
                continue
            if value is not None:
                if value > dose.before:
                    self.pending.pop(name)
                    continue
                dose.sampled = True
            stock = row.get("stock_"+name)
            if type(dose.stock) is int and type(stock) is int:
                dose.compared = True
                dose.decreased |= stock < dose.stock

    def execution(self, row, at):
        row = dose_receipt(row)
        sent = row.get("sent")
        key = row.get("supply") or row.get("action") or sent
        stamp = row.get("time")
        if key not in ("potion_hp", "potion_mp") or stamp is None or stamp > at:
            return
        name = key[-2:]
        if stamp <= self.receipts.get(name, -1):
            return
        self.receipts[name] = stamp
        if sent in ("supply_discarded", "discarded"):
            previous, n = self.rejections.get(name, (0, 0))
            n = n + 1 if stamp - previous <= FOLLOWUP_SEC else 1
            self.rejections[name] = stamp, n
            if n == 2:
                yield "supply_blocked", dict(supply=key, frame=row.get("frame"), sent=sent)
            return
        self.rejections.pop(name, None)
        if sent != key:
            return
        self.pending.pop(name, None)
        press, before = row.get("press_time"), row.get(name)
        if press is not None and stamp <= press <= at and before is not None:
            self.pending[name] = _Press(press, before, row.get("stock_"+name))
