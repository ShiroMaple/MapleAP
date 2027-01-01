"""Review a finished run without modifying its observed readings or experience.

Persist the original snapshot and the normalized settlement separately. A price
of None is unknown. Rows reflected in the wallet are reported at full value
but never added or subtracted a second time.
"""
from __future__ import annotations

from copy import deepcopy

from src.earnings.ledger import _MAX_INTEGER, _integer, _number, _rate, _wallet_incomplete


MAX_ITEMS = 256
MAX_NAME = 64
_FIELDS = {"version", "meso_start", "meso_end", "meso_change", "drops", "consumables"}
_LINE = {"name", "quantity", "unit_price", "in_wallet"}


class SettlementError(ValueError):
    """A stable reason and optional one-based row index for localized feedback."""

    def __init__(self, reason="invalid", row=None):
        self.reason = reason
        self.row = row
        super().__init__(reason)


def _signed(value):
    return type(value) is int and abs(value) <= _MAX_INTEGER


def normalize_settlement(raw: dict | None) -> dict:
    """Validate manual input or an imported JSON record and return a fresh copy."""
    if raw is None or isinstance(raw, dict) and not raw:
        return {}
    if not isinstance(raw, dict) or not raw.keys() <= _FIELDS:
        raise SettlementError()
    if type(raw.get("version", 1)) is not int or raw.get("version", 1) != 1:
        raise SettlementError("version")
    start, end, change = (raw.get(k) for k in ("meso_start", "meso_end", "meso_change"))
    if start is not None or end is not None:
        if change is not None or not _integer(start) or not _integer(end):
            raise SettlementError("range")
    if change is not None and not _signed(change):
        raise SettlementError("change")
    clean = dict(version=1, meso_start=start, meso_end=end, meso_change=change)
    count = 0
    for kind in ("drops", "consumables"):
        rows = raw.get(kind, [])
        if not isinstance(rows, list):
            raise SettlementError()
        if count + len(rows) > MAX_ITEMS:
            raise SettlementError("limit")
        clean[kind] = []
        total = units = 0
        for entry in rows:
            count += 1
            if not isinstance(entry, dict) or not entry.keys() <= _LINE:
                raise SettlementError("invalid", count)
            name, quantity = entry.get("name"), entry.get("quantity")
            price, paid = entry.get("unit_price"), entry.get("in_wallet", False)
            if not isinstance(name, str) or not name.strip() or len(name) > MAX_NAME or not name.isprintable():
                raise SettlementError("name", count)
            if not _integer(quantity, 1):
                raise SettlementError("quantity", count)
            if price is not None and not _integer(price):
                raise SettlementError("price", count)
            if type(paid) is not bool:
                raise SettlementError("invalid", count)
            units += quantity
            if price is not None:
                total += price * quantity
            if not _integer(units) or not _integer(total):
                raise SettlementError("overflow", count)
            clean[kind].append(dict(name=name.strip(), quantity=quantity, unit_price=price, in_wallet=paid))
    if not count and start is None and change is None:
        return {}
    return clean


def _values(rows):
    quantity = unknown = total = adjustment = 0
    missing = False
    for row in rows:
        units, price, included = row["quantity"], row["unit_price"], row["in_wallet"]
        quantity += units
        if price is None:
            unknown += units
            missing |= not included
        else:
            total += units * price
            if not included:
                adjustment += units * price
    return dict(quantity=quantity, unknown=unknown, value=None if unknown else total,
                adjustment=None if missing else adjustment)


def apply_settlement(snapshot: dict, settlement: dict | None) -> dict:
    """Overlay the selected wallet and line items onto an untouched base snapshot.

    An explicitly submitted wallet-only statement uses its change as the
    estimate, with no other adjustments entered. Incomplete automatic balance
    data and unpriced adjustments are never extrapolated to a complete net.
    """
    if not isinstance(snapshot, dict):
        raise SettlementError("snapshot")
    record = normalize_settlement(settlement)
    result = deepcopy(snapshot)
    if not record:
        return result
    active = snapshot.get("active_sec")
    if active is not None and not _number(active):
        raise SettlementError("snapshot")
    duration = active or 0
    change = record["meso_change"]
    if record["meso_start"] is not None:
        source = "manual_range"
        change = record["meso_end"] - record["meso_start"]
    elif change is not None:
        source = "manual_change"
    else:
        source = "automatic"
        change = snapshot.get("meso_change")
        if change is not None and not _signed(change):
            raise SettlementError("snapshot")
    if source != "automatic":
        result.update(meso=record["meso_end"], meso_per_hour=_rate(change, duration),
                      meso_per_hour_5m=None)
    quality = snapshot.get("quality") or {}
    if not isinstance(quality, dict):
        raise SettlementError("snapshot")
    incomplete = source == "automatic" and (
        quality.get("meso_partial") or quality.get("meso_gaps", quality.get("gaps"))
        or quality.get("meso_stale", quality.get("stale"))
        # Older reports could mark a short mid-run wallet observation as
        # complete. Recheck its measured coverage without altering history.
        or "meso_coverage_sec" in quality and not quality.get("manual")
        and _wallet_incomplete(duration, quality["meso_coverage_sec"]))
    drops, costs = (_values(record[k]) for k in ("drops", "consumables"))
    included = {row["in_wallet"] for row in record["drops"]}
    net = None
    if change is None:
        status = "wallet_missing"
    elif incomplete:
        status = "wallet_gap"
    elif drops["adjustment"] is None or costs["adjustment"] is None:
        status = "unpriced"
    else:
        net = change + drops["adjustment"] - costs["adjustment"]
        if not _signed(net):
            raise SettlementError("overflow")
        status = "complete" if drops["quantity"] or costs["quantity"] else "wallet_only"
    result.update(
        wallet_source=source, meso_change=change, settlement_status=status,
        drop_quantity=drops["quantity"], unpriced_drop_quantity=drops["unknown"],
        drop_value=drops["value"], added_drop_value=drops["adjustment"],
        drops_in_wallet=None if len(included) > 1 else True in included,
        consumption_quantity=costs["quantity"], unpriced_quantity=costs["unknown"],
        consumption_cost=costs["value"], deducted_cost=costs["adjustment"],
        net_estimate=net, net_per_hour=_rate(net, duration),
    )
    return result
