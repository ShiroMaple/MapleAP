"""A compact record of the decision as published, independent of execution.

The executor can legitimately replace a requested attack with a wait or step.
Never restore a receipt, time, measured position, health or target from this
map. Only the original immutable scalar decision fields may be projected.
"""
from __future__ import annotations

_FIELDS = ("action", "reason", "eligible", "side", "supply")


def remember_intent(row):
    row["planned_intent"] = {key: row[key] for key in _FIELDS if key in row}


def recorded_intent(row):
    original = row.get("planned_intent")
    if not isinstance(original, dict) or not original or len(original) > len(_FIELDS):
        return row
    for key, value in original.items():
        if key not in _FIELDS or value is not None and not (
                type(value) is bool if key == "eligible" else type(value) is str and len(value) <= 96):
            return row
    return {**row, **original}


def has_receipt(row, *, preserve_legacy=False):
    sent = row.get("sent")
    if not isinstance(sent, str) or not sent:
        return False
    if sent != "superseded" or row.get("receipt_replaced") is True:
        return True
    if preserve_legacy and "planned_intent" not in row:
        # Legacy viewers displayed the recorded token, even if ambiguous.
        return True
    from .schema import number
    return number(row.get("execute_done")) is not None
