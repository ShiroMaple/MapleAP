from __future__ import annotations

from collections.abc import Mapping
from math import isfinite


def _encode_time(value: float) -> float | None:
    if value == float("-inf"):
        return None
    if type(value) in (int, float) and isfinite(value):
        return float(value)
    raise ValueError(f"Non-finite buff timer value: {value!r}")


def _decode_time(value: object) -> float:
    if value is None:
        return float("-inf")
    if type(value) in (int, float) and isfinite(value):
        return float(value)
    raise ValueError(f"Invalid buff timer value: {value!r}")


class BuffTimers:
    def __init__(self, intervals: Mapping[str, float]) -> None:
        self._intervals = dict(intervals)
        self._next_due = {name: float("-inf") for name in self._intervals}
        self.blocked_until = float("-inf")

    def due(self, now: float) -> str | None:
        if now < self.blocked_until:
            return None
        for name, ready_at in self._next_due.items():
            if now >= ready_at:
                return name
        return None

    def block(self, now: float, duration: float) -> None:
        self.blocked_until = max(self.blocked_until, now + duration)

    def sent(self, name: str, now: float, duration: float) -> None:
        self._next_due[name] = now + self._intervals[name]
        self.block(now, duration)

    def snapshot(self) -> dict[str, object]:
        return {
            "next_due": {name: _encode_time(ready_at) for name, ready_at in self._next_due.items()},
            "blocked_until": _encode_time(self.blocked_until),
        }

    def restore(self, state: Mapping[str, object]) -> None:
        if not isinstance(state, Mapping):
            raise ValueError("Buff timer snapshot must be a mapping")
        raw_due = state.get("next_due")
        if not isinstance(raw_due, Mapping):
            raise ValueError("Buff timer snapshot missing next_due mapping")
        if "blocked_until" not in state:
            raise ValueError("Buff timer snapshot missing blocked_until")
        decoded_due: dict[str, float] = {}
        for name, raw_val in raw_due.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"Invalid buff name in snapshot: {name!r}")
            decoded_due[name] = _decode_time(raw_val)
        blocked_until = _decode_time(state["blocked_until"])
        self._next_due = {
            name: decoded_due.get(name, float("-inf"))
            for name in self._intervals
        }
        self.blocked_until = blocked_until
