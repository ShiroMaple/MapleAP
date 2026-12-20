"""Potion rules over explicitly timestamped HUD and inventory observations."""

from dataclasses import dataclass, replace
from enum import Enum
from math import isfinite

INVENTORY_MAX_AGE = 2.0


class Resource(Enum):
    HP = "hp"
    MP = "mp"


@dataclass(frozen=True)
class PotionRule:
    threshold: float
    cooldown: float
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isfinite(self.threshold) or not 0 <= self.threshold <= 100:
            raise ValueError("Potion threshold must be a percentage")
        if not isfinite(self.cooldown) or self.cooldown <= 0:
            raise ValueError("Potion cooldown must be finite and positive")


@dataclass(frozen=True)
class Hud:
    sequence: int
    captured_at: float
    hp: float | None
    mp: float | None


@dataclass(frozen=True)
class Inventory:
    captured_at: float
    hp: int | None = None
    mp: int | None = None


@dataclass(frozen=True)
class PotionState:
    stock_at: float | None = None
    empty: bool = False
    last_use_at: float | None = None
    used_hud_sequence: int = -1


def observe_stock(
    state: PotionState, count: int | None, captured_at: float
) -> tuple[PotionState, bool]:
    """Return an alert on the transition to confirmed depletion."""
    if type(count) is not int or count < 0:
        return state, False
    if state.stock_at is not None and captured_at <= state.stock_at:
        return state, False
    empty = count == 0
    return replace(state, stock_at=captured_at, empty=empty), empty and not state.empty


def should_use(
    state: PotionState, rule: PotionRule, hud: Hud, percent: float | None, now: float
) -> bool:
    return (
        rule.enabled
        and not state.empty
        and percent is not None
        and 0 < percent <= rule.threshold
        and hud.sequence > state.used_hud_sequence
        and (state.last_use_at is None or now - state.last_use_at >= rule.cooldown)
    )
