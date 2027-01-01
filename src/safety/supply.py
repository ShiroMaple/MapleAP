"""MSCW supply decisions. Inventory checks never access the input backend."""
from __future__ import annotations

from src.core import frame_work


class SupplyGuard:
    """Two-level HP/MP supply logic with cooldowns and confirmed-depletion hard stop."""

    def __init__(self, supply_cfg: dict):
        self.hp_heal_pct = float(supply_cfg["hp_heal_pct"])
        self.hp_stop_pct = float(supply_cfg["hp_stop_pct"])
        self.mp_heal_pct = float(supply_cfg["mp_heal_pct"])
        self.cooldown_sec = float(supply_cfg["cooldown_sec"])
        self.stop_on_depleted = bool(supply_cfg["stop_on_depleted"])
        self.next_hp_at = float("-inf")
        self.next_mp_at = float("-inf")
        self.allow_mp_during_hp_cooldown = supply_cfg.get("allow_mp_during_hp_cooldown", False)
        self.animation = supply_cfg.get("hp_animation")
        self.last_health = None
        self.hp_sent = 0
        self.mp_sent = 0

    def set_health_pause(self, cutoff: int) -> None:
        """Set once before warmup so the planner and executor share one cutoff."""
        if type(cutoff) is not int or not 0 <= cutoff <= 99:
            raise ValueError("Invalid HP pause threshold")
        self.hp_stop_pct = cutoff

    def ready(self, kind: str, captured: float) -> bool:
        """Only a new observation after the last confirmed cooldown can authorize a dose."""
        if kind == "potion_hp":
            return captured >= self.next_hp_at
        return kind == "potion_mp" and captured >= self.next_mp_at

    def evaluate(self, hp_pct: float | None, mp_pct: float | None, inventory, now: float) -> tuple[str | None, str | None]:
        if hp_pct is None or not 0 < hp_pct <= 100 or hp_pct <= self.hp_stop_pct:
            return "health", None
        # Apply anticipation only to supply timing. The stop uses measured HP.
        threshold = self.hp_heal_pct
        if self.animation and self.last_health and threshold:
            previous, seen = self.last_health
            if (0 < now-seen <= self.animation["max_gap_sec"]
                    and previous-hp_pct >= self.animation["min_drop"]):
                threshold = min(100, threshold+self.animation["anticipate_pct"])
        self.last_health = hp_pct, now
        if hp_pct < threshold:
            if self.stop_on_depleted and inventory is not None and inventory.hp == 0:
                return "hp_potion_depleted", None
            if self.ready("potion_hp", now):
                return None, "potion_hp"
            if not self.allow_mp_during_hp_cooldown:
                return None, None
        if mp_pct is not None and 0 <= mp_pct <= 100 and mp_pct < self.mp_heal_pct:
            if self.stop_on_depleted and inventory is not None and inventory.mp == 0:
                return "mp_potion_depleted", None
            if self.ready("potion_mp", now):
                return None, "potion_mp"
        return None, None

    def mark_sent(self, kind: str, now: float) -> None:
        if kind == "potion_hp":
            self.next_hp_at = now + self.cooldown_sec
            self.hp_sent += 1
        elif kind == "potion_mp":
            self.next_mp_at = now + self.cooldown_sec
            self.mp_sent += 1

    def stats(self) -> dict:
        return dict(hp_sent=self.hp_sent, mp_sent=self.mp_sent)


def inspect_supply_frame(pipe, frame, captured):
    """Sample inventory and advance the guard exactly once per eligible decision."""
    hp_pct, mp_pct = pipe.read_vitals(frame)
    pipe._stock_seq += 1
    inventory = frame_work.timed(
        "stock_ms", pipe.stock_monitor.observe, frame,
        profile=pipe.profile,
        window_id=pipe.window_id,
        sequence=pipe._stock_seq,
        captured_at=captured,
        settings=pipe.potion_stock_cfg,
        potion_keys=pipe.potion_keys,
    )
    stop_reason, supply_action = frame_work.timed(
        "supply_ms", pipe.supply_guard.evaluate, hp_pct, mp_pct, inventory, captured)
    if not stop_reason and supply_action:
        frame_work.request_supply(supply_action, captured)
    stock = dict(hp=inventory.hp, mp=inventory.mp) if inventory is not None else None
    return hp_pct, stop_reason, dict(mp=mp_pct, stock=stock, supply=supply_action)
