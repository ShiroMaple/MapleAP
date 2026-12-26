"""Translate measured route and HUD evidence into a battle-map decision."""

from dataclasses import replace
from math import dist

from src.decision import grinding, movement
from src.decision.resources import Hud, Inventory, PotionState


class BattleMapController:
    """Track the decision state for a single capture or trial session."""

    def __init__(self) -> None:
        self._profile: str | None = None
        self._checkpoint: object = None
        self._goal_number = 0
        self._state = grinding.State()
        self._potion_window = 0
        self._potion_keys = ("", "")

    def start_session(self) -> None:
        """Restart patrol while keeping confirmed stock for the same window and keys."""
        hp, mp = self._state.hp, self._state.mp
        self._state = grinding.State(
            hp=PotionState(stock_at=hp.stock_at, empty=hp.empty),
            mp=PotionState(stock_at=mp.stock_at, empty=mp.empty),
        )
        self._checkpoint = None

    def evaluate(self, **evidence) -> dict:
        _, telemetry = self.step(**evidence)
        return telemetry

    def step(
        self,
        *,
        now: float,
        captured_at: float | None,
        sequence: int,
        profile: str,
        observed_map: str,
        approved_map: str,
        map_ready: bool,
        route: object,
        waypoint_index: int,
        waypoint: tuple[float, float] | None,
        position: tuple[float, float] | None,
        target: str | None,
        health: tuple[float, float] | None,
        blocked: bool,
        limits: grinding.Limits,
        requested: grinding.Session = grinding.Session.RUNNING,
        inventory: Inventory | None = None,
        route_step: bool = False,
        window_id: int = 0,
        potion_keys: tuple[str, str] = ("", ""),
    ) -> tuple[grinding.Decision, dict]:
        if profile != self._profile:
            self._profile = profile
            self._state = grinding.State()
        if window_id > 0:
            new_window = window_id != self._potion_window
            hp, mp = self._state.hp, self._state.mp
            if new_window or potion_keys[0] != self._potion_keys[0]:
                hp = replace(hp, stock_at=None, empty=False)
            if new_window or potion_keys[1] != self._potion_keys[1]:
                mp = replace(mp, stock_at=None, empty=False)
            if hp is not self._state.hp or mp is not self._state.mp:
                self._state = replace(self._state, hp=hp, mp=mp)
            self._potion_window = window_id
            self._potion_keys = potion_keys
        checkpoint = (profile, window_id, observed_map, approved_map, route, waypoint_index, waypoint)
        if checkpoint != self._checkpoint:
            self._checkpoint = checkpoint
            self._goal_number += 1
        goal = str(self._goal_number) if waypoint is not None else None

        if inventory is not None and not 0 <= now - inventory.captured_at <= limits.inventory_max_age:
            inventory = None
        frame = None
        if captured_at is not None:
            approach = None
            if goal is not None and position is not None and waypoint is not None:
                approach = movement.Observation(goal, sequence, captured_at, dist(position, waypoint))
            hud = Hud(sequence, captured_at, *health) if health is not None else None
            frame = grinding.Frame(
                captured_at,
                bool(approved_map and map_ready and observed_map == approved_map),
                approach,
                target,
                hud,
                inventory,
                route_step,
            )
        request = grinding.Session.FOCUS_BLOCKED if blocked else requested
        decision = grinding.decide(self._state, grinding.Snapshot(now, request, goal, frame), limits)
        self._state = decision.state
        return decision, {
            "waypoint": waypoint_index + 1 if goal is not None else None,
            "map_id": observed_map,
            "action": decision.action.value,
            "reason": decision.reason,
            "potion": decision.potion.value if decision.potion else None,
            "inventory": {"hp": inventory.hp, "mp": inventory.mp} if inventory else None,
            "recovery_attempts": decision.state.movement_state.attempts,
        }
