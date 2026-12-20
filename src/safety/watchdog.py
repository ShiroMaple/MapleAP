"""
Anti-stuck watchdog to recover characters blocked by map terrain or obstacles.
"""

from __future__ import annotations
import logging
import random
import time
from typing import Optional

from src.core.config import config
from src.core.context import context
from src.input.base import BaseInput

logger = logging.getLogger("MSAP.Safety.Watchdog")


class Watchdog:
    """Monitors player mobility and executes unstuck maneuvers if position remains stationary."""

    def __init__(self, input_controller: Optional[BaseInput] = None) -> None:
        self.input_ctrl = input_controller

    def check(self) -> bool:
        """Call periodically from the engine loop to detect and escape stuck states."""
        if not context.is_running or context.is_paused:
            return False

        mode = str(config.get("navigation.patrol_mode", "generic")).strip().lower()
        if mode == "off" or not config.get("safety.watchdog.enabled", True):
            context.is_stuck = False
            context.last_move_time = time.time()
            return False

        threshold = config.get("navigation.stuck_threshold_seconds", 5.0)
        elapsed = time.time() - context.last_move_time

        if elapsed > threshold:
            context.is_stuck = True
            logger.warning(f"Player appears stuck for {elapsed:.1f}s. Performing recovery maneuver...")
            self.recover_once()
            context.last_move_time = time.time()
            return True

        return False

    def _pick_recovery_direction(self) -> str:
        """Prefer walking toward the active Routine target X; fallback randomly when unknown."""
        routine = getattr(context, "routine", None)
        if routine is not None and len(routine) > 0:
            idx = getattr(routine, "index", 0)
            if 0 <= idx < len(routine):
                elem = routine[idx]
                if hasattr(elem, "x"):
                    dx = float(elem.x) - float(context.player_pos[0])
                    if abs(dx) > 0.5:
                        return "right" if dx > 0 else "left"
        return random.choice(["left", "right"])

    def recover_once(self, *, walk_budget_ms: float | None = None) -> None:
        if not self.input_ctrl:
            return

        self.input_ctrl.release_all()
        if walk_budget_ms is not None:
            direction = self._pick_recovery_direction()
            key = str(config.get(f"keybindings.{direction}", direction))
            self.input_ctrl.press(key, down_time=walk_budget_ms / 1000.0)
            context.set_facing(direction)
            return

        # Legacy recovery allows longer movement and optional jumping.
        time.sleep(0.1)

        # 2. Safe flat walk pull-back using active Profile keys (jump only if explicitly allowed)
        direction = self._pick_recovery_direction()
        dir_key = str(config.get(f"keybindings.{direction}", direction))
        allow_jump = bool(config.get("navigation.watchdog_allow_jump", False))

        self.input_ctrl.key_down(dir_key)
        try:
            if allow_jump:
                jump_key = str(config.get("keybindings.jump", "alt"))
                self.input_ctrl.press(jump_key)
                time.sleep(0.2)
            else:
                time.sleep(0.28)
        finally:
            self.input_ctrl.key_up(dir_key)

        context.set_facing(direction)
        time.sleep(0.15)
