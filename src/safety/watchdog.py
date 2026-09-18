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

logger = logging.getLogger("MaplePilot.Safety.Watchdog")


class Watchdog:
    """Monitors player mobility and executes unstuck maneuvers if position remains stationary."""

    def __init__(self, input_controller: Optional[BaseInput] = None) -> None:
        self.input_ctrl = input_controller

    def check(self) -> bool:
        """Call periodically from the engine loop to detect and escape stuck states."""
        if not context.is_running or context.is_paused:
            return False

        threshold = config.get("navigation.stuck_threshold_seconds", 5.0)
        elapsed = time.time() - context.last_move_time

        if elapsed > threshold:
            context.is_stuck = True
            logger.warning(f"Player appears stuck for {elapsed:.1f}s. Performing recovery maneuver...")
            self._recover()
            context.last_move_time = time.time()
            return True

        return False

    def _recover(self) -> None:
        if not self.input_ctrl:
            return

        # 1. Release all held keys
        self.input_ctrl.release_all()
        time.sleep(0.1)

        # 2. Random jump in an escape direction
        dir_key = random.choice(["left", "right"])
        jump_key = config.get("keybindings.jump", "alt")

        self.input_ctrl.key_down(dir_key)
        self.input_ctrl.press(jump_key)
        time.sleep(0.2)
        self.input_ctrl.press(jump_key)
        self.input_ctrl.key_up(dir_key)
        time.sleep(0.3)
