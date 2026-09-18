"""
Dual-mode navigation orchestrator: Routine route cruising with dynamic mob engagement hooks.
"""

from __future__ import annotations
import logging
import math
import time
from typing import Optional

from src.combat.base import Adjust, Move
from src.combat.loader import CommandBook
from src.core.config import config
from src.core.context import context
from src.input.base import BaseInput
from src.navigation.components import Point
from src.navigation.routine import Routine

logger = logging.getLogger("MaplePilot.Combat.Strategy")


class DualModeNavigator:
    """Coordinates Routine waypoint traversal while allowing local detours to eliminate nearby mobs."""

    def __init__(self, input_controller: BaseInput, command_book: Optional[CommandBook] = None) -> None:
        self.input_ctrl = input_controller
        self.command_book = command_book
        self.last_hunt_time = 0.0

    def cycle(self) -> None:
        """Single navigation/combat tick called by the main bot engine loop."""
        if not context.is_running or context.is_paused:
            return

        # 1. Check Rune Priority
        if context.rune_active and config.get("safety.rune_solver.enabled", True):
            self._handle_rune_priority()
            return

        # 2. Check Dynamic Mob Engagement Hook
        if config.get("navigation.enable_dynamic_hunting", True):
            engaged = self._try_engage_nearby_mobs()
            if engaged:
                return

        # 3. Standard Routine Progression
        self._progress_routine()

    def _progress_routine(self) -> None:
        routine: Routine = context.routine
        if not routine or len(routine) == 0:
            return

        # Record current position in layout quadtree
        if config.get("navigation.record_layout", True) and context.layout:
            context.layout.add(context.player_pos[0], context.player_pos[1])

        current_elem = routine[routine.index]

        if isinstance(current_elem, Point):
            px, py = context.player_pos
            tx, ty = current_elem.x, current_elem.y
            dist = math.hypot(px - tx, py - ty)
            tol = config.get("navigation.move_tolerance", 3.5)

            if dist <= tol:
                # Arrived at point
                if current_elem.adjust:
                    Adjust(tx, ty, self.input_ctrl).execute()

                # Execute bound skills/actions
                current_elem.execute()

                # Step to next instruction
                routine.step()
            else:
                # Move towards point
                Move(tx, ty, self.input_ctrl).execute()
        else:
            # Control flow instruction (Jump, Label, Setting, Wait)
            current_elem.execute()
            routine.step()

    def _try_engage_nearby_mobs(self) -> bool:
        """If mobs are detected in visual range within max deviation, perform local attack."""
        mobs = context.detected_mobs
        if not mobs:
            return False

        now = time.time()
        if now - self.last_hunt_time < 0.4:
            return False

        # Filter mobs within comfortable distance (in screen pixel radius)
        max_dist = config.get("navigation.max_hunt_deviation_pixels", 250)
        close_mobs = [m for m in mobs if m.distance_to_player <= max_dist]

        if not close_mobs:
            return False

        target_mob = close_mobs[0]
        # Face mob direction and attack
        screen_w = context.window_rect.get("width", 1280)
        mob_x = target_mob.center[0]

        if mob_x < screen_w // 2 - 30:
            left_key = config.get("keybindings.left", "left")
            self.input_ctrl.press(left_key, down_time=0.04)
        elif mob_x > screen_w // 2 + 30:
            right_key = config.get("keybindings.right", "right")
            self.input_ctrl.press(right_key, down_time=0.04)

        attack_key = config.get("keybindings.attack", "ctrl")
        self.input_ctrl.press(attack_key)
        self.last_hunt_time = now
        return True

    def _handle_rune_priority(self) -> None:
        """Move towards the rune position."""
        rx, ry = context.rune_pos
        px, py = context.player_pos
        dist = math.hypot(px - rx, py - ry)
        tol = config.get("navigation.move_tolerance", 3.5)

        if dist > tol:
            Move(rx, ry, self.input_ctrl).execute()
        else:
            # Reached rune -> trigger interact
            interact_key = config.get("keybindings.interact", "space")
            self.input_ctrl.press(interact_key, down_time=0.2)
            time.sleep(0.5)
