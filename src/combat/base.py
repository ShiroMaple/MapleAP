"""
Base classes for character job abilities, movements, and buff rotations.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
import math
import time
from typing import Optional, Tuple
from src.core.config import config
from src.core.context import context
from src.input.base import BaseInput


class Command(ABC):
    """Abstract base command for in-game skills and movements."""

    def __init__(self, input_controller: Optional[BaseInput] = None) -> None:
        self.input_ctrl = input_controller

    @abstractmethod
    def execute(self) -> None:
        pass


class Move(Command):
    """Standard horizontal and ladder movement towards target coordinates."""

    def __init__(self, target_x: float, target_y: float, input_controller: Optional[BaseInput] = None) -> None:
        super().__init__(input_controller)
        self.target_x = target_x
        self.target_y = target_y

    def execute(self) -> None:
        if not self.input_ctrl:
            return

        curr_x, curr_y = context.player_pos
        dx = self.target_x - curr_x
        dy = self.target_y - curr_y
        tol = config.get("navigation.move_tolerance", 3.5)

        # Horizontal movement
        if abs(dx) > tol:
            move_key = config.get("keybindings.right", "right") if dx > 0 else config.get("keybindings.left", "left")
            self.input_ctrl.key_down(move_key)
            # Estimate move duration
            time.sleep(min(0.35, max(0.08, abs(dx) * 0.04)))
            self.input_ctrl.key_up(move_key)

        # Vertical movement (jump or fall)
        if dy < -tol * 1.5:
            # Target is higher -> Jump
            jump_key = config.get("keybindings.jump", "alt")
            self.input_ctrl.press(jump_key)
        elif dy > tol * 1.5:
            # Target is lower -> Down jump
            down_key = config.get("keybindings.down", "down")
            jump_key = config.get("keybindings.jump", "alt")
            self.input_ctrl.key_down(down_key)
            self.input_ctrl.press(jump_key)
            self.input_ctrl.key_up(down_key)


class Adjust(Command):
    """Fine-tuning micro-movement to land precisely on a platform or NPC."""

    def __init__(self, target_x: float, target_y: float, input_controller: Optional[BaseInput] = None) -> None:
        super().__init__(input_controller)
        self.target_x = target_x
        self.target_y = target_y

    def execute(self) -> None:
        if not self.input_ctrl:
            return

        curr_x, _ = context.player_pos
        dx = self.target_x - curr_x
        adj_tol = config.get("navigation.adjust_tolerance", 1.5)

        if abs(dx) > adj_tol:
            move_key = config.get("keybindings.right", "right") if dx > 0 else config.get("keybindings.left", "left")
            self.input_ctrl.press(move_key, down_time=0.04)


class Buff(Command):
    """Periodic buff management."""

    def __init__(self, interval_seconds: float = 120.0, input_controller: Optional[BaseInput] = None) -> None:
        super().__init__(input_controller)
        self.interval = interval_seconds
        self.last_cast = 0.0

    def execute(self) -> None:
        now = time.time()
        if now - self.last_cast >= self.interval:
            self.cast_buffs()
            self.last_cast = now

    def cast_buffs(self) -> None:
        """Override in subclass to trigger specific buff hotkeys."""
        pass
