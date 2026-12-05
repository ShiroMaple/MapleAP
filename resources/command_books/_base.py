"""
Shared command helpers and dynamic key resolver reused across all job CommandBooks.
"""

from __future__ import annotations
import time
from typing import Dict, Tuple

from src.combat.base import BaseJobDefinition, Buff, Command
from src.combat.physics import PhysicsController
from src.core.config import config
from src.core.context import context
from src.input.humanizer import Humanizer


def sleep_interruptible(seconds: float) -> bool:
    """Sleep in short slices, returning False early if engine paused or stopped."""
    was_running = context.is_running
    deadline = time.time() + max(0.0, seconds)
    while True:
        if context.is_paused or (was_running and not context.is_running):
            return False
        rem = deadline - time.time()
        if rem <= 0.0:
            return True
        time.sleep(min(0.05, rem))


class DynamicKeyLookup:
    """Base dynamic key resolver backed by active Profile `keybindings.*` config."""

    CONFIG_MAP: Dict[str, Tuple[str, str]] = {
        "attack": ("keybindings.attack", "ctrl"),
        "sub_attack": ("keybindings.sub_attack", "c"),
        "jump": ("keybindings.jump", "alt"),
        "loot": ("keybindings.loot", "z"),
        "potion_hp": ("keybindings.potion_hp", "page down"),
        "potion_mp": ("keybindings.potion_mp", "page up"),
        "buff_1": ("keybindings.buff_1", "3"),
        "skill_1": ("keybindings.skill_1", "1"),
        "skill_2": ("keybindings.skill_2", "2"),
    }

    @classmethod
    def resolve(cls, name: str, default: str = "") -> str:
        path, fallback = cls.CONFIG_MAP.get(name.lower(), (f"keybindings.{name.lower()}", default))
        return str(config.get(path, fallback))


class BasicAttack(Command):
    """Standard ground primary attack respecting profile keybindings and humanizer."""

    def execute(self) -> None:
        if self.input_ctrl:
            down_t = Humanizer.get_down_time()
            self.input_ctrl.press(DynamicKeyLookup.resolve("attack", "ctrl"), down_time=down_t)


class BasicSubAttack(Command):
    """Secondary attack / finisher command respecting profile `keybindings.sub_attack`."""

    def execute(self) -> None:
        if self.input_ctrl:
            down_t = Humanizer.get_down_time()
            self.input_ctrl.press(DynamicKeyLookup.resolve("sub_attack", "c"), down_time=down_t)


class BasicLoot(Command):
    """Loot nearby dropped mesos and items."""

    def execute(self) -> None:
        if self.input_ctrl:
            loot_key = DynamicKeyLookup.resolve("loot", "z")
            for idx in range(3):
                if context.is_paused:
                    break
                self.input_ctrl.press(loot_key, down_time=0.04)
                if idx < 2 and not sleep_interruptible(0.12):
                    break


class BasicJumpAttack(Command):
    """Jump + attack combo scaled dynamically by effective Speed/Jump kinematics."""

    APEX_DELAY_FACTOR: float = 0.25
    MIN_DELAY_SEC: float = 0.055
    MAX_DELAY_SEC: float = 0.22

    def execute(self) -> None:
        if not self.input_ctrl:
            return
        jump_key = DynamicKeyLookup.resolve("jump", "alt")
        attack_key = DynamicKeyLookup.resolve("attack", "ctrl")
        tap_sec = max(0.03, float(config.get("physics.jump_tap_ms", 52.0)) / 1000.0)
        eff_apex_ms = PhysicsController(self.input_ctrl).effective_jump_apex_ms()
        apex_delay_sec = min(
            self.MAX_DELAY_SEC,
            max(self.MIN_DELAY_SEC, (eff_apex_ms * self.APEX_DELAY_FACTOR) / 1000.0),
        )
        self.input_ctrl.press(jump_key, down_time=tap_sec)
        if sleep_interruptible(apex_delay_sec):
            self.input_ctrl.press(attack_key, down_time=Humanizer.get_down_time())


class BaseMSCWJob(BaseJobDefinition):
    """
    Shared base class for MSCW job CommandBooks.
    Provides conservative baseline attack, jump-attack, loot, and profile keybindings
    so advancement skeletons inherit runnable combat primitives without code duplication.
    """

    DEFAULT_ATTACK_REACH: Dict[str, float] = {
        "attack_reach_x": 135.0,
        "attack_reach_up": 90.0,
        "attack_reach_down": 55.0,
    }
    KEY_CONFIG_MAP: Dict[str, Tuple[str, str]] = dict(DynamicKeyLookup.CONFIG_MAP)
    COMMANDS = {
        "attack": BasicAttack,
        "subattack": BasicSubAttack,
        "jumpattack": BasicJumpAttack,
        "loot": BasicLoot,
    }
