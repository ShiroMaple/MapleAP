"""
Beginner (新手/初心) CommandBook for MapleStory Classic.
"""

import time
from src.combat.base import Buff, Command
from src.core.config import config
from src.input.humanizer import Humanizer


class Key:
    """Key mappings for Beginner job."""
    ATTACK = config.get("keybindings.attack", "ctrl")
    JUMP = config.get("keybindings.jump", "alt")
    LOOT = config.get("keybindings.loot", "z")
    POTION_HP = config.get("keybindings.potion_hp", "page down")
    POTION_MP = config.get("keybindings.potion_mp", "page up")


class Attack(Command):
    """Basic standard single attack."""
    def execute(self) -> None:
        if self.input_ctrl:
            down_t = Humanizer.get_down_time()
            self.input_ctrl.press(Key.ATTACK, down_time=down_t)


class DoubleAttack(Command):
    """Consecutive double attack combo."""
    def execute(self) -> None:
        if self.input_ctrl:
            self.input_ctrl.press(Key.ATTACK, down_time=Humanizer.get_down_time())
            time.sleep(0.4)
            self.input_ctrl.press(Key.ATTACK, down_time=Humanizer.get_down_time())


class Loot(Command):
    """Loot nearby dropped mesos and items."""
    def execute(self) -> None:
        if self.input_ctrl:
            for _ in range(3):
                self.input_ctrl.press(Key.LOOT, down_time=0.04)
                time.sleep(0.12)


class JumpAttack(Command):
    """Jump and attack combo."""
    def execute(self) -> None:
        if self.input_ctrl:
            self.input_ctrl.press(Key.JUMP, down_time=0.05)
            time.sleep(0.1)
            self.input_ctrl.press(Key.ATTACK, down_time=Humanizer.get_down_time())


class JobBuff(Buff):
    """Beginner job buff (passive or long-interval recovery)."""
    def __init__(self, input_controller=None) -> None:
        super().__init__(interval_seconds=600.0, input_controller=input_controller)

    def cast_buffs(self) -> None:
        pass
