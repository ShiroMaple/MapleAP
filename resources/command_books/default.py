"""
Default CommandBook template for MapleStory Worlds / Artale.
"""

from src.combat.base import Buff, Command
from src.core.config import config


class Key:
    """Default key mapping class for this job."""
    ATTACK = "ctrl"
    SKILL_1 = "1"
    SKILL_2 = "2"
    BUFF_1 = "3"


class Attack(Command):
    def execute(self) -> None:
        if self.input_ctrl:
            self.input_ctrl.press(Key.ATTACK)


class Skill1(Command):
    def execute(self) -> None:
        if self.input_ctrl:
            self.input_ctrl.press(Key.SKILL_1)


class JobBuff(Buff):
    def __init__(self, input_controller=None) -> None:
        super().__init__(interval_seconds=180.0, input_controller=input_controller)

    def cast_buffs(self) -> None:
        if self.input_ctrl:
            self.input_ctrl.press(Key.BUFF_1)
