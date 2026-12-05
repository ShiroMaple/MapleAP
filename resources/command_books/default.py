"""
Default CommandBook template for MapleStory Worlds / Artale.
"""

from src.combat.base import Buff, Command
from src.core.config import config


class Key:
    """Dynamic key mapping lookup for this job (resolves active Profile at execution time)."""

    CONFIG_MAP = {
        "attack": ("keybindings.attack", "ctrl"),
        "skill_1": ("keybindings.skill_1", "1"),
        "skill_2": ("keybindings.skill_2", "2"),
        "buff_1": ("keybindings.buff_1", "3"),
    }

    @classmethod
    def resolve(cls, name: str, default: str = "") -> str:
        path, fallback = cls.CONFIG_MAP.get(name.lower(), (f"keybindings.{name.lower()}", default))
        return str(config.get(path, fallback))


class Attack(Command):
    def execute(self) -> None:
        if self.input_ctrl:
            self.input_ctrl.press(Key.resolve("attack", "ctrl"))


class Skill1(Command):
    def execute(self) -> None:
        if self.input_ctrl:
            self.input_ctrl.press(Key.resolve("skill_1", "1"))


class JobBuff(Buff):
    def __init__(self, input_controller=None) -> None:
        super().__init__(interval_seconds=180.0, input_controller=input_controller)

    def cast_buffs(self) -> None:
        if self.input_ctrl:
            self.input_ctrl.press(Key.resolve("buff_1", "3"))
