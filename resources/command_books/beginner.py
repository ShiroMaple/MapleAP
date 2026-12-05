"""
Beginner (新手/初心) CommandBook for MapleStory Classic Worlds.
"""

from resources.command_books._base import (
    BaseMSCWJob,
    BasicAttack,
    BasicJumpAttack,
    BasicLoot,
    DynamicKeyLookup,
    sleep_interruptible,
)
from src.combat.base import Buff, Command
from src.input.humanizer import Humanizer


class Key(DynamicKeyLookup):
    """Dynamic keybinding lookup for Beginner job (always resolves active Profile)."""

    CONFIG_MAP = {
        "attack": ("keybindings.attack", "ctrl"),
        "jump": ("keybindings.jump", "alt"),
        "loot": ("keybindings.loot", "z"),
        "potion_hp": ("keybindings.potion_hp", "page down"),
        "potion_mp": ("keybindings.potion_mp", "page up"),
    }


class Attack(BasicAttack):
    """Basic standard single attack."""


class DoubleAttack(Command):
    """Consecutive double attack combo."""

    def execute(self) -> None:
        if self.input_ctrl:
            attack_key = Key.resolve("attack", "ctrl")
            self.input_ctrl.press(attack_key, down_time=Humanizer.get_down_time())
            if sleep_interruptible(0.4):
                self.input_ctrl.press(attack_key, down_time=Humanizer.get_down_time())


class Loot(BasicLoot):
    """Loot nearby dropped mesos and items."""


class JumpAttack(BasicJumpAttack):
    """Jump and attack combo using active profile jump timings and keybindings."""


class JobBuff(Buff):
    """Beginner job buff (no active combat buff modifiers)."""

    def __init__(self, input_controller=None) -> None:
        super().__init__(interval_seconds=600.0, input_controller=input_controller)

    def cast_buffs(self) -> None:
        pass


class BeginnerJob(BaseMSCWJob):
    """Beginner (`新手`) job metadata (baseline unspecialized reach, no extra job toggles)."""

    JOB_ID = "beginner"
    DISPLAY_I18N = "jobs.names.beginner"
    JOB_BRANCH = "beginner"
    JOB_TIER = 0
    SORT_ORDER = 0
    IS_PLACEHOLDER = False
    DEFAULT_ATTACK_REACH = {
        "attack_reach_x": 135.0,
        "attack_reach_up": 90.0,
        "attack_reach_down": 55.0,
    }
    JOB_FEATURES = ()
    BUFF_SPECS = ()
    KEY_CONFIG_MAP = dict(Key.CONFIG_MAP)
    COMMANDS = {
        "attack": Attack,
        "doubleattack": DoubleAttack,
        "loot": Loot,
        "jumpattack": JumpAttack,
    }
