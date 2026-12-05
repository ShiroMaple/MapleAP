"""
Thief (飞侠 1转) CommandBook providing inheritable throwing-star jump throw (`跳镖`) support.
2nd/3rd job advancements (e.g. Assassin, Hermit, Bandit) can inherit `ThiefJob` cleanly.
"""

from typing import Dict

from resources.command_books._base import (
    BaseMSCWJob,
    BasicAttack,
    BasicJumpAttack,
    BasicLoot,
    DynamicKeyLookup,
)
from src.combat.base import Buff, JobFeatureSpec
from src.combat.jump_throw import execute_jump_throw_combo


class Key(DynamicKeyLookup):
    """Dynamic keybinding lookup for Thief advancement line."""

    CONFIG_MAP = {
        "attack": ("keybindings.attack", "ctrl"),
        "jump": ("keybindings.jump", "alt"),
        "loot": ("keybindings.loot", "z"),
        "buff_1": ("keybindings.buff_1", "3"),
        "skill_1": ("keybindings.skill_1", "1"),
    }


class Attack(BasicAttack):
    """Primary throwing star / claw attack."""


class JumpThrow(BasicJumpAttack):
    """Thief `跳镖`: instant jump takeoff followed immediately by projectile throw."""

    def execute(self) -> None:
        execute_jump_throw_combo(self.input_ctrl)


class Loot(BasicLoot):
    """Loot dropped mesos and stars/items."""


class JobBuff(Buff):
    """Thief 1st-job buff manager (extended cleanly via `BUFF_SPECS` in 2nd+ advancements)."""

    def __init__(self, input_controller=None) -> None:
        super().__init__(interval_seconds=180.0, input_controller=input_controller)


class ThiefJob(BaseMSCWJob):
    """1st-job Thief base definition inherited by 2nd/3rd job advancements."""

    JOB_ID = "thief"
    DISPLAY_I18N = "jobs.names.thief"
    JOB_BRANCH = "thief"
    JOB_TIER = 1
    SORT_ORDER = 40
    IS_PLACEHOLDER = False
    DEFAULT_ATTACK_REACH = {
        "attack_reach_x": 380.0,
        "attack_reach_up": 95.0,
        "attack_reach_down": 60.0,
    }
    JOB_FEATURES = (
        JobFeatureSpec(
            key="jump_throw",
            label_i18n="jobs.features.jump_throw",
            default_enabled=True,
            command_name="jumpthrow",
            tooltip_i18n="jobs.features.jump_throw_tip",
        ),
    )
    BUFF_SPECS = ()
    KEY_CONFIG_MAP = dict(Key.CONFIG_MAP)
    COMMANDS = {
        "attack": Attack,
        "jumpthrow": JumpThrow,
        "jumpattack": JumpThrow,
        "loot": Loot,
    }

    @classmethod
    def resolve_attack_action(cls, feature_states: Dict[str, bool]) -> str:
        """Execute `jumpthrow` (`跳镖`) when enabled on Thief or any inheriting subclass."""
        if feature_states.get("jump_throw", True):
            return "jumpthrow"
        return "attack"
