"""
Assassin (刺客 · 飞侠2转) CommandBook inheriting Thief 1st-job `跳镖` & adding `Haste` speed/jump buff.
"""

from resources.command_books.thief import Attack, JobBuff, JumpThrow, Key, Loot, ThiefJob
from src.combat.base import BuffSpec


class AssassinBuff(JobBuff):
    """Assassin periodic buff manager including Haste (`轻功`)."""

    BUFF_SPECS = (
        BuffSpec(
            key="haste",
            label_i18n="jobs.buffs.haste",
            keybinding_path="keybindings.buff_1",
            fallback_key="3",
            interval_seconds=180.0,
            duration_seconds=200.0,
            speed_bonus=40.0,
            jump_bonus=23.0,
        ),
    )


class AssassinJob(ThiefJob):
    """2nd-job Assassin: inherits Thief `jump_throw` (`跳镖`) and adds `Haste` speed/jump scaling."""

    JOB_ID = "assassin"
    DISPLAY_I18N = "jobs.names.assassin"
    JOB_BRANCH = "thief"
    JOB_TIER = 2
    SORT_ORDER = 41
    IS_PLACEHOLDER = False
    DEFAULT_ATTACK_REACH = {
        "attack_reach_x": 440.0,
        "attack_reach_up": 105.0,
        "attack_reach_down": 65.0,
    }
    BUFF_SPECS = AssassinBuff.BUFF_SPECS
    COMMANDS = {
        "attack": Attack,
        "jumpthrow": JumpThrow,
        "jumpattack": JumpThrow,
        "loot": Loot,
    }
