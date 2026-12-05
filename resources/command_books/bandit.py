"""
Bandit (`侠盗 · Bandit`) 2nd-job CommandBook skeleton inheriting `ThiefJob` with melee dagger defaults.
"""

from resources.command_books.thief import ThiefJob
from src.combat.base import JobFeatureSpec


class BanditJob(ThiefJob):
    """
    2nd-job Bandit placeholder (MSCW official CN name: `侠盗`).
    Inherits `ThiefJob` capability tree while defaulting `jump_throw` OFF and resetting reach to
    conservative melee baseline until live dagger calibration.
    """

    JOB_ID = "bandit"
    DISPLAY_I18N = "jobs.names.bandit"
    JOB_TIER = 2
    SORT_ORDER = 43
    IS_PLACEHOLDER = True
    DEFAULT_ATTACK_REACH = {
        "attack_reach_x": 135.0,
        "attack_reach_up": 90.0,
        "attack_reach_down": 55.0,
    }
    JOB_FEATURES = (
        JobFeatureSpec(
            key="jump_throw",
            label_i18n="jobs.features.jump_throw",
            default_enabled=False,
            command_name="jumpthrow",
            tooltip_i18n="jobs.features.jump_throw_tip",
        ),
    )
