"""
Magician (`法师 · Magician`) 1st-job CommandBook skeleton for MSCW.
Uses conservative baseline kinematics/reach until live-client spell timings and ranges are verified.
"""

from resources.command_books._base import BaseMSCWJob


class MagicianJob(BaseMSCWJob):
    """1st-job Magician base definition inherited by F/P, I/L, and Cleric/Priest branches."""

    JOB_ID = "magician"
    DISPLAY_I18N = "jobs.names.magician"
    JOB_BRANCH = "magician"
    JOB_TIER = 1
    SORT_ORDER = 20
    IS_PLACEHOLDER = True
