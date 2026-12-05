"""
Warrior (`战士 · Warrior`) 1st-job CommandBook skeleton for MSCW.
Uses conservative baseline kinematics/reach until live-client skill parameters are verified.
"""

from resources.command_books._base import BaseMSCWJob


class WarriorJob(BaseMSCWJob):
    """1st-job Warrior base definition inherited by Fighter / Page / Spearman branches."""

    JOB_ID = "warrior"
    DISPLAY_I18N = "jobs.names.warrior"
    JOB_BRANCH = "warrior"
    JOB_TIER = 1
    SORT_ORDER = 10
    IS_PLACEHOLDER = True
