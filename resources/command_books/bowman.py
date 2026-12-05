"""
Bowman (`弓箭手 · Bowman`) 1st-job CommandBook skeleton for MSCW.
Uses conservative baseline kinematics/reach until live-client bow/crossbow ranges are verified.
"""

from resources.command_books._base import BaseMSCWJob


class BowmanJob(BaseMSCWJob):
    """1st-job Bowman base definition inherited by Hunter / Crossbowman branches."""

    JOB_ID = "bowman"
    DISPLAY_I18N = "jobs.names.bowman"
    JOB_BRANCH = "bowman"
    JOB_TIER = 1
    SORT_ORDER = 30
    IS_PLACEHOLDER = True
