"""
Spearman (`枪手 · Spearman`) 2nd-job CommandBook skeleton inheriting `WarriorJob`.
"""

from resources.command_books.warrior import WarriorJob


class SpearmanJob(WarriorJob):
    """2nd-job Spearman placeholder (inherits 1st-job Warrior baseline)."""

    JOB_ID = "spearman"
    DISPLAY_I18N = "jobs.names.spearman"
    JOB_TIER = 2
    SORT_ORDER = 15
    IS_PLACEHOLDER = True
