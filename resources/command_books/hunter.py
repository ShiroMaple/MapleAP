"""
Hunter (`猎人 · Hunter`) 2nd-job CommandBook skeleton inheriting `BowmanJob`.
"""

from resources.command_books.bowman import BowmanJob


class HunterJob(BowmanJob):
    """2nd-job Hunter placeholder (inherits 1st-job Bowman baseline)."""

    JOB_ID = "hunter"
    DISPLAY_I18N = "jobs.names.hunter"
    JOB_TIER = 2
    SORT_ORDER = 31
    IS_PLACEHOLDER = True
