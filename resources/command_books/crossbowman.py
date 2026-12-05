"""
Crossbowman (`弩手 · Crossbowman`) 2nd-job CommandBook skeleton inheriting `BowmanJob`.
"""

from resources.command_books.bowman import BowmanJob


class CrossbowmanJob(BowmanJob):
    """2nd-job Crossbowman placeholder (inherits 1st-job Bowman baseline)."""

    JOB_ID = "crossbowman"
    DISPLAY_I18N = "jobs.names.crossbowman"
    JOB_TIER = 2
    SORT_ORDER = 33
    IS_PLACEHOLDER = True
