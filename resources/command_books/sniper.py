"""
Sniper (`狙击手 · Sniper`) 3rd-job CommandBook skeleton inheriting `CrossbowmanJob`.
"""

from resources.command_books.crossbowman import CrossbowmanJob


class SniperJob(CrossbowmanJob):
    """3rd-job Sniper placeholder (inherits Crossbowman -> Bowman MRO chain)."""

    JOB_ID = "sniper"
    DISPLAY_I18N = "jobs.names.sniper"
    JOB_TIER = 3
    SORT_ORDER = 34
    IS_PLACEHOLDER = True
