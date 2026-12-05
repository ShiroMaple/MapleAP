"""
Ranger (`游侠 · Ranger`) 3rd-job CommandBook skeleton inheriting `HunterJob`.
"""

from resources.command_books.hunter import HunterJob


class RangerJob(HunterJob):
    """3rd-job Ranger placeholder (inherits Hunter -> Bowman MRO chain)."""

    JOB_ID = "ranger"
    DISPLAY_I18N = "jobs.names.ranger"
    JOB_TIER = 3
    SORT_ORDER = 32
    IS_PLACEHOLDER = True
