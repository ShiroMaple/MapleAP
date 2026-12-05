"""
Crusader (`十字军 · Crusader`) 3rd-job CommandBook skeleton inheriting `FighterJob`.
"""

from resources.command_books.fighter import FighterJob


class CrusaderJob(FighterJob):
    """3rd-job Crusader placeholder (inherits Fighter -> Warrior MRO chain)."""

    JOB_ID = "crusader"
    DISPLAY_I18N = "jobs.names.crusader"
    JOB_TIER = 3
    SORT_ORDER = 12
    IS_PLACEHOLDER = True
