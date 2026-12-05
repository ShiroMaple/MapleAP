"""
White Knight (`白骑士 · White Knight`) 3rd-job CommandBook skeleton inheriting `PageJob`.
"""

from resources.command_books.page import PageJob


class WhiteKnightJob(PageJob):
    """3rd-job White Knight placeholder (inherits Page -> Warrior MRO chain)."""

    JOB_ID = "white_knight"
    DISPLAY_I18N = "jobs.names.white_knight"
    JOB_TIER = 3
    SORT_ORDER = 14
    IS_PLACEHOLDER = True
