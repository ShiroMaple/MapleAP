"""
Page (`侍从 · Page`) 2nd-job CommandBook skeleton inheriting `WarriorJob`.
"""

from resources.command_books.warrior import WarriorJob


class PageJob(WarriorJob):
    """2nd-job Page placeholder (inherits 1st-job Warrior baseline)."""

    JOB_ID = "page"
    DISPLAY_I18N = "jobs.names.page"
    JOB_TIER = 2
    SORT_ORDER = 13
    IS_PLACEHOLDER = True
