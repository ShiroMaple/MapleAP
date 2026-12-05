"""
Fighter (`斗士 · Fighter`) 2nd-job CommandBook skeleton inheriting `WarriorJob`.
"""

from resources.command_books.warrior import WarriorJob


class FighterJob(WarriorJob):
    """2nd-job Fighter placeholder (inherits 1st-job Warrior baseline)."""

    JOB_ID = "fighter"
    DISPLAY_I18N = "jobs.names.fighter"
    JOB_TIER = 2
    SORT_ORDER = 11
    IS_PLACEHOLDER = True
