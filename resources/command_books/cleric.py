"""
Cleric (`牧师 · Cleric`) 2nd-job CommandBook skeleton inheriting `MagicianJob`.
"""

from resources.command_books.magician import MagicianJob


class ClericJob(MagicianJob):
    """2nd-job Cleric placeholder (inherits 1st-job Magician baseline)."""

    JOB_ID = "cleric"
    DISPLAY_I18N = "jobs.names.cleric"
    JOB_TIER = 2
    SORT_ORDER = 25
    IS_PLACEHOLDER = True
