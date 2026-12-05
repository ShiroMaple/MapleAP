"""
Hermit (`隐士 · Hermit`) 3rd-job CommandBook skeleton inheriting `AssassinJob` (`jump_throw` + `Haste`).
"""

from resources.command_books.assassin import AssassinJob


class HermitJob(AssassinJob):
    """3rd-job Hermit placeholder (inherits Assassin `Haste` buff and Thief `jump_throw` MRO chain)."""

    JOB_ID = "hermit"
    DISPLAY_I18N = "jobs.names.hermit"
    JOB_TIER = 3
    SORT_ORDER = 42
    IS_PLACEHOLDER = True
