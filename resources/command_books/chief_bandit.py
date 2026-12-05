"""
Chief Bandit (`豪侠 · Chief Bandit`) 3rd-job CommandBook skeleton inheriting `BanditJob`.
"""

from resources.command_books.bandit import BanditJob


class ChiefBanditJob(BanditJob):
    """3rd-job Chief Bandit placeholder (inherits Bandit dagger baseline)."""

    JOB_ID = "chief_bandit"
    DISPLAY_I18N = "jobs.names.chief_bandit"
    JOB_TIER = 3
    SORT_ORDER = 44
    IS_PLACEHOLDER = True
