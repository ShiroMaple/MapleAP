"""
Dragon Knight (`龙骑士 · Dragon Knight`) 3rd-job CommandBook skeleton inheriting `SpearmanJob`.
"""

from resources.command_books.spearman import SpearmanJob


class DragonKnightJob(SpearmanJob):
    """3rd-job Dragon Knight placeholder (inherits Spearman -> Warrior MRO chain)."""

    JOB_ID = "dragon_knight"
    DISPLAY_I18N = "jobs.names.dragon_knight"
    JOB_TIER = 3
    SORT_ORDER = 16
    IS_PLACEHOLDER = True
