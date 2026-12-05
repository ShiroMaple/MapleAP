"""
Priest (`祭司 · Priest`) 3rd-job CommandBook skeleton inheriting `ClericJob`.
"""

from resources.command_books.cleric import ClericJob


class PriestJob(ClericJob):
    """3rd-job Priest placeholder (inherits Cleric -> Magician MRO chain)."""

    JOB_ID = "priest"
    DISPLAY_I18N = "jobs.names.priest"
    JOB_TIER = 3
    SORT_ORDER = 26
    IS_PLACEHOLDER = True
