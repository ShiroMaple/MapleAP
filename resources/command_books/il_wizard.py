"""
I/L Wizard (`冰雷巫师 · I/L Wizard`) 2nd-job CommandBook skeleton inheriting `MagicianJob`.
"""

from resources.command_books.magician import MagicianJob


class ILWizardJob(MagicianJob):
    """2nd-job Ice/Lightning Wizard placeholder (inherits 1st-job Magician baseline)."""

    JOB_ID = "il_wizard"
    DISPLAY_I18N = "jobs.names.il_wizard"
    JOB_TIER = 2
    SORT_ORDER = 23
    IS_PLACEHOLDER = True
