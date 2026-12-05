"""
F/P Wizard (`火毒巫师 · F/P Wizard`) 2nd-job CommandBook skeleton inheriting `MagicianJob`.
"""

from resources.command_books.magician import MagicianJob


class FPWizardJob(MagicianJob):
    """2nd-job Fire/Poison Wizard placeholder (inherits 1st-job Magician baseline)."""

    JOB_ID = "fp_wizard"
    DISPLAY_I18N = "jobs.names.fp_wizard"
    JOB_TIER = 2
    SORT_ORDER = 21
    IS_PLACEHOLDER = True
