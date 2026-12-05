"""
F/P Mage (`火毒魔导士 · F/P Mage`) 3rd-job CommandBook skeleton inheriting `FPWizardJob`.
"""

from resources.command_books.fp_wizard import FPWizardJob


class FPMageJob(FPWizardJob):
    """3rd-job Fire/Poison Mage placeholder (inherits F/P Wizard -> Magician MRO chain)."""

    JOB_ID = "fp_mage"
    DISPLAY_I18N = "jobs.names.fp_mage"
    JOB_TIER = 3
    SORT_ORDER = 22
    IS_PLACEHOLDER = True
