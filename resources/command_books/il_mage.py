"""
I/L Mage (`冰雷魔导士 · I/L Mage`) 3rd-job CommandBook skeleton inheriting `ILWizardJob`.
"""

from resources.command_books.il_wizard import ILWizardJob


class ILMageJob(ILWizardJob):
    """3rd-job Ice/Lightning Mage placeholder (inherits I/L Wizard -> Magician MRO chain)."""

    JOB_ID = "il_mage"
    DISPLAY_I18N = "jobs.names.il_mage"
    JOB_TIER = 3
    SORT_ORDER = 24
    IS_PLACEHOLDER = True
