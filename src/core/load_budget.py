"""Per-run pressure signal for optional work. Never authorizes an action."""
from math import isfinite
import os


class LoadBudget:
    """Track decision age relative to the executor's unchanged validity window.

    Only the decision thread writes this state. Escalate on two busy frames or
    one frame at the limit. Require six lighter frames to recover each step.
    """

    def __init__(self, *, enabled=True):
        self.enabled = enabled and os.environ.get("MAPLEAP_LOAD_BUDGET") != "0"
        self.reset()

    def reset(self):
        self.level = 0
        self._streak = 0

    def observe(self, age_ms, grace_ms) -> int:
        if (not self.enabled or type(age_ms) not in (int, float) or type(grace_ms) not in (int, float)
                or not isfinite(age_ms) or not isfinite(grace_ms) or age_ms < 0 or grace_ms <= 0):
            self.reset()
        elif age_ms >= grace_ms:
            self.level = 2
            self._streak = 0
        elif self.level < 2 and age_ms >= grace_ms * (.80 if self.level == 0 else .90):
            self._streak = max(0, self._streak) + 1
            if self._streak == 2:
                self.level += 1
                self._streak = 0
        elif self.level and age_ms <= grace_ms * (.65 if self.level == 1 else .80):
            self._streak = min(0, self._streak) - 1
            if self._streak == -6:
                self.level -= 1
                self._streak = 0
        else:
            self._streak = 0
        return self.level
