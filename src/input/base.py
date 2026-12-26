"""
Abstract interface for keyboard and mouse simulation.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Callable, Optional, Tuple


class BaseInput(ABC):
    """Abstract base for input controller implementations."""

    def request_control_access(self) -> bool:
        """Return whether the platform permits keyboard output, requesting access if needed."""
        return True

    def set_input_blocker(self, blocker: Optional[Callable[[], bool]]) -> None:
        """Attach an optional predicate suppressing outgoing key/click actions while True."""
        self._input_blocker = blocker

    def is_input_blocked(self) -> bool:
        """Return True when outgoing key/click simulation is currently blocked."""
        blocker = getattr(self, "_input_blocker", None)
        if blocker is None:
            return False
        try:
            return bool(blocker())
        except Exception:
            return False

    @abstractmethod
    def key_down(self, key: str) -> None:
        """Simulate holding a key down."""
        pass

    @abstractmethod
    def key_up(self, key: str) -> None:
        """Simulate releasing a key."""
        pass

    @abstractmethod
    def press(self, key: str, down_time: Optional[float] = None) -> None:
        """Simulate pressing and releasing a key with randomized human-like duration."""
        pass

    @abstractmethod
    def click(self, target: Tuple[int, int], button: str = "left") -> None:
        """Simulate clicking at screen coordinates."""
        pass

    @abstractmethod
    def release_all(self) -> None:
        """Release all currently held down keys."""
        pass
