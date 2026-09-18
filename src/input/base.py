"""
Abstract interface for keyboard and mouse simulation.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional, Tuple


class BaseInput(ABC):
    """Abstract base for input controller implementations."""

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
