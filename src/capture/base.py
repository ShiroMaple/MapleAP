"""
Abstract base class for screen capture engines.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple
import numpy as np


class BaseCapturer(ABC):
    """Abstract interface defining required operations for game window screen capture."""

    def __init__(self) -> None:
        self.is_running: bool = False
        self.window_info: Dict[str, int] = {"left": 0, "top": 0, "width": 1280, "height": 720}

    @abstractmethod
    def find_window(self, title_query: str) -> Optional[int]:
        """Find the game window handle by title substring."""
        pass

    @abstractmethod
    def get_window_rect(self, hwnd: int) -> Optional[Dict[str, int]]:
        """Get window client bounding rectangle (left, top, width, height)."""
        pass

    @abstractmethod
    def grab_frame(self) -> Optional[np.ndarray]:
        """Capture the current game window contents as a BGR numpy array."""
        pass

    @abstractmethod
    def focus_window(self, hwnd: int) -> bool:
        """Bring the specified window to front and activate focus."""
        pass

    @abstractmethod
    def start(self) -> None:
        """Start background capture worker thread."""
        pass

    @abstractmethod
    def stop(self) -> None:
        """Stop background capture worker thread."""
        pass
