"""
Routine DSL primitive components (Point, Label, Jump, Setting, Wait).
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
from typing import Any, Callable, List, Optional, Tuple


@dataclass
class RopeRegion:
    """Represents a climbable vertical rope or ladder segment in minimap pixel coordinates."""

    x: float
    y_top: float
    y_bottom: float
    require_jump: bool = True
    label: str = ""

    def __post_init__(self) -> None:
        self.x = float(self.x)
        y1, y2 = float(self.y_top), float(self.y_bottom)
        self.y_top = min(y1, y2)
        self.y_bottom = max(y1, y2)

    def spans_vertical_move(self, from_y: float, to_y: float, reach_tolerance: float = 12.0) -> bool:
        """Return True if this rope can bridge ascending from `from_y` toward `to_y`."""
        return (
            self.y_top < (from_y - 1.5)
            and self.y_bottom >= (from_y - reach_tolerance)
            and self.y_top <= (to_y + reach_tolerance)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": round(self.x, 2),
            "y_top": round(self.y_top, 2),
            "y_bottom": round(self.y_bottom, 2),
            "require_jump": bool(self.require_jump),
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RopeRegion:
        return cls(
            x=float(data["x"]),
            y_top=float(data["y_top"]),
            y_bottom=float(data["y_bottom"]),
            require_jump=bool(data.get("require_jump", True)),
            label=str(data.get("label", "")),
        )

from src.core.config import config
from src.core.context import context
from src.input.humanizer import Humanizer


class Component(ABC):
    """Abstract base class for all executable routine instructions."""

    @abstractmethod
    def execute(self) -> None:
        pass

    @abstractmethod
    def __repr__(self) -> str:
        pass


class Point(Component):
    """A spatial waypoint destination with bound skill commands."""

    def __init__(
        self,
        x: float,
        y: float,
        commands: Optional[List[Any]] = None,
        adjust: bool = False,
        frequency: int = 1,
        skip: bool = False,
    ) -> None:
        self.x = float(x)
        self.y = float(y)
        self.location = (self.x, self.y)
        self.commands = commands or []
        self.adjust = adjust
        self.frequency = max(1, frequency)
        self.skip = skip
        self.counter = 0

    def execute(self) -> None:
        self.counter += 1
        if self.skip and self.counter == 1:
            return
        if (self.counter - 1) % self.frequency != 0:
            return

        # Execute bound commands
        for cmd in self.commands:
            if callable(cmd):
                cmd()
            elif hasattr(cmd, "execute"):
                cmd.execute()
            Humanizer.sleep_action_interval(0.04)

    def __repr__(self) -> str:
        cmd_str = f", cmds={len(self.commands)}" if self.commands else ""
        return f"Point({self.x:.1f}, {self.y:.1f}{cmd_str})"


class Label(Component):
    """Bookmark identifier inside a routine sequence."""

    def __init__(self, name: str) -> None:
        self.name = name.strip()

    def execute(self) -> None:
        pass

    def __repr__(self) -> str:
        return f"Label('{self.name}')"


class Jump(Component):
    """Unconditional or loop branch jumping to target Label."""

    def __init__(self, label_name: str) -> None:
        self.label_name = label_name.strip()

    def execute(self) -> None:
        if context.routine is not None:
            context.routine.jump_to(self.label_name)

    def __repr__(self) -> str:
        return f"Jump('{self.label_name}')"


class Setting(Component):
    """Dynamically mutates a configuration setting at routine runtime."""

    def __init__(self, key_path: str, value: Any) -> None:
        self.key_path = key_path.strip()
        self.value = value

    def execute(self) -> None:
        config.set(self.key_path, self.value)

    def __repr__(self) -> str:
        return f"Setting({self.key_path}={self.value})"


class Wait(Component):
    """Delays execution for a specified duration (interruptible on pause/stop)."""

    def __init__(self, duration: float) -> None:
        self.duration = float(duration)

    def execute(self) -> None:
        was_running = context.is_running
        deadline = time.time() + max(0.0, self.duration)
        while True:
            if context.is_paused or (was_running and not context.is_running):
                break
            remaining = deadline - time.time()
            if remaining <= 0.0:
                break
            context.last_move_time = time.time()
            time.sleep(min(0.05, remaining))

    def __repr__(self) -> str:
        return f"Wait({self.duration}s)"
