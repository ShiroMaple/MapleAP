"""
Thread-safe Publish-Subscribe Event Bus for decoupling system components.
"""

from __future__ import annotations
import inspect
import logging
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Type, TypeVar

logger = logging.getLogger("MSAP.EventBus")

T = TypeVar("T")


@dataclass
class Event:
    """Base class for all system events."""
    timestamp: float = 0.0


@dataclass
class PlayerMovedEvent(Event):
    """Fired when the player's position on the minimap updates."""
    x: float = 0.0
    y: float = 0.0


@dataclass
class HealthChangedEvent(Event):
    """Fired when HP, MP, or EXP percentages change."""
    hp: float = 100.0
    mp: float = 100.0
    exp: float = 0.0


@dataclass
class RuneStateEvent(Event):
    """Fired when a rune is detected, approached, or solved."""
    state: str = "none"  # "detected", "near", "solving", "solved", "failed"
    location: tuple[int, int] = (0, 0)
    solution: list[str] | None = None


@dataclass
class LieDetectorDetectedEvent(Event):
    """Fired when an anti-bot Lie Detector challenge is detected or cleared."""
    state: str = "detected"  # "detected", "cleared"
    source: str = "unconfigured"
    confidence: float = 0.0


@dataclass
class StrangerDetectedEvent(Event):
    """Fired when another player is detected in the map."""
    stranger_count: int = 0
    positions: list[tuple[int, int]] | None = None


@dataclass
class PotionStockDepletedEvent(Event):
    """The active potion shortcut has a verified zero count."""

    resource: str = ""


@dataclass
class BotStatusChangedEvent(Event):
    """Fired when the bot starts, pauses, stops, changes capture state, or updates step."""
    is_running: bool = False
    is_capturing: bool = False
    routine_name: str = ""
    current_step: int = 0
    status_text: str = ""


class EventBus:
    """Thread-safe event bus supporting synchronous and decoupled dispatch."""

    def __init__(self) -> None:
        self._subscribers: Dict[Type[Event], List[Callable[[Any], None]]] = {}
        self._lock = threading.RLock()

    def subscribe(self, event_type: Type[T], handler: Callable[[T], None]) -> None:
        """Subscribe a callable handler to an event type."""
        with self._lock:
            if event_type not in self._subscribers:
                self._subscribers[event_type] = []
            if handler not in self._subscribers[event_type]:
                self._subscribers[event_type].append(handler)
                logger.debug(f"Subscribed {handler.__name__} to {event_type.__name__}")

    def unsubscribe(self, event_type: Type[T], handler: Callable[[T], None]) -> None:
        """Unsubscribe a callable handler from an event type."""
        with self._lock:
            if event_type in self._subscribers and handler in self._subscribers[event_type]:
                self._subscribers[event_type].remove(handler)
                logger.debug(f"Unsubscribed {handler.__name__} from {event_type.__name__}")

    def publish(self, event: Event) -> None:
        """Publish an event to all registered subscribers."""
        event_type = type(event)
        with self._lock:
            handlers = list(self._subscribers.get(event_type, []))

        for handler in handlers:
            try:
                handler(event)
            except Exception as e:
                logger.error(f"Error handling {event_type.__name__} in {handler}: {e}", exc_info=True)


# Global default instance
event_bus = EventBus()
