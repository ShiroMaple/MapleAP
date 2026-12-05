"""Core infrastructure module containing Config, EventBus, and AppContext."""

from src.core.config import ConfigManager, config
from src.core.event_bus import (
    Event,
    EventBus,
    event_bus,
    PlayerMovedEvent,
    HealthChangedEvent,
    RuneStateEvent,
    LieDetectorDetectedEvent,
    StrangerDetectedEvent,
    BotStatusChangedEvent,
)
from src.core.context import AppContext, context, DetectionBox
from src.core.i18n import I18nManager, i18n, tr, LanguageChangedEvent

__all__ = [
    "ConfigManager",
    "config",
    "Event",
    "EventBus",
    "event_bus",
    "PlayerMovedEvent",
    "HealthChangedEvent",
    "RuneStateEvent",
    "LieDetectorDetectedEvent",
    "StrangerDetectedEvent",
    "BotStatusChangedEvent",
    "AppContext",
    "context",
    "DetectionBox",
    "I18nManager",
    "i18n",
    "tr",
    "LanguageChangedEvent",
]
