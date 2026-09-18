"""
Unit tests for Core (Config, EventBus, Context) and Input (Humanizer, DirectInput mappings).
"""

import sys
import pytest
from src.core.config import ConfigManager
from src.core.event_bus import EventBus, PlayerMovedEvent, HealthChangedEvent
from src.core.context import AppContext
from src.input.humanizer import Humanizer
from src.input import create_input_controller


def test_config_manager():
    cfg = ConfigManager()
    assert cfg.get("active_profile") in ("classic_cn", "mscw")
    
    # Test switching to mscw profile
    cfg.switch_profile("mscw")
    assert cfg.get("window.title") == "MapleStory Worlds"
    assert cfg.get("keybindings.attack") == "ctrl"
    
    # Test switching to classic_cn profile
    cfg.switch_profile("classic_cn")
    assert cfg.get("active_profile") == "classic_cn"
    assert cfg.get("window.process") == "Maplestory_Classic"
    
    # Test setting values with dot-notation
    cfg.set("custom.test_key", 12345)
    assert cfg.get("custom.test_key") == 12345
    assert cfg.get("nonexistent.key", "default_val") == "default_val"


def test_event_bus():
    bus = EventBus()
    received = []

    def on_player_moved(evt: PlayerMovedEvent):
        received.append((evt.x, evt.y))

    bus.subscribe(PlayerMovedEvent, on_player_moved)
    bus.publish(PlayerMovedEvent(x=10.5, y=20.0))

    assert len(received) == 1
    assert received[0] == (10.5, 20.0)

    # Test unsubscribe
    bus.unsubscribe(PlayerMovedEvent, on_player_moved)
    bus.publish(PlayerMovedEvent(x=30.0, y=40.0))
    assert len(received) == 1


def test_context_state():
    ctx = AppContext()
    ctx.set_player_pos(15.0, 25.0)
    assert ctx.player_pos == (15.0, 25.0)

    ctx.set_health(80.5, 45.0, 12.3)
    assert ctx.hp_percent == 80.5
    assert ctx.mp_percent == 45.0
    assert ctx.exp_percent == 12.3


def test_humanizer_timing():
    down_times = [Humanizer.get_down_time(0.05) for _ in range(50)]
    for dt in down_times:
        assert 0.03 <= dt <= 0.11

    # Check jitter
    x, y = Humanizer.jitter_coordinates(100, 200, radius=3)
    assert 97 <= x <= 103
    assert 197 <= y <= 203


def test_create_input_controller():
    controller = create_input_controller()
    assert controller is not None
