"""
Unit tests for multi-language localization (i18n) module.
"""

import pytest
from src.core.i18n import I18nManager, tr
from src.core.event_bus import event_bus, Event


def test_i18n_supported_languages():
    manager = I18nManager()
    assert "zh_CN" in manager.SUPPORTED_LANGUAGES
    assert "zh_TW" in manager.SUPPORTED_LANGUAGES
    assert "en_US" in manager.SUPPORTED_LANGUAGES


def test_i18n_translation_keys():
    manager = I18nManager()

    # Test English
    manager.set_language("en_US")
    assert manager.tr("buttons.start") == "▶ START (Insert)"
    assert manager.tr("tabs.perception") == "👁 Live Perception"
    assert manager.get_game_asset_suffix() == "eng"

    # Test Simplified Chinese
    manager.set_language("zh_CN")
    assert manager.tr("buttons.start") == "▶ 启动 (Insert)"
    assert manager.tr("tabs.perception") == "👁 实时感知视窗"
    assert manager.get_game_asset_suffix() == "cn"

    # Test Traditional Chinese
    manager.set_language("zh_TW")
    assert manager.tr("buttons.start") == "▶ 啟動 (Insert)"
    assert manager.tr("tabs.perception") == "👁 即時感知視窗"
    assert manager.get_game_asset_suffix() == "cn"


def test_i18n_parameter_interpolation():
    manager = I18nManager()
    manager.set_language("zh_CN")
    text = manager.tr("status.loaded_job", job="Cleric")
    assert "Cleric" in text

    manager.set_language("en_US")
    text_en = manager.tr("status.loaded_job", job="Cleric")
    assert "Cleric" in text_en


def test_i18n_fallback():
    manager = I18nManager()
    manager.set_language("zh_TW")
    # Non-existent key falls back to key path
    assert manager.tr("nonexistent.nested.key") == "nonexistent.nested.key"


def test_i18n_language_switch_event():
    manager = I18nManager()
    events = []

    from src.core.i18n import LanguageChangedEvent
    event_bus.subscribe(LanguageChangedEvent, lambda e: events.append(e.language_code))

    manager.set_language("en_US")
    manager.set_language("zh_CN")
    assert len(events) >= 1
    assert events[-1] == "zh_CN"
