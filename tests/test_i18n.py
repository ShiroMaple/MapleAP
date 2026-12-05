"""
Unit tests for multi-language localization (i18n) module.
"""

import glob
import yaml
import pytest
from src.core.i18n import I18nManager, i18n, tr
from src.core.event_bus import event_bus, Event


@pytest.fixture(autouse=True)
def _isolate_i18n_config(tmp_path, monkeypatch):
    from src.core.config import config

    orig_user_path = config.user_path
    orig_lang = i18n.current_language
    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    yield
    i18n.set_language(orig_lang)
    config.user_path = orig_user_path


def test_i18n_supported_languages():
    manager = I18nManager()
    assert "zh_CN" in manager.SUPPORTED_LANGUAGES
    assert "zh_TW" in manager.SUPPORTED_LANGUAGES
    assert "en_US" in manager.SUPPORTED_LANGUAGES


def test_i18n_translation_keys():
    manager = I18nManager()

    # Test English
    manager.set_language("en_US")
    assert manager.tr("buttons.capture") == "👁 Capture"
    assert manager.tr("buttons.run") == "▶ Run"
    assert manager.tr("tabs.perception") == "👁 Live Perception"
    assert isinstance(manager.tr("routine_table.headers"), list)
    assert manager.tr("routine_table.headers") == ["Index", "Type", "Details", "Actions/Bound"]
    assert manager.get_game_asset_suffix() == "eng"

    # Test Simplified Chinese
    manager.set_language("zh_CN")
    assert manager.tr("buttons.capture") == "👁 捕获画面"
    assert manager.tr("buttons.run") == "▶ 运行"
    assert manager.tr("tabs.perception") == "👁 实时感知视窗"
    assert manager.tr("routine_table.headers") == ["序号", "指令类型", "详细参数", "绑定技能动作"]
    assert manager.get_game_asset_suffix() == "cn"

    # Test Traditional Chinese
    manager.set_language("zh_TW")
    assert manager.tr("buttons.capture") == "👁 擷取畫面"
    assert manager.tr("buttons.run") == "▶ 執行"
    assert manager.tr("tabs.perception") == "👁 即時感知視窗"
    assert manager.get_game_asset_suffix() == "cn"


def test_all_config_keys_translated_in_all_languages():
    all_keys = set()
    for path in ["config/config_default.yaml"] + sorted(glob.glob("config/profiles/*.yaml")):
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        def _walk(obj, prefix=""):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    kp = f"{prefix}.{k}" if prefix else str(k)
                    if isinstance(v, dict):
                        _walk(v, kp)
                    else:
                        all_keys.add(kp)

        _walk(data)

    manager = I18nManager()
    for lang in ("zh_CN", "zh_TW", "en_US"):
        manager.set_language(lang)
        missing = [
            kp for kp in sorted(all_keys)
            if manager.tr(f"config_schema.fields.{kp.replace('.', '__')}").startswith("config_schema.fields.")
        ]
        assert not missing, f"Missing config field translations for {lang}: {missing}"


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


def test_all_mscw_job_names_translated_in_all_languages():
    from src.combat.loader import CommandBookLoader

    entries = CommandBookLoader.list_job_entries()
    job_ids = [e.job_id for e in entries]
    assert len(job_ids) == 26  # 25 canonical MSCW classes + default

    manager = I18nManager()
    for lang in ("zh_CN", "zh_TW", "en_US"):
        manager.set_language(lang)
        missing = [jid for jid in job_ids if manager.tr(f"jobs.names.{jid}") == f"jobs.names.{jid}"]
        assert not missing, f"Missing job translations in {lang}: {missing}"
        assert manager.tr("jobs.placeholder_tag") != "jobs.placeholder_tag"
        assert manager.tr("job_panel.placeholder_notice") != "job_panel.placeholder_notice"

    manager.set_language("zh_CN")
    assert manager.tr("jobs.names.bandit") == "侠盗 (Bandit · 2转)"
    assert manager.tr("jobs.names.chief_bandit") == "豪侠 (Chief Bandit · 3转)"
    assert manager.tr("jobs.names.spearman") == "枪手 (Spearman · 2转)"
    assert manager.tr("jobs.names.assassin") == "刺客 (Assassin · 2转)"
