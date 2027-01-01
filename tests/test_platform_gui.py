"""
GUI tests for the `single_platform` (单平台战斗) patrol mode.
"""

from __future__ import annotations

import re

import pytest

from src.core.config import config
from src.core.context import context
from src.core.i18n import i18n, tr
from src.engine import engine
from src.gui.feature_toggles import (
    is_single_platform_candidates_available,
    is_single_platform_combat_available,
)
from src.gui.main_window import MainWindow
from src.gui.qt_compat import QWidget, Qt
from src.gui.theme import MIN_UI_FONT_PX, apply_dark_theme


def _find_sub_min_css_fonts(qss: str, min_px: int) -> list[str]:
    bad: list[str] = []
    min_pt = min_px * 0.75
    pat = re.compile(
        r"(?:font-size\s*:|\bfont\s*:\s*(?:bold|italic|\s)*)(\d+(?:\.\d+)?)\s*(px|pt)",
        re.IGNORECASE,
    )
    for match in pat.finditer(qss):
        val = float(match.group(1))
        unit = match.group(2).lower()
        if (unit == "px" and val < min_px) or (unit == "pt" and val < min_pt):
            bad.append(match.group(0).strip())
    return bad


@pytest.fixture
def isolated_gui_env(tmp_path, monkeypatch):
    user_cfg = tmp_path / "config_user.yaml"
    prev_lang = i18n.current_language
    prev_running = context.is_running
    prev_paused = context.is_paused
    prev_capturing = context.is_capturing
    monkeypatch.setattr(config, "user_path", str(user_cfg))
    # Restore the original in-memory settings on teardown. Reloading from
    # user_cfg here would leak the test's saved patrol mode into later tests.
    monkeypatch.setattr(config, "_config", {})
    config.reload()
    i18n.set_language("zh_CN")
    config.switch_profile("mscw_classic", persist=False)
    context.is_running = False
    context.is_paused = False
    context.is_capturing = False
    yield user_cfg
    context.is_running = prev_running
    context.is_paused = prev_paused
    context.is_capturing = prev_capturing
    i18n.set_language(prev_lang)


def _find_patrol_combo(window: MainWindow):
    combo = window.settings_widget._patrol_mode_combo
    assert combo is not None
    return combo


def test_single_platform_gate_and_default_preserved(qapp, isolated_gui_env):
    i18n.set_language("en_US")
    i18n.set_language("zh_CN")
    config.switch_profile("classic_cn", persist=False)
    assert config.get("navigation.patrol_mode") == "generic"
    assert is_single_platform_combat_available() is False

    window = MainWindow()
    window.show()
    try:
        panel = window.feature_panel
        assert panel.radio_mode_local is not None
        assert panel.radio_mode_single_platform is not None
        assert panel.radio_mode_single_platform.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert panel.radio_mode_single_platform.text() == "单平台战斗"
        assert panel.radio_mode_single_platform.isEnabled() is False
        assert panel.radio_mode_local.isEnabled() is False
        assert window.lbl_single_platform_hint.isVisible() is False

        # Rejects programmatic selection while profile gate is absent
        panel.radio_mode_single_platform.setChecked(True)
        qapp.processEvents()
        assert config.get("navigation.patrol_mode") == "generic"
        assert panel.radio_mode_generic.isChecked() is True
        assert panel.radio_mode_single_platform.isChecked() is False

        # False and non-bool values keep gate closed
        for bad_val in (False, "false", "true", 1):
            config.set("navigation.single_platform.enabled", bad_val)
            assert is_single_platform_combat_available() is False
            panel.refresh_from_config()
            assert panel.radio_mode_single_platform.isEnabled() is False

        # Settings combo includes single_platform right alongside local, disabled when gated off
        window.settings_widget.populate_tree()
        combo = _find_patrol_combo(window)
        idx_local = combo.findData("local")
        idx_sp = combo.findData("single_platform")
        assert idx_local >= 0 and idx_sp >= 0
        assert "单平台战斗" in combo.itemText(idx_sp)
        item = combo.model().item(idx_sp)
        assert item is not None and item.isEnabled() is False
        tip = str(combo.itemData(idx_sp, Qt.ItemDataRole.ToolTipRole))
        assert "navigation.single_platform.enabled" in tip

        # Attempting to force combo index reverts without persisting
        combo.setCurrentIndex(idx_sp)
        qapp.processEvents()
        assert config.get("navigation.patrol_mode") == "generic"
        assert combo.currentData() == "generic"

        # Switching to mscw_classic enables single_platform alongside local while preserving generic default
        config.switch_profile("mscw_classic", persist=False)
        panel.refresh_from_config()
        assert config.get("navigation.patrol_mode") == "generic"
        assert panel.radio_mode_local.isEnabled() is True
        assert panel.radio_mode_single_platform.isEnabled() is True
    finally:
        window.close()


def test_single_platform_selection_hints_and_i18n(qapp, isolated_gui_env):
    config.set("navigation.single_platform.enabled", True)
    assert is_single_platform_combat_available() is True

    window = MainWindow()
    window.show()
    try:
        panel = window.feature_panel
        assert panel.radio_mode_local.isEnabled() is True
        assert panel.radio_mode_single_platform.isEnabled() is True

        # Selecting single_platform keeps routine hidden, shows hint, disables incompatible features
        panel.radio_mode_single_platform.setChecked(True)
        qapp.processEvents()
        assert config.get("navigation.patrol_mode") == "single_platform"
        assert config.get("navigation.single_platform_mode") is True
        assert window.lbl_routine.isVisible() is False
        assert window.combo_routine.isVisible() is False
        assert window.lbl_single_platform_hint.isVisible() is True
        assert window.lbl_local.isVisible() is False
        assert panel.get_checkbox("enable_dynamic_hunting").text() == tr("toggles.items.enable_dynamic_hunting")
        assert panel.get_checkbox("finisher_enabled").isEnabled() is False
        assert panel.get_checkbox("buffs_enabled").isEnabled() is False
        assert panel.get_checkbox("auto_loot").isEnabled() is False

        hint_text = window.lbl_single_platform_hint.text()
        radio_tip = panel.radio_mode_single_platform.toolTip()
        for keyword in ("站稳", "同层", "无需路线", "攻击开关", "HP/MP", "补给开关", "自动跨层"):
            assert keyword in hint_text, f"Missing '{keyword}' in hint: {hint_text}"
            assert keyword in radio_tip, f"Missing '{keyword}' in tooltip: {radio_tip}"

        # Running status text names the new mode
        context.is_capturing = True
        assert "单平台战斗" in window._format_running_focus_status()
        context.is_capturing = False

        # Uncheck/recheck patrol checkbox remembers single_platform while enabled
        panel.cb_patrol_enabled.setChecked(False)
        qapp.processEvents()
        assert config.get("navigation.patrol_mode") == "off"
        assert panel.radio_mode_single_platform.isChecked() is True
        assert panel.radio_mode_single_platform.isEnabled() is False
        panel.cb_patrol_enabled.setChecked(True)
        qapp.processEvents()
        assert config.get("navigation.patrol_mode") == "single_platform"
        assert panel.radio_mode_single_platform.isEnabled() is True

        # Falls back cleanly when re-checking after gate disabled
        panel.cb_patrol_enabled.setChecked(False)
        config.set("navigation.single_platform.enabled", False)
        panel.cb_patrol_enabled.setChecked(True)
        qapp.processEvents()
        assert config.get("navigation.patrol_mode") == "generic"
        assert panel.radio_mode_single_platform.isEnabled() is False

        # Settings widget enables option, shows wrapped hint label, and persists
        config.set("navigation.single_platform.enabled", True)
        window.tabs.setCurrentWidget(window.settings_widget)
        window.settings_widget.populate_tree()
        combo = _find_patrol_combo(window)
        idx_sp = combo.findData("single_platform")
        assert combo.model().item(idx_sp).isEnabled() is True
        combo.setCurrentIndex(idx_sp)
        qapp.processEvents()
        assert config.get("navigation.patrol_mode") == "single_platform"
        assert window.settings_widget._lbl_single_platform_hint is not None
        assert window.settings_widget._lbl_single_platform_hint.isVisible() is True
        assert "无需路线" in window.settings_widget._lbl_single_platform_hint.text()

        # Check zh_TW and en_US translations
        i18n.set_language("zh_TW")
        qapp.processEvents()
        assert panel.radio_mode_single_platform.text() == "單平台戰鬥"
        assert "無需路線" in window.lbl_single_platform_hint.text()
        assert "單平台戰鬥" in _find_patrol_combo(window).itemText(_find_patrol_combo(window).findData("single_platform"))

        i18n.set_language("en_US")
        qapp.processEvents()
        assert panel.radio_mode_single_platform.text() == "Single-Platform Combat"
        assert "no routine required" in window.lbl_single_platform_hint.text().lower()
        assert "auto cross-platform travel is disabled" in window.lbl_single_platform_hint.text().lower()

        # Switching back to generic restores routine selector and hides single_platform hint
        panel.radio_mode_generic.setChecked(True)
        qapp.processEvents()
        assert window.lbl_routine.isVisible() is True
        assert window.combo_routine.isVisible() is True
        assert window.lbl_single_platform_hint.isVisible() is False
        assert window.settings_widget._lbl_single_platform_hint.isVisible() is False
    finally:
        window.close()


def test_single_platform_runtime_switch_triggers_safe_stop(qapp, isolated_gui_env, monkeypatch):
    config.set("navigation.single_platform.enabled", True)
    stops: list[str] = []

    def fake_stop():
        stops.append(str(config.get("navigation.patrol_mode")))
        context.is_running = False

    monkeypatch.setattr(engine, "stop", fake_stop)
    window = MainWindow()
    try:
        panel = window.feature_panel

        # 1. generic -> routine while running does NOT trigger single_platform stop
        context.is_running = True
        panel.radio_mode_routine.setChecked(True)
        qapp.processEvents()
        assert stops == []
        assert context.is_running is True

        # 2. routine -> single_platform while running calls engine.stop()
        panel.radio_mode_single_platform.setChecked(True)
        qapp.processEvents()
        assert stops == ["single_platform"]
        assert context.is_running is False

        # 3. single_platform -> generic while running calls engine.stop()
        context.is_running = True
        panel.radio_mode_generic.setChecked(True)
        qapp.processEvents()
        assert stops == ["single_platform", "generic"]
        assert context.is_running is False

        # 4. SettingsWidget combo switch generic -> single_platform -> off while running calls engine.stop()
        combo = _find_patrol_combo(window)
        context.is_running = True
        combo.setCurrentIndex(combo.findData("single_platform"))
        qapp.processEvents()
        assert stops[-1] == "single_platform"
        assert context.is_running is False

        context.is_running = True
        combo = _find_patrol_combo(window)
        combo.setCurrentIndex(combo.findData("off"))
        qapp.processEvents()
        assert stops[-1] == "off"
        assert context.is_running is False

        # 5. Unchecking patrol checkbox from single_platform while running calls engine.stop()
        panel.cb_patrol_enabled.setChecked(True)
        panel.radio_mode_single_platform.setChecked(True)
        qapp.processEvents()
        context.is_running = True
        panel.cb_patrol_enabled.setChecked(False)
        qapp.processEvents()
        assert stops[-1] == "off"
        assert context.is_running is False

        # 6. FeatureTogglePanel reset from single_platform back to default generic calls engine.stop()
        panel.cb_patrol_enabled.setChecked(True)
        panel.radio_mode_single_platform.setChecked(True)
        qapp.processEvents()
        context.is_running = True
        panel.btn_reset.click()
        qapp.processEvents()
        assert stops[-1] == "generic"
        assert context.is_running is False

        # 7. SettingsWidget reload reverting unsaved single_platform -> generic calls engine.stop()
        window.settings_widget._apply_setting("navigation.patrol_mode", "single_platform")
        qapp.processEvents()
        assert config.get("navigation.patrol_mode") == "single_platform"
        context.is_running = True
        window.settings_widget._on_reload()
        qapp.processEvents()
        assert config.get("navigation.patrol_mode") == "generic"
        assert stops[-1] == "generic"
        assert context.is_running is False
        assert len(stops) == 7

        # 8. Switching profile from single_platform to another profile while running calls engine.stop()
        config.set("navigation.single_platform.enabled", True)
        panel.refresh_from_config()
        panel.radio_mode_single_platform.setChecked(True)
        qapp.processEvents()
        context.is_running = True
        idx_modern = window.combo_profile.findData("mscw_modern")
        assert idx_modern >= 0
        window.combo_profile.setCurrentIndex(idx_modern)
        qapp.processEvents()
        assert len(stops) == 8
        assert context.is_running is False
    finally:
        window.close()


def test_single_platform_settings_toggle_updates_combo_live(qapp, isolated_gui_env):
    config.set("navigation.single_platform.enabled", False)
    window = MainWindow()
    try:
        sw = window.settings_widget
        combo = _find_patrol_combo(window)
        idx_sp = combo.findData("single_platform")
        assert combo.model().item(idx_sp).isEnabled() is False

        sw._apply_setting("navigation.single_platform.enabled", True)
        qapp.processEvents()
        assert combo.model().item(idx_sp).isEnabled() is True

        sw._apply_setting("navigation.single_platform.enabled", False)
        qapp.processEvents()
        assert combo.model().item(idx_sp).isEnabled() is False
    finally:
        window.close()


def test_single_platform_small_window_layout_and_min_font(qapp, isolated_gui_env):
    apply_dark_theme(qapp)
    config.set("navigation.single_platform.enabled", True)
    window = MainWindow()
    window.resize(900, 620)
    window.show()
    try:
        panel = window.feature_panel
        panel.radio_mode_single_platform.setChecked(True)
        qapp.processEvents()

        assert panel.radio_mode_local.isVisible() is True
        assert panel.radio_mode_single_platform.isVisible() is True
        assert window.lbl_single_platform_hint.isVisible() is True
        assert window.lbl_single_platform_hint.wordWrap() is True

        # Radio buttons fit within their parent row container (no horizontal clipping)
        nav_row = panel.radio_mode_single_platform.parentWidget()
        assert nav_row is not None
        assert panel.radio_mode_local.geometry().right() <= nav_row.width()
        assert panel.radio_mode_single_platform.geometry().right() <= nav_row.width()
        assert panel.radio_mode_generic.geometry().right() <= nav_row.width()
        assert panel.radio_mode_routine.geometry().right() <= nav_row.width()

        # Hint label fits inside window width
        assert window.lbl_single_platform_hint.width() <= window.width()

        # Candidate templates checkbox fits inside its row container in zh_CN and en_US
        cand_cb = panel.cb_include_candidates
        cand_row = panel.include_candidates_row
        assert cand_cb.isVisible() is True
        assert cand_cb.geometry().right() <= cand_row.width()
        i18n.set_language("en_US")
        qapp.processEvents()
        assert cand_cb.isVisible() is True
        assert cand_cb.geometry().right() <= cand_row.width()
        i18n.set_language("zh_CN")
        qapp.processEvents()

        # Settings tab combo and wrapped hint remain visible and usable at compact window size
        window.tabs.setCurrentWidget(window.settings_widget)
        qapp.processEvents()
        combo = _find_patrol_combo(window)
        hint = window.settings_widget._lbl_single_platform_hint
        assert combo.isVisible() is True
        assert hint is not None and hint.isVisible() is True and hint.wordWrap() is True

        # Every widget font & CSS font-size obeys the >=12px rule
        for widget in (
            panel.radio_mode_single_platform,
            cand_cb,
            window.lbl_single_platform_hint,
            hint,
            combo,
            *[w for w in panel.findChildren(QWidget)],
        ):
            assert _find_sub_min_css_fonts(widget.styleSheet() or "", MIN_UI_FONT_PX) == []
            f = widget.font()
            if f.pixelSize() > 0:
                assert f.pixelSize() >= MIN_UI_FONT_PX
            else:
                assert f.pointSizeF() >= MIN_UI_FONT_PX * 0.75
    finally:
        window.close()


def test_single_platform_include_candidates_gate_binding_and_persistence(qapp, isolated_gui_env, monkeypatch):
    import yaml

    sync_calls: list[bool] = []
    monkeypatch.setattr(engine, "sync_runtime_toggles", lambda: sync_calls.append(True))

    window = MainWindow()
    window.show()
    try:
        panel = window.feature_panel
        cb = panel.cb_include_candidates

        # Supported profile defaults to false and checkbox stays hidden outside single_platform mode
        assert is_single_platform_candidates_available() is True
        assert config.get("navigation.single_platform.include_candidates") is False
        assert cb.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert cb.isVisible() is False
        assert cb.isChecked() is False

        # Selecting single_platform shows & enables the checkbox with default unchecked
        panel.radio_mode_single_platform.setChecked(True)
        qapp.processEvents()
        assert cb.isVisible() is True
        assert cb.isEnabled() is True
        assert cb.isChecked() is False
        assert cb.text() == "启用未验证模板"
        assert "navigation.single_platform.include_candidates" in cb.toolTip()

        # Non-bool truthy values never check the box
        for bad_val in (False, "false", "true", 1):
            config.set("navigation.single_platform.include_candidates", bad_val)
            panel.refresh_from_config()
            assert cb.isChecked() is False

        # Checking persists profile-scoped override and notifies engine
        config.set("navigation.single_platform.include_candidates", False)
        panel.refresh_from_config()
        sync_calls.clear()
        cb.setChecked(True)
        qapp.processEvents()
        assert config.get("navigation.single_platform.include_candidates") is True
        assert sync_calls
        saved = yaml.safe_load(isolated_gui_env.read_text(encoding="utf-8"))
        assert saved["profile_overrides"]["mscw_classic"]["navigation"]["single_platform"]["include_candidates"] is True

        # Mode switching hides checkbox outside single_platform while preserving the setting
        panel.radio_mode_generic.setChecked(True)
        qapp.processEvents()
        assert cb.isVisible() is False
        assert config.get("navigation.single_platform.include_candidates") is True

        panel.radio_mode_single_platform.setChecked(True)
        qapp.processEvents()
        assert cb.isVisible() is True
        assert cb.isChecked() is True

        panel.cb_patrol_enabled.setChecked(False)
        qapp.processEvents()
        assert cb.isVisible() is False
        panel.cb_patrol_enabled.setChecked(True)
        qapp.processEvents()
        assert cb.isVisible() is True
        assert cb.isChecked() is True

        # Switching to unsupported profile hides, disables, unchecks, and rejects programmatic toggle
        idx_cn = window.combo_profile.findData("classic_cn")
        assert idx_cn >= 0
        window.combo_profile.setCurrentIndex(idx_cn)
        qapp.processEvents()
        assert is_single_platform_candidates_available() is False
        assert cb.isVisible() is False
        assert cb.isEnabled() is False
        assert cb.isChecked() is False
        # The CN profile has its own candidate setting. This hidden legacy
        # control must not overwrite that value or create an override.
        before = config.get("navigation.single_platform.include_candidates", False)
        cb.setChecked(True)
        qapp.processEvents()
        assert config.get("navigation.single_platform.include_candidates", False) is before
        assert cb.isChecked() is False
        saved = yaml.safe_load(isolated_gui_env.read_text(encoding="utf-8"))
        assert "classic_cn" not in saved.get("profile_overrides", {})

        # Even if single_platform.enabled is forced True, missing candidate_directory blocks the option
        config.set("navigation.single_platform.enabled", True)
        config.set("navigation.patrol_mode", "single_platform")
        panel.refresh_from_config()
        assert is_single_platform_candidates_available() is False
        assert cb.isVisible() is False
        assert cb.isEnabled() is False
        config.set("navigation.single_platform.include_candidates", False)
        config.set("navigation.single_platform.candidate_directory", "   ")
        panel.refresh_from_config()
        assert is_single_platform_candidates_available() is False
        assert cb.isVisible() is False
        assert cb.isEnabled() is False

        # Switching back to supported profile restores persisted value and reset restores false
        idx_classic = window.combo_profile.findData("mscw_classic")
        assert idx_classic >= 0
        window.combo_profile.setCurrentIndex(idx_classic)
        qapp.processEvents()
        assert is_single_platform_candidates_available() is True
        assert config.get("navigation.single_platform.include_candidates") is True
        panel.btn_reset.click()
        qapp.processEvents()
        assert config.get("navigation.single_platform.include_candidates") is False
        assert cb.isChecked() is False
    finally:
        window.close()


def test_single_platform_include_candidates_i18n_and_settings_sync(qapp, isolated_gui_env):
    window = MainWindow()
    window.show()
    try:
        panel = window.feature_panel
        sw = window.settings_widget
        panel.radio_mode_single_platform.setChecked(True)
        qapp.processEvents()

        # Live settings edits update checkbox checked state and availability
        sw._apply_setting("navigation.single_platform.include_candidates", True)
        qapp.processEvents()
        assert panel.cb_include_candidates.isChecked() is True

        saved_dir = config.get("navigation.single_platform.candidate_directory")
        sw._apply_setting("navigation.single_platform.candidate_directory", "")
        qapp.processEvents()
        assert panel.cb_include_candidates.isVisible() is False
        assert panel.cb_include_candidates.isEnabled() is False
        assert panel.cb_include_candidates.isChecked() is False

        sw._apply_setting("navigation.single_platform.candidate_directory", saved_dir)
        qapp.processEvents()
        assert panel.cb_include_candidates.isVisible() is True
        assert panel.cb_include_candidates.isEnabled() is True
        assert panel.cb_include_candidates.isChecked() is True

        # Verify trilingual checkbox text and config_schema field translations
        expected = {
            "zh_CN": ("启用未验证模板", "启用未验证模板", "未验证模板候选目录"),
            "zh_TW": ("啟用未驗證模板", "啟用未驗證模板", "未驗證模板候選目錄"),
            "en_US": (
                "Enable unverified templates",
                "Enable unverified templates",
                "Unverified template candidate directory",
            ),
        }
        for lang, (cb_text, schema_inc, schema_dir) in expected.items():
            i18n.set_language(lang)
            qapp.processEvents()
            assert panel.cb_include_candidates.text() == cb_text
            assert tr("config_schema.fields.navigation__single_platform__include_candidates") == schema_inc
            assert tr("config_schema.fields.navigation__single_platform__candidate_directory") == schema_dir
            entries = {entry.key_path: entry for entry in sw._field_entries}
            assert entries["navigation.single_platform.include_candidates"].display_name == schema_inc
            assert entries["navigation.single_platform.candidate_directory"].display_name == schema_dir
    finally:
        window.close()
