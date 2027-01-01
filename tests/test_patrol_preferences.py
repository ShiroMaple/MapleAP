"""Offline Qt tests for PatrolPreferences persistence, isolation, validation, and recovery."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from src.core.config import config
from src.core.i18n import i18n
from src.gui import patrol_panel as patrol_panel_mod
from src.gui import patrol_preferences as prefs_mod
from src.gui.patrol_panel import PatrolPanel
from src.gui.patrol_preferences import PatrolPreferences, default_preferences_path, resolve_profile_layout
from src.gui.qt_compat import Qt, QtCore, QtGui
from src.gui.theme import apply_dark_theme


def _press_key(button, qt_key: int, text: str = "") -> None:
    button.start_recording()
    event = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress,
        qt_key,
        Qt.KeyboardModifier.NoModifier,
        text,
    )
    button.keyPressEvent(event)


def _commit_atlas(panel: PatrolPanel, text: str) -> None:
    edit = panel._env_widgets["same"].edit_atlas
    assert edit is not None
    edit.setText(text)
    edit.editingFinished.emit()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _wait_ms(qapp, ms: int) -> None:
    loop = QtCore.QEventLoop()
    QtCore.QTimer.singleShot(ms, loop.quit)
    loop.exec()


def test_default_path_uses_runtime_root_and_no_global_config_writes(qapp, monkeypatch, tmp_path):
    apply_dark_theme(qapp)
    monkeypatch.setattr(prefs_mod, "get_runtime_root", lambda: str(tmp_path / "runtime"))
    assert default_preferences_path() == tmp_path / "runtime" / "config" / "patrol_preferences.json"
    assert resolve_profile_layout("mscw_classic") == ("mscw", "classic")
    assert resolve_profile_layout("mscw_modern") == ("mscw", "modern")
    assert resolve_profile_layout("classic_cn") == ("classic_cn", "classic")
    assert resolve_profile_layout("mscw_classic", layout="custom") == ("mscw", "custom")

    orig_user = config.user_path
    orig_raw = deepcopy(config.raw)
    spy_save = Mock(side_effect=AssertionError("must not save global config"))
    spy_switch = Mock(side_effect=AssertionError("must not switch global profile"))
    monkeypatch.setattr(config, "save", spy_save, raising=False)
    monkeypatch.setattr(config, "switch_profile", spy_switch, raising=False)

    panel = PatrolPanel("mscw_classic")
    try:
        prefs = PatrolPreferences(panel)
        assert prefs.path == tmp_path / "runtime" / "config" / "patrol_preferences.json"
        assert prefs.restore() is False
        panel.spin_hp.setValue(68)
        assert prefs.flush() is True
        assert prefs.path.is_file()
        assert list(prefs.path.parent.glob("*.tmp")) == []
        assert config.user_path == orig_user
        assert config.raw == orig_raw
        spy_save.assert_not_called()
        spy_switch.assert_not_called()
    finally:
        panel.close()


def test_stationary_priority_roundtrip_and_live_change_does_not_reload(qapp, tmp_path):
    from src.gui.patrol_state import Round

    path = tmp_path / "preferences.json"
    panel = PatrolPanel("mscw_classic")
    try:
        prefs = PatrolPreferences(panel, path=path)
        assert panel.select_job("assassin")
        panel.env_tabs.setCurrentIndex(panel._env_order.index("stationary"))
        controls = panel._env_widgets["stationary"]
        spin = controls.spin_return_priority
        assert (spin.minimum(), spin.maximum(), spin.value()) == (26, 420, 64)
        assert not spin.isEnabled()
        controls.cb_return.setChecked(True)
        assert spin.isEnabled()
        initial = Round.prepare("mscw_classic", panel.arguments())
        panel.set_session_locked(True, allow_live=True)
        edits = []
        panel.live_changed.connect(lambda: edits.append(True))
        spin.setValue(85)
        assert edits
        updated = Round.prepare("mscw_classic", panel.arguments())
        assert not initial.requires_reload(updated)
        assert updated.live_settings().stationary_return_priority_px == 85
        assert "--stationary-return-priority-px" not in updated.manual_arguments()
        assert prefs.flush()
    finally:
        panel.close()

    other = PatrolPanel("mscw_classic")
    try:
        assert PatrolPreferences(other, path=path).restore()
        controls = other._env_widgets["stationary"]
        assert controls.spin_return_priority.value() == 85
        args = other.arguments()
        assert args[args.index("--stationary-return-priority-px") + 1] == "85"
        controls.cb_return.setChecked(False)
        assert "--stationary-return-priority-px" not in other.arguments()
        assert not controls.spin_return_priority.isEnabled()
    finally:
        other.close()


def test_roundtrip_all_user_settings_and_ignore_auth_identity_runtime(qapp, tmp_path):
    orig_lang = i18n.current_language
    i18n.current_language = "zh_CN"
    prefs_path = tmp_path / "patrol_preferences.json"
    atlas_file = tmp_path / "sample_atlas.yaml"
    atlas_file.write_text("profile: mscw_classic\n", encoding="utf-8")

    panel = PatrolPanel("mscw_classic")
    try:
        prefs = PatrolPreferences(panel, path=prefs_path, debounce_ms=500)
        assert panel.select_job("assassin") is True
        as_w = panel._job_widgets["assassin"]

        # Simulate runtime identity and run-mode changes that MUST NOT be persisted.
        panel.set_identity(SimpleNamespace(character="assassin_main", name="LiveHero"))
        panel.radio_read_only.setChecked(True)

        # Common settings.
        panel.cb_timer.setChecked(True)
        panel.spin_seconds.setValue(300)
        panel.combo_record.setCurrentIndex(panel.combo_record.findData("full"))
        panel.cb_candidates.setChecked(False)
        panel.cb_skip_turn.setChecked(False)

        # Client settings.
        panel.cb_predict.setChecked(True)
        panel.cb_one_shot.setChecked(True)

        # Assassin character + layout settings.
        panel.spin_hp.setValue(72)
        panel.spin_mp.setValue(38)
        panel.set_session_locked(True, allow_live=True)
        _press_key(panel.hk_hp, Qt.Key.Key_R, "r")
        _press_key(panel.hk_mp, Qt.Key.Key_T, "t")
        panel.set_session_locked(False)
        as_w.buff_checks["haste"].setChecked(False)
        as_w.spin_reach.setValue(360)

        # Switch to ground basic 'ctrl' and rebind attack key to 'x'.
        _press_key(as_w.hk_attack, Qt.Key.Key_Control)
        assert as_w.cb_jump_basic is not None
        as_w.cb_jump_basic.setChecked(False)
        _press_key(as_w.hk_attack, Qt.Key.Key_X, "x")
        _press_key(as_w.hk_low_trigger, Qt.Key.Key_F, "f")
        _press_key(as_w.hk_high_trigger, Qt.Key.Key_G, "g")
        _press_key(panel.hk_pet_food, Qt.Key.Key_6, "6")
        panel.cb_pet_food.setChecked(False)

        # Environment state across tabs, ending on stationary to verify _before_stationary preservation.
        _commit_atlas(panel, str(atlas_file))
        panel.env_tabs.setCurrentIndex(panel._env_order.index("stationary"))
        st_w = panel._env_widgets["stationary"]
        assert st_w.cb_loot is not None and st_w.cb_return is not None
        st_w.cb_loot.setChecked(True)
        st_w.cb_return.setChecked(True)

        assert prefs.flush() is True
        saved = _read_json(prefs_path)

        # Ensure forbidden auth/auto/identity/runtime keys are absent.
        serialized = json.dumps(saved)
        for forbidden in ("radio_execute", "radio_read_only", "auto_mode", "auto_authorized", "identity", "session_locked", "LiveHero"):
            assert forbidden not in serialized

        assert saved["common"] == {
            "include_candidates": False,
            "record_mode": "full",
            "seconds": 300,
            "skip_aligned_turn": False,
            "timer_enabled": True,
        }
        assert saved["clients"]["mscw"] == {
            "mode": "stationary",
            "one_shot": True,
            "predict_attacks": True,
        }
        as_doc = saved["characters"]["mscw:assassin:assassin_main"]
        assert as_doc["hp_pct"] == 72.0
        assert as_doc["mp_pct"] == 38.0
        assert as_doc["buffs"]["haste"] is False
        assert as_doc["buffs"]["booster"] is True
        assert as_doc["pet_food_enabled"] is False
        assert as_doc["stationary"] == {"loot": True, "return": True}
        assert as_doc["same"] == {"platform_atlas": str(atlas_file)}
        assert as_doc["layouts"]["classic"] == {
            "attack_binding": "x",
            "attack_reach": 360.0,
            "high_trigger": "g",
            "hp_key": "r",
            "mp_key": "t",
            "logical_key": "ctrl",
            "low_trigger": "f",
            "pet_food_key": "6",
        }

        # Inject forbidden authority/identity fields and verify restore ignores them completely.
        saved["execute"] = False
        saved["auto_mode"] = True
        saved["identity"] = "Spoofed"
        saved["session_locked"] = True
        saved["common"]["radio_read_only"] = True
        saved["clients"]["mscw"]["execute"] = False
        _write_json(prefs_path, saved)
    finally:
        panel.close()

    panel2 = PatrolPanel("mscw_classic")
    try:
        assert panel2.radio_execute.isChecked() is True
        prefs2 = PatrolPreferences(panel2, path=prefs_path, debounce_ms=500)
        assert prefs2.restore() is True

        # Auth/identity/lock stay strictly at panel defaults.
        assert panel2.radio_execute.isChecked() is True
        assert panel2.radio_read_only.isChecked() is False
        assert panel2._display_identity is None
        assert panel2._session_locked is False

        # Common settings restored.
        assert panel2.cb_timer.isChecked() is True
        assert panel2.spin_seconds.isEnabled() is True
        assert panel2.spin_seconds.value() == 300
        assert panel2.combo_record.currentData() == "full"
        assert panel2.cb_candidates.isChecked() is False
        assert panel2.cb_skip_turn.isChecked() is False

        # Client mode is stationary (predict/one_shot hidden/disabled while active in stationary).
        assert panel2._active_mode() == "stationary"
        assert panel2._predict_attacks is True
        assert panel2._one_shot is True

        # Assassin character + layout restored.
        as_w2 = panel2._job_widgets["assassin"]
        assert panel2.spin_hp.value() == 72.0
        assert panel2.spin_mp.value() == 38.0
        assert (panel2.hk_hp.key_name, panel2.hk_mp.key_name) == ("r", "t")
        assert as_w2.buff_checks["haste"].isChecked() is False
        assert as_w2.buff_checks["booster"].isChecked() is True
        assert as_w2.spin_reach.value() == 360.0
        assert as_w2.hk_low_trigger is not None and as_w2.hk_low_trigger.key_name == "f"
        assert as_w2.hk_high_trigger is not None and as_w2.hk_high_trigger.key_name == "g"
        assert panel2.cb_pet_food.isChecked() is False
        assert panel2.hk_pet_food.key_name == "6"
        st_w2 = panel2._env_widgets["stationary"]
        assert st_w2.cb_loot is not None and st_w2.cb_loot.isChecked() is True
        assert st_w2.cb_return is not None and st_w2.cb_return.isChecked() is True

        # Leaving stationary reveals preserved ground-basic 'ctrl' bound to 'x', predict/one_shot, and atlas.
        panel2.env_tabs.setCurrentIndex(panel2._env_order.index("same"))
        assert panel2.cb_predict.isChecked() is True
        assert panel2.cb_one_shot.isChecked() is True
        sel = panel2._selection()
        assert sel.attack_key == "ctrl"
        assert sel.attack_binding == "x"
        assert sel.low_trigger == "f"
        assert sel.high_trigger == "g"
        assert sel.platform_atlas == str(atlas_file)
    finally:
        i18n.current_language = orig_lang
        panel2.close()


def test_debounce_autosave_and_reset_buttons(qapp, tmp_path):
    prefs_path = tmp_path / "debounce.json"
    panel = PatrolPanel("mscw_classic")
    try:
        prefs = PatrolPreferences(panel, path=prefs_path, debounce_ms=40)
        panel.spin_hp.setValue(66)
        # Debounce must defer the write.
        assert not prefs_path.exists()
        _wait_ms(qapp, 120)
        assert prefs_path.is_file()
        assert _read_json(prefs_path)["characters"]["mscw:assassin:assassin_main"]["hp_pct"] == 66.0

        # Rebind keys, flush, then click reset buttons to confirm reset signals trigger save.
        as_w = panel._job_widgets["assassin"]
        _press_key(as_w.hk_attack, Qt.Key.Key_X, "x")
        _press_key(as_w.hk_low_trigger, Qt.Key.Key_F, "f")
        _press_key(as_w.hk_high_trigger, Qt.Key.Key_G, "g")
        _press_key(panel.hk_pet_food, Qt.Key.Key_6, "6")
        assert prefs.flush() is True
        lay = _read_json(prefs_path)["characters"]["mscw:assassin:assassin_main"]["layouts"]["classic"]
        assert (lay["attack_binding"], lay["low_trigger"], lay["high_trigger"], lay["pet_food_key"]) == ("x", "f", "g", "6")

        as_w.btn_attack_reset.click()
        as_w.btn_low_reset.click()
        as_w.btn_high_reset.click()
        panel.btn_pet_food_reset.click()
        assert prefs.flush() is True
        lay = _read_json(prefs_path)["characters"]["mscw:assassin:assassin_main"]["layouts"]["classic"]
        assert (lay["attack_binding"], lay["low_trigger"], lay["high_trigger"], lay["pet_food_key"]) == ("", "", "", "")
    finally:
        panel.close()


def test_isolation_across_characters_layouts_and_clients(qapp, monkeypatch, tmp_path):
    prefs_path = tmp_path / "isolated.json"
    # Load each client's own shipped profile and keep every write in the temporary store.
    monkeypatch.setattr(config, "user_path", str(tmp_path / "user.yaml"))

    # 1. mscw_classic: configure assassin and magician independently.
    p_classic = PatrolPanel("mscw_classic")
    try:
        prefs_classic = PatrolPreferences(p_classic, path=prefs_path, debounce_ms=500)
        assert p_classic.select_job("assassin") is True
        as_w = p_classic._job_widgets["assassin"]
        p_classic.spin_hp.setValue(77)
        p_classic.spin_mp.setValue(41)
        p_classic.cb_timer.setChecked(True)
        p_classic.spin_seconds.setValue(240)
        p_classic.cb_one_shot.setChecked(True)
        _press_key(as_w.hk_attack, Qt.Key.Key_X, "x")
        _press_key(as_w.hk_low_trigger, Qt.Key.Key_F, "f")
        _press_key(as_w.hk_high_trigger, Qt.Key.Key_G, "g")
        _press_key(p_classic.hk_pet_food, Qt.Key.Key_6, "6")
        as_w.spin_reach.setValue(350)

        assert p_classic.select_job("magician") is True
        mg_w = p_classic._job_widgets["magician"]
        p_classic.spin_hp.setValue(33)
        p_classic.spin_mp.setValue(22)
        _press_key(mg_w.hk_attack, Qt.Key.Key_Y, "y")
        mg_w.spin_reach.setValue(280)

        assert prefs_classic.flush() is True
    finally:
        p_classic.close()

    # 2. mscw_modern: same game client ("mscw"), different layout ("modern").
    p_modern = PatrolPanel("mscw_modern")
    try:
        prefs_modern = PatrolPreferences(p_modern, path=prefs_path, debounce_ms=500)
        assert prefs_modern.restore() is True
        assert p_modern.select_job("assassin") is True
        as_w = p_modern._job_widgets["assassin"]
        # Shared client/character prefs loaded, classic layout keys MUST NOT leak.
        assert p_modern.spin_hp.value() == 77.0
        assert p_modern.cb_one_shot.isChecked() is True
        assert as_w.hk_attack.key_name == "q"
        assert as_w.hk_low_trigger.key_name == "c"
        assert as_w.hk_high_trigger.key_name == "v"
        assert p_modern.hk_pet_food.key_name == "5"
        assert as_w.spin_reach.value() == 400.0

        # Save distinct modern layout bindings.
        _press_key(as_w.hk_attack, Qt.Key.Key_J, "j")
        _press_key(as_w.hk_low_trigger, Qt.Key.Key_R, "r")
        _press_key(as_w.hk_high_trigger, Qt.Key.Key_E, "e")
        _press_key(p_modern.hk_pet_food, Qt.Key.Key_7, "7")
        as_w.spin_reach.setValue(310)
        assert prefs_modern.flush() is True
    finally:
        p_modern.close()

    # 3. classic_cn: different client ("classic_cn"). Only common prefs shared.
    p_cn = PatrolPanel("classic_cn")
    try:
        prefs_cn = PatrolPreferences(p_cn, path=prefs_path, debounce_ms=500)
        assert prefs_cn.restore() is True
        assert p_cn.select_job("assassin") is True
        with pytest.raises(ValueError):
            p_cn.arguments()
        as_w = p_cn._job_widgets["assassin"]
        assert p_cn.cb_timer.isChecked() is True
        assert p_cn.spin_seconds.value() == 240
        assert p_cn.spin_hp.value() == 50.0
        assert p_cn.cb_one_shot.isChecked() is False
        assert as_w.hk_attack.key_name == "a"
        assert as_w.hk_low_trigger.key_name == "c"
        assert as_w.spin_reach.value() == 400.0

        p_cn.spin_hp.setValue(90)
        _press_key(as_w.hk_attack, Qt.Key.Key_K, "k")
        assert prefs_cn.flush() is True
    finally:
        p_cn.close()

    # 4. Reload mscw_classic & mscw_modern and verify zero cross-contamination.
    p_classic2 = PatrolPanel("mscw_classic")
    p_modern2 = PatrolPanel("mscw_modern")
    try:
        PatrolPreferences(p_classic2, path=prefs_path).restore()
        PatrolPreferences(p_modern2, path=prefs_path).restore()

        assert p_classic2.select_job("assassin") is True
        assert p_classic2.spin_hp.value() == 77.0
        assert p_classic2._job_widgets["assassin"].hk_attack.key_name == "x"
        assert p_classic2._job_widgets["assassin"].hk_low_trigger.key_name == "f"
        assert p_classic2._job_widgets["assassin"].hk_high_trigger.key_name == "g"
        assert p_classic2._job_widgets["assassin"].spin_reach.value() == 350.0

        assert p_classic2.select_job("magician") is True
        assert p_classic2.spin_hp.value() == 33.0
        assert p_classic2.spin_mp.value() == 22.0
        assert p_classic2._job_widgets["magician"].hk_attack.key_name == "y"
        assert p_classic2._job_widgets["magician"].spin_reach.value() == 280.0

        assert p_modern2.select_job("assassin") is True
        assert p_modern2._job_widgets["assassin"].hk_attack.key_name == "j"
        assert p_modern2._job_widgets["assassin"].hk_low_trigger.key_name == "r"
        assert p_modern2._job_widgets["assassin"].hk_high_trigger.key_name == "e"
        assert p_modern2.hk_pet_food.key_name == "7"
        assert p_modern2._job_widgets["assassin"].spin_reach.value() == 310.0
    finally:
        p_classic2.close()
        p_modern2.close()


def test_empty_unconfigured_profiles_do_not_crash_or_clobber_common(qapp, tmp_path):
    prefs_path = tmp_path / "empty_prof.json"
    p_classic = PatrolPanel("mscw_classic")
    try:
        pr_c = PatrolPreferences(p_classic, path=prefs_path)
        p_classic.cb_timer.setChecked(True)
        p_classic.spin_seconds.setValue(333)
        assert pr_c.flush() is True
    finally:
        p_classic.close()

    panel = PatrolPanel("missing_profile")
    try:
        prefs = PatrolPreferences(panel, path=prefs_path)
        assert prefs.restore() is True
        assert prefs.flush() is True
        assert prefs.reset() is False
    finally:
        panel.close()

    saved = _read_json(prefs_path)
    assert saved["common"]["timer_enabled"] is True
    assert saved["common"]["seconds"] == 333


def test_conflict_validation_swaps_and_invalid_values(qapp, tmp_path):
    prefs_path = tmp_path / "conflicts.json"

    # Case 1: reserved, multi-key, loot, buff, hide, unselected attack, out-of-range numeric, strikes in read-only.
    _write_json(
        prefs_path,
        {
            "version": 1,
            "common": {"record_mode": "strikes", "seconds": 0, "timer_enabled": "yes"},
            "characters": {
                "mscw:assassin:assassin_main": {
                    "hp_pct": 150,
                    "mp_pct": True,
                    "layouts": {
                        "classic": {
                            "logical_key": "ctrl",
                            "attack_binding": "a",  # conflicts with unselected primary attack
                            "low_trigger": "z",  # conflicts with loot
                            "high_trigger": "1",  # conflicts with haste buff
                            "pet_food_key": "4",  # conflicts with exit_hide
                            "attack_reach": 99999,
                        }
                    },
                }
            },
        },
    )
    panel = PatrolPanel("mscw_classic")
    try:
        panel.radio_read_only.setChecked(True)
        prefs = PatrolPreferences(panel, path=prefs_path)
        assert prefs.restore() is True
        assert panel.combo_record.currentData() == "final_tail"
        assert panel.radio_read_only.isChecked() is True
        assert panel.spin_seconds.value() == 120
        assert panel.cb_timer.isChecked() is False
        assert panel.spin_hp.value() == 50.0
        assert panel.spin_mp.value() == 50.0
        as_w = panel._job_widgets["assassin"]
        assert as_w.hk_attack.key_name == "ctrl"
        assert panel._key_state["assassin"].attack_binding == ""
        assert as_w.hk_low_trigger.key_name == "c"
        assert as_w.hk_high_trigger.key_name == "v"
        assert panel.hk_pet_food.key_name == "5"
        assert as_w.spin_reach.value() == 400.0
        assert len(prefs.last_warnings) >= 6
    finally:
        panel.close()

    # Case 2: reserved emergency stop, multi-key, and cascading pairwise conflict.
    _write_json(
        prefs_path,
        {
            "version": 1,
            "characters": {
                "mscw:assassin:assassin_main": {
                    "layouts": {
                        "classic": {
                            "logical_key": "jump+a",
                            "attack_binding": "c",
                            "low_trigger": "g",
                            "high_trigger": "g",
                            "pet_food_key": "ctrl+x",
                        }
                    }
                }
            },
        },
    )
    panel2 = PatrolPanel("mscw_classic")
    try:
        prefs2 = PatrolPreferences(panel2, path=prefs_path)
        assert prefs2.restore() is True
        as_w = panel2._job_widgets["assassin"]
        assert as_w.hk_attack.key_name == "a"
        assert as_w.hk_low_trigger.key_name == "c"
        assert as_w.hk_high_trigger.key_name == "v"
        assert panel2.hk_pet_food.key_name == "5"
    finally:
        panel2.close()

    # Case 3: single override colliding with default low_trigger ('c').
    _write_json(
        prefs_path,
        {
            "version": 1,
            "characters": {
                "mscw:assassin:assassin_main": {
                    "layouts": {"classic": {"logical_key": "jump+a", "attack_binding": "c", "low_trigger": ""}}
                }
            },
        },
    )
    panel3 = PatrolPanel("mscw_classic")
    try:
        PatrolPreferences(panel3, path=prefs_path).restore()
        assert panel3._job_widgets["assassin"].hk_attack.key_name == "a"
        assert panel3._job_widgets["assassin"].hk_low_trigger.key_name == "c"
    finally:
        panel3.close()

    # Case 4: clean swaps (C <-> V and attack='c' with low='x') must be accepted.
    _write_json(
        prefs_path,
        {
            "version": 1,
            "characters": {
                "mscw:assassin:assassin_main": {
                    "layouts": {
                        "classic": {
                            "logical_key": "jump+a",
                            "attack_binding": "c",
                            "low_trigger": "x",
                            "high_trigger": "v",
                        }
                    }
                }
            },
        },
    )
    panel4 = PatrolPanel("mscw_classic")
    try:
        prefs4 = PatrolPreferences(panel4, path=prefs_path)
        assert prefs4.restore() is True
        assert prefs4.last_warnings == []
        as_w = panel4._job_widgets["assassin"]
        assert as_w.hk_attack.key_name == "c"
        assert as_w.hk_low_trigger.key_name == "x"
        assert as_w.hk_high_trigger.key_name == "v"
    finally:
        panel4.close()

    # Case 5: emergency stop ('f12'), hp potion ('shift'), invalid/alias logical_key, and jump+ctrl roundtrip.
    _write_json(
        prefs_path,
        {
            "version": 1,
            "characters": {
                "mscw:assassin:assassin_main": {
                    "layouts": {
                        "classic": {
                            "logical_key": "c",  # alias, must be rejected
                            "attack_binding": "f12",  # emergency stop
                            "low_trigger": "shift",  # potion_hp
                        }
                    }
                }
            },
        },
    )
    panel5 = PatrolPanel("mscw_classic")
    try:
        prefs5 = PatrolPreferences(panel5, path=prefs_path)
        assert prefs5.restore() is True
        as_w = panel5._job_widgets["assassin"]
        assert panel5._selection().attack_key == "jump+a"
        assert as_w.hk_attack.key_name == "a"
        assert as_w.hk_low_trigger.key_name == "c"
        assert as_w.lbl_hint.property("role") == "error"
        assert len(prefs5.last_warnings) >= 3
    finally:
        panel5.close()


def test_corrupted_json_unknown_fields_and_version_mismatch(qapp, tmp_path):
    prefs_path = tmp_path / "corrupt.json"
    bad_payloads = [
        b"{not valid json",
        b"\xff\xfe\x00",
        b"[]",
        b'{"version": 1, "common": {"hp": NaN}}',
        b'{"version": 99, "common": {"timer_enabled": true}}',
    ]
    panel = PatrolPanel("mscw_classic")
    try:
        prefs = PatrolPreferences(panel, path=prefs_path)
        for raw in bad_payloads:
            prefs_path.write_bytes(raw)
            assert prefs.restore() is False
            assert panel.cb_timer.isChecked() is False
            assert panel.spin_hp.value() == 50.0

        # Partially corrupted sections + unknown fields still recover valid character entries.
        _write_json(
            prefs_path,
            {
                "version": 1,
                "unknown_top": 123,
                "common": ["bad"],
                "clients": "bad",
                "characters": {
                    "mscw:assassin:assassin_main": {
                        "hp_pct": 64,
                        "unknown_char_field": True,
                        "buffs": {"haste": False, "future_buff": False},
                        "layouts": {"classic": {"attack_reach": 330, "extra_key": "ignored"}},
                    }
                },
            },
        )
        assert prefs.restore() is True
        assert panel.spin_hp.value() == 64.0
        assert panel._job_widgets["assassin"].buff_checks["haste"].isChecked() is False
        assert panel._job_widgets["assassin"].spin_reach.value() == 330.0
    finally:
        panel.close()


def test_reset_persists_defaults_preserving_other_layouts_and_clients(qapp, tmp_path):
    prefs_path = tmp_path / "reset.json"
    _write_json(
        prefs_path,
        {
            "version": 1,
            "common": {"timer_enabled": True, "seconds": 360, "record_mode": "full"},
            "clients": {
                "mscw": {"mode": "paired", "predict_attacks": False, "one_shot": False},
                "classic_cn": {"mode": "auto", "predict_attacks": True, "one_shot": True},
            },
            "characters": {
                "mscw:assassin:assassin_main": {
                    "hp_pct": 80.0,
                    "layouts": {
                        "classic": {"logical_key": "jump+a", "attack_binding": "x", "attack_reach": 340.0},
                        "modern": {"logical_key": "jump+a", "attack_binding": "j", "attack_reach": 310.0},
                    },
                },
                "classic_cn:assassin:assassin_main": {
                    "hp_pct": 91.0,
                    "layouts": {"default": {"logical_key": "a", "attack_binding": "k"}},
                },
            },
        },
    )

    panel = PatrolPanel("mscw_classic")
    try:
        panel.set_identity(SimpleNamespace(character="assassin_main", name="KeepIdentity"))
        panel.radio_read_only.setChecked(True)
        prefs = PatrolPreferences(panel, path=prefs_path)
        assert prefs.restore() is True
        assert panel.spin_hp.value() == 80.0

        assert prefs.reset() is True
        assert panel.spin_hp.value() == 50.0
        assert panel.cb_timer.isChecked() is False
        assert panel.spin_seconds.value() == 120
        assert panel.combo_record.currentData() == "final_tail"
        assert panel.cb_predict.isChecked() is True
        assert panel._active_mode() == "same"
        assert panel._job_widgets["assassin"].hk_attack.key_name == "a"
        assert panel._job_widgets["assassin"].spin_reach.value() == 400.0
        # Run mode and identity remain untouched.
        assert panel.radio_read_only.isChecked() is True
        assert panel._display_identity.name == "KeepIdentity"

        saved = _read_json(prefs_path)
        assert saved["common"]["timer_enabled"] is False
        assert saved["characters"]["mscw:assassin:assassin_main"]["hp_pct"] == 50.0
        assert saved["characters"]["mscw:assassin:assassin_main"]["layouts"]["classic"]["attack_binding"] == ""
        assert saved["characters"]["mscw:assassin:assassin_main"]["layouts"]["modern"] == {
            "attack_binding": "j",
            "attack_reach": 310.0,
            "logical_key": "jump+a",
        }
        assert saved["clients"]["classic_cn"] == {"mode": "auto", "one_shot": True, "predict_attacks": True}
        assert saved["characters"]["classic_cn:assassin:assassin_main"]["hp_pct"] == 91.0
    finally:
        panel.close()


def test_session_lock_blocks_restore_and_reset(qapp, tmp_path):
    prefs_path = tmp_path / "locked.json"
    _write_json(
        prefs_path,
        {"version": 1, "characters": {"mscw:assassin:assassin_main": {"hp_pct": 88.0}}},
    )
    panel = PatrolPanel("mscw_classic")
    try:
        prefs = PatrolPreferences(panel, path=prefs_path)
        panel.set_session_locked(True)
        assert prefs.restore() is True
        assert panel.spin_hp.value() == 50.0
        assert any("locked" in w.lower() for w in prefs.last_warnings)
        assert prefs.reset() is False
        assert _read_json(prefs_path)["characters"]["mscw:assassin:assassin_main"]["hp_pct"] == 88.0
    finally:
        panel.close()


def test_min_font_and_existing_panel_smoke(qapp):
    panel = PatrolPanel("mscw_classic")
    try:
        assert hasattr(panel, "export_preferences")
        assert hasattr(panel, "import_preferences")
        assert hasattr(panel, "reset_preferences")
        exported = panel.export_preferences()
        assert set(exported.keys()) == {"common", "client", "jobs"}
        assert "assassin" in exported["jobs"]
        assert "magician" in exported["jobs"]
    finally:
        panel.close()


def test_safety_exit_roundtrip_and_reset(qapp, tmp_path):
    from src.safety.health_pause import HealthPause
    path = tmp_path / "config" / "patrol_preferences.json"
    first = PatrolPanel("mscw_classic")
    second = PatrolPanel("mscw_classic")
    try:
        stored = PatrolPreferences(first, path=path)
        choice = HealthPause(True, 15, "town", "7")
        first.health_pause.apply(choice)
        assert stored.flush()
        loaded = PatrolPreferences(second, path=path)
        assert loaded.restore() and second.health_pause.read() == choice
        assert loaded.reset()
        assert second.health_pause.read() == HealthPause(True, 10, town_key="=")
        assert stored.restore() and first.health_pause.read() == HealthPause(True, 10, town_key="=")
        # Legacy stop-only preferences kept no binding. Preserve the action and threshold.
        second.health_pause.restore(HealthPause(False, 16))
        assert second.health_pause.read() == HealthPause(False, 16, "stop", "=")
        assert second.health_pause.read().arguments() == ["--no-hp-stop"]
        assert HealthPause.read({"hp_stop_enabled": False, "hp_stop_pct": 0}) is None
        assert HealthPause.read({"hp_stop_enabled": True, "hp_stop_pct": 10, "hp_stop_action": "town"}) is None
    finally:
        first.close()
        second.close()
