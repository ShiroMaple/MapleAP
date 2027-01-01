"""Offline unit tests for PatrolPanel and pure-Python V0.15 patrol option validation."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest
import yaml

from src.core.config import config
from src.core.i18n import i18n, tr
from src.decision import loadout
from src.gui.patrol_options import (
    PatrolSelection,
    build_arguments,
    load_profile_spec,
)
from src.gui.patrol_panel import PatrolPanel
from src.gui.qt_compat import QFileDialog, QPushButton, QWidget
from src.gui.theme import MIN_UI_FONT_PX, apply_dark_theme
from tools import trial_v111, trial_v15


def _flag_value(args: list[str], flag: str) -> str:
    idx = args.index(flag)
    return args[idx + 1]


def _check_with_trial_v15(monkeypatch, tmp_path, args: list[str]) -> None:
    """Validate generated flags through trial_v15's real parser with capture disabled."""
    assert "--scene" not in args and "--output" not in args and "--edit-bounds" not in args
    check_args = [a for a in args if a not in ("--execute", "--read-only")]
    check_args.extend(["--check-loadout", "--output", str(tmp_path / "never_created")])
    cap = Mock(side_effect=AssertionError("offline check must not touch capture"))
    monkeypatch.setitem(sys.modules, "Quartz", None)
    monkeypatch.setattr(trial_v111, "wait_for_plate", cap)
    monkeypatch.setattr(sys, "argv", ["trial_v15", *check_args])
    trial_v15.main()
    assert not (tmp_path / "never_created").exists()
    cap.assert_not_called()


def _select_job(panel: PatrolPanel, job_id: str) -> None:
    idx = panel._job_order.index(job_id)
    panel.job_tabs.setCurrentIndex(idx)


def _select_env(panel: PatrolPanel, mode: str) -> None:
    idx = panel._env_order.index(mode)
    panel.env_tabs.setCurrentIndex(idx)


def _press_hotkey(button, key, text: str = "") -> None:
    from src.gui.qt_compat import Qt, QtCore, QtGui

    button.click()
    assert button.is_recording is True
    event = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, text)
    button.keyPressEvent(event)
    assert button.is_recording is False


def _combo_enabled(combo, data: str) -> bool:
    idx = combo.findData(data)
    assert idx >= 0, f"missing combo option {data!r}"
    item = combo.model().item(idx)
    return bool(item.isEnabled())


def _commit_atlas(panel: PatrolPanel, text: str) -> None:
    edit = panel._env_widgets["same"].edit_atlas
    edit.setText(text)
    edit.editingFinished.emit()


def test_walk_and_timed_menu_reach_integrated_worker(qapp, monkeypatch, tmp_path):
    panel = PatrolPanel("mscw_classic")
    try:
        assert panel.combat_mode.currentData() == "target"
        for mode in ("walk", "timed"):
            panel.combat_mode.setCurrentIndex(panel.combat_mode.findData(mode))
            panel.retranslate_ui()
            args = panel.arguments()
            assert _flag_value(args, "--combat") == mode
            assert "--predict-attacks" not in args and "--one-shot" not in args
            _check_with_trial_v15(monkeypatch, tmp_path, args)
        panel.set_session_locked(True, allow_live=True)
        assert not panel.combat_mode.isEnabled()
        panel.set_session_locked(False)
        _select_env(panel, "stationary")
        with pytest.raises(ValueError):
            panel.arguments()
    finally:
        panel.close()


def test_defaults_and_no_side_effects(qapp, monkeypatch, tmp_path):
    apply_dark_theme(qapp)
    orig_user = config.user_path
    orig_raw = deepcopy(config.raw)

    panel = PatrolPanel("mscw_classic")
    try:
        default_args = panel.arguments()
        assert default_args == [
            "--profile", "mscw_classic",
            "--job", "assassin",
            "--character", "assassin_main",
            "--attack-key", "jump+a",
            "--floor-strategy", "same",
            "--predict-attacks",
            "--hp-stop-pct", "10",
            "--attack-reach", "400",
            "--hp-pct", "50",
            "--mp-pct", "50",
            "--unlimited",
            "--final-only",
            "--skip-aligned-turn",
            "--include-candidates",
            "--jump-macros",
            "--execute",
        ]
        assert default_args.count("--unlimited") == 1
        assert "--seconds" not in default_args
        assert default_args.count("--jump-macros") == 1
        assert "--no-tail" not in default_args
        assert "--one-shot" not in default_args
        assert panel.cb_timer.isChecked() is False
        assert panel.spin_seconds.isEnabled() is False
        assert panel.spin_seconds.value() == 120
        assert panel.spin_hp.value() == 50
        assert panel.spin_mp.value() == 50
        assert panel.combo_record.currentData() == "final_tail"
        assert panel.cb_candidates.isChecked() is True
        assert panel.cb_skip_turn.isChecked() is True
        _check_with_trial_v15(monkeypatch, tmp_path, default_args)

        # Enabling the timer emits only --seconds N (validated through trial_v15's current parser).
        panel.cb_timer.setChecked(True)
        assert panel.spin_seconds.isEnabled() is True
        timed_args = panel.arguments()
        assert "--unlimited" not in timed_args
        assert _flag_value(timed_args, "--seconds") == "120"
        _check_with_trial_v15(monkeypatch, tmp_path, timed_args)
        panel.cb_timer.setChecked(False)
        assert panel.spin_seconds.isEnabled() is False
        assert panel.spin_seconds.value() == 120
        assert panel.arguments().count("--unlimited") == 1
        assert "--seconds" not in panel.arguments()

        assert panel.radio_execute.isChecked() is True
        assert panel.radio_read_only.isChecked() is False
        assert config.user_path == orig_user
        assert config.raw == orig_raw

        # Job switcher uses dropdown picker + stacked pages; magician has no jump-throw macros.
        assert panel.job_picker.current_job() == "assassin"
        assert panel.select_job("magician")
        assert panel.job_picker.current_job() == "magician"
        mg_spec = panel._spec.find_job("magician")
        mg_w = panel._job_widgets["magician"]
        assert mg_spec is not None and mg_spec.capabilities.has_jump_macros is False
        assert mg_spec.capabilities.jump_macro_triggers == ()
        assert mg_w.hk_low_trigger is None and mg_w.hk_high_trigger is None
        assert mg_w.cb_jump_basic is None
        assert not hasattr(mg_w, "combo_attack")
        assert not hasattr(mg_w, "cb_jump_macro")

        for mode in ("stationary", "same", "paired", "auto"):
            assert panel.env_tabs.isTabEnabled(panel._env_order.index(mode))
            assert panel.env_tabs.isTabVisible(panel._env_order.index(mode))

        # Shared prediction and pet-food controls live in the persistent common area.
        assert panel.cb_predict.isEnabled() is True
        assert panel.cb_predict.isChecked() is True
        assert panel.cb_one_shot.isEnabled() is True
        assert panel.cb_one_shot.isChecked() is False
        assert mg_spec.capabilities.shared_pet is True
        assert panel.cb_pet_food.isEnabled() is True
        assert panel.cb_pet_food.isChecked() is True
        assert panel.hk_pet_food.key_name == "5"
        for mode, ew in panel._env_widgets.items():
            assert not hasattr(ew, "cb_predict"), f"{mode} should not own cb_predict"
            assert not hasattr(ew, "cb_one_shot"), f"{mode} should not own cb_one_shot"

        same_w = panel._env_widgets["same"]
        paired_w = panel._env_widgets["paired"]
        assert not hasattr(same_w, "cb_edit_bounds")
        assert isinstance(same_w.btn_edit_bounds, QPushButton)
        assert same_w.btn_edit_bounds.isEnabled()
        assert not same_w.btn_edit_bounds.isHidden()
        assert isinstance(paired_w.btn_edit_bounds, QPushButton)
        assert not paired_w.btn_edit_bounds.isHidden()
        assert panel._env_widgets["stationary"].btn_edit_bounds is None
        assert panel._env_widgets["auto"].btn_edit_bounds is None
        assert same_w.edit_atlas.isEnabled()
        for job_state in panel._by_job.values():
            for mode_state in job_state.values():
                assert "edit_bounds" not in mode_state
                assert "predict_attacks" not in mode_state
                assert "one_shot" not in mode_state

        # Compact bottom card footprint and >=12px fonts throughout.
        panel.resize(1092, 260)
        panel.show()
        qapp.processEvents()
        assert panel.sizeHint().height() <= 260
        for widget in [panel, *panel.findChildren(QWidget)]:
            f = widget.font()
            if f.pixelSize() > 0:
                assert f.pixelSize() >= MIN_UI_FONT_PX
            else:
                assert f.pointSizeF() >= MIN_UI_FONT_PX * 0.75
    finally:
        panel.close()


def test_assassin_bindings_trial_marker_and_mode_preservation(qapp, monkeypatch, tmp_path):
    from src.gui.qt_compat import Qt

    panel = PatrolPanel("mscw_classic")
    try:
        _select_job(panel, "assassin")
        assert panel.job_picker.current_job() == "assassin"
        assert panel.spin_hp.value() == 50
        assert panel.spin_mp.value() == 50

        jw = panel._job_widgets["assassin"]
        assert jw.hk_attack.key_name == "a"
        assert jw.spin_reach.value() == 400
        assert jw.hk_low_trigger is not None and jw.hk_low_trigger.key_name == "c"
        assert jw.hk_high_trigger is not None and jw.hk_high_trigger.key_name == "v"
        assert jw.cb_jump_basic is not None and jw.cb_jump_basic.isHidden() is True
        assert panel.radio_execute.isChecked() is True
        assert panel.arguments().count("--jump-macros") == 1
        panel.radio_read_only.setChecked(True)
        assert "--jump-macros" not in panel.arguments()  # read-only omits --jump-macros
        panel.radio_execute.setChecked(True)

        # Pressing Ctrl switches to jump+ctrl (trial jump_basic) and still enables macros.
        _press_hotkey(jw.hk_attack, Qt.Key.Key_Control)
        assert jw.cb_jump_basic.isHidden() is False and jw.cb_jump_basic.isChecked() is True
        badge = jw.lbl_mode_badge.text()
        assert "试跑" in badge or "Trial" in badge or "試跑" in badge
        trial_args = panel.arguments()
        assert _flag_value(trial_args, "--attack-key") == "jump+ctrl"
        assert trial_args.count("--jump-macros") == 1

        # Unchecking jump switches to ground ctrl (basic) without disarming physical jump triggers.
        jw.cb_jump_basic.setChecked(False)
        ground_args = panel.arguments()
        assert _flag_value(ground_args, "--attack-key") == "ctrl"
        assert "--jump-macros" in ground_args
        assert jw.hk_low_trigger.isEnabled() and jw.hk_high_trigger.isEnabled()

        # Reset returns to verified jump+a with macros and triggers enabled.
        jw.btn_attack_reset.click()
        assert jw.hk_attack.key_name == "a"
        assert jw.hk_low_trigger.isEnabled() is True and jw.hk_high_trigger.isEnabled() is True
        assert jw.cb_jump_basic.isHidden() is True

        # All four environment tabs enabled for assassin.
        for mode in ("stationary", "same", "paired", "auto"):
            assert panel.env_tabs.isTabEnabled(panel._env_order.index(mode)) is True

        # Configure same page with shared prediction controls and explicit timer.
        from tests.test_platform_atlas import _base_atlas_dict, _make_world, _save_atlas
        raw = yaml.safe_load(Path(config._find_profile_path("mscw_classic")).read_text())
        size = tuple(raw["vision"]["detection"]["mob_appearance"]["frame_size"])
        atlas = _save_atlas(tmp_path, _base_atlas_dict(_make_world(*size), size))
        same_w = panel._env_widgets["same"]
        assert same_w.btn_edit_bounds.isEnabled() is True
        assert not same_w.btn_edit_bounds.isHidden()
        _commit_atlas(panel, str(atlas))
        assert panel.cb_predict.isChecked() is True
        assert panel.cb_one_shot.isEnabled() is True
        panel.cb_one_shot.setChecked(True)
        panel.combo_record.setCurrentIndex(panel.combo_record.findData("final_tail"))
        panel.cb_candidates.setChecked(True)
        panel.radio_execute.setChecked(True)
        panel.cb_timer.setChecked(True)
        panel.spin_seconds.setValue(90)

        same_args = panel.arguments()
        assert "--job" in same_args and _flag_value(same_args, "--job") == "assassin"
        assert _flag_value(same_args, "--character") == "assassin_main"
        assert _flag_value(same_args, "--attack-key") == "jump+a"
        assert _flag_value(same_args, "--floor-strategy") == "same"
        assert "--edit-bounds" not in same_args
        assert _flag_value(same_args, "--platform-atlas") == str(atlas)
        assert "--predict-attacks" in same_args
        assert "--one-shot" in same_args
        assert "--final-only" in same_args and "--no-tail" not in same_args
        assert "--include-candidates" in same_args
        assert "--skip-aligned-turn" in same_args
        assert _flag_value(same_args, "--seconds") == "90"
        assert "--unlimited" not in same_args
        assert same_args.count("--jump-macros") == 1
        assert "--execute" in same_args and "--read-only" not in same_args
        _check_with_trial_v15(monkeypatch, tmp_path, same_args)

        # Switch to paired: shared predict/one-shot remain on; no platform-atlas or --edit-bounds leaked.
        _select_env(panel, "paired")
        paired_w = panel._env_widgets["paired"]
        assert paired_w.btn_edit_bounds.isEnabled() is True
        assert not paired_w.btn_edit_bounds.isHidden()
        assert panel.cb_predict.isEnabled() is True
        assert panel.cb_predict.isChecked() is True
        assert panel.cb_one_shot.isEnabled() is True
        assert panel.cb_one_shot.isChecked() is True
        panel.combo_record.setCurrentIndex(panel.combo_record.findData("final_only"))
        paired_args = panel.arguments()
        assert _flag_value(paired_args, "--floor-strategy") == "paired"
        assert "--edit-bounds" not in paired_args
        assert "--platform-atlas" not in paired_args
        assert "--predict-attacks" in paired_args
        assert "--one-shot" in paired_args
        assert paired_args.count("--jump-macros") == 1
        assert "--final-only" in paired_args and "--no-tail" in paired_args
        _check_with_trial_v15(monkeypatch, tmp_path, paired_args)

        # Switch to stationary: predict/one-shot disabled & omitted; loot/return apply; jump_throw forced.
        _select_env(panel, "stationary")
        assert jw.cb_jump_basic.isHidden() is True
        assert panel.cb_predict.isEnabled() is False
        assert panel.cb_predict.isChecked() is False
        assert panel.cb_one_shot.isEnabled() is False
        assert panel.cb_one_shot.isChecked() is False
        st_w = panel._env_widgets["stationary"]
        st_w.cb_loot.setChecked(True)
        st_w.cb_return.setChecked(True)
        st_args = panel.arguments()
        assert "--stationary" in st_args
        assert "--stationary-loot" in st_args
        assert "--stationary-return" in st_args
        assert _flag_value(st_args, "--attack-key") == "jump+a"
        assert "--floor-strategy" not in st_args
        assert "--predict-attacks" not in st_args
        assert "--one-shot" not in st_args
        assert "--edit-bounds" not in st_args
        assert "--platform-atlas" not in st_args
        assert st_args.count("--jump-macros") == 1
        _check_with_trial_v15(monkeypatch, tmp_path, st_args)

        # Programmatic toggle while disabled in stationary does not erase saved predict/one-shot.
        panel.cb_predict.setChecked(False)
        panel.cb_one_shot.setChecked(False)

        # Magician can stay stationary. Switching back to patrol restores shared flags.
        _select_job(panel, "magician")
        assert panel._active_mode() == "stationary"
        _select_env(panel, "same")
        assert panel._active_mode() == "same"
        assert panel.spin_hp.value() == 50
        assert panel.cb_predict.isEnabled() is True
        assert panel.cb_predict.isChecked() is True
        assert panel.cb_one_shot.isEnabled() is True
        assert panel.cb_one_shot.isChecked() is True
        mg_args = panel.arguments()
        assert _flag_value(mg_args, "--job") == "magician"
        assert "--edit-bounds" not in mg_args
        assert "--platform-atlas" not in mg_args
        assert "--stationary-loot" not in mg_args
        assert "--predict-attacks" in mg_args and "--one-shot" in mg_args
        assert "--jump-macros" not in mg_args
        assert not same_w.btn_edit_bounds.isHidden() and same_w.btn_edit_bounds.isEnabled()
        assert not paired_w.btn_edit_bounds.isHidden()
        assert not same_w.edit_atlas.isHidden()
        _check_with_trial_v15(monkeypatch, tmp_path, mg_args)

        # Switch to auto on magician: still preserves shared predict/one-shot.
        _select_env(panel, "auto")
        assert panel.cb_predict.isChecked() is True
        assert panel.cb_one_shot.isChecked() is True
        assert "--predict-attacks" in panel.arguments()
        assert "--one-shot" in panel.arguments()

        # Switch back to assassin: same page edits preserved, draw button restored, no --edit-bounds.
        _select_job(panel, "assassin")
        _select_env(panel, "same")
        assert panel.spin_hp.value() == 50
        assert same_w.btn_edit_bounds.isEnabled() is True
        assert not same_w.btn_edit_bounds.isHidden()
        assert same_w.edit_atlas.text() == str(atlas)
        assert panel.cb_predict.isChecked() is True
        assert panel.cb_one_shot.isChecked() is True
        assert "--edit-bounds" not in panel.arguments()

        # Unchecking predict disables and unchecks one-shot across patrol modes.
        panel.cb_predict.setChecked(False)
        assert panel.cb_one_shot.isEnabled() is False
        assert panel.cb_one_shot.isChecked() is False
        assert "--predict-attacks" not in panel.arguments()
        assert "--one-shot" not in panel.arguments()
        _select_env(panel, "auto")
        assert panel.cb_predict.isChecked() is False
        assert panel.cb_one_shot.isChecked() is False

        # Per-page stationary flags still intact.
        _select_env(panel, "stationary")
        assert st_w.cb_loot.isChecked() is True
        assert st_w.cb_return.isChecked() is True

        # Unsupported predict capability disables/omits prediction and restores on return.
        from dataclasses import replace
        _select_env(panel, "same")
        panel.cb_predict.setChecked(True)
        panel.cb_one_shot.setChecked(True)
        orig_spec = panel._spec
        mg = orig_spec.find_job("magician")
        no_pred_mg = replace(mg, capabilities=replace(mg.capabilities, supports_predict_attacks=False))
        panel._spec = replace(orig_spec, jobs=tuple(no_pred_mg if j == mg else j for j in orig_spec.jobs))
        _select_job(panel, "magician")
        assert panel.cb_predict.isEnabled() is False and panel.cb_predict.isChecked() is False
        assert panel.cb_one_shot.isEnabled() is False and panel.cb_one_shot.isChecked() is False
        assert "--predict-attacks" not in panel.arguments() and "--one-shot" not in panel.arguments()
        _select_job(panel, "assassin")
        assert panel.cb_predict.isEnabled() is True and panel.cb_predict.isChecked() is True
        assert panel.cb_one_shot.isEnabled() is True and panel.cb_one_shot.isChecked() is True
        assert "--predict-attacks" in panel.arguments() and "--one-shot" in panel.arguments()
        panel._spec = orig_spec
    finally:
        panel.close()


def test_illegal_combinations_raise_value_error(qapp, tmp_path):
    from src.gui.qt_compat import Qt

    panel = PatrolPanel("mscw_classic")
    try:
        # Ground skills now support both stationary and marked routes.
        _select_job(panel, "magician")
        _select_env(panel, "stationary")
        assert "--stationary" in panel.arguments()
        assert _flag_value(panel.arguments(), "--attack-key") == "a"
        assert panel._job_widgets["magician"].lbl_hint.property("role") != "error"
        _select_env(panel, "paired")
        assert _flag_value(panel.arguments(), "--floor-strategy") == "paired"

        # Stationary mode forces jump_throw. Leaving it restores the prior ground ctrl binding.
        _select_env(panel, "same")
        _select_job(panel, "assassin")
        jw = panel._job_widgets["assassin"]
        _press_hotkey(jw.hk_attack, Qt.Key.Key_Control)
        jw.cb_jump_basic.setChecked(False)
        assert _flag_value(panel.arguments(), "--attack-key") == "ctrl"
        assert "--jump-macros" in panel.arguments()
        _select_env(panel, "stationary")
        assert _flag_value(panel.arguments(), "--attack-key") == "jump+a"
        assert panel.arguments().count("--jump-macros") == 1
        _press_hotkey(jw.hk_attack, Qt.Key.Key_Control)
        assert jw.hk_attack.key_name == "a"
        assert jw.lbl_hint.property("role") == "error"

        # Returning to same restores ground ctrl binding and keeps manual triggers.
        _select_env(panel, "same")
        assert _flag_value(panel.arguments(), "--attack-key") == "ctrl"
        assert "--jump-macros" in panel.arguments()

        # Rebinding attack to a conflicting fixed key is rejected and retains ctrl.
        _press_hotkey(jw.hk_attack, Qt.Key.Key_Alt)
        assert jw.hk_attack.key_name == "ctrl"
        assert jw.lbl_hint.property("role") == "error"

        # Assassin reach below close_throw minimum raises ValueError in patrol mode.
        jw.btn_attack_reset.click()
        assert _flag_value(panel.arguments(), "--attack-key") == "jump+a"
        jw.spin_reach.setValue(30)
        with pytest.raises(ValueError):
            panel.arguments()
        jw.spin_reach.setValue(400)

        # Missing atlas file raises ValueError once edit is committed.
        _commit_atlas(panel, str(tmp_path / "missing.json"))
        with pytest.raises(ValueError, match="not found"):
            panel.arguments()
    finally:
        panel.close()

    # Pure builder rejects illegal direct option combinations and keeps timer_enabled=True default.
    spec = load_profile_spec("mscw_classic")
    base_sel = dict(
        profile="mscw_classic",
        job="assassin",
        character="assassin_main",
        attack_key="jump+a",
        mode="same",
        seconds=120,
        hp_pct=50.0,
        mp_pct=50.0,
        attack_reach=400.0,
    )
    default_built = build_arguments(spec, PatrolSelection(**base_sel))
    assert _flag_value(default_built, "--seconds") == "120"
    assert "--unlimited" not in default_built
    unlimited_built = build_arguments(spec, PatrolSelection(**base_sel, timer_enabled=False))
    assert unlimited_built.count("--unlimited") == 1
    assert "--seconds" not in unlimited_built
    macro_ctrl = build_arguments(spec, PatrolSelection(**{**base_sel, "attack_key": "ctrl"}, execute=True, jump_macros=True))
    assert macro_ctrl.count("--jump-macros") == 1
    with pytest.raises(ValueError, match="Unverified attack mode"):
        build_arguments(spec, PatrolSelection(**{**base_sel, "attack_key": "a"}))

    for bad in (
        dict(one_shot=True),
        dict(mode="stationary", predict_attacks=True),
        dict(mode="stationary", edit_bounds=True),
        dict(mode="auto", edit_bounds=True),
        dict(mode="auto", stationary_loot=True),
        dict(mode="same", stationary_return=True),
        dict(seconds=0),
        dict(seconds=0, timer_enabled=False),
        dict(timer_enabled=1),
        dict(hp_pct=101.0),
        dict(execute=False, jump_macros=True),
        dict(execute=True, jump_macros=1),
        dict(job="magician", character="shiftgolf", attack_key="a", mode="stationary", predict_attacks=True),
        dict(job="magician", character="shiftgolf", attack_key="a", execute=True, jump_macros=True),
    ):
        with pytest.raises(ValueError):
            build_arguments(spec, PatrolSelection(**{**base_sel, **bad}))


def test_retranslate_preserves_selections_and_enable_disable(qapp):
    prev_lang = i18n.current_language
    panel = PatrolPanel("mscw_classic")
    try:
        i18n.current_language = "zh_CN"
        panel.retranslate_ui()
        _select_job(panel, "assassin")
        _select_env(panel, "auto")
        panel.spin_hp.setValue(72)
        panel.spin_mp.setValue(41)
        panel.cb_timer.setChecked(True)
        panel.spin_seconds.setValue(180)
        panel.combo_record.setCurrentIndex(panel.combo_record.findData("final_tail"))
        panel.cb_candidates.setChecked(True)
        panel.cb_predict.setChecked(True)
        panel.cb_one_shot.setChecked(True)
        panel.radio_execute.setChecked(True)
        before = panel.arguments()

        for lang, expected_env, expected_exec in (
            ("zh_TW", "自動跨層", "執行"),
            ("en_US", "Auto floors", "Execute"),
            ("zh_CN", "自动跨层", "执行"),
        ):
            i18n.current_language = lang
            panel.retranslate_ui()
            assert panel.env_tabs.tabText(panel._env_order.index("auto")) == expected_env
            assert panel.radio_execute.text() == expected_exec
            assert panel.arguments() == before

        # Verify parent setEnabled(False)/(True) preserves child capability gating.
        panel.setEnabled(False)
        assert panel.isEnabled() is False
        assert panel.spin_seconds.isEnabled() is False
        assert panel._env_widgets["same"].btn_edit_bounds.isEnabled() is False
        assert panel._env_widgets["paired"].btn_edit_bounds.isEnabled() is False
        panel.setEnabled(True)
        assert panel.spin_seconds.isEnabled() is True
        assert panel.cb_one_shot.isEnabled() is True
        assert panel._env_widgets["same"].btn_edit_bounds.isEnabled() is True
        assert panel._env_widgets["paired"].btn_edit_bounds.isEnabled() is True

        panel.cb_timer.setChecked(False)
        panel.setEnabled(False)
        panel.setEnabled(True)
        assert panel.spin_seconds.isEnabled() is False

        assert panel._env_widgets["same"].btn_edit_bounds.text() == str(tr("patrol_panel.draw_same"))
        assert panel._env_widgets["same"].btn_edit_bounds.toolTip() == str(tr("patrol_panel.draw_same_tip"))
        assert panel._env_widgets["paired"].btn_edit_bounds.text() == str(tr("patrol_panel.draw_paired"))
        assert panel._env_widgets["paired"].btn_edit_bounds.toolTip() == str(tr("patrol_panel.draw_paired_tip"))
    finally:
        i18n.current_language = prev_lang
        panel.close()


def test_i18n_patrol_panel_keys_parity():
    dicts = {}
    for lang in ("zh_CN", "zh_TW", "en_US"):
        path = Path(loadout.ROOT) / "resources" / "i18n" / f"{lang}.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "patrol_panel" in data
        dicts[lang] = data["patrol_panel"]

    def _keys(mapping, prefix=""):
        out = set()
        for k, v in mapping.items():
            full = f"{prefix}{k}"
            if isinstance(v, dict):
                out |= _keys(v, f"{full}.")
            else:
                out.add(full)
        return out

    assert _keys(dicts["zh_CN"]) == _keys(dicts["zh_TW"]) == _keys(dicts["en_US"])


def test_profile_without_loadouts_degrades_gracefully(qapp):
    panel = PatrolPanel("missing_profile")
    try:
        assert panel.top_bar.isEnabled() is False
        assert panel.common_bar.isEnabled() is False
        assert panel.run_mode_box.isEnabled() is False
        assert panel.job_picker.isEnabled() is False
        assert panel.env_tabs.isEnabled() is False
        with pytest.raises(ValueError):
            panel.arguments()
        panel.retranslate_ui()
    finally:
        panel.close()


def test_optional_turn_and_strike_evidence_controls(qapp, monkeypatch, tmp_path):
    panel = PatrolPanel("mscw_classic")
    try:
        assert panel.radio_execute.isChecked() is True
        assert _combo_enabled(panel.combo_record, "strikes")
        panel.radio_read_only.setChecked(True)
        assert not _combo_enabled(panel.combo_record, "strikes")
        panel.radio_execute.setChecked(True)
        assert _combo_enabled(panel.combo_record, "strikes")
        panel.combo_record.setCurrentIndex(panel.combo_record.findData("strikes"))
        panel.cb_skip_turn.setChecked(True)
        args = panel.arguments()
        assert {"--execute", "--final-only", "--strike-samples", "--skip-aligned-turn"} <= set(args)
        assert "--no-tail" not in args
        # Real parser, no game. Replace runner at the last boundary before capture.
        runner = Mock()
        monkeypatch.setattr(trial_v111, "run", runner)
        monkeypatch.setattr(sys, "argv", ["trial_v15", *args, "--output", str(tmp_path / "unused")])
        trial_v15.main()
        options = runner.call_args.args[0]
        assert options.skip_aligned_turn and options.strike_samples and options.execute and options.unlimited
        panel.cb_skip_turn.setChecked(False)
        assert "--skip-aligned-turn" not in panel.arguments()
        panel.radio_read_only.setChecked(True)
        assert not _combo_enabled(panel.combo_record, "strikes")
        assert panel.combo_record.currentData() == "final_tail"
        assert "--strike-samples" not in panel.arguments()
        assert "--final-only" in panel.arguments()
        assert "--read-only" in panel.arguments()
    finally:
        panel.close()


def test_panel_uses_shared_desktop_threshold_and_checks_calibration(qapp, monkeypatch):
    from src.decision.v132 import passage_settings
    from src.gui import patrol_options
    from src.core.i18n import tr

    panel = PatrolPanel("mscw_classic")
    try:
        for spec in panel._spec.jobs:
            _select_job(panel, spec.job)
            base = yaml.safe_load(Path(config._find_profile_path(panel._spec.profile)).read_text())
            line = passage_settings(base)["supply"]["hp_stop_pct"]
            assert spec.hp_stop_pct == line
            controls = panel._job_widgets[spec.job]
            line = panel.health_pause.read().cutoff
            assert line == 10 and panel.health_pause.read().enabled
            panel.spin_hp.setValue(line)
            assert controls.lbl_hint.text() == tr("patrol_panel.hp_stop_warn", hp=line, stop=line)
            panel.spin_hp.setValue(line + 1)
            assert controls.lbl_hint.text() != tr("patrol_panel.hp_stop_warn", hp=line, stop=line)
            if spec.local_preset:
                assert tr("patrol_panel.attack_trial_warn") in controls.lbl_hint.text()
            else:
                assert controls.lbl_hint.property("role") != "warn"
        # If the calibration is missing, offer no runnable choice for the affected job.
        monkeypatch.setattr(patrol_options, "passage_settings", lambda _: {})
        invalid = load_profile_spec("mscw_classic")
        assert all(job.error and not job.attack_keys for job in invalid.jobs)
    finally:
        panel.close()


def test_annotation_has_no_run_arguments_or_side_effects(qapp, tmp_path):
    panel = PatrolPanel("mscw_classic")
    emitted = []
    panel.annotation_requested.connect(emitted.append)
    try:
        same, paired = (panel._env_widgets[m] for m in ("same", "paired"))
        _select_job(panel, "assassin")
        for mode in ("stationary", "same", "paired", "auto", "same"):
            _select_env(panel, mode)
        panel.radio_execute.setChecked(True)
        panel.cb_predict.setChecked(True)
        panel.cb_one_shot.setChecked(True)
        _commit_atlas(panel, str(tmp_path / "missing.json"))
        panel.retranslate_ui()
        with pytest.raises(ValueError):
            panel.arguments()
        assert emitted == []

        for mode, current, other in (("same", same, paired), ("paired", paired, same)):
            _select_env(panel, mode)
            emitted.clear()
            other.btn_edit_bounds.click()
            panel.setEnabled(False)
            current.btn_edit_bounds.click()
            panel.setEnabled(True)
            assert emitted == []
            current.btn_edit_bounds.click()
            assert emitted == [mode]
            ann_args = panel.annotation_arguments()
            assert ann_args == [
                "--annotate-only", "--profile", "mscw_classic", "--job", "assassin",
                "--character", "assassin_main", "--floor-strategy", mode,
            ]
            assert "--jump-macros" not in ann_args
            assert "--unlimited" not in ann_args
            assert "--seconds" not in ann_args

        emitted.clear()
        for job, mode in (("assassin", "stationary"), ("assassin", "auto"), ("magician", "stationary")):
            _select_job(panel, job)
            _select_env(panel, mode)
            same.btn_edit_bounds.click()
            paired.btn_edit_bounds.click()
            with pytest.raises(ValueError):
                panel.annotation_arguments()
        assert emitted == []
    finally:
        panel.close()


def test_annotation_needs_a_calibrated_character(qapp):
    from dataclasses import replace

    panel = PatrolPanel("mscw_classic")
    try:
        _select_job(panel, "assassin")
        spec = panel._spec
        job = spec.find_job("assassin")
        for unavailable in (replace(job, error="missing calibration"),
                            replace(job, capabilities=replace(job.capabilities, supports_edit_bounds=False))):
            panel._spec = replace(spec, jobs=tuple(unavailable if j == job else j for j in spec.jobs))
            panel._sync_mode_constraints()
            for mode in ("same", "paired"):
                _select_env(panel, mode)
                button = panel._env_widgets[mode].btn_edit_bounds
                assert button.isHidden() and not button.isEnabled()
                with pytest.raises(ValueError):
                    panel.annotation_arguments()
    finally:
        panel.close()


@pytest.mark.parametrize("lang,expected", [("zh_CN", "允许仅凭预测出手"), ("zh_TW", "允許僅憑預測出手"),
                                             ("en_US", "Attack on prediction alone")])
def test_actual_draw_and_prediction_labels_fit(qapp, monkeypatch, lang, expected):
    monkeypatch.setattr(i18n, "current_language", lang)
    panel = PatrolPanel("mscw_classic")
    try:
        _select_job(panel, "assassin")
        panel.resize(1092, 260)
        panel.show()
        jw = panel._job_widgets["assassin"]
        for mode in ("same", "paired", "auto", "stationary"):
            _select_env(panel, mode)
            qapp.processEvents()
            pred, shot, scope = panel.cb_predict, panel.cb_one_shot, panel.lbl_predict_scope
            assert pred.text() == expected
            if mode == "stationary":
                assert not pred.isChecked()
            else:
                assert pred.isChecked()
            assert pred.toolTip() and not pred.toolTip().startswith("patrol_panel.")
            assert shot.toolTip() and not shot.toolTip().startswith("patrol_panel.")
            assert panel.cb_timer.toolTip() and not panel.cb_timer.toolTip().startswith("patrol_panel.")
            assert jw.hk_low_trigger.toolTip() and not jw.hk_low_trigger.toolTip().startswith("patrol_controls.")
            assert jw.hk_high_trigger.toolTip() and not jw.hk_high_trigger.toolTip().startswith("patrol_controls.")
            if lang == "zh_CN":
                assert "自动巡航" in pred.toolTip() and "打空" in pred.toolTip()
                assert "自动巡航" in shot.toolTip()
                assert jw.lbl_low_trigger.text() == "矮跳" and jw.lbl_high_trigger.text() == "高跳"
                assert "C" in jw.lbl_hint.text() and "V" in jw.lbl_hint.text()
            elif lang == "zh_TW":
                assert "自動巡航" in pred.toolTip()
                assert jw.lbl_low_trigger.text() == "矮跳" and jw.lbl_high_trigger.text() == "高跳"
            else:
                assert "Auto patrol only" in pred.toolTip()
                assert jw.lbl_low_trigger.text() == "Low" and jw.lbl_high_trigger.text() == "High"
            for widget in (
                pred, shot, scope, panel.cb_timer, panel.spin_seconds,
                panel.cb_pet_food, panel.hk_pet_food,
                jw.hk_attack, jw.lbl_low_trigger, jw.hk_low_trigger, jw.lbl_high_trigger, jw.hk_high_trigger,
            ):
                assert widget.isVisible() and widget.width() >= widget.sizeHint().width(), (lang, mode, widget)
                assert widget.height() >= widget.sizeHint().height(), (lang, mode, widget)
                font = widget.font()
                assert font.pixelSize() >= MIN_UI_FONT_PX or font.pointSizeF() >= 9
            assert pred.geometry().right() < shot.geometry().left()
            assert shot.geometry().right() < scope.geometry().left()
            if mode in ("same", "paired"):
                btn = panel._env_widgets[mode].btn_edit_bounds
                if lang == "zh_CN":
                    assert btn.text() == ("绘制单平台范围" if mode == "same" else "绘制双层路线")
                assert btn.isVisible() and btn.width() >= btn.sizeHint().width()
                assert btn.height() >= btn.sizeHint().height()
                font = btn.font()
                assert font.pixelSize() >= MIN_UI_FONT_PX or font.pointSizeF() >= 9
            assert panel.top_bar.sizeHint().width() <= panel.top_bar.width()
            assert panel.common_bar.sizeHint().width() <= panel.common_bar.width()
    finally:
        panel.close()


def test_jump_macro_capability_custom_keys_and_independence(qapp, monkeypatch):
    from src.gui.qt_compat import Qt

    panel = PatrolPanel("mscw_classic")
    try:
        mg_w = panel._job_widgets["magician"]
        assert mg_w.hk_low_trigger is None and mg_w.hk_high_trigger is None
        _select_job(panel, "assassin")
        jw = panel._job_widgets["assassin"]
        assert jw.hk_low_trigger is not None and jw.hk_low_trigger.key_name == "c"
        assert jw.hk_high_trigger is not None and jw.hk_high_trigger.key_name == "v"

        # Execute mode enables --jump-macros for jump+a across all four modes.
        panel.radio_execute.setChecked(True)
        for mode in ("same", "paired", "auto", "stationary"):
            _select_env(panel, mode)
            assert panel.arguments().count("--jump-macros") == 1

        # jump+ctrl also enables --jump-macros; ground ctrl also keeps physical triggers available.
        _select_env(panel, "same")
        _press_hotkey(jw.hk_attack, Qt.Key.Key_Control)
        assert _flag_value(panel.arguments(), "--attack-key") == "jump+ctrl"
        assert panel.arguments().count("--jump-macros") == 1
        assert jw.hk_low_trigger.isEnabled() is True and jw.hk_high_trigger.isEnabled() is True
        jw.cb_jump_basic.setChecked(False)
        assert _flag_value(panel.arguments(), "--attack-key") == "ctrl"
        assert "--jump-macros" in panel.arguments()
        assert jw.hk_low_trigger.isEnabled() and jw.hk_high_trigger.isEnabled()
        jw.btn_attack_reset.click()

        # Rebinding triggers emits shared --low-trigger / --high-trigger flags and updates manual_helpers.
        _press_hotkey(jw.hk_low_trigger, Qt.Key.Key_X, "x")
        # Binding to the loot key (Z) is rejected.
        _press_hotkey(jw.hk_high_trigger, Qt.Key.Key_Z, "z")
        assert jw.hk_high_trigger.key_name == "v"
        assert jw.lbl_hint.property("role") == "error"
        _press_hotkey(jw.hk_high_trigger, Qt.Key.Key_B, "b")
        rebound = panel.arguments()
        assert _flag_value(rebound, "--low-trigger") == "x"
        assert _flag_value(rebound, "--high-trigger") == "b"
        assert "X/B" in panel.manual_helpers("assassin", (), True)
        # Duplicate/conflicting trigger key is rejected.
        _press_hotkey(jw.hk_low_trigger, Qt.Key.Key_B, "b")
        assert jw.hk_low_trigger.key_name == "x"
        assert jw.lbl_hint.property("role") == "error"

        # Switching to magician and back preserves rebound triggers independently.
        _select_job(panel, "magician")
        assert "--jump-macros" not in panel.arguments()
        assert "--low-trigger" not in panel.arguments()
        _select_job(panel, "assassin")
        assert jw.hk_low_trigger.key_name == "x" and jw.hk_high_trigger.key_name == "b"
        assert panel.arguments().count("--jump-macros") == 1
        panel.radio_read_only.setChecked(True)
        assert "--jump-macros" not in panel.arguments()
        panel.radio_execute.setChecked(True)
        jw.btn_low_reset.click()
        jw.btn_high_reset.click()
        assert "--low-trigger" not in panel.arguments() and "--high-trigger" not in panel.arguments()
    finally:
        panel.close()

    orig_resolve = loadout.resolve

    def custom_triggers(*args, **kwargs):
        res = orig_resolve(*args, **kwargs)
        if res["loadout"]["job"]["job"] == "assassin":
            res["loadout"]["character"]["keybindings"]["jump_throw_trigger"] = "x"
            res["loadout"]["character"]["keybindings"]["jump_throw_high_trigger"] = "z"
        return res

    monkeypatch.setattr(loadout, "resolve", custom_triggers)
    panel = PatrolPanel("mscw_classic")
    try:
        _select_job(panel, "assassin")
        jw = panel._job_widgets["assassin"]
        assert jw.hk_low_trigger.key_name == "x" and jw.hk_high_trigger.key_name == "z"
        assert "X/Z" in panel.manual_helpers("assassin", (), True)
    finally:
        panel.close()

    def missing_high(*args, **kwargs):
        res = orig_resolve(*args, **kwargs)
        if res["loadout"]["job"]["job"] == "assassin":
            res["loadout"]["character"]["keybindings"].pop("jump_throw_high_trigger", None)
        return res

    monkeypatch.setattr(loadout, "resolve", missing_high)
    panel = PatrolPanel("mscw_classic")
    try:
        _select_job(panel, "assassin")
        jw = panel._job_widgets["assassin"]
        assert jw.hk_low_trigger is None and jw.hk_high_trigger is None
        panel.radio_execute.setChecked(True)
        assert "--jump-macros" not in panel.arguments()
    finally:
        panel.close()


def test_session_lock_and_atlas_changed_signal(qapp, monkeypatch, tmp_path):
    from tests.test_platform_atlas import _base_atlas_dict, _make_world, _save_atlas
    raw = yaml.safe_load(Path(config._find_profile_path("mscw_classic")).read_text())
    size = tuple(raw["vision"]["detection"]["mob_appearance"]["frame_size"])
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    atlas1 = str(_save_atlas(dir_a, _base_atlas_dict(_make_world(*size), size)))
    atlas2 = str(_save_atlas(dir_b, _base_atlas_dict(_make_world(*size), size)))

    panel = PatrolPanel("mscw_classic")
    atlas_events: list[str] = []
    ann_events: list[str] = []
    panel.atlas_changed.connect(atlas_events.append)
    panel.annotation_requested.connect(ann_events.append)
    try:
        _select_job(panel, "assassin")
        _select_env(panel, "same")
        same_w = panel._env_widgets["same"]
        paired_w = panel._env_widgets["paired"]
        jw = panel._job_widgets["assassin"]
        panel.cb_predict.setChecked(True)
        panel.cb_one_shot.setChecked(True)

        # Half-typed draft does not emit or apply until editingFinished.
        same_w.edit_atlas.setText(str(tmp_path / "half"))
        assert atlas_events == []
        assert "--platform-atlas" not in panel.arguments()
        assert same_w.btn_atlas_clear.isEnabled() is True

        # Locking with allow_map=False disables all controls and reverts uncommitted draft.
        panel.set_session_locked(True)
        assert panel.top_bar.isEnabled() is False
        assert panel.common_bar.isEnabled() is False
        assert panel.run_mode_box.isEnabled() is False
        assert panel.job_picker.isEnabled() is False
        assert panel.job_tabs.isEnabled() is False
        assert panel.env_tabs.isEnabled() is False
        assert panel.env_tabs.tabBar().isEnabled() is False
        assert panel.cb_predict.isEnabled() is False
        assert panel.cb_predict.isChecked() is True
        assert panel.cb_one_shot.isEnabled() is False
        assert panel.cb_one_shot.isChecked() is True
        assert panel.cb_pet_food.isEnabled() is False
        assert panel.hk_pet_food.isEnabled() is False
        assert jw.hk_attack.isEnabled() is False
        assert jw.hk_low_trigger.isEnabled() is False
        assert jw.hk_high_trigger.isEnabled() is False
        assert same_w.btn_edit_bounds.isEnabled() is False
        assert same_w.edit_atlas.isEnabled() is False
        assert same_w.edit_atlas.text() == ""
        same_w.btn_edit_bounds.click()
        same_w.btn_atlas_clear.click()
        assert ann_events == [] and atlas_events == []

        # Retranslating while locked preserves lock, tab visibility, and selections.
        prev_lang = i18n.current_language
        try:
            i18n.current_language = "en_US"
            panel.retranslate_ui()
            assert panel.top_bar.isEnabled() is False
            assert panel.env_tabs.isEnabled() is False
            assert panel.cb_predict.isChecked() is True
            assert panel.cb_one_shot.isChecked() is True
        finally:
            i18n.current_language = prev_lang
            panel.retranslate_ui()

        # allow_map=True on same enables only same's draw button and atlas controls.
        panel.set_session_locked(True, allow_map=True)
        assert panel.top_bar.isEnabled() is False
        assert panel.common_bar.isEnabled() is False
        assert panel.job_tabs.isEnabled() is False
        assert panel.env_tabs.isEnabled() is True
        assert panel.env_tabs.tabBar().isEnabled() is False
        assert same_w.btn_edit_bounds.isEnabled() is True
        assert paired_w.btn_edit_bounds.isEnabled() is False
        assert same_w.edit_atlas.isEnabled() is True
        assert same_w.btn_atlas_browse.isEnabled() is True
        assert same_w.btn_atlas_clear.isEnabled() is False

        same_w.btn_edit_bounds.click()
        paired_w.btn_edit_bounds.click()
        assert ann_events == ["same"]

        # Half-input still does not emit; editingFinished emits once (deduplicated on repeated finish).
        same_w.edit_atlas.setText(atlas1)
        assert atlas_events == []
        assert "--platform-atlas" not in panel.arguments()
        same_w.edit_atlas.editingFinished.emit()
        same_w.edit_atlas.editingFinished.emit()
        assert atlas_events == [atlas1]
        assert _flag_value(panel.arguments(), "--platform-atlas") == atlas1

        # Cancel browse emits nothing; picking a new file emits once.
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: ("", ""))
        same_w.btn_atlas_browse.click()
        assert atlas_events == [atlas1]
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: (atlas2, ""))
        same_w.btn_atlas_browse.click()
        assert atlas_events == [atlas1, atlas2]
        assert _flag_value(panel.arguments(), "--platform-atlas") == atlas2

        # Parent setEnabled(False) overrides allow_map=True, then restores it.
        panel.setEnabled(False)
        assert same_w.btn_edit_bounds.isEnabled() is False
        assert same_w.edit_atlas.isEnabled() is False
        panel.setEnabled(True)
        assert panel.top_bar.isEnabled() is False
        assert same_w.btn_edit_bounds.isEnabled() is True
        assert same_w.edit_atlas.isEnabled() is True

        # Clear emits "" once and disables clear button.
        same_w.btn_atlas_clear.click()
        assert atlas_events == [atlas1, atlas2, ""]
        assert same_w.btn_atlas_clear.isEnabled() is False
        same_w.btn_atlas_clear.click()
        assert atlas_events == [atlas1, atlas2, ""]

        # Clearing an uncommitted draft emits nothing.
        same_w.edit_atlas.setText(str(tmp_path / "draft"))
        same_w.btn_atlas_clear.click()
        assert atlas_events == [atlas1, atlas2, ""]

        # Unlock restores normal constraints (timer off => spin_seconds still disabled).
        panel.set_session_locked(False)
        assert panel.top_bar.isEnabled() is True
        assert panel.common_bar.isEnabled() is True
        assert panel.run_mode_box.isEnabled() is True
        assert panel.job_picker.isEnabled() is True
        assert panel.job_tabs.isEnabled() is True
        assert panel.env_tabs.tabBar().isEnabled() is True
        assert panel.spin_seconds.isEnabled() is False
        assert panel.cb_predict.isEnabled() is True
        assert panel.cb_one_shot.isEnabled() is True
        assert panel.cb_pet_food.isEnabled() is True
        assert panel.hk_pet_food.isEnabled() is True
        assert jw.hk_attack.isEnabled() is True
        assert jw.hk_low_trigger.isEnabled() is True
        assert jw.hk_high_trigger.isEnabled() is True

        # allow_map=True on paired enables only paired's draw button (not same's atlas or draw).
        _select_env(panel, "paired")
        panel.set_session_locked(True, allow_map=True)
        assert paired_w.btn_edit_bounds.isEnabled() is True
        assert same_w.btn_edit_bounds.isEnabled() is False
        assert same_w.edit_atlas.isEnabled() is False
        ann_events.clear()
        paired_w.btn_edit_bounds.click()
        same_w.btn_edit_bounds.click()
        assert ann_events == ["paired"]

        # The same allow_map lock applies to the magician's new map controls.
        panel.set_session_locked(False)
        _select_job(panel, "magician")
        _select_env(panel, "same")
        panel.set_session_locked(True, allow_map=True)
        assert not same_w.btn_edit_bounds.isHidden() and same_w.btn_edit_bounds.isEnabled()
        assert not same_w.edit_atlas.isHidden() and same_w.edit_atlas.isEnabled()
        panel.set_session_locked(False)
        assert panel.env_tabs.isTabEnabled(panel._env_order.index("stationary"))
        assert panel.env_tabs.isTabEnabled(panel._env_order.index("paired"))
        assert panel.env_tabs.isTabEnabled(panel._env_order.index("same")) is True
        assert panel.env_tabs.isTabEnabled(panel._env_order.index("auto")) is True
    finally:
        panel.close()

    # Profile without loadouts keeps bars disabled across lock/unlock cycles.
    empty = PatrolPanel("missing_profile")
    try:
        empty.set_session_locked(True)
        empty.set_session_locked(False)
        assert empty.top_bar.isEnabled() is False
        assert empty.common_bar.isEnabled() is False
        assert empty.env_tabs.isEnabled() is False
    finally:
        empty.close()
