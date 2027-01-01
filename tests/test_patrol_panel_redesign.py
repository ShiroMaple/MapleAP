"""Offline regression tests for the redesigned PatrolPanel and PatrolJobPicker."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock

import pytest

from src.core.config import config
from src.core.i18n import i18n, tr
from src.gui import patrol_panel as patrol_panel_mod
from src.gui.patrol_job_picker import JOB_TREE
from src.gui.patrol_options import JobCapabilities, JobSpec, PatrolSelection, ProfilePatrolSpec
from src.gui.patrol_panel import PatrolPanel
from src.gui.qt_compat import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    Qt,
    QtCore,
    QtGui,
    QtWidgets,
)
from src.gui.theme import MIN_UI_FONT_PX, apply_dark_theme


def _flag_value(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


def _press_key(btn, qt_key: int, text: str = "") -> None:
    btn.start_recording()
    event = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress,
        qt_key,
        Qt.KeyboardModifier.NoModifier,
        text,
    )
    btn.keyPressEvent(event)


def _assert_min_font(root: QWidget) -> None:
    for widget in [root, *root.findChildren(QWidget)]:
        font = widget.font()
        if font.pixelSize() > 0:
            assert font.pixelSize() >= MIN_UI_FONT_PX, f"{widget} pixelSize={font.pixelSize()}"
        else:
            assert font.pointSizeF() >= MIN_UI_FONT_PX * 0.75, f"{widget} pointSizeF={font.pointSizeF()}"


def test_defaults_and_no_legacy_attack_widgets(qapp):
    apply_dark_theme(qapp)
    orig_user = config.user_path
    orig_raw = deepcopy(config.raw)
    orig_lang = i18n.current_language
    i18n.current_language = "zh_CN"

    panel = PatrolPanel("mscw_classic")
    try:
        # No horizontal job tab bar; job_tabs is a QStackedWidget.
        assert isinstance(panel.job_tabs, QtWidgets.QStackedWidget)
        assert not isinstance(panel.job_tabs, QTabWidget)
        assert isinstance(panel.env_tabs, QTabWidget)
        assert panel.env_tabs.count() == 4
        assert panel._env_order == ["stationary", "same", "paired", "auto"]

        # No hidden legacy attack dropdown or separate jump-macro checkbox.
        assert set(panel.findChildren(QComboBox)) == {panel.combo_record, panel.combat_mode}
        for jw in panel._job_widgets.values():
            assert not hasattr(jw, "combo_attack")
            assert not hasattr(jw, "cb_jump_macro")
            assert not hasattr(jw, "cb_pet_food")

        # The GUI preset is independent of the legacy command-line default.
        assert panel.job_picker.current_job() == "assassin"
        assert panel.select_job("magician")
        assert panel.spin_hp.value() == 50
        assert panel.spin_mp.value() == 50
        assert panel.cb_timer.isChecked() is False
        assert panel.spin_seconds.isEnabled() is False
        assert panel.spin_seconds.value() == 120
        assert panel.combo_record.currentData() == "final_tail"
        assert panel.cb_candidates.isChecked() is True
        assert panel.cb_skip_turn.isChecked() is True
        assert panel.cb_predict.isChecked() is True
        assert panel.cb_one_shot.isChecked() is False
        assert panel._active_mode() == "same"
        assert panel.radio_execute.isChecked() is True
        assert panel.radio_read_only.isChecked() is False
        assert bool(panel.run_mode_box.property("executeArmed")) is True

        # The client has a calibrated Black Pig hunger pose shared between jobs.
        assert panel.cb_pet_food.isEnabled() and panel.cb_pet_food.isChecked()
        assert panel.hk_pet_food.isEnabled() and panel.hk_pet_food.key_name == "5"
        default_args = panel.arguments()
        assert default_args == [
            "--profile", "mscw_classic",
            "--job", "magician",
            "--character", "shiftgolf",
            "--attack-key", "a",
            "--pet-food-key", "5",
            "--floor-strategy", "same",
            "--predict-attacks",
            "--hp-stop-pct", "10",
            "--attack-reach", "300",
            "--hp-pct", "50",
            "--mp-pct", "50",
            "--unlimited",
            "--final-only",
            "--skip-aligned-turn",
            "--include-candidates",
            "--execute",
        ]

        # Switch to assassin: user-specified defaults hold.
        assert panel.select_job("assassin") is True
        assert panel.spin_hp.value() == 50
        assert panel.spin_mp.value() == 50
        as_w = panel._job_widgets["assassin"]
        assert as_w.spin_reach.value() == 400
        assert as_w.hk_attack.key_name == "a"
        assert as_w.hk_low_trigger is not None and as_w.hk_low_trigger.key_name == "c"
        assert as_w.hk_high_trigger is not None and as_w.hk_high_trigger.key_name == "v"
        assert all(cb.isChecked() for cb in as_w.buff_checks.values())
        assert panel.cb_pet_food.isEnabled() is True
        assert panel.cb_pet_food.isChecked() is True
        assert panel.hk_pet_food.isEnabled() is True
        assert panel.hk_pet_food.key_name == "5"
        assert panel.lbl_pet_food_note.isHidden() is True
        assert panel.radio_execute.isChecked() is True

        assassin_args = panel.arguments()
        assert _flag_value(assassin_args, "--attack-key") == "jump+a"
        assert _flag_value(assassin_args, "--attack-reach") == "400"
        assert _flag_value(assassin_args, "--hp-pct") == "50"
        assert _flag_value(assassin_args, "--mp-pct") == "50"
        assert "--jump-macros" in assassin_args
        assert "--no-pet-food" not in assassin_args
        assert "--disable-buff" not in assassin_args
        assert "--execute" in assassin_args

        # Read-only disables --jump-macros automatically.
        panel.radio_read_only.setChecked(True)
        assert "--jump-macros" not in panel.arguments()
        assert "--read-only" in panel.arguments()

        # Stationary disables prediction and one-shot even though they default ON.
        panel.env_tabs.setCurrentIndex(panel._env_order.index("stationary"))
        assert panel.cb_predict.isEnabled() is False
        assert panel.cb_predict.isChecked() is False
        assert panel.cb_one_shot.isEnabled() is False
        assert panel.cb_one_shot.isChecked() is False
        st_args = panel.arguments()
        assert "--stationary" in st_args
        assert "--predict-attacks" not in st_args
        assert "--one-shot" not in st_args

        # Returning to same restores predict=True, one_shot=False.
        panel.env_tabs.setCurrentIndex(panel._env_order.index("same"))
        assert panel.cb_predict.isEnabled() is True
        assert panel.cb_predict.isChecked() is True
        assert panel.cb_one_shot.isEnabled() is True
        assert panel.cb_one_shot.isChecked() is False

        assert config.user_path == orig_user
        assert config.raw == orig_raw
    finally:
        i18n.current_language = orig_lang
        panel.close()


def test_job_picker_tree_and_select_job(qapp):
    orig_lang = i18n.current_language
    i18n.current_language = "zh_CN"
    panel = PatrolPanel("mscw_classic")
    try:
        picker = panel.job_picker
        assert [p for p, _c in JOB_TREE] == ["beginner", "warrior", "magician", "bowman", "thief", "pirate"]
        assert sum(1 + len(children) for _p, children in JOB_TREE) == 22

        # Parent and child can be selected without granting uncalibrated actions.
        thief_item = picker.item_for_job("thief")
        assassin_item = picker.item_for_job("assassin")
        bandit_item = picker.item_for_job("bandit")
        assert thief_item is not None and assassin_item is not None and bandit_item is not None
        assert bool(thief_item.flags() & Qt.ItemFlag.ItemIsEnabled) is True
        assert bool(thief_item.flags() & Qt.ItemFlag.ItemIsSelectable) is True
        assert bool(assassin_item.flags() & Qt.ItemFlag.ItemIsSelectable) is True
        assert bool(bandit_item.flags() & Qt.ItemFlag.ItemIsSelectable) is True
        assert "Thief" in thief_item.text(0)
        assert "Assassin" in assassin_item.text(0)
        assert thief_item.text(1) == str(tr("patrol_panel.status_pending"))
        assert assassin_item.text(1) == str(tr("patrol_panel.status_verified"))

        picker._activate_item(thief_item)
        assert picker.current_job() == "thief" and panel._active_job().local_preset
        assert not panel.job_tabs.isHidden() and not panel.health_pause.isHidden()
        assert panel.radio_execute.isChecked() and panel.env_tabs.isEnabled()
        assert panel.hk_hp.isEnabled()
        # A preset alone cannot authorize execution against an unknown character.
        with pytest.raises(ValueError):
            panel.arguments()
        for job in panel.pending_jobs:
            assert panel.select_job(job)
            assert picker.current_job() == job and picker.button.text() != ""
        assert panel.select_job("assassin") and panel._active_job().job == "assassin"
        assert not panel.job_tabs.isHidden() and panel.radio_execute.isChecked()

        # select_job API contracts.
        assert panel.select_job("magician") is True
        assert panel.select_job("assassin") is True  # switch
        assert panel.job_tabs.currentIndex() == panel._job_order.index("assassin")
        assert picker.current_job() == "assassin"
        assert panel.select_job("assassin") is True  # already active
        assert panel.select_job("bandit") is True
        assert panel.select_job("thief") is True
        assert panel.select_job("no_such_job") is False  # missing

        # Programmatic job_tabs.setCurrentIndex keeps picker synced.
        seen: list[int] = []
        panel.job_tabs.currentChanged.connect(seen.append)
        panel.job_tabs.setCurrentIndex(panel._job_order.index("magician"))
        assert picker.current_job() == "magician"
        assert seen == [panel._job_order.index("magician")]

        # Session lock blocks select_job even for valid/active jobs.
        panel.set_session_locked(True)
        assert panel.select_job("assassin") is False
        assert panel.select_job("magician") is False
        assert panel.job_tabs.currentIndex() == panel._job_order.index("magician")
        panel.set_session_locked(False)
        assert panel.select_job("assassin") is True

        # Popup fonts all >= 12px.
        picker.show_popup()
        qapp.processEvents()
        _assert_min_font(picker.popup)
        picker.hide_popup()
    finally:
        i18n.current_language = orig_lang
        panel.close()


def test_attack_hotkey_mapping_rebind_contract_and_conflicts(qapp, monkeypatch):
    panel = PatrolPanel("mscw_classic")
    try:
        assert panel.select_job("assassin") is True
        as_w = panel._job_widgets["assassin"]
        assert as_w.cb_jump_basic is not None
        assert as_w.cb_jump_basic.isHidden() is True

        # Pressing Ctrl switches to jump+ctrl (trial) and reveals checked 'Jump' box.
        _press_key(as_w.hk_attack, Qt.Key.Key_Control)
        assert as_w.cb_jump_basic.isHidden() is False
        assert as_w.cb_jump_basic.isChecked() is True
        assert as_w.hk_low_trigger.isEnabled() is True
        assert as_w.hk_high_trigger.isEnabled() is True
        assert panel._selection().attack_key == "jump+ctrl"
        assert panel._selection().jump_macros is True

        # Unchecking 'Jump' switches to ground basic 'ctrl'.
        as_w.cb_jump_basic.setChecked(False)
        assert panel._selection().attack_key == "ctrl"
        assert panel._selection().jump_macros is True

        # Rebind the basic attack, retaining its calibration and jump choice.
        _press_key(as_w.hk_attack, Qt.Key.Key_X, "x")
        assert _flag_value(panel.arguments(), "--attack-binding") == "x"
        sel = panel._selection()
        assert sel.attack_key == "ctrl"
        assert sel.attack_binding == "x"
        assert sel.low_trigger == ""
        assert sel.high_trigger == ""
        assert sel.pet_food_key == ""
        assert sel.jump_macros is True

        # Re-checking 'Jump' preserves custom binding on jump+ctrl.
        as_w.cb_jump_basic.setChecked(True)
        sel = panel._selection()
        assert sel.attack_key == "jump+ctrl"
        assert sel.attack_binding == "x"

        # Entering stationary saves jump+ctrl+x and temporarily switches to jump_throw 'jump+a'.
        panel.env_tabs.setCurrentIndex(panel._env_order.index("stationary"))
        sel = panel._selection()
        assert sel.attack_key == "jump+a"
        assert sel.attack_binding == ""
        assert sel.jump_macros is True
        assert as_w.cb_jump_basic.isHidden() is True
        assert as_w.hk_low_trigger.isEnabled() is True

        # Pressing Ctrl while in stationary is rejected with error and keeps jump+a.
        _press_key(as_w.hk_attack, Qt.Key.Key_Control)
        assert panel._selection().attack_key == "jump+a"
        assert as_w.hk_attack.key_name == "a"
        assert as_w.lbl_hint.property("role") == "error"

        # Returning to same restores jump+ctrl+x.
        panel.env_tabs.setCurrentIndex(panel._env_order.index("same"))
        sel = panel._selection()
        assert sel.attack_key == "jump+ctrl"
        assert sel.attack_binding == "x"
        assert as_w.cb_jump_basic.isHidden() is False
        assert as_w.cb_jump_basic.isChecked() is True

        # Pressing A returns to verified jump+a, clears attack_binding, hides 'Jump', enables triggers.
        _press_key(as_w.hk_attack, Qt.Key.Key_A, "a")
        sel = panel._selection()
        assert sel.attack_key == "jump+a"
        assert sel.attack_binding == ""
        assert sel.jump_macros is True
        assert as_w.cb_jump_basic.isHidden() is True
        assert as_w.hk_low_trigger.isEnabled() is True

        # Conflict check: binding attack to low trigger 'c' is rejected.
        _press_key(as_w.hk_attack, Qt.Key.Key_C, "c")
        assert as_w.hk_attack.key_name == "a"
        assert as_w.lbl_hint.property("role") == "error"

        # Rebind low_trigger, high_trigger, and pet_food; unmodified reverts to "".
        _press_key(as_w.hk_low_trigger, Qt.Key.Key_F, "f")
        _press_key(as_w.hk_high_trigger, Qt.Key.Key_G, "g")
        _press_key(panel.hk_pet_food, Qt.Key.Key_6, "6")
        sel = panel._selection()
        assert sel.low_trigger == "f"
        assert sel.high_trigger == "g"
        assert sel.pet_food_key == "6"

        # Conflict check: duplicate trigger rejected.
        _press_key(as_w.hk_low_trigger, Qt.Key.Key_G, "g")
        assert as_w.hk_low_trigger.key_name == "f"
        assert as_w.lbl_hint.property("role") == "error"

        # Feeding is shared, while trigger settings belong to the job.
        assert panel.select_job("magician") is True
        mg_sel = panel._selection()
        assert mg_sel.attack_key == "a"
        assert mg_sel.attack_binding == ""
        assert mg_sel.pet_food_key == "6"
        assert mg_sel.low_trigger == ""
        assert mg_sel.high_trigger == ""
        assert mg_sel.no_pet_food is False

        assert panel.select_job("assassin") is True
        sel = panel._selection()
        assert sel.low_trigger == "f"
        assert sel.high_trigger == "g"
        assert sel.pet_food_key == "6"
        assert "F/G" in panel.manual_helpers("assassin", (), True)

        # Disabling pet food omits pet_food_key while remembering '6'.
        panel.cb_pet_food.setChecked(False)
        sel = panel._selection()
        assert sel.no_pet_food is True
        assert sel.pet_food_key == ""
        panel.cb_pet_food.setChecked(True)
        assert panel._selection().pet_food_key == "6"

        # Pressing original default keys clears rebind fields back to "".
        _press_key(as_w.hk_low_trigger, Qt.Key.Key_C, "c")
        _press_key(as_w.hk_high_trigger, Qt.Key.Key_V, "v")
        _press_key(panel.hk_pet_food, Qt.Key.Key_5, "5")
        sel = panel._selection()
        assert (sel.attack_binding, sel.low_trigger, sel.high_trigger, sel.pet_food_key) == ("", "", "", "")
    finally:
        panel.close()


def test_reparented_run_mode_box_and_locking(qapp):
    host = QWidget()
    layout = QVBoxLayout(host)
    dashboard_slot = QFrame(host)
    dash_layout = QHBoxLayout(dashboard_slot)
    panel = PatrolPanel("mscw_classic", host)
    dash_layout.addWidget(panel.run_mode_box)
    layout.addWidget(dashboard_slot)
    layout.addWidget(panel)
    try:
        assert panel.run_mode_box.parent() is dashboard_slot
        assert panel.radio_execute.isChecked() is True
        assert panel.run_mode_box.isEnabled() is True
        assert "runModeBox" in panel.run_mode_box.styleSheet()

        panel.set_session_locked(True, allow_map=True)
        assert panel.run_mode_box.isEnabled() is False
        assert panel.radio_read_only.isEnabled() is False
        assert panel.radio_execute.isEnabled() is False
        assert panel.job_picker.isEnabled() is False
        assert panel.select_job("assassin") is False
        assert panel.cb_pet_food.isEnabled() is False

        panel.set_session_locked(False)
        assert panel.run_mode_box.isEnabled() is True
        assert panel.radio_read_only.isEnabled() is True
        assert panel.radio_execute.isEnabled() is True
        assert panel.job_picker.isEnabled() is True
        assert panel.select_job("assassin") is True
    finally:
        panel.close()
        host.close()


def test_unconfigured_profile_disables_controls_without_fallback(qapp):
    panel = PatrolPanel("missing_profile")
    try:
        assert panel.job_picker.isEnabled() is False
        assert panel.top_bar.isEnabled() is False
        assert panel.common_bar.isEnabled() is False
        assert panel.run_mode_box.isEnabled() is False
        assert panel.env_tabs.isEnabled() is False
        assert panel.radio_read_only.isChecked() is True
        assert panel.select_job("assassin") is False
        assert panel.select_job("magician") is False
        assert hasattr(panel, "lbl_unavailable")
        assert panel.lbl_unavailable.text().strip() != ""
        with pytest.raises(ValueError):
            panel.arguments()
    finally:
        panel.close()


def test_provisional_job_forces_read_only(qapp, monkeypatch):
    base_spec = patrol_panel_mod.load_profile_spec("mscw_classic")
    prov_jobs = tuple(
        replace(j, job_status="provisional") if j.job == "assassin" else j
        for j in base_spec.jobs
    )
    fake_spec = ProfilePatrolSpec(
        profile=base_spec.profile,
        default_job="magician",
        default_include_candidates=base_spec.default_include_candidates,
        jobs=prov_jobs,
        default_seconds=base_spec.default_seconds,
    )
    monkeypatch.setattr(patrol_panel_mod, "load_profile_spec", lambda _p: fake_spec)
    panel = PatrolPanel("mscw_classic")
    try:
        assert panel.radio_execute.isChecked() is True
        assert panel.select_job("assassin") is True
        assert panel.radio_read_only.isChecked() is True
        assert panel.radio_execute.isEnabled() is False
    finally:
        panel.close()


@pytest.mark.parametrize("lang", ["zh_CN", "zh_TW", "en_US"])
def test_compact_1160x800_no_truncation_and_min_fonts(qapp, lang):
    apply_dark_theme(qapp)
    orig_lang = i18n.current_language
    i18n.current_language = lang
    panel = PatrolPanel("mscw_classic")
    try:
        panel.retranslate_ui()
        assert panel.select_job("assassin") is True
        panel.resize(1132, 260)
        panel.show()
        qapp.processEvents()

        assert panel.sizeHint().height() <= 265, f"{lang} height={panel.sizeHint().height()}"
        assert panel.minimumSizeHint().width() <= 1132, f"{lang} minWidth={panel.minimumSizeHint().width()}"
        _assert_min_font(panel)

        # Verify key labels/checkboxes/buttons are not clipped wider than their allocated geometry.
        for widget in panel.findChildren(QWidget):
            if not widget.isVisible():
                continue
            if isinstance(widget, (QCheckBox, QPushButton)) and widget.text():
                needed = widget.sizeHint().width()
                assert widget.width() + 2 >= needed, (
                    f"{lang} clipped {widget.objectName() or type(widget).__name__} "
                    f"{widget.text()!r}: w={widget.width()} < hint={needed}"
                )
            elif isinstance(widget, QLabel) and widget.text() and not widget.wordWrap():
                needed = widget.fontMetrics().horizontalAdvance(widget.text())
                assert widget.width() + 2 >= needed, (
                    f"{lang} clipped label {widget.text()!r}: w={widget.width()} < text={needed}"
                )

        # Confirm picker popup also fits neatly and renders without truncation.
        panel.job_picker.show_popup()
        qapp.processEvents()
        _assert_min_font(panel.job_picker.popup)
        assert panel.job_picker.popup.width() >= 280
        tree = panel.job_picker.tree
        assert tree.visualItemRect(tree.topLevelItem(0)).height() >= 28
        fm = tree.fontMetrics()
        for jid, item in panel.job_picker._items.items():
            indent = tree.indentation() if item.parent() is not None else 0
            needed_col0 = fm.horizontalAdvance(item.text(0)) + indent + 24
            needed_col1 = fm.horizontalAdvance(item.text(1)) + 12
            assert tree.columnWidth(0) + 2 >= needed_col0, f"{lang} tree col0 {jid!r} {tree.columnWidth(0)} < {needed_col0}"
            assert tree.columnWidth(1) + 2 >= needed_col1, f"{lang} tree col1 {jid!r} {tree.columnWidth(1)} < {needed_col1}"
        panel.job_picker.hide_popup()

        # Also check worst-case width: assassin with Ctrl jump-basic visible + all 4 reset buttons visible.
        as_w = panel._job_widgets["assassin"]
        _press_key(as_w.hk_attack, Qt.Key.Key_Control)
        _press_key(as_w.hk_attack, Qt.Key.Key_X, "x")
        _press_key(as_w.hk_low_trigger, Qt.Key.Key_F, "f")
        _press_key(as_w.hk_high_trigger, Qt.Key.Key_G, "g")
        _press_key(panel.hk_pet_food, Qt.Key.Key_6, "6")
        qapp.processEvents()
        assert panel.minimumSizeHint().width() <= 1132, (
            f"{lang} worst-case minWidth={panel.minimumSizeHint().width()}"
        )
        assert panel.sizeHint().height() <= 265, (
            f"{lang} worst-case height={panel.sizeHint().height()}"
        )
    finally:
        i18n.current_language = orig_lang
        panel.close()


def test_stationary_loot_conflict_and_retranslate_preservation(qapp, monkeypatch):
    orig_lang = i18n.current_language
    i18n.current_language = "zh_CN"
    panel = PatrolPanel("mscw_classic")
    try:
        assert panel.select_job("assassin") is True
        as_w = panel._job_widgets["assassin"]

        # Reject conflicts at edit time even when the action belongs to another environment.
        _press_key(panel.hk_pet_food, Qt.Key.Key_Z, "z")
        assert panel._selection().pet_food_key == ""
        assert panel.hk_pet_food.key_name == "5"
        panel.env_tabs.setCurrentIndex(panel._env_order.index("stationary"))
        st_w = panel._env_widgets["stationary"]
        st_w.cb_loot.setChecked(True)
        assert st_w.lbl_hint.property("role") == "muted"

        # Reset pet food key clears conflict immediately.
        panel.btn_pet_food_reset.click()
        assert panel._selection().pet_food_key == ""
        assert st_w.lbl_hint.property("role") == "muted"

        # Language hot-switch preserves attack/trigger/pet_food/buff/env selections.
        panel.env_tabs.setCurrentIndex(panel._env_order.index("same"))
        _press_key(as_w.hk_attack, Qt.Key.Key_F, "f")
        _press_key(as_w.hk_low_trigger, Qt.Key.Key_G, "g")
        _press_key(panel.hk_pet_food, Qt.Key.Key_6, "6")
        panel.spin_hp.setValue(65)
        for lang in ("zh_TW", "en_US", "zh_CN"):
            i18n.current_language = lang
            panel.retranslate_ui()
            sel = panel._selection()
            assert sel.attack_key == "jump+a"
            assert sel.attack_binding == "f"
            assert sel.low_trigger == "g"
            assert sel.pet_food_key == "6"
            assert sel.hp_pct == 65
            assert sel.execute is True
    finally:
        i18n.current_language = orig_lang
        panel.close()


def test_magician_rebind_and_shared_pet(qapp, monkeypatch):
    panel = PatrolPanel("mscw_classic")
    try:
        assert panel.select_job("magician")
        assert panel.job_tabs.currentIndex() == panel._job_order.index("magician")
        mg_w = panel._job_widgets["magician"]
        assert mg_w.cb_jump_basic is None
        assert mg_w.hk_low_trigger is None
        assert mg_w.hk_high_trigger is None
        assert panel.cb_pet_food.isEnabled()
        assert panel.hk_pet_food.isEnabled()

        # Rebinding magician attack key preserves logical 'a' and sets attack_binding='s'.
        _press_key(mg_w.hk_attack, Qt.Key.Key_S, "s")
        sel = panel._selection()
        assert sel.attack_key == "a"
        assert sel.attack_binding == "s"
        assert sel.pet_food_key == "5"
        assert sel.no_pet_food is False

        # Conflict with jump key 'alt' rejected cleanly.
        _press_key(mg_w.hk_attack, Qt.Key.Key_Alt)
        assert mg_w.hk_attack.key_name == "s"
        assert mg_w.lbl_hint.property("role") == "error"

        # Reset button restores default 'a'.
        mg_w.btn_attack_reset.click()
        assert panel._selection().attack_key == "a"
        assert panel._selection().attack_binding == ""
        assert mg_w.hk_attack.key_name == "a"
    finally:
        panel.close()
