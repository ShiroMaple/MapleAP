"""Offline tests for PatrolPanel timed buff and pet food checkboxes."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.core.config import config
from src.core.i18n import i18n, tr
from src.decision import loadout
from src.gui.patrol_options import (
    ENV_MODES,
    PatrolSelection,
    TimedBuffOption,
    _fmt_num,
    build_arguments,
    load_profile_spec,
)
from src.gui.patrol_panel import PatrolPanel
from src.gui.qt_compat import QHBoxLayout, QWidget
from src.gui.theme import MIN_UI_FONT_PX, apply_dark_theme


def _select_job(panel: PatrolPanel, job_id: str) -> None:
    panel.job_tabs.setCurrentIndex(panel._job_order.index(job_id))


def _select_env(panel: PatrolPanel, mode: str) -> None:
    panel.env_tabs.setCurrentIndex(panel._env_order.index(mode))


def _disabled_buff_args(args: list[str]) -> list[str]:
    return [args[i + 1] for i, token in enumerate(args) if token == "--disable-buff"]


def _expected_buff_text(buff: TimedBuffOption) -> str:
    key = f"patrol_panel.buff_{buff.name}"
    translated = tr(key)
    name = buff.name if translated == key else str(translated)
    return str(tr("patrol_panel.buff_check", name=name, key=buff.key, seconds=_fmt_num(buff.interval_sec)))


def _find_support_row(page_layout, target_widget) -> QHBoxLayout:
    for i in range(page_layout.count()):
        sub = page_layout.itemAt(i).layout()
        if isinstance(sub, QHBoxLayout):
            widgets = [sub.itemAt(j).widget() for j in range(sub.count())]
            if target_widget in widgets:
                return sub
    raise AssertionError("support checkbox row not found")


def _resolved_assassin_support() -> tuple[tuple[TimedBuffOption, ...], str]:
    base_profile = yaml.safe_load(Path(config._find_profile_path("mscw_classic")).read_text(encoding="utf-8"))
    resolved = loadout.resolve(base_profile, "assassin", "assassin_main", execute=False)
    kb = resolved["keybindings"]
    tb = kb["timed_buffs"]
    buffs = tuple(
        TimedBuffOption(str(name), str(key).strip().lower(), float(tb["intervals_sec"][name]))
        for name, key in tb["keys"].items()
    )
    return buffs, str(kb["pet_food"]).strip().lower()


def _press_hotkey(button, key, text: str = "") -> None:
    from src.gui.qt_compat import Qt, QtCore, QtGui

    button.click()
    assert button.is_recording is True
    event = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, text)
    button.keyPressEvent(event)
    assert button.is_recording is False


def test_defaults_resolved_order_single_row_and_compact_hint(qapp):
    apply_dark_theme(qapp)
    expected_buffs, expected_food_key = _resolved_assassin_support()
    expected_order = tuple(b.name for b in expected_buffs)

    spec = load_profile_spec("mscw_classic")
    mg_spec = spec.find_job("magician")
    as_spec = spec.find_job("assassin")
    assert mg_spec is not None and as_spec is not None
    assert mg_spec.capabilities.timed_buffs == ()
    assert mg_spec.capabilities.buff_names == ()
    assert mg_spec.capabilities.has_timed_buffs is False
    assert mg_spec.capabilities.has_pet_food is True
    assert mg_spec.capabilities.shared_pet is True
    assert mg_spec.capabilities.pet_food_key == expected_food_key
    assert as_spec.capabilities.timed_buffs == expected_buffs
    assert as_spec.capabilities.buff_names == expected_order
    assert as_spec.capabilities.has_timed_buffs is True
    assert as_spec.capabilities.shared_pet is False
    assert as_spec.capabilities.pet_food_key == expected_food_key

    panel = PatrolPanel("mscw_classic")
    try:
        assert panel.select_job("magician")
        mg_w = panel._job_widgets["magician"]
        assert mg_w.buff_checks == {}
        assert panel.cb_pet_food.isEnabled() is True
        assert panel.cb_pet_food.isChecked() is True
        assert panel.hk_pet_food.isEnabled() is True
        assert panel.hk_pet_food.key_name == expected_food_key
        assert panel.lbl_pet_food_note.isHidden() is True
        mg_args = panel.arguments()
        assert "--disable-buff" not in mg_args
        assert "--no-pet-food" not in mg_args
        assert mg_args[mg_args.index("--pet-food-key") + 1] == expected_food_key

        _select_job(panel, "assassin")
        as_w = panel._job_widgets["assassin"]
        assert tuple(as_w.buff_checks.keys()) == expected_order
        assert all(cb.isChecked() for cb in as_w.buff_checks.values())
        assert panel.cb_pet_food.isEnabled() is True
        assert panel.cb_pet_food.isChecked() is True
        assert panel.hk_pet_food.isEnabled() is True
        assert panel.hk_pet_food.key_name == expected_food_key
        assert panel.lbl_pet_food_note.isHidden() is True

        # All calibrated buffs share a single horizontal row in resolved order; pet food lives in common_bar.
        row = _find_support_row(as_w.page.layout(), as_w.buff_checks[expected_order[0]])
        row_widgets = [row.itemAt(i).widget() for i in range(row.count()) if row.itemAt(i).widget() is not None]
        assert row_widgets == [*[as_w.buff_checks[name] for name in expected_order], as_w.lbl_mode_badge]
        assert panel.cb_pet_food.parentWidget() is panel.common_bar
        assert panel.hk_pet_food.parentWidget() is panel.common_bar

        as_args = panel.arguments()
        assert "--disable-buff" not in as_args
        assert "--no-pet-food" not in as_args

        # Hint keeps combat/exit summary and drops duplicated controls.
        hint = as_w.lbl_hint.text()
        caps = as_spec.capabilities
        assert str(tr("patrol_panel.feat_throw")) in hint
        assert str(tr("patrol_panel.feat_high_jump")) in hint
        assert str(tr("patrol_panel.feat_dark_sight", key=caps.exit_hide_key)) in hint
        assert str(tr("patrol_panel.feat_buffs", keys="/".join(caps.buff_names))) not in hint
        assert str(tr("patrol_panel.feat_pet_food")) not in hint
        assert str(tr("patrol_panel.feat_bounds")) not in hint
        assert str(tr("patrol_panel.feat_loot", key=caps.loot_key)) not in hint
        assert str(tr("patrol_panel.feat_return")) not in hint

        panel.resize(1050, 220)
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


def test_independent_toggles_all_envs_and_job_isolation(qapp):
    from src.gui.qt_compat import Qt

    expected_buffs, expected_food_key = _resolved_assassin_support()
    first, second = expected_buffs[0].name, expected_buffs[1].name

    panel = PatrolPanel("mscw_classic")
    try:
        _select_job(panel, "assassin")
        as_w = panel._job_widgets["assassin"]
        assert panel.cb_pet_food.isEnabled() is True

        # Disable first buff only.
        as_w.buff_checks[first].setChecked(False)
        args = panel.arguments()
        assert _disabled_buff_args(args) == [first]
        assert "--no-pet-food" not in args

        # Disable second buff only.
        as_w.buff_checks[first].setChecked(True)
        as_w.buff_checks[second].setChecked(False)
        args = panel.arguments()
        assert _disabled_buff_args(args) == [second]
        assert "--no-pet-food" not in args

        # Disable pet food only.
        as_w.buff_checks[second].setChecked(True)
        panel.cb_pet_food.setChecked(False)
        args = panel.arguments()
        assert _disabled_buff_args(args) == []
        assert "--no-pet-food" in args

        # Disable all buffs and pet food; verify across every environment mode.
        as_w.buff_checks[first].setChecked(False)
        as_w.buff_checks[second].setChecked(False)
        panel.radio_execute.setChecked(True)
        panel.combo_record.setCurrentIndex(panel.combo_record.findData("strikes"))
        panel.cb_skip_turn.setChecked(True)
        for mode in ENV_MODES:
            _select_env(panel, mode)
            args = panel.arguments()
            assert _disabled_buff_args(args) == [first, second]
            assert "--no-pet-food" in args
            assert "--strike-samples" in args
            assert "--skip-aligned-turn" in args

        # Switching to magician emits no buffs; shared pet food state stays synchronized across pet-capable jobs.
        _select_job(panel, "magician")
        mg_w = panel._job_widgets["magician"]
        assert mg_w.buff_checks == {}
        assert panel.cb_pet_food.isEnabled() is True
        assert panel.cb_pet_food.isChecked() is False
        assert panel.hk_pet_food.isEnabled() is True
        mg_args = panel.arguments()
        assert "--disable-buff" not in mg_args
        assert "--no-pet-food" not in mg_args
        assert "--pet-food-key" not in mg_args
        assert "--strike-samples" in mg_args
        assert "--skip-aligned-turn" in mg_args
        panel.cb_pet_food.setChecked(True)
        mg_on = panel.arguments()
        assert mg_on[mg_on.index("--pet-food-key") + 1] == expected_food_key
        assert "--no-pet-food" not in mg_on
        panel.cb_pet_food.setChecked(False)

        # Returning to assassin preserves per-job unchecked buffs and shared unchecked pet food.
        _select_job(panel, "assassin")
        assert as_w.buff_checks[first].isChecked() is False
        assert as_w.buff_checks[second].isChecked() is False
        assert panel.cb_pet_food.isEnabled() is True
        assert panel.cb_pet_food.isChecked() is False
        args = panel.arguments()
        assert _disabled_buff_args(args) == [first, second]
        assert "--no-pet-food" in args

        # Re-enable and rebind pet-food key via HotkeyButton; console shortcut F9 is rejected, reset restores default.
        panel.cb_pet_food.setChecked(True)
        _press_hotkey(panel.hk_pet_food, Qt.Key.Key_F9)
        assert panel.hk_pet_food.key_name == expected_food_key
        assert as_w.lbl_hint.property("role") == "error"
        _press_hotkey(panel.hk_pet_food, Qt.Key.Key_F6)
        rebound = panel.arguments()
        assert "--no-pet-food" not in rebound
        assert rebound[rebound.index("--pet-food-key") + 1] == "f6"
        panel.btn_pet_food_reset.click()
        assert panel.hk_pet_food.key_name == expected_food_key
        assert "--pet-food-key" not in panel.arguments()
    finally:
        panel.close()


def test_custom_order_decimal_seconds_and_missing_translation_fallback(qapp, monkeypatch):
    orig_resolve = loadout.resolve

    def fake_resolve(*args, **kwargs):
        res = orig_resolve(*args, **kwargs)
        if res["loadout"]["job"]["job"] == "assassin":
            res["keybindings"]["timed_buffs"] = {
                "after_attack_sec": 0.8,
                "after_buff_sec": 0.8,
                "intervals_sec": {"alpha": 12.50, "zeta": 180.0},
                "keys": {"zeta": "f3", "alpha": "f4"},
            }
            res["keybindings"]["pet_food"] = "f9"
            res["loadout"]["character"]["pet_food"] = {**res["loadout"]["character"]["pet_food"], "key": "f9"}
        return res

    monkeypatch.setattr(loadout, "resolve", fake_resolve)
    prev_lang = i18n.current_language
    i18n.current_language = "zh_CN"
    panel = PatrolPanel("mscw_classic")
    try:
        _select_job(panel, "assassin")
        as_w = panel._job_widgets["assassin"]
        assert list(as_w.buff_checks.keys()) == ["zeta", "alpha"]
        assert as_w.buff_checks["zeta"].text() == str(
            tr("patrol_panel.buff_check", name="zeta", key="f3", seconds="180")
        )
        assert as_w.buff_checks["alpha"].text() == str(
            tr("patrol_panel.buff_check", name="alpha", key="f4", seconds="12.5")
        )
        assert panel.cb_pet_food.isEnabled() is True
        assert panel.cb_pet_food.text() == str(tr("patrol_controls.pet_food_cb"))
        assert panel.hk_pet_food.key_name == "f9"

        as_w.buff_checks["alpha"].setChecked(False)
        assert _disabled_buff_args(panel.arguments()) == ["alpha"]
        as_w.buff_checks["zeta"].setChecked(False)
        panel.cb_pet_food.setChecked(False)
        args = panel.arguments()
        assert _disabled_buff_args(args) == ["zeta", "alpha"]
        assert "--no-pet-food" in args
    finally:
        i18n.current_language = prev_lang
        panel.close()


def test_partial_support_capabilities(qapp, monkeypatch):
    orig_resolve = loadout.resolve

    def buffs_only(*args, **kwargs):
        res = orig_resolve(*args, **kwargs)
        if res["loadout"]["job"]["job"] == "assassin":
            res["keybindings"].pop("pet_food", None)
            res["loadout"]["character"].pop("pet_food", None)
            res.get("vision", {}).pop("pet_food", None)
        return res

    monkeypatch.setattr(loadout, "resolve", buffs_only)
    panel = PatrolPanel("mscw_classic")
    try:
        _select_job(panel, "assassin")
        as_w = panel._job_widgets["assassin"]
        assert as_w.buff_checks
        assert panel.cb_pet_food.isEnabled() is False
        assert panel.cb_pet_food.isChecked() is False
        assert panel.hk_pet_food.isEnabled() is False
        spec = load_profile_spec("mscw_classic")
        with pytest.raises(ValueError, match="pet-food"):
            build_arguments(
                spec,
                PatrolSelection(
                    profile="mscw_classic",
                    job="assassin",
                    character="assassin_main",
                    attack_key="jump+a",
                    mode="same",
                    seconds=120,
                    hp_pct=50.0,
                    mp_pct=50.0,
                    attack_reach=400.0,
                    no_pet_food=True,
                ),
            )
    finally:
        panel.close()

    def food_only(*args, **kwargs):
        res = orig_resolve(*args, **kwargs)
        if res["loadout"]["job"]["job"] == "assassin":
            res["keybindings"].pop("timed_buffs", None)
        return res

    monkeypatch.setattr(loadout, "resolve", food_only)
    panel = PatrolPanel("mscw_classic")
    try:
        _select_job(panel, "assassin")
        as_w = panel._job_widgets["assassin"]
        assert as_w.buff_checks == {}
        assert panel.cb_pet_food.isEnabled() is True
        assert panel.cb_pet_food.isChecked() is True
        panel.cb_pet_food.setChecked(False)
        args = panel.arguments()
        assert "--disable-buff" not in args
        assert "--no-pet-food" in args
        spec = load_profile_spec("mscw_classic")
        with pytest.raises(ValueError, match="--disable-buff"):
            build_arguments(
                spec,
                PatrolSelection(
                    profile="mscw_classic",
                    job="assassin",
                    character="assassin_main",
                    attack_key="jump+a",
                    mode="same",
                    seconds=120,
                    hp_pct=50.0,
                    mp_pct=50.0,
                    attack_reach=400.0,
                    disabled_buffs=("haste",),
                ),
            )
    finally:
        panel.close()


def test_validation_rejects_unsupported_support_options():
    expected_buffs, _ = _resolved_assassin_support()
    first, second = expected_buffs[0].name, expected_buffs[1].name
    spec = load_profile_spec("mscw_classic")

    mg_base = dict(
        profile="mscw_classic",
        job="magician",
        character="shiftgolf",
        attack_key="a",
        mode="same",
        seconds=120,
        hp_pct=50.0,
        mp_pct=50.0,
        attack_reach=300.0,
    )
    for bad in (dict(disabled_buffs=(first,)), dict(no_pet_food=True)):
        with pytest.raises(ValueError):
            build_arguments(spec, PatrolSelection(**{**mg_base, **bad}))

    as_base = dict(
        profile="mscw_classic",
        job="assassin",
        character="assassin_main",
        attack_key="jump+a",
        mode="same",
        seconds=120,
        hp_pct=60.0,
        mp_pct=50.0,
        attack_reach=400.0,
    )
    for bad in (
        dict(disabled_buffs=("unknown_buff",)),
        dict(disabled_buffs=("",)),
        dict(disabled_buffs=first),
        dict(no_pet_food=1),
    ):
        with pytest.raises(ValueError):
            build_arguments(spec, PatrolSelection(**{**as_base, **bad}))

    # Same contract as the V15 parser for a non-UI caller.
    with pytest.raises(ValueError, match="Duplicate"):
        build_arguments(spec, PatrolSelection(**{**as_base, "disabled_buffs": (second, first, first)}))
    for mode in ENV_MODES:
        args = build_arguments(
            spec,
            PatrolSelection(**{**as_base, "mode": mode, "disabled_buffs": (first,), "no_pet_food": True}),
        )
        assert _disabled_buff_args(args) == [first]
        assert "--no-pet-food" in args


def test_retranslate_updates_support_labels_and_preserves_state(qapp):
    expected_buffs, expected_food_key = _resolved_assassin_support()
    first = expected_buffs[0].name
    prev_lang = i18n.current_language
    panel = PatrolPanel("mscw_classic")
    try:
        _select_job(panel, "assassin")
        as_w = panel._job_widgets["assassin"]
        assert panel.cb_pet_food.isEnabled() is True
        as_w.buff_checks[first].setChecked(False)
        panel.cb_pet_food.setChecked(False)
        before = panel.arguments()

        seen_labels = {}
        for lang in ("zh_CN", "zh_TW", "en_US"):
            i18n.current_language = lang
            panel.retranslate_ui()
            for buff in expected_buffs:
                assert as_w.buff_checks[buff.name].text() == _expected_buff_text(buff)
            food_text = str(tr("patrol_controls.pet_food_cb"))
            assert panel.cb_pet_food.text() == food_text
            assert panel.hk_pet_food.key_name == expected_food_key
            assert as_w.buff_checks[first].isChecked() is False
            assert panel.cb_pet_food.isChecked() is False
            assert panel.arguments() == before
            seen_labels[lang] = (as_w.buff_checks[first].text(), food_text)

        assert seen_labels["zh_CN"] != seen_labels["en_US"]
    finally:
        i18n.current_language = prev_lang
        panel.close()
