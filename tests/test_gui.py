"""
Automated unit tests for Desktop GUI interface and widgets.
"""

import pytest

from src.gui.main_window import MainWindow


def test_potion_stock_alert_is_delivered_on_the_ui_thread(qapp, tmp_path, monkeypatch):
    from threading import Thread, get_ident

    from src.core.config import config
    from src.core.event_bus import PotionStockDepletedEvent, event_bus
    from src.core.i18n import tr
    from src.gui.qt_compat import QApplication

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    beeps = []
    monkeypatch.setattr(QApplication, "beep", lambda: beeps.append(get_ident()))
    window = MainWindow()
    try:
        alert = PotionStockDepletedEvent(resource="mp")
        worker = Thread(target=event_bus.publish, args=(alert,))
        worker.start()
        worker.join()
        assert not beeps
        qapp.processEvents()
        assert beeps == [get_ident()]
        assert window.status_bar.currentMessage() == tr("status.mp_potions_depleted")
        assert window.btn_run_pause.text() == tr("buttons.run") + " [Ins]"
    finally:
        window.close()


def test_engine_status_is_delivered_on_the_ui_thread(qapp, tmp_path, monkeypatch):
    from threading import Thread, get_ident

    from src.core.config import config
    from src.core.event_bus import BotStatusChangedEvent, event_bus

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    window = MainWindow()
    received = []
    monkeypatch.setattr(window, "_log", lambda message: received.append((get_ident(), message)))
    try:
        event = BotStatusChangedEvent(status_text="Focus restored")
        worker = Thread(target=event_bus.publish, args=(event,))
        worker.start()
        worker.join()
        assert not received
        qapp.processEvents()
        assert received == [(get_ident(), "[Status] Focus restored")]
    finally:
        window.close()


def test_main_window_instantiation(qapp, tmp_path, monkeypatch):
    from src.core.config import config

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    window = MainWindow()
    assert window is not None
    assert window.tabs.count() == 5
    assert "[F11]" in window.btn_capture.text()
    assert "[Ins]" in window.btn_run_pause.text()

    # Test UI tick
    window._on_ui_tick()
    assert window.lbl_fps.text().startswith("FPS:")

    # Test profile selection
    assert window.combo_profile.count() >= 3
    idx_modern = window.combo_profile.findData("mscw_modern")
    assert idx_modern >= 0
    window.combo_profile.setCurrentIndex(idx_modern)
    from src.core.config import config
    assert config.get("active_profile") == "mscw_modern"
    assert window.settings_widget.combo_profile.currentData() == "mscw_modern"

    # Test tab switching
    for i in range(window.tabs.count()):
        window.tabs.setCurrentIndex(i)
        qapp.processEvents()

    # Verify widget rendering grab
    pix = window.grab()
    assert pix.width() > 0 and pix.height() > 0

    # Default startup state must be non-capturing and non-running
    from src.core.context import context
    from src.gui.qt_compat import Qt

    assert context.is_capturing is False
    assert context.is_running is False
    assert context.is_paused is False
    assert window.btn_capture.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert window.btn_run_pause.focusPolicy() == Qt.FocusPolicy.NoFocus

    # Verify calibrate-rope & save-rope buttons relocated into RoutineEditor and remain NoFocus
    assert not hasattr(window, "btn_calibrate_ropes")
    assert not hasattr(window, "btn_save_ropes")
    assert window.routine_editor.btn_calibrate_ropes.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert window.routine_editor.btn_save_ropes.focusPolicy() == Qt.FocusPolicy.NoFocus

    # Verify SettingsWidget has sidebar category navigation, search bar, and translated fields
    assert window.settings_widget.category_list.count() == 9
    assert len(window.settings_widget._field_entries) > 50

    assert hasattr(window, "perception_panel")
    assert len(window.perception_panel._checkboxes) == 4
    assert window.perception_panel.get_checkbox("rune_solver") is None
    assert hasattr(window.perception_panel, "slider_yolo_conf")
    assert window.perception_panel.slider_yolo_conf.minimum() == 15
    assert window.perception_panel.slider_yolo_conf.maximum() == 95
    for _, cb in window.perception_panel._checkboxes.values():
        assert cb.focusPolicy() == Qt.FocusPolicy.NoFocus
    for tid in ("hp_enabled", "mp_enabled"):
        hb = window.perception_panel.get_hotkey_button(tid)
        assert hb is not None
        assert hb.focusPolicy() == Qt.FocusPolicy.NoFocus

    assert hasattr(window, "feature_panel")
    assert len(window.feature_panel._group_boxes) == 2
    assert len(window.feature_panel._checkboxes) == 10
    assert window.feature_panel.cb_patrol_enabled.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert window.feature_panel.radio_mode_generic.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert window.feature_panel.radio_mode_routine.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert not hasattr(window.feature_panel, "radio_mode_off")
    assert not hasattr(window.feature_panel, "lbl_patrol_mode")
    assert "（互斥）" not in window.feature_panel.cb_patrol_enabled.text()
    assert "(Exclusive)" not in window.feature_panel.cb_patrol_enabled.text()
    for _, cb in window.feature_panel._checkboxes.values():
        assert cb.focusPolicy() == Qt.FocusPolicy.NoFocus
    for tid in ("enable_dynamic_hunting", "finisher_enabled", "auto_loot"):
        hb = window.feature_panel.get_hotkey_button(tid)
        assert hb is not None
        assert hb.focusPolicy() == Qt.FocusPolicy.NoFocus

    assert hasattr(window, "buff_editor")
    assert window.tabs.indexOf(window.buff_editor) == 2
    assert window.buff_editor.spin_cast_interval.value() == 800
    for b in (
        window.buff_editor.btn_add,
        window.buff_editor.btn_import,
        window.buff_editor.btn_test,
        window.buff_editor.btn_reset_timers,
        window.buff_editor.btn_up,
        window.buff_editor.btn_down,
        window.buff_editor.btn_delete,
    ):
        assert b.focusPolicy() == Qt.FocusPolicy.NoFocus

    assert hasattr(window, "log_panel")
    assert window.log_panel.log_view is window.log_view
    assert window.log_panel.debug_splitter.isVisible() is False
    window.close()


def test_feature_toggle_panel_live_persistence_and_sync(qapp, tmp_path, monkeypatch):
    from src.core.config import config
    from src.core.i18n import i18n

    user_cfg_file = tmp_path / "config_user.yaml"
    monkeypatch.setattr(config, "user_path", str(user_cfg_file))
    config.switch_profile("mscw_modern", persist=True)

    window = MainWindow()
    panel = window.feature_panel
    perc = window.perception_panel
    try:
        # 1. Collapsing hides cards without losing state
        assert panel.is_collapsed is False
        panel.btn_collapse.click()
        qapp.processEvents()
        assert panel.is_collapsed is True
        assert panel.cards_container.isVisible() is False
        panel.btn_collapse.click()
        qapp.processEvents()
        assert panel.is_collapsed is False

        # 2. Prefix patrol checkbox enables/disables mutually exclusive radios and persists `navigation.patrol_mode`
        assert panel.cb_patrol_enabled.isChecked() is True
        assert panel.radio_mode_generic.isChecked() is True
        assert panel.radio_mode_generic.isEnabled() is True
        assert panel.radio_mode_routine.isChecked() is False
        assert panel.radio_mode_routine.isEnabled() is True

        panel.radio_mode_routine.setChecked(True)
        qapp.processEvents()
        assert panel.radio_mode_generic.isChecked() is False
        assert config.get("navigation.patrol_mode") == "routine"
        assert config.get("navigation.single_platform_mode") is False

        # Unchecking prefix checkbox sets patrol_mode='off', greys out radios, and remembers 'routine'
        panel.cb_patrol_enabled.setChecked(False)
        qapp.processEvents()
        assert config.get("navigation.patrol_mode") == "off"
        assert panel.radio_mode_generic.isEnabled() is False
        assert panel.radio_mode_routine.isEnabled() is False
        assert panel.radio_mode_routine.isChecked() is True

        # Re-checking prefix checkbox re-enables radios and restores remembered 'routine'
        panel.cb_patrol_enabled.setChecked(True)
        qapp.processEvents()
        assert panel.radio_mode_generic.isEnabled() is True
        assert panel.radio_mode_routine.isEnabled() is True
        assert config.get("navigation.patrol_mode") == "routine"

        panel.radio_mode_generic.setChecked(True)
        qapp.processEvents()
        assert config.get("navigation.patrol_mode") == "generic"

        # 3. Clicking checkboxes across left perception panel & bottom dock persists targeted overrides
        cb_mp = perc.get_checkbox("mp_enabled")
        cb_jump = panel.get_checkbox("watchdog_allow_jump")
        assert cb_mp is not None and cb_jump is not None
        assert cb_mp.isChecked() is True
        assert cb_jump.isChecked() is False

        cb_mp.setChecked(False)
        cb_jump.setChecked(True)
        qapp.processEvents()
        assert config.get("safety.health_monitor.mp_enabled") is False
        assert config.get("navigation.watchdog_allow_jump") is True
        assert user_cfg_file.exists()

        # Reload verifies targeted overrides survive config.reload() on active profile
        config.reload()
        assert config.get("safety.health_monitor.mp_enabled") is False
        assert config.get("navigation.watchdog_allow_jump") is True

        # 4. Reset button restores defaults across both panels
        panel.btn_reset.click()
        qapp.processEvents()
        assert config.get("safety.health_monitor.mp_enabled") is True
        assert config.get("navigation.watchdog_allow_jump") is False
        assert cb_mp.isChecked() is True
        assert cb_jump.isChecked() is False

        # 5. Language switch retranslates groups, radios & checkboxes cleanly
        prev_lang = i18n.current_language
        i18n.set_language("en_US")
        qapp.processEvents()
        assert "Generic Simple Patrol" in panel.radio_mode_generic.text()
        assert "Drop Guard" in panel.get_checkbox("single_platform_guard").text()
        assert "Perception & Supply" in perc.lbl_title.text()
        i18n.set_language(prev_lang)
    finally:
        window.close()


def test_settings_widget_redesign_translation_search_and_sync(qapp, tmp_path, monkeypatch):
    from src.core.config import config
    from src.core.i18n import i18n

    user_cfg_file = tmp_path / "config_user.yaml"
    monkeypatch.setattr(config, "user_path", str(user_cfg_file))
    config.switch_profile("mscw_modern", persist=True)
    prev_lang = i18n.current_language
    i18n.set_language("zh_CN")

    window = MainWindow()
    window.show()
    try:
        sw = window.settings_widget
        window.tabs.setCurrentWidget(sw)
        qapp.processEvents()

        # 1. All keys have localized Chinese titles in zh_CN while keeping raw key_path
        by_key = {e.key_path: e for e in sw._field_entries}
        hp_entry = by_key["safety.health_monitor.hp_threshold"]
        assert "HP" in hp_entry.display_name and "阈值" in hp_entry.display_name
        assert not hp_entry.display_name.startswith("config_schema.")

        # 2. Search filtering by Chinese name & raw key hides non-matching rows/cards
        sw.search_input.setText("阈值")
        qapp.processEvents()
        assert hp_entry.row_widget.isVisible() is True
        assert by_key["window.title"].row_widget.isVisible() is False
        assert sw.lbl_empty_state.isVisible() is False

        sw.search_input.setText("nonexistent_xyz_12345")
        qapp.processEvents()
        assert sw.lbl_empty_state.isVisible() is True

        sw.search_input.clear()
        qapp.processEvents()

        # 3. Category navigation filters right-side cards cleanly
        for i in range(sw.category_list.count()):
            item = sw.category_list.item(i)
            if item.data(0x0100) == "safety":  # Qt.ItemDataRole.UserRole
                sw.category_list.setCurrentRow(i)
                break
        qapp.processEvents()
        assert hp_entry.group_widget.isVisible() is True
        assert by_key["window.title"].group_widget.isVisible() is False

        # 4. Switching language translates Configuration Keys dynamically
        i18n.set_language("en_US")
        qapp.processEvents()
        by_key_en = {e.key_path: e for e in sw._field_entries}
        assert by_key_en["safety.health_monitor.hp_threshold"].display_name == "HP Potion Trigger Threshold (%)"
        assert by_key_en["window.title"].display_name == "Window Title Query"
    finally:
        i18n.set_language(prev_lang)
        window.close()


def test_rope_calibrator_zoom_capture_edit_delete_undo(qapp, tmp_path):
    import numpy as np
    from src.core.context import context
    from src.gui.rope_calibrator import RopeCalibratorWindow
    from src.navigation.routine import Routine

    preview_calls = {"start": 0, "stop": 0}
    routine = Routine("calib_test")
    routine.source_path = str(tmp_path / "calib_test.csv")
    context.routine = routine
    context.minimap_crop = np.zeros((200, 300, 3), dtype=np.uint8)
    context.set_ropes([])

    win = RopeCalibratorWindow(
        preview_starter=lambda: preview_calls.__setitem__("start", preview_calls["start"] + 1),
        preview_stopper=lambda: preview_calls.__setitem__("stop", preview_calls["stop"] + 1),
    )
    win.show()
    win.resize(980, 620)
    qapp.processEvents()
    assert preview_calls["start"] == 1

    # 1. Verify ZoomedMinimapCanvas coordinate roundtrip at 4x zoom
    win.canvas.set_zoom_preset(4.0)
    win.canvas._compute_geometry(300, 200)
    wx, wy = win.canvas.minimap_to_widget(150.0, 100.0)
    mx, my = win.canvas.widget_to_minimap(wx, wy)
    assert mx == pytest.approx(150.0)
    assert my == pytest.approx(100.0)

    # 2. Verify canvas creation + two-point live player capture
    win._on_canvas_create(80.0, 60.0, 140.0)
    assert len(context.ropes) == 1
    assert win.table.rowCount() == 1

    context.player_pos = (120.0, 210.0)
    assert win.capture_player_point() is None  # anchor point 1
    assert win._pending_anchor == (120.0, 210.0)

    context.player_pos = (120.4, 140.0)
    rope2 = win.capture_player_point()         # anchor point 2 completes rope
    assert rope2 is not None
    assert rope2.x == pytest.approx(120.2)
    assert rope2.y_top == pytest.approx(140.0)
    assert rope2.y_bottom == pytest.approx(210.0)
    assert len(context.ropes) == 2

    # 3. Verify deletion & Ctrl+Z undo restoration
    win._delete_selected()
    assert len(context.ropes) == 1
    assert win.undo() is True
    assert len(context.ropes) == 2

    # 4. Verify persistence on close & clean preview stop
    win.close()
    qapp.processEvents()
    assert preview_calls["stop"] == 1
    assert (tmp_path / "calib_test.ropes.yaml").exists()

    context.minimap_crop = None
    context.routine = None
    context.set_ropes([])


def test_feature_panel_hotkey_buttons_capture_sync_and_reset(qapp, tmp_path, monkeypatch):
    from src.core.config import config
    from src.gui.qt_compat import Qt

    try:
        from PyQt6.QtCore import QEvent
        from PyQt6.QtGui import QKeyEvent
    except ImportError:
        from PySide6.QtCore import QEvent
        from PySide6.QtGui import QKeyEvent

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)

    window = MainWindow()
    try:
        panel = window.feature_panel
        perc = window.perception_panel
        btn_atk = panel.get_hotkey_button("enable_dynamic_hunting")
        btn_sub = panel.get_hotkey_button("finisher_enabled")
        btn_hp = perc.get_hotkey_button("hp_enabled")
        btn_mp = perc.get_hotkey_button("mp_enabled")
        assert all(b is not None for b in (btn_atk, btn_sub, btn_hp, btn_mp))

        # 1. Start recording -> StrongFocus, Escape cancels cleanly -> NoFocus
        orig_hp = btn_hp.key_name
        btn_hp.click()
        qapp.processEvents()
        assert btn_hp.is_recording is True
        assert btn_hp.focusPolicy() == Qt.FocusPolicy.StrongFocus

        esc_ev = QKeyEvent(QEvent.Type.KeyPress, int(Qt.Key.Key_Escape), Qt.KeyboardModifier.NoModifier)
        btn_hp.keyPressEvent(esc_ev)
        assert btn_hp.is_recording is False
        assert btn_hp.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert btn_hp.key_name == orig_hp

        # 2. Capture letter 'x' on sub-attack finisher hotkey -> updates config immediately
        btn_sub.click()
        q_x = QKeyEvent(QEvent.Type.KeyPress, int(Qt.Key.Key_X), Qt.KeyboardModifier.NoModifier, "x")
        btn_sub.keyPressEvent(q_x)
        assert btn_sub.is_recording is False
        assert btn_sub.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert btn_sub.key_name == "x"
        assert "[X]" in btn_sub.text()
        assert config.get("keybindings.sub_attack") == "x"

        # 3. Capture Space key on HP potion hotkey -> canonical "space"
        btn_hp.click()
        q_sp = QKeyEvent(QEvent.Type.KeyPress, int(Qt.Key.Key_Space), Qt.KeyboardModifier.NoModifier, " ")
        btn_hp.keyPressEvent(q_sp)
        assert btn_hp.key_name == "space"
        assert "[Space]" in btn_hp.text()
        assert config.get("keybindings.potion_hp") == "space"

        # 4. Settings -> PerceptionSupplyPanel bidirectional sync
        config.set("keybindings.potion_mp", "h")
        window._on_settings_feedback("saved")
        assert btn_mp.key_name == "h"
        assert "[H]" in btn_mp.text()

        # 5. Reset button restores both toggles and hotkey bindings across both panels
        panel.btn_reset.click()
        qapp.processEvents()
        assert btn_sub.key_name == "c"
        assert config.get("keybindings.sub_attack") == "c"
        assert btn_hp.key_name == "page down"
    finally:
        window.close()
        config.switch_profile("mscw_modern", persist=False)


def test_perception_supply_panel_telemetry_and_nameplate_reidentify(qapp, tmp_path, monkeypatch):
    import numpy as np
    from src.core.config import config
    from src.core.context import context
    from src.engine import engine

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)

    reid_calls = []
    monkeypatch.setattr(engine, "reidentify_nameplate", lambda manual_name=None: reid_calls.append(manual_name))

    window = MainWindow()
    perc = window.perception_panel
    try:
        preview = np.full((22, 90, 3), 18, dtype=np.uint8)
        context.set_health(100.0, 100.0, 30.71, valid=True)
        context.set_health_numbers(344, 344, 463, 463, 527, 30.71)
        context.set_current_platform_bounds((20.0, 68.0, 58.0))
        context.set_nameplate_state("ShiftGolf", "auto", True, 0.94, preview)

        window._on_ui_tick()
        qapp.processEvents()

        assert perc.lbl_hp_val.text() == "344/344 (100.0%)"
        assert perc.lbl_mp_val.text() == "463/463 (100.0%)"
        assert perc.lbl_exp_val.text() == "527 (30.71%)"
        assert "20 .. 68" in perc.lbl_meta_platform.text()
        assert perc.edit_nameplate.text() == "ShiftGolf"
        assert not perc.lbl_name_preview.pixmap().isNull()

        # Click re-identify without editing name -> triggers fresh automatic scan (None)
        perc.btn_reidentify.click()
        assert reid_calls[-1] is None

        # User edits IGN in box and clicks re-identify -> passes edited IGN string
        perc.edit_nameplate.setText("NewIGN")
        perc._on_name_text_edited("NewIGN")
        perc.btn_reidentify.click()
        assert reid_calls[-1] == "NewIGN"
    finally:
        window.close()
        context.clear_health_numbers()
        context.set_current_platform_bounds(None)
        context.set_nameplate_state("", "unscanned", False, 0.0, None)


def test_log_panel_clear_and_debug_mode_split(qapp, tmp_path, monkeypatch):
    from src.core.config import config
    from src.core.context import DetectionBox, context

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)

    window = MainWindow()
    window.show()
    lp = window.log_panel
    try:
        # 1. Clear button empties log messages cleanly
        window._log("Test line 1")
        window._log("Test line 2")
        assert "Test line 2" in lp.log_view.toPlainText()
        lp.btn_clear.click()
        qapp.processEvents()
        assert lp.log_view.toPlainText() == ""

        # 2. Toggling Debug Mode reveals raw YOLO + Decision split views
        window.tabs.setCurrentWidget(lp)
        qapp.processEvents()
        assert lp.debug_splitter.isVisible() is False
        context.raw_yolo_detections = [
            DetectionBox("mob", 0.78, (100, 200, 140, 240), (120, 220), 50.0, status="detected", track_id=1),
            DetectionBox("mob", 0.28, (300, 200, 340, 240), (320, 220), 90.0, status="below_threshold", track_id=0),
        ]
        context.yolo_infer_ms = 11.4
        context.set_decision_analysis(
            {
                "patrol_mode": "generic",
                "execution_mode": "dry_run",
                "state": "patrol_right",
                "patrol_dir": "right",
                "facing": "right",
                "player_pos": [50.0, 58.0],
                "player_screen_pos": [600.0, 420.0],
                "platform_bounds": [20.0, 80.0, 58.0],
                "safe_bounds": [24.5, 75.5],
                "bounds_source": "minimap_terrain",
                "raw_candidate_count": 2,
                "valid_mob_count": 1,
                "in_reach_count": 0,
                "same_platform_count": 1,
                "selected_target": None,
                "skipped_mobs": [{"class_name": "mob", "confidence": 0.28, "reason": "below_threshold"}],
                "emitted_actions": ["[DRY-RUN] HOLD d (cruise)"],
                "summary": "mode=generic/DRY state=patrol_right",
            }
        )

        lp.btn_debug_mode.click()
        qapp.processEvents()
        assert lp.debug_splitter.isVisible() is True
        assert lp.yolo_table.rowCount() == 2
        assert lp.yolo_table.item(1, 3).text() == "below_threshold"
        assert "patrol_right" in lp.decision_view.toPlainText()

        # Multiple UI ticks with identical state must not spam duplicate transition lines
        before_cnt = lp.log_view.document().blockCount()
        lp.refresh_debug_views()
        lp.refresh_debug_views()
        assert lp.log_view.document().blockCount() == before_cnt
    finally:
        window.close()
        context.raw_yolo_detections = []
        context.yolo_infer_ms = 0.0
        context.set_decision_analysis({})


def test_yolo_threshold_slider_auto_loot_and_lie_detector_ui(qapp, tmp_path, monkeypatch):
    from src.core.config import config

    user_cfg_file = tmp_path / "config_user.yaml"
    monkeypatch.setattr(config, "user_path", str(user_cfg_file))
    config.switch_profile("mscw_modern", persist=True)
    legacy_paths = {
        "vision.detection.partition_enabled": True,
        "vision.detection.far_confidence_threshold": 0.82,
    }
    assert config.save_user_overrides(legacy_paths)

    window = MainWindow()
    panel = window.feature_panel
    perc = window.perception_panel
    try:
        setting_paths = {entry.key_path for entry in window.settings_widget._field_entries}
        assert setting_paths.isdisjoint(legacy_paths)
        assert "vision.detection.confidence_threshold" in setting_paths
        # 1. Lie Detector moved to Safety group; Rune Solver removed from Perception group
        assert perc.get_checkbox("rune_solver") is None
        cb_lie = panel.get_checkbox("lie_detector")
        cb_loot = panel.get_checkbox("auto_loot")
        btn_loot = panel.get_hotkey_button("auto_loot")
        assert cb_lie is not None and cb_loot is not None and btn_loot is not None
        assert cb_lie.isChecked() is True
        assert cb_loot.isChecked() is False
        assert btn_loot.key_name == "z"

        cb_lie.setChecked(False)
        cb_loot.setChecked(True)
        qapp.processEvents()
        assert config.get("safety.lie_detector.enabled") is False
        assert config.get("combat.auto_loot.enabled") is True

        # 2. YOLO slider lowers confidence + tracks downward & persists across reload
        assert perc.slider_yolo_conf.value() == 55
        assert perc.lbl_yolo_conf_val.text() == "0.55"

        perc.slider_yolo_conf.setValue(20)
        qapp.processEvents()
        assert perc.lbl_yolo_conf_val.text() == "0.20"
        assert config.get("vision.detection.confidence_threshold") == pytest.approx(0.20)
        assert config.get("vision.detection.track_keep_confidence") == pytest.approx(0.20)
        assert config.get("vision.detection.candidate_confidence_threshold") == pytest.approx(0.20)

        config.reload()
        assert config.get("vision.detection.confidence_threshold") == pytest.approx(0.20)
        assert config.get("safety.lie_detector.enabled") is False
        assert config.get("combat.auto_loot.enabled") is True

        # 3. Raising slider back restores baseline hysteresis/candidate thresholds (0.30 / 0.25)
        perc.slider_yolo_conf.setValue(65)
        qapp.processEvents()
        assert config.get("vision.detection.confidence_threshold") == pytest.approx(0.65)
        assert config.get("vision.detection.track_keep_confidence") == pytest.approx(0.30)
        assert config.get("vision.detection.candidate_confidence_threshold") == pytest.approx(0.25)

        # 3b. HP/MP threshold sliders and Perception FPS slider (capped <= 60)
        assert perc.slider_hp_threshold.value() == 65
        assert perc.lbl_hp_threshold_pct.text() == "65%"
        assert perc.slider_mp_threshold.value() == 40
        assert perc.lbl_mp_threshold_pct.text() == "40%"
        assert perc.slider_perception_fps.maximum() == 60
        assert perc.slider_perception_fps.value() == 15
        assert perc.lbl_perception_fps_val.text() == "15 FPS"

        perc.slider_hp_threshold.setValue(50)
        perc.slider_mp_threshold.setValue(35)
        perc.slider_perception_fps.setValue(45)
        qapp.processEvents()
        assert perc.lbl_hp_threshold_pct.text() == "50%"
        assert perc.lbl_mp_threshold_pct.text() == "35%"
        assert perc.lbl_perception_fps_val.text() == "45 FPS"
        assert config.get("safety.health_monitor.hp_threshold") == pytest.approx(50)
        assert config.get("safety.health_monitor.mp_threshold") == pytest.approx(35)
        assert config.get("vision.perception_fps_limit") == 45

        # 4. Reset defaults restores all toggles, potion sliders, perception FPS, and YOLO thresholds cleanly
        panel.btn_reset.click()
        qapp.processEvents()
        assert cb_lie.isChecked() is True
        assert cb_loot.isChecked() is False
        assert perc.slider_hp_threshold.value() == 65
        assert perc.lbl_hp_threshold_pct.text() == "65%"
        assert perc.slider_mp_threshold.value() == 40
        assert perc.lbl_mp_threshold_pct.text() == "40%"
        assert perc.slider_yolo_conf.value() == 55
        assert perc.slider_perception_fps.value() == 15
        assert perc.lbl_perception_fps_val.text() == "15 FPS"
        assert config.get("vision.detection.confidence_threshold") == pytest.approx(0.55)
        assert config.get("vision.perception_fps_limit") == 15
    finally:
        window.close()
        config.switch_profile("mscw_modern", persist=False)


def test_facing_and_map_cache_controls_ui_and_canvas(qapp, tmp_path, monkeypatch):
    import numpy as np
    from src.core.config import config
    from src.core.context import context
    from src.engine import engine

    user_cfg_file = tmp_path / "config_user.yaml"
    monkeypatch.setattr(config, "user_path", str(user_cfg_file))
    config.switch_profile("mscw_modern", persist=True)

    def _fake_toggle_safe(is_safe=None):
        new_val = (not bool(context.minimap_is_safe_zone)) if is_safe is None else bool(is_safe)
        context.set_minimap_map_state(
            context.minimap_map_id,
            context.minimap_platforms,
            new_val,
            "safe_zone" if new_val else "cached",
        )
        return True

    rescan_calls = []
    monkeypatch.setattr(engine, "toggle_current_map_safe_zone", _fake_toggle_safe)
    monkeypatch.setattr(engine, "rescan_current_map", lambda: rescan_calls.append(True))

    window = MainWindow()
    perc = window.perception_panel
    canvas = window.canvas
    try:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        context.latest_frame = frame
        context.latest_frame_seq += 1
        context.minimap_rect = (10, 10, 180, 120)
        context.minimap_content_bounds = (10, 24, 160, 88)
        context.set_player_pos(75.0, 62.0)
        context.set_player_screen_pos(320.0, 260.0)
        context.set_facing("left", source="visual", confidence=0.87)
        context.set_minimap_map_state(
            "map_180x120_demo",
            [
                {"id": "plat_0", "kind": "flat", "left_x": 20.0, "right_x": 120.0, "y_min": 50.0, "y_max": 50.0, "points": [[20.0, 50.0], [120.0, 50.0]]},
                {"id": "plat_1", "kind": "slope", "left_x": 40.0, "right_x": 110.0, "y_min": 70.0, "y_max": 90.0, "points": [[40.0, 70.0], [110.0, 90.0]]},
            ],
            is_safe_zone=False,
            scan_status="cached",
        )
        perc.refresh_live_state()
        canvas.resize(640, 480)
        canvas.grab()
        qapp.processEvents()

        assert "87%" in perc.lbl_meta_facing.text()
        assert "map_180x120_demo" in perc.lbl_meta_map.text()
        assert canvas._cached_pixmap is not None
        sig_left = canvas._cached_sig

        # Switching facing direction invalidates DebugCanvas paint cache cleanly
        context.set_facing("right", source="visual", confidence=0.92)
        canvas.grab()
        qapp.processEvents()
        assert canvas._cached_sig != sig_left

        # Safe zone & rescan buttons dispatch through MainWindow/Engine cleanly
        sz_events = []
        rescan_events = []
        perc.safe_zone_toggled.connect(lambda flag: sz_events.append(bool(flag)))
        perc.map_rescan_requested.connect(lambda: rescan_events.append(True))

        perc.btn_toggle_safe_zone.click()
        qapp.processEvents()
        assert sz_events == [True]
        assert context.minimap_is_safe_zone is True

        perc.btn_rescan_map.click()
        qapp.processEvents()
        assert rescan_events == [True]
        assert rescan_calls == [True]
    finally:
        context.latest_frame = None
        context.minimap_rect = (0, 0, 0, 0)
        context.set_facing(None)
        context.set_minimap_map_state("", [], False, "idle")
        context.set_current_platform_bounds(None)
        window.close()
        config.switch_profile("mscw_modern", persist=False)


def test_buff_schedule_editor_crud(qapp, tmp_path, monkeypatch):
    from src.core.config import config
    from src.core.context import context
    from src.core.i18n import i18n
    from src.engine import engine

    user_cfg_file = tmp_path / "config_user.yaml"
    monkeypatch.setattr(config, "user_path", str(user_cfg_file))
    config.switch_profile("mscw_modern", persist=True)
    config.set("combat.buff_scheduler.entries", [])

    pressed_keys = []
    monkeypatch.setattr(engine.input_ctrl, "press", lambda k, down_time=None: pressed_keys.append(k))

    window = MainWindow()
    ed = window.buff_editor
    prev_job = config.get("combat.active_job", "beginner")
    prev_lang = i18n.current_language
    try:
        i18n.set_language("zh_CN")
        # 1. Add custom buff & edit duration / CD / hotkey -> persists per profile
        ed.btn_add.click()
        qapp.processEvents()
        assert ed.table.rowCount() == 1
        assert len(config.get("combat.buff_scheduler.entries", [])) == 1

        ed.table.selectRow(0)
        entry_id = ed._entries[0].id
        ed._on_row_hotkey_changed(entry_id, "4")
        ed._entries[0].name = "Rage"
        ed._entries[0].duration_sec = 120.0
        ed._entries[0].cooldown_sec = 5.0
        ed._persist_entries()
        qapp.processEvents()

        # Reload verifies YAML persistence & profile isolation
        config.switch_profile("classic_cn", persist=True)
        ed.reload_from_config()
        assert ed.table.rowCount() == 0
        config.switch_profile("mscw_modern", persist=True)
        ed.reload_from_config()
        assert ed.table.rowCount() == 1
        assert ed._entries[0].hotkey == "4"
        assert ed._entries[0].name == "Rage"

        # 2. Import job presets (`assassin` -> Haste) & Trigger All Enabled Buffs (staggered)
        engine.load_job("assassin")
        ed.btn_import.click()
        qapp.processEvents()
        assert ed.table.rowCount() == 2
        assert any(e.preset_key == "haste" for e in ed._entries)

        # Configure second buff enabled with hotkey "5" and a third disabled buff with hotkey "6"
        ed._entries[1].hotkey = "5"
        ed._entries[1].enabled = True
        ed._persist_entries()
        ed.btn_add.click()
        ed._entries[2].hotkey = "6"
        ed._entries[2].enabled = False
        ed._persist_entries()
        ed.spin_cast_interval.setValue(80)
        qapp.processEvents()

        assert "立即触发" in ed.btn_test.text()
        assert "[F8]" in ed.btn_test.text()

        pressed_keys.clear()
        ed.btn_test.click()
        qapp.processEvents()
        assert "4" in pressed_keys
        # Wait briefly for staggered background cast of the 2nd enabled buff ("5"); disabled ("6") must not fire
        import time as _time
        deadline = _time.monotonic() + 1.0
        while "5" not in pressed_keys and _time.monotonic() < deadline:
            _time.sleep(0.02)
        assert "5" in pressed_keys
        assert "6" not in pressed_keys

        # Remove the extra test row before continuing move/delete assertions
        ed.table.selectRow(2)
        ed.btn_delete.click()
        assert ed.table.rowCount() == 2

        ed.btn_reset_timers.click()
        qapp.processEvents()
        assert ed._entries[0].id not in ed._get_scheduler()._last_casts

        # Move down / Delete row
        first_id = ed._entries[0].id
        ed.table.selectRow(0)
        ed.btn_down.click()
        assert ed._entries[1].id == first_id
        ed.table.selectRow(1)
        ed.btn_delete.click()
        assert ed.table.rowCount() == 1

        # 3. Master toggle warning appears cleanly when combat.buffs_enabled == False
        cb_buffs = window.feature_panel.get_checkbox("buffs_enabled")
        assert cb_buffs is not None
        cb_buffs.setChecked(False)
        qapp.processEvents()
        assert ed.lbl_master_warn.isVisibleTo(ed) is True
        cb_buffs.setChecked(True)
        qapp.processEvents()
        assert ed.lbl_master_warn.isVisible() is False

        # 4. Translated hotkey labels
        i18n.set_language("en_US")
        qapp.processEvents()
        assert "[F11]" in window.btn_capture.text()
        assert "[Ins]" in window.btn_run_pause.text()
        assert "Trigger Now" in ed.btn_test.text()
        assert "[F8]" in ed.btn_test.text()

    finally:
        i18n.set_language(prev_lang)
        context.is_running = False
        engine.load_job(str(prev_job))
        config.set("combat.buff_scheduler.entries", [])
        window.close()
        config.switch_profile("mscw_modern", persist=False)


@pytest.mark.windows
def test_main_window_global_hotkey_polling(qapp, tmp_path, monkeypatch):
    from src.core.config import config
    from src.core.context import context
    from src.engine import engine
    from src.gui.hotkey_button import HotkeyButton
    from src.input.windows import key_name_to_vk
    from src.safety.focus_guard import FocusGuard

    prev_profile = config.get("active_profile")
    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    config.set("combat.buffs_enabled", True)
    config.set("safety.focus_guard.enabled", True)
    config.set("combat.buff_scheduler.entries", [
        {"id": "test_buff", "name": "Test Buff", "hotkey": "5", "enabled": True},
    ])

    pressed_keys = []
    toggle_calls = []
    monkeypatch.setattr(engine.input_ctrl, "press", lambda key, down_time=None: pressed_keys.append(key))
    monkeypatch.setattr(engine, "toggle_capture", lambda: toggle_calls.append("capture"))
    monkeypatch.setattr(engine, "toggle_run_pause", lambda: toggle_calls.append("run"))

    window = MainWindow()
    ed = window.buff_editor
    try:
        f11_vk = key_name_to_vk("f11")
        ins_vk = key_name_to_vk("insert")
        f8_vk = key_name_to_vk("f8")
        down_set = set()
        game_focused = [False]

        def _check(vk: int) -> bool:
            return vk in down_set

        # F8 must NOT trigger when target game window is unfocused
        pressed_keys.clear()
        down_set.add(f8_vk)
        window._poll_global_hotkeys(vk_pressed_fn=_check, focus_checker=lambda: game_focused[0])
        down_set.clear()
        window._poll_global_hotkeys(vk_pressed_fn=_check, focus_checker=lambda: game_focused[0])
        assert pressed_keys == []

        # F8 triggers enabled buffs on rising edge when target game window IS focused
        game_focused[0] = True
        down_set.add(f8_vk)
        window._poll_global_hotkeys(vk_pressed_fn=_check, focus_checker=lambda: game_focused[0])
        window._poll_global_hotkeys(vk_pressed_fn=_check, focus_checker=lambda: game_focused[0])
        down_set.clear()
        window._poll_global_hotkeys(vk_pressed_fn=_check, focus_checker=lambda: game_focused[0])
        assert "5" in pressed_keys
        ed._get_scheduler().cancel_manual_trigger()

        # Rising edge fires once per press (holding keeps edge suppressed)
        down_set.add(f11_vk)
        window._poll_global_hotkeys(vk_pressed_fn=_check)
        window._poll_global_hotkeys(vk_pressed_fn=_check)
        down_set.clear()
        window._poll_global_hotkeys(vk_pressed_fn=_check)
        assert toggle_calls == ["capture"]

        down_set.add(ins_vk)
        window._poll_global_hotkeys(vk_pressed_fn=_check)
        down_set.clear()
        window._poll_global_hotkeys(vk_pressed_fn=_check)
        assert toggle_calls == ["capture", "run"]

        # Suppress while a HotkeyButton is recording
        hk_btn = window.feature_panel.get_hotkey_button("enable_dynamic_hunting")
        assert isinstance(hk_btn, HotkeyButton)
        hk_btn.start_recording()
        down_set.add(f11_vk)
        window._poll_global_hotkeys(vk_pressed_fn=_check)
        assert toggle_calls == ["capture", "run"]
        hk_btn.stop_recording()
        down_set.clear()
        window._poll_global_hotkeys(vk_pressed_fn=_check)

        # Deduplicate start_stop if configured equal to FocusGuard pause_hotkey while guard is active
        config.set("keybindings.start_stop", "f9")
        f9_vk = key_name_to_vk("f9")
        context.is_running = True
        engine.focus_guard = FocusGuard(target_hwnd=123, sound_feedback=False)
        down_set.add(f9_vk)
        window._poll_global_hotkeys(vk_pressed_fn=_check)
        assert toggle_calls == ["capture", "run"]
    finally:
        context.is_running = False
        engine.focus_guard = None
        window.close()
        config.switch_profile(prev_profile, persist=False)


@pytest.mark.windows
def test_buff_editor_cast_interval_and_standalone_buff_app(qapp, tmp_path, monkeypatch):
    from src.buff_app import BuffTimerMainWindow, StandaloneBuffRunner
    from src.core.config import config
    from src.gui.qt_compat import Qt
    from src.input.base import BaseInput

    class _MockInput(BaseInput):
        def __init__(self) -> None:
            self.actions: list[tuple[str, str]] = []

        def key_down(self, key: str) -> None:
            if not self.is_input_blocked():
                self.actions.append(("down", key))

        def key_up(self, key: str) -> None:
            self.actions.append(("up", key))

        def press(self, key: str, down_time=None) -> None:
            if not self.is_input_blocked():
                self.actions.append(("press", key))

        def click(self, target, button="left") -> None:
            pass

        def release_all(self) -> None:
            self.actions.append(("release_all", ""))

    user_cfg = tmp_path / "config_user.yaml"
    monkeypatch.setattr(config, "user_path", str(user_cfg))
    config.switch_profile("mscw_modern", persist=True)

    mock_in = _MockInput()
    runner = StandaloneBuffRunner(input_ctrl=mock_in, hwnd_resolver=lambda: 0)
    win = BuffTimerMainWindow(runner=runner)
    try:
        # 1. Dynamic cast interval & focus settle spinboxes default cleanly (800ms / 1000ms) & persist
        assert win.buff_editor.spin_cast_interval.value() == 800
        assert win.buff_editor.spin_focus_delay.value() == 1000
        win.buff_editor.spin_cast_interval.setValue(950)
        win.buff_editor.spin_focus_delay.setValue(1250)
        qapp.processEvents()
        assert config.get("combat.buff_scheduler.cast_interval_ms") == 950
        assert config.get("combat.buff_scheduler.focus_delay_ms") == 1250

        # 2. Job preset selector loads CommandBook & imports presets independently of main engine
        idx_ass = win.combo_job.findData("assassin")
        assert idx_ass >= 0
        win.combo_job.setCurrentIndex(idx_ass)
        qapp.processEvents()
        win.buff_editor.btn_import.click()
        qapp.processEvents()
        assert len(runner.scheduler.get_entries()) >= 1

        # 3. Switching profiles shares & isolates Profile configs identically to main MSAP
        idx_cn = win.combo_profile.findData("classic_cn")
        assert idx_cn >= 0
        win.combo_profile.setCurrentIndex(idx_cn)
        qapp.processEvents()
        assert config.get("active_profile") == "classic_cn"
        assert runner.scheduler.get_entries() == []

        idx_mod = win.combo_profile.findData("mscw_modern")
        win.combo_profile.setCurrentIndex(idx_mod)
        qapp.processEvents()
        assert len(runner.scheduler.get_entries()) >= 1

        # 4. Compact option checkboxes (Always on Top, Focus Guard, Master Auto-Cast)
        win.cb_always_on_top.setChecked(True)
        qapp.processEvents()
        assert bool(win.windowFlags() & Qt.WindowType.WindowStaysOnTopHint) is True

        win.cb_focus_guard.setChecked(True)
        win.cb_master_enable.setChecked(True)
        qapp.processEvents()
        assert config.get("safety.focus_guard.enabled") is True
        assert config.get("combat.buffs_enabled") is True

        # 4b. Standalone BuffApp shares [F8] Trigger Now button and game-focused F8 hotkey
        from src.input.windows import key_name_to_vk

        assert "[F8]" in win.buff_editor.btn_test.text()
        standalone_presses = []
        monkeypatch.setattr(runner.input_ctrl, "press", lambda k: standalone_presses.append(k))
        entries = runner.scheduler.get_entries()
        entries[0].hotkey = "7"
        entries[0].enabled = True
        runner.scheduler.save_entries(entries)
        win.buff_editor.reload_from_config()

        f8_vk = key_name_to_vk("f8")
        down_f8 = {f8_vk}
        win._poll_global_hotkey(vk_pressed_fn=lambda vk: vk in down_f8, focus_checker=lambda: False)
        win._poll_global_hotkey(vk_pressed_fn=lambda vk: False, focus_checker=lambda: False)
        assert standalone_presses == []

        win._poll_global_hotkey(vk_pressed_fn=lambda vk: vk in down_f8, focus_checker=lambda: True)
        win._poll_global_hotkey(vk_pressed_fn=lambda vk: False, focus_checker=lambda: True)
        assert standalone_presses == ["7"]

        # 5. Start/Stop runner & focus-loss blocking without stopping runner state
        win.btn_start_stop.click()
        qapp.processEvents()
        assert runner.is_running is True

        runner._on_focus_block_changed(True)
        win._sync_live_status()
        assert runner.is_input_blocked() is True
        assert runner.is_running is True

        runner._on_focus_block_changed(False)
        win._sync_live_status()
        assert runner.is_input_blocked() is False
        assert runner.is_running is True

        # 6. Live focus settle countdown banner displays clearly in both Standalone & MainWindow status
        from src.safety.focus_guard import FocusSettleSnapshot

        settle_snap = FocusSettleSnapshot(
            has_target=True,
            is_focused=True,
            focused_elapsed_sec=0.5,
            required_delay_sec=1.25,
            remaining_sec=0.75,
            ready=False,
            reason="settling",
        )
        monkeypatch.setattr(runner, "get_focus_settle_snapshot", lambda: settle_snap)
        win._sync_live_status()
        assert f"{settle_snap.remaining_sec:.1f}s" in win.lbl_runner_banner.text()

    finally:
        win.close()
        assert runner.is_running is False
        config.set("combat.buff_scheduler.entries", [])
        config.set("combat.buff_scheduler.focus_delay_ms", 1000)
        config.switch_profile("mscw_modern", persist=False)


def test_main_window_focus_delay_and_countdown(qapp, tmp_path, monkeypatch):
    from src.core.config import config
    from src.core.context import context

    prev_profile = config.get("active_profile")
    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    win = MainWindow()
    try:
        win.buff_editor.spin_focus_delay.setValue(1250)
        assert config.get("combat.buff_scheduler.focus_delay_ms") == 1250
        context.is_running = True
        context.is_paused = False
        context.set_focus_input_blocked(True)
        context.set_buff_focus_state(True, reason="settling", remaining_sec=0.75)
        status = win._format_running_focus_status()
        assert "0.8s" in status or "0.7s" in status
    finally:
        context.is_running = False
        context.set_focus_input_blocked(False)
        context.set_buff_focus_state(False, reason="ready", remaining_sec=0.0)
        win.close()
        config.switch_profile(prev_profile, persist=False)


def _find_sub_min_css_fonts(text: str, min_px: int) -> list[str]:
    import re

    violations: list[str] = []
    min_pt = min_px * 0.75
    css_pat = re.compile(
        r"(?:font-size\s*:|\bfont\s*:\s*(?:bold|italic|\s)*)(\d+(?:\.\d+)?)\s*(px|pt)",
        re.IGNORECASE,
    )
    for m in css_pat.finditer(text):
        val = float(m.group(1))
        unit = m.group(2).lower()
        if (unit == "px" and val < min_px) or (unit == "pt" and val < min_pt):
            violations.append(m.group(0).strip())
    return violations


def _scan_src_font_violations(min_px: int) -> list[str]:
    import ast
    import pathlib

    src_root = pathlib.Path(__file__).resolve().parents[1] / "src"
    theme_path = (src_root / "gui" / "theme.py").resolve()
    violations: list[str] = []

    for py_path in sorted(src_root.rglob("*.py")):
        source = py_path.read_text(encoding="utf-8")
        rel = py_path.relative_to(src_root.parent).as_posix()
        for hit in _find_sub_min_css_fonts(source, min_px):
            violations.append(f"{rel}: CSS '{hit}' < {min_px}px")

        tree = ast.parse(source, filename=rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func_name = ""
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr

            if func_name == "QFont" and py_path.resolve() != theme_path:
                violations.append(f"{rel}:{node.lineno}: use make_ui_font() instead of raw QFont()")
            elif func_name == "make_ui_font":
                size_node = None
                if len(node.args) >= 2:
                    size_node = node.args[1]
                for kw in node.keywords:
                    if kw.arg == "pixel_size":
                        size_node = kw.value
                if isinstance(size_node, ast.Constant) and isinstance(size_node.value, (int, float)):
                    if float(size_node.value) < min_px:
                        violations.append(f"{rel}:{node.lineno}: make_ui_font(..., {size_node.value}) < {min_px}px")
            elif func_name == "setPixelSize" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, (int, float)) and float(arg0.value) < min_px:
                    violations.append(f"{rel}:{node.lineno}: setPixelSize({arg0.value}) < {min_px}px")
            elif func_name in ("setPointSize", "setPointSizeF") and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, (int, float)) and float(arg0.value) < (min_px * 0.75):
                    violations.append(f"{rel}:{node.lineno}: {func_name}({arg0.value}) < {min_px}px")

    return violations


def test_theme_and_source_fonts_at_least_12px(qapp):
    from src.gui.theme import MIN_UI_FONT_PX, apply_dark_theme, clamp_font_px, make_ui_font

    assert MIN_UI_FONT_PX == 12
    assert clamp_font_px(8) == 12
    assert clamp_font_px(14) == 14
    assert make_ui_font("Segoe UI", 9).pixelSize() == 12

    apply_dark_theme(qapp)
    assert qapp.font().pixelSize() >= MIN_UI_FONT_PX
    assert _find_sub_min_css_fonts(qapp.styleSheet(), MIN_UI_FONT_PX) == []

    # 1. Static source check across src/**/*.py
    src_violations = _scan_src_font_violations(MIN_UI_FONT_PX)
    assert src_violations == [], f"Found UI font violations below {MIN_UI_FONT_PX}px:\n" + "\n".join(src_violations)


@pytest.mark.parametrize(
    "window_kind",
    ["main", pytest.param("standalone_buff", marks=pytest.mark.windows)],
)
def test_window_fonts_at_least_12px(window_kind, qapp, tmp_path, monkeypatch):
    from src.core.config import config
    from src.gui.qt_compat import QWidget
    from src.gui.theme import MIN_UI_FONT_PX, apply_dark_theme

    apply_dark_theme(qapp)
    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user_font_guard.yaml"))
    if window_kind == "main":
        win = MainWindow()
    else:
        from src.buff_app import BuffTimerMainWindow

        win = BuffTimerMainWindow()
    try:
        for widget in [win, *win.findChildren(QWidget)]:
            qss = widget.styleSheet() or ""
            css_bad = _find_sub_min_css_fonts(qss, MIN_UI_FONT_PX)
            assert css_bad == [], (
                f"{win.__class__.__name__}.{widget.objectName() or widget.__class__.__name__} "
                f"has sub-12px CSS: {css_bad}"
            )
            f = widget.font()
            px = f.pixelSize()
            if px > 0:
                assert px >= MIN_UI_FONT_PX, (
                    f"{widget.__class__.__name__} font pixelSize={px} < {MIN_UI_FONT_PX}"
                )
            else:
                assert f.pointSizeF() >= (MIN_UI_FONT_PX * 0.75), (
                    f"{widget.__class__.__name__} font pointSizeF={f.pointSizeF()} < 9pt"
                )
    finally:
        win.close()
