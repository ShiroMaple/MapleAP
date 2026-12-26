"""Exercise the engine capture-only entry point without a game window."""

from types import SimpleNamespace

import numpy as np

from src.core.context import AppContext
from src.decision.battle_map import BattleMapController
from src.decision.resources import Inventory
from src.engine import MSAPEngine
from src.navigation import Point, Routine


def test_capture_only_loop_publishes_preview_without_dispatching_input(monkeypatch):
    import src.engine as engine_module

    context = AppContext()
    context.is_capturing = True
    context.routine = Routine("test-routine")
    context.routine.append(Point(12, 5))
    context.set_minimap_map_state("test-battle-map", [], False, "scanned")
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    context.update_frame(frame, {"left": 0, "top": 0, "width": 32, "height": 32})
    assert context.capture_time(frame, context.latest_frame_seq) is not None
    assert context.capture_time(frame.copy(), context.latest_frame_seq) is None

    settings = {
        "navigation.decision_preview.enabled": True,
        "navigation.decision_preview": {"battle_map_id": "test-battle-map"},
        "navigation.patrol_mode": "routine",
    }
    original_get = engine_module.config.get
    monkeypatch.setattr(engine_module.config, "get", lambda key, default=None: settings.get(key, original_get(key, default)))
    monkeypatch.setattr(engine_module, "context", context)

    def analyze(_frame):
        context.set_health(35, 80)

    stock_observations = []
    engine = SimpleNamespace(
        _decision_preview=BattleMapController(),
        _potion_stock=SimpleNamespace(observe=lambda _frame, **kwargs: stock_observations.append(kwargs)),
        _get_perception_period=lambda: 0.05,
        minimap_tracker=SimpleNamespace(update=lambda _: ((1, 5), [])),
        health_reader=SimpleNamespace(analyze=analyze, get_cached_boxes=lambda: ()),
        player_tracker=SimpleNamespace(update=lambda *args, **kwargs: None),
        detector=SimpleNamespace(detect=lambda _: None),
        navigator=SimpleNamespace(analyze_dry_run=lambda: {"state": "existing_state", "selected_target": None}),
    )
    engine._decision_evidence = lambda *args: MSAPEngine._decision_evidence(engine, *args)
    engine._update_decision_preview = lambda *args: MSAPEngine._update_decision_preview(engine, *args)

    MSAPEngine._update_perception(engine, frame, frame_seq=context.latest_frame_seq)

    analysis = context.get_decision_analysis()
    assert analysis["state"] == "existing_state"
    assert analysis["grinding_preview"] == {
        "waypoint": 1,
        "map_id": "test-battle-map",
        "action": "potion",
        "reason": "potion_due",
        "potion": "hp",
        "inventory": None,
        "recovery_attempts": 0,
    }
    assert context.routine.index == 0

    settings["navigation.decision_preview.enabled"] = False
    settings["vision.potion_stock"] = {"fixture": "verified"}
    settings["keybindings.potion_hp"] = "shift"
    settings["keybindings.potion_mp"] = "end"
    MSAPEngine._update_perception(engine, frame, frame_seq=context.latest_frame_seq)
    assert stock_observations[-1]["settings"] == settings["vision.potion_stock"]
    assert stock_observations[-1]["potion_keys"] == ("shift", "end")


def test_supply_panel_shows_confirmed_stock_and_clears_unknown_stock(qapp, monkeypatch):
    import src.gui.perception_supply_panel as panel_module

    get = panel_module.config.get
    monkeypatch.setattr(
        panel_module.config, "get",
        lambda key, default=None: {"fixture": "verified"} if key == "vision.potion_stock" else get(key, default),
    )
    engine = SimpleNamespace(stock=Inventory(1.0, hp=33, mp=38))
    engine.current_potion_stock = lambda: engine.stock
    widget = panel_module.PerceptionSupplyPanel(engine_ref=engine)
    try:
        assert "33" in widget.lbl_potion_stock.text()
        assert "38" in widget.lbl_potion_stock.text()
        engine.stock = None
        widget.refresh_live_state()
        assert "33" not in widget.lbl_potion_stock.text()
        assert "38" not in widget.lbl_potion_stock.text()
    finally:
        widget.cleanup()
        widget.close()


def test_debug_panel_renders_proposed_action_and_explicit_inventory_status(monkeypatch):
    import src.gui.log_panel as panel_module
    from src.gui.qt_compat import QApplication

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    context = AppContext()
    context.set_decision_analysis({
        "grinding_preview": {
            "waypoint": 2,
            "map_id": "test-battle-map",
            "action": "potion",
            "reason": "potion_due",
            "potion": "hp",
            "inventory": None,
            "recovery_attempts": 0,
        },
    })
    monkeypatch.setattr(panel_module, "context", context)
    widget = panel_module.LogDebugWidget()
    try:
        widget.btn_debug_mode.setChecked(True)
        widget.refresh_debug_views()
        app.processEvents()
        output = widget.decision_view.toPlainText()
        assert "read-only" in output
        assert "test-battle-map | Waypoint: 2" in output
        assert "Action: potion | Reason: potion_due" in output
        assert "Stock: unobserved" in output
    finally:
        widget.cleanup()
        widget.close()


def test_debug_panel_exports_raw_capture_without_resize_or_overlay(qapp, monkeypatch, tmp_path):
    import cv2
    import src.gui.log_panel as panel_module

    context = AppContext()
    frame = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    context.update_frame(frame, {"left": 0, "top": 0, "width": 5, "height": 4})
    path = tmp_path / "raw-capture.png"
    monkeypatch.setattr(panel_module, "context", context)
    monkeypatch.setattr(panel_module.QFileDialog, "getSaveFileName", lambda *_: (str(path), "PNG"))
    widget = panel_module.LogDebugWidget()
    try:
        widget.btn_save_frame.click()
        np.testing.assert_array_equal(cv2.imread(str(path)), frame)
        assert path.name in widget.log_view.toPlainText()
    finally:
        widget.cleanup()
        widget.close()
