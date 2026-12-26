"""Exercise the trial controller with fake actions and confirmed observations."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.context import AppContext, DetectionBox
from src.decision.resources import Inventory
from src.engine import MSAPEngine
from src.navigation import Point, Routine


@pytest.mark.parametrize("trial", [False, True])
def test_engine_runtime_limit_stops_a_focus_blocked_session(monkeypatch, trial):
    import src.engine as engine_module
    import src.safety.session as session_module

    engine = MSAPEngine()
    context = AppContext()
    context.is_running = context.is_capturing = context.focus_input_blocked = True
    context.start_time = 100.0
    engine._grinding_trial = trial
    engine._is_active = engine._capture_requested = True
    monkeypatch.setattr(engine_module, "context", context)
    monkeypatch.setattr(session_module, "context", context)
    monkeypatch.setattr(session_module, "time", SimpleNamespace(time=lambda: 341.0))
    get = engine_module.config.get
    monkeypatch.setattr(
        engine_module.config, "get",
        lambda key, default=None: 4 / 60 if key == "safety.session.max_runtime_hours" else get(key, default),
    )
    monkeypatch.setattr(engine, "_sync_focus_guard_state", lambda: True)
    monkeypatch.setattr(engine, "_update_buff_focus_gate", lambda: None)
    preview = []
    releases = []
    monkeypatch.setattr(engine, "_ensure_preview_thread", lambda: preview.append(True))
    monkeypatch.setattr(engine.input_ctrl, "release_all", lambda: releases.append(True))

    engine._main_loop()

    assert releases
    assert not context.is_running
    assert context.is_capturing
    assert preview == [True]


@pytest.mark.parametrize("trial", [False, True])
def test_engine_loop_failure_stops_automation_and_releases_keys(monkeypatch, caplog, trial):
    import src.engine as engine_module

    engine = MSAPEngine()
    context = AppContext()
    context.is_running = True
    engine._grinding_trial = trial
    engine._is_active = True
    monkeypatch.setattr(engine_module, "context", context)
    monkeypatch.setattr(engine.capturer, "stop", lambda: None)
    releases = []
    monkeypatch.setattr(engine.input_ctrl, "release_all", lambda: releases.append(True))

    def fail():
        raise RuntimeError("loop failed")

    monkeypatch.setattr(engine, "_sync_focus_guard_state", fail)
    engine._main_loop()

    assert releases
    assert not context.is_running
    assert not engine._is_active
    assert "stopped after an execution error" in caplog.text
    assert "RuntimeError: loop failed" in caplog.text


def test_stopping_capture_ends_trial_and_releases_keys(monkeypatch):
    import src.engine as engine_module

    engine = MSAPEngine()
    context = AppContext()
    context.is_running = context.is_capturing = True
    engine._grinding_trial = engine._is_active = engine._capture_requested = True
    monkeypatch.setattr(engine_module, "context", context)

    releases = []
    monkeypatch.setattr(engine.input_ctrl, "release_all", lambda: releases.append(True))
    monkeypatch.setattr(engine.capturer, "stop", lambda: None)

    engine.stop_capture()

    assert releases
    assert not engine._is_active
    assert not context.is_running
    assert not context.is_capturing


def test_trial_dispatches_navigation_and_combat_exclusively_and_releases_on_focus_loss(monkeypatch, caplog):
    import src.engine as engine_module

    engine = MSAPEngine()
    context = AppContext()
    context.is_running = context.is_capturing = True
    context.window_handle = 10
    context.routine = Routine("trial")
    context.routine.append(Point(12, 5))
    context.routine.append(Point(30, 5))
    context.set_minimap_map_state("trial-map", [], False, "scanned")
    context.latest_frame = np.zeros((32, 32, 3), dtype=np.uint8)
    monkeypatch.setattr(engine_module, "context", context)

    settings = {
        "navigation.decision_preview": {"battle_map_id": "trial-map"},
        "navigation.decision_preview.battle_map_id": "trial-map",
        "navigation.patrol_mode": "routine",
        "navigation.decision_runtime.enabled": True,
        "keybindings.potion_hp": "test-hp",
    }
    get = engine_module.config.get
    monkeypatch.setattr(engine_module.config, "get", lambda key, default=None: settings.get(key, get(key, default)))
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(engine_module, "time", SimpleNamespace(monotonic=lambda: clock.now, time=lambda: clock.now))
    focused = True
    monkeypatch.setattr(engine, "_grinding_trial", True)
    monkeypatch.setattr(engine, "_is_active", True)
    monkeypatch.setattr(engine, "_should_run_perception", lambda *args: False)
    monkeypatch.setattr(engine.buff_focus_gate, "_hwnd", context.window_handle)
    monkeypatch.setattr(engine.buff_focus_gate, "is_currently_focused", lambda: focused)
    monkeypatch.setattr(engine.lie_detector_guard, "check_and_handle", lambda _: False)

    actions = []
    alerts = []
    releases = []

    def record(action):
        assert not engine._input_is_blocked()
        actions.append(action)

    def progress(*, can_advance, walk_budget_ms=None, hold_walk=None):
        record("route")
        if context.player_pos == context.routine[context.routine.index].location:
            assert walk_budget_ms is None
            assert can_advance()
            context.routine.step()
        else:
            assert walk_budget_ms is None and hold_walk is not None

    def attack(*_):
        record("attack")
        return True

    monkeypatch.setattr(engine.navigator, "tick_buffs_only", lambda: None)
    monkeypatch.setattr(engine.navigator, "attack_routine_target", attack)
    monkeypatch.setattr(engine.navigator, "_progress_routine", progress)
    monkeypatch.setattr(engine.navigator, "release_movement", lambda: None)
    monkeypatch.setattr(engine.input_ctrl, "release_all", lambda: releases.append(True))
    monkeypatch.setattr(engine.input_ctrl, "press", lambda key, **_: record(key))
    monkeypatch.setattr(engine, "_report_stock_depleted", alerts.append)

    def observe(at, x, *, hp=90, target=None, stock=None):
        clock.now = at
        context.player_pos = (x, 5)
        context.set_health(hp, 80)
        context.latest_frame_seq += 1
        analysis = {
            "state": "routine_attack" if target else "routine",
            "selected_target": {"class_name": target} if target else None,
        }
        evidence = engine._decision_evidence(
            analysis, context.player_pos, at, context.latest_frame_seq, context.window_handle, engine_module._potion_keys(),
        )
        evidence["inventory"] = stock
        mob = DetectionBox(target, 0.9, (0, 0, 4, 4), (2, 2)) if target else None
        engine._grinding_frame = (analysis, evidence, mob)
        engine._tick_grinding_trial(at, 0.1)
        assert engine._input_is_blocked()

    observe(0, 1)
    with caplog.at_level(logging.INFO, logger=engine_module.logger.name):
        observe(1, 3, target="test-target")
    assert "target=test-target track=0 bbox=(0, 0, 4, 4) status=detected" in caplog.text
    observe(2, 3, target="test-target", hp=35, stock=Inventory(2, hp=2))
    observe(3, 3, target="test-target")
    with caplog.at_level(logging.INFO, logger=engine_module.logger.name):
        observe(4, 12, stock=Inventory(4, hp=0))
        engine._tick_grinding_trial(clock.now, 0.1)
    assert context.routine.index == 1
    arrivals = [record.getMessage() for record in caplog.records if "Decision trial reached waypoint" in record.message]
    assert arrivals == ["Decision trial reached waypoint 1 at minimap position (12, 5)"]

    focused = False
    observe(5, 12, target="test-target", stock=Inventory(5, hp=0))
    assert actions == ["route", "attack", "test-hp", "attack", "route"]
    assert context.get_decision_analysis()["grinding_trial"]["reason"] == "focus_blocked"
    assert [resource.value for resource in alerts] == ["hp"]
    assert len(releases) >= 4

    focused = True
    clock.now = 5.1
    engine._tick_grinding_trial(clock.now, 0.1)
    assert actions == ["route", "attack", "test-hp", "attack", "route"]
    observe(6, 14, stock=Inventory(6, hp=0))
    assert actions[-1] == "route"
    assert len(actions) == 6
    # The focus gate has already followed a replacement native window. The last
    # observation still belongs to the previous window and cannot carry authority.
    context.window_handle = 20
    engine.buff_focus_gate._hwnd = 20
    clock.now = 6.1
    old_evidence = engine._grinding_frame[1]
    assert not engine._grinding_can_act(old_evidence)
    engine._tick_grinding_trial(clock.now, 0.1)
    assert len(actions) == 6
    assert context.get_decision_analysis()["grinding_trial"]["reason"] == "battle_map_unconfirmed"

    observe(7, 16)
    assert actions[-1] == "route"
    assert len(actions) == 7

    observe(8, 16, stock=Inventory(8, hp=0))
    assert len(alerts) == 2
    engine._grinding_decisions.start_session()
    observe(9, 16, stock=Inventory(9, hp=0))
    assert len(alerts) == 2
    observe(10, 16, stock=Inventory(10, hp=2))
    observe(11, 16, stock=Inventory(11, hp=0))
    assert len(alerts) == 3
    settings["keybindings.potion_hp"] = "new-hp"
    assert not engine._grinding_can_act(engine._grinding_frame[1])
    observe(12, 16, hp=30)
    assert actions[-1] == "new-hp"
