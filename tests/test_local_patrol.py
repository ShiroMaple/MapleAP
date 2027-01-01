"""Run the local engine against simulated input, a virtual clock and real minimap crops."""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import src.engine as runtime
from src.core.config import config
from src.core.context import AppContext
from src.decision.local_patrol import LocalPatrol, LocalSettings
from src.vision.minimap import MinimapTracker


@pytest.fixture
def classic(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "_config", {})
    monkeypatch.setattr(config, "user_path", str(tmp_path / "user.yaml"))
    assert config.switch_profile("mscw_classic")
    config.set("vision.minimap.map_cache_dir", str(tmp_path / "maps"))
    config.set("navigation.patrol_mode", "local")
    config.set("navigation.decision_preview.battle_map_id", "wrong-map")
    config.set("navigation.decision_runtime.enabled", False)
    return LocalSettings(**config.get("navigation.local_patrol"))


@pytest.fixture
def scene(monkeypatch, classic, request):
    config.set("navigation.local_target_only", getattr(request, "param", False))
    ctx = AppContext()
    monkeypatch.setattr(runtime, "context", ctx)
    engine = runtime.MSAPEngine()
    ctx.routine = None
    ctx.set_minimap_map_state("never-configured", [], False, "scanned")
    ctx.window_handle = 77
    ctx.latest_frame = np.zeros((40, 60, 3), dtype=np.uint8)
    clock = SimpleNamespace(now=0.0, focus=True)
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: clock.now, time=lambda: clock.now))
    monkeypatch.setattr(engine.buff_focus_gate, "is_currently_focused", lambda: clock.focus)
    monkeypatch.setattr(engine.buff_focus_gate, "evaluate", lambda **kw: SimpleNamespace(ready=True, reason="", remaining_sec=0))
    monkeypatch.setattr(engine, "_resolve_target_hwnd", lambda: 77)
    monkeypatch.setattr(engine.input_ctrl, "request_control_access", lambda: True)
    monkeypatch.setattr(engine.capturer, "start", lambda: None)
    monkeypatch.setattr(engine.capturer, "focus_window", lambda _: None)
    monkeypatch.setattr(engine, "_should_run_perception", lambda *args: False)
    monkeypatch.setattr(engine.lie_detector_guard, "check_and_handle", lambda _: False)
    monkeypatch.setattr(runtime, "threading", SimpleNamespace(Thread=lambda **kw: SimpleNamespace(start=lambda: None)))
    config.set("safety.focus_guard.enabled", False)
    actions = []
    def emit(key):
        assert not engine._input_is_blocked()
        actions.append((clock.now, key))
    monkeypatch.setattr(engine.input_ctrl, "press", lambda key, **kw: emit(key))
    monkeypatch.setattr(engine.input_ctrl, "release_all", lambda: actions.append((clock.now, "release")))
    monkeypatch.setattr(engine._grinding_walk, "renew", lambda d, until: emit(d))
    engine.start()
    assert ctx.is_running and ctx.is_capturing and engine._grinding_trial and engine._local
    def tick(x=50, y=60, bounds=(30, 70, 61), hp=100, delta=0.1, mobs=(), anchor=None):
        clock.now += delta
        ctx.player_pos = (x, y) if x is not None else None
        ctx.current_platform_bounds = bounds
        ctx.set_health(hp, 90)
        ctx.latest_frame_seq += 1
        e = engine._decision_evidence({}, ctx.player_pos, clock.now, ctx.latest_frame_seq, ctx.window_handle, runtime._potion_keys())
        engine._local.prepare(e, bounds, clock.now)
        target = engine._observe_local_target(engine._local, e, anchor, mobs) if engine._local.selector else None
        engine._grinding_frame = ({}, e, target)
        engine._tick_grinding_trial(clock.now, 0.1)
        assert engine._input_is_blocked()
    return engine, ctx, clock, actions, tick


@pytest.mark.parametrize("attack", [False, True])
def test_three_laps_without_route_or_targets(scene, attack):
    engine, ctx, clock, actions, tick = scene
    config.set("navigation.enable_dynamic_hunting", attack)
    tick()
    assert not actions
    tick()
    patrol = engine._local
    assert patrol.bounds == (38, 62)
    x = 50
    for _ in range(190):
        x += 1 if patrol.direction == "right" else -1
        tick(x)
        if patrol.laps == 3:
            break
    assert patrol.laps == 3 and patrol.arrivals == 7
    assert ctx.routine is None and config.get("navigation.decision_preview.battle_map_id") == "wrong-map"
    primary = config.get("keybindings.attack")
    presses = [at for at, key in actions if key == primary]
    assert len(presses) == patrol.attacks
    assert (len(presses) >= 9 if attack else not presses)
    assert all(b-a >= patrol.settings.attack_interval_sec for a,b in zip(presses, presses[1:]))
    assert set(key for _,key in actions) <= {"left", "right", "release", primary}
    assert ctx.get_decision_analysis()["exp_gain"] is None


def test_local_interruptions_and_potion_priority(scene):
    engine, ctx, clock, actions, tick = scene
    tick()
    tick()
    tick(hp=20, delta=1.3)
    assert actions[-1][1] == config.get("keybindings.potion_hp")
    tick()
    assert actions[-1][1] == config.get("keybindings.attack")
    clock.focus = False
    tick()
    assert actions[-1][1] == "release"
    clock.focus = True
    engine._tick_grinding_trial(clock.now, 0.1)
    assert actions[-1][1] == "release"
    tick(51)
    assert actions[-1][1] == "right"
    clock.now += 2
    engine._tick_grinding_trial(clock.now, 0.1)
    assert actions[-1][1] == "release"
    before = len(actions)
    tick(x=None)
    tick(bounds=None)
    tick(y=75, bounds=(10, 95, 76))
    tick(x=74, bounds=(10, 95, 61))
    ctx.set_minimap_map_state("new", [], False, "scanned")
    tick()
    ctx.set_minimap_map_state("never-configured", [], True, "safe_zone")
    tick()
    assert all(key == "release" for _,key in actions[before:])
    assert engine._local.bounds == (38,62)


def test_no_fallback_to_entire_minimap_or_unsafe_recovery(scene):
    engine, ctx, clock, actions, tick = scene
    for _ in range(3):
        tick(bounds=None)
        tick(bounds=(48,52,61))
    assert not actions
    for _ in range(75):
        tick()
    # The exhausted goal is held locally. A global manual pause would
    # prevent the two new progress observations from ever reaching it.
    assert not ctx.is_paused
    trial = ctx.get_decision_analysis()["grinding_trial"]
    assert (trial["action"], trial["reason"]) == ("hold", "recovery_limit_reached")
    assert actions[-1][1] == "release"
    count = len(actions)
    tick(x=55)
    assert ctx.get_decision_analysis()["grinding_trial"]["reason"] == "recovery_confirming"
    assert len(actions) == count
    tick(x=55)
    assert ctx.get_decision_analysis()["grinding_trial"]["action"] == "move"


@pytest.mark.parametrize("sample, expected", [
    ("sunset_sky", (11.5, 35.5)),
    ("right_portal", (165.5, 174.0)),
    ("window_screenshot", None),
])
def test_real_minimap_cold_start(monkeypatch, scene, sample, expected):
    import src.vision.minimap as module

    engine, ctx, _, actions, tick = scene
    monkeypatch.setattr(module, "context", ctx)
    tracker = MinimapTracker()
    crop = cv2.imread(str(Path(__file__).parent / f"fixtures/minimap/mscw_classic_{sample}.png"))
    pos = tracker._track_player(crop)
    bounds = tracker._detect_content_bounds(crop, player_pos=pos)
    for _ in range(6):
        tracker._update_map_topology_state(crop, bounds, player_pos=pos)
    platform = tracker._lookup_platform_for_player(pos)
    patrol = engine._local
    tick(*pos, bounds=platform)
    tick(*pos, bounds=platform)
    assert patrol.bounds == expected
    if expected is None:
        assert patrol.reason == "waiting_platform" and not actions
        return
    assert patrol.map_id == ctx.minimap_map_id not in ("wrong-map", "never-configured")
    # The starting point and terrain come from the real crop. Only the subsequent
    # motion is simulated, following the direction emitted by the controller.
    x, y = pos
    for _ in range(200):
        direction = next(key for _, key in reversed(actions) if key in ("left", "right"))
        x += 1 if direction == "right" else -1
        assert platform[0] <= x <= platform[1]
        tick(x, y, bounds=tracker._lookup_platform_for_player((x, y)))
        if patrol.laps == 3:
            break
    assert patrol.laps == 3 and patrol.attacks > 0


def test_local_gui_selects_only_supported_profiles(qapp, classic):
    from src.gui.feature_toggles import FeatureTogglePanel
    from src.core.i18n import tr
    panel = FeatureTogglePanel()
    try:
        panel.refresh_from_config()
        assert panel.radio_mode_local.isChecked()
        assert panel.get_checkbox("enable_dynamic_hunting").text() == tr("toggles.items.enable_dynamic_hunting_local")
        panel.cb_target_only.click()
        assert config.get("navigation.local_target_only")
        assert panel.get_checkbox("enable_dynamic_hunting").text() == tr("toggles.items.local_target")
        panel.cb_target_only.click()
        assert not config.get("navigation.local_target_only")
        assert not panel.get_checkbox("auto_loot").isEnabled()
        panel.radio_mode_generic.click()
        assert panel.get_checkbox("auto_loot").isEnabled()
        panel.radio_mode_local.click()
        assert config.get("navigation.patrol_mode") == "local"
        assert config.switch_profile("mscw_modern")
        panel.refresh_from_config()
        assert panel.radio_mode_local.isEnabled()
        assert config.switch_profile("classic_cn")
        panel.refresh_from_config()
        assert not panel.radio_mode_local.isEnabled()
    finally:
        panel.close()


@pytest.mark.parametrize("text", ["EXP 1.414[33.67%]", "EXP 1,414[33.67%]", "EXP 1 414[33.67%]"])
def test_live_exp_grouping_does_not_truncate_gain(text):
    from src.vision.health import parse_hud_bar_numbers_from_boxes
    result = parse_hud_bar_numbers_from_boxes([SimpleNamespace(cx=5, text=text)], (0, 2), (2, 4), (4, 6))
    assert result["exp_value"] == 1414
    assert result["exp_ocr_pct"] == 33.67


def test_transient_exp_ocr_spike_does_not_inflate_patrol_gain(monkeypatch, classic):
    import src.vision.health as health

    ctx = AppContext()
    monkeypatch.setattr(health, "context", ctx)
    samples = iter(["1428", "1461134", "1475", "1501135", "1509", "250000", "250007"])
    reader = health.HealthBarReader(ocr_fn=lambda _: [SimpleNamespace(cx=410, text=next(samples))])
    frame = np.zeros((120, 180, 3), dtype=np.uint8)
    patrol = LocalPatrol(classic, "mscw_classic", 0)
    patrol.bounds = (48, 65.5)
    for expected in [1428, 1428, 1475, 1475, 1509, 1509, 250007]:
        reader.read_hud_numbers_sync(frame, (0, 80, 60, 8), (60, 80, 60, 8), (120, 80, 60, 8))
        assert ctx.exp_value == expected
        assert patrol.telemetry(ctx.exp_value)["exp_gain"] == expected - 1428


def test_overlapping_stair_near_turn_does_not_hide_floor(classic):
    tracker = MinimapTracker()
    tracker._current_map_platforms = [
        {"left_x": 105, "right_x": 124, "y_min": 179},
        {"left_x": 44, "right_x": 111, "y_min": 183.2},
    ]
    # The character is still on the original ground just after turning.
    assert tracker._lookup_platform_for_player((102.5, 178.5)) == (44, 111, 183.2)
    assert tracker._lookup_platform_for_player((106.5, 178.5)) == (105, 124, 179)


@pytest.mark.parametrize("source", ["manual", "profile_text_warning", "scan_error"])
def test_takeover_stops_and_stays_locked_across_focus_and_restart(monkeypatch, scene, source):
    import src.safety.lie_detector as protection
    engine, ctx, clock, actions, tick = scene
    monkeypatch.setattr(protection, "context", ctx)
    monkeypatch.setattr(engine.capturer, "stop", lambda: None)
    config.set("safety.lie_detector.alert_sound", False)
    config.set("safety.lie_detector.pause_on_detect", False)
    tick()
    tick()
    tick(51, delta=1.4)
    assert engine._local.attacks == 1
    before = len(actions)
    guard = engine.lie_detector_guard
    if source == "manual":
        engine.request_takeover()
    else:
        from concurrent.futures import Future
        scan = guard._strategy
        scan._pending = Future()
        scan._started = 0
        if source == "scan_error":
            scan._pending.set_exception(RuntimeError("no OCR"))
        else:
            scan._pending.set_result((True, 1.0))
        monkeypatch.setattr(guard, "check_and_handle", protection.LieDetectorGuard.check_and_handle.__get__(guard))
        tick(52, hp=5, delta=1.5)
    assert ctx.lie_detector_active and guard.source == source
    assert engine._input_is_blocked() and actions[-1][1] == "release"
    engine.resume()
    engine._on_focus_block_changed(True)
    engine._on_focus_block_changed(False)
    assert not engine._sync_focus_guard_state()
    assert not ctx.is_running and not ctx.is_capturing
    config.set("safety.lie_detector.enabled", False)
    engine.sync_runtime_toggles()
    engine.stop_capture()
    engine.toggle_run_pause()
    assert ctx.lie_detector_active and not ctx.is_running
    assert actions[before:] and {key for _, key in actions[before:]} == {"release"}
    engine.acknowledge_takeover()
    assert not ctx.lie_detector_active and not ctx.is_running and not ctx.is_capturing


def test_warning_ocr_uses_profile_terms_and_waits_for_first_scan(monkeypatch, classic):
    from src.safety import lie_detector as protection
    ctx = AppContext()
    monkeypatch.setattr(protection, "context", ctx)
    config.set("safety.lie_detector.alert_sound", False)
    pending = []
    monkeypatch.setattr(protection, "Thread", lambda **kw: SimpleNamespace(start=lambda: pending.append(kw)))
    guard = protection.LieDetectorGuard()
    scan = protection.ProfileWarningStrategy(config.get("safety.lie_detector"),
                                         ocr=lambda _: [SimpleNamespace(text="LIE"), SimpleNamespace(text="Detector")])
    guard.set_strategy(scan)
    frame = np.ones((10, 20, 3), dtype=np.uint8)
    assert guard.check_and_handle(frame) and not ctx.lie_detector_active
    assert guard.check_and_handle(frame) and len(pending) == 1
    pending[0]["target"](*pending[0]["args"])
    assert guard.check_and_handle(frame) and ctx.lie_detector_active
    assert guard.source == "profile_text_warning"
    guard.reset()
    assert config.switch_profile("mscw_modern")
    assert config.get("safety.lie_detector.warning_terms")
    assert config.switch_profile("classic_cn")
    assert not config.get("safety.lie_detector.warning_terms")


def test_warning_scan_timeout_latches_stop(monkeypatch, classic):
    from src.safety import lie_detector as protection
    ctx = AppContext()
    monkeypatch.setattr(protection, "context", ctx)
    config.set("safety.lie_detector.alert_sound", False)
    monkeypatch.setattr(protection, "Thread", lambda **kw: SimpleNamespace(start=lambda: None))
    guard = protection.LieDetectorGuard()
    guard.configure_local(config.get("safety.lie_detector"))
    frame = np.zeros((10, 20, 3), dtype=np.uint8)
    assert guard.check_and_handle(frame)
    guard._strategy._started -= guard._strategy.timeout + 1
    assert guard.check_and_handle(frame)
    assert ctx.lie_detector_active and guard.source == "scan_error"


def test_takeover_banner_requires_acknowledgement_without_restart(qapp, monkeypatch, classic):
    from src.gui import main_window as gui
    from src.core.i18n import tr
    from src.safety import lie_detector as protection

    ctx = AppContext()
    monkeypatch.setattr(gui, "context", ctx)
    monkeypatch.setattr(runtime, "context", ctx)
    monkeypatch.setattr(protection, "context", ctx)
    controller = runtime.MSAPEngine()
    monkeypatch.setattr(gui, "engine", controller)
    alarms = []
    monkeypatch.setattr(gui.QApplication, "alert", lambda *a: alarms.append("alert"))
    monkeypatch.setattr(gui.QApplication, "beep", lambda: alarms.append("beep"))
    config.set("safety.lie_detector.alert_sound", True)
    window = gui.MainWindow()
    try:
        assert window.lbl_takeover.text() == tr("status.takeover_experimental")
        ctx.is_running = True
        window._sync_action_buttons()
        assert not window.btn_takeover.isHidden()
        ctx.is_running = False
        ctx.lie_detector_active = True
        controller.lie_detector_guard.source = "profile_text_warning"
        window._sync_action_buttons()
        assert not window.btn_run_pause.isEnabled() and not window.btn_capture.isEnabled()
        assert window.lbl_takeover.text() == tr("status.takeover_warning")
        assert alarms == ["alert", "beep"] and window._warning_timer.isActive()
        window.btn_takeover.click()
        assert not ctx.is_running and not ctx.lie_detector_active
        assert window.btn_run_pause.isEnabled() and not window._warning_timer.isActive()
    finally:
        window.close()


@pytest.mark.macos
def test_macos_emergency_key_uses_configured_key_state(monkeypatch, classic):
    import Quartz
    from pynput.keyboard import Key
    from src.safety.focus_guard import FocusGuard

    config.set("safety.focus_guard.terminate_hotkey", "f12")
    guard = FocusGuard(target_hwnd=0, sound_feedback=False)
    seen = []
    def key_state(source, code):
        seen.append(code)
        return code == Key.f12.value.vk
    monkeypatch.setattr(Quartz, "CGEventSourceKeyState", key_state)
    code = guard._resolve_hotkey_vk("safety.focus_guard.terminate_hotkey", "f10", 0)
    assert guard._is_key_pressed(code) and seen == [Key.f12.value.vk]


@pytest.mark.parametrize("style", ["guide", "dark"])
def test_real_warning_headers_preempt_attacks_and_potions_before_ocr(monkeypatch, scene, style):
    from src.safety import lie_detector as protection

    engine, ctx, _, actions, tick = scene
    monkeypatch.setattr(protection, "context", ctx)
    config.set("safety.lie_detector.alert_sound", False)
    tick()
    tick()
    tick(51, delta=1.4)
    assert engine._local.attacks == 1
    before = len(actions)
    guard = engine.lie_detector_guard
    monkeypatch.setattr(guard, "check_and_handle", protection.LieDetectorGuard.check_and_handle.__get__(guard))
    header = cv2.imread(str(Path(__file__).parent / f"fixtures/lie_detector/{style}_header.png"))
    # Move the header away from both of the supplied Windows screenshot positions.
    frame = np.zeros((490, 770, 3), dtype=np.uint8)
    frame[10:10 + header.shape[0], 25:25 + header.shape[1]] = header
    ctx.latest_frame = frame
    tick(52, hp=1, delta=1.4)
    assert ctx.lie_detector_active and guard.source == f"profile_title/{style}_title"
    assert guard._strategy._pending is None
    assert engine._local.attacks == 1 and engine._grinding_frame is None
    assert actions[before:] and {key for _, key in actions[before:]} == {"release"}
    ctx.latest_frame = np.zeros_like(frame)
    tick(53, delta=2.0)
    assert ctx.lie_detector_active and engine._input_is_blocked()


def test_missing_warning_asset_disallows_start(monkeypatch, classic):
    ctx = AppContext()
    monkeypatch.setattr(runtime, "context", ctx)
    engine = runtime.MSAPEngine()
    config.set("safety.lie_detector.title_templates", ["../another-profile.png"])
    engine.start()
    assert not ctx.is_running and not ctx.is_capturing


def test_window_emergency_key_can_only_stop(monkeypatch, classic, qapp):
    from src.gui import main_window as gui
    from src.gui.qt_compat import Qt

    config.set("safety.focus_guard.terminate_hotkey", "f12")
    ctx = AppContext()
    ctx.is_running = True
    monkeypatch.setattr(gui, "context", ctx)
    calls = []
    monkeypatch.setattr(gui.engine, "request_takeover", lambda: calls.append("stop"))
    event = SimpleNamespace(key=lambda: Qt.Key.Key_F12, text=lambda: "", accept=lambda: calls.append("accepted"))
    gui.MainWindow.keyPressEvent(None, event)
    assert calls == ["stop", "accepted"]
    assert ctx.is_running and not ctx.lie_detector_active


@pytest.mark.parametrize("scene", [True], indirect=True)
def test_target_only_requires_fresh_forward_target_each_cast(scene):
    from src.core.context import DetectionBox

    engine, ctx, clock, actions, tick = scene
    config.set("navigation.enable_dynamic_hunting", True)
    config.set("vision.detection.enabled", True)
    def mob(x=605, y=508, status="detected", kind="mob"):
        return DetectionBox(kind, 0.94, (x-20, y-25, x+20, y+25), (x, y), status=status)
    anchor = (500, 500)
    for i in range(22):
        tick(x=49+i//5, anchor=anchor)
    for invalid in (mob(470), mob(900), mob(y=430), mob(status="tracked"), mob(status="ghost"),
                    mob(status="hp_bar_locked"), mob(kind="item")):
        for _ in range(2):
            tick(x=54, anchor=anchor, mobs=[invalid])
    tick(55, anchor=anchor, mobs=[mob()])
    tick(55, mobs=[mob()])
    tick(56, anchor=anchor, mobs=[mob()])
    tick(56, anchor=anchor, mobs=[mob()], delta=0.35)
    assert engine._local.attacks == 0
    tick(57, anchor=anchor, mobs=[mob(592)])
    assert engine._local.attacks == 1
    assert actions[-1][1] == config.get("keybindings.attack")
    tick(58, anchor=anchor, mobs=[mob()])
    tick(59, anchor=anchor, delta=1.5)
    tick(60, anchor=anchor, mobs=[mob()])
    tick(61, anchor=anchor, mobs=[mob()])
    tick(59, anchor=anchor, mobs=[mob()])
    assert engine._local.direction == "left" and engine._local.attacks == 1
    config.set("vision.detection.enabled", False)
    for _ in range(3):
        tick(58, anchor=anchor, mobs=[mob(440)])
    assert engine._local.attacks == 1


def test_direct_detection_recognizes_live_blue_snail_and_stump(monkeypatch, classic):
    from src.vision import detector as vision
    from src.core.context import DetectionBox
    monkeypatch.setattr(vision, "context", AppContext())
    monkeypatch.setattr(vision.OnnxYoloDetector, "_init_session", lambda self: None)
    detector = vision.OnnxYoloDetector()
    w,h = config.get("vision.detection.mob_appearance.frame_size")
    frame = np.zeros((h,w,3), np.uint8)
    for name, x in [("blue_snail_holdout",109), ("stump_replay",1041), ("graffiti_negative",500)]:
        patch = cv2.imread(str(Path(__file__).parent / f"fixtures/mob_detection/classic_{name}.png"))
        frame[300:300+patch.shape[0], x:x+patch.shape[1]] = patch
    assert sorted(box.center[0] for box in detector.detect(frame,direct_only=True)) == [135,1081]
    monkeypatch.setattr(vision,"scan_combat_zone_mob_hp_bars",lambda *a,**kw: pytest.fail("synthetic HP target"))
    assert not detector.detect(np.zeros_like(frame),direct_only=True)
    monkeypatch.setattr(detector, "_detect_appearance",lambda *_: [
        DetectionBox("item", 0.99, (1,1,32,32), (16,16)),
        DetectionBox("mob", 0.12, (1,1,32,32), (16,16))])
    assert not detector.detect(frame,direct_only=True)
