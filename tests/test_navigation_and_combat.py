"""
Unit tests for Navigation (QuadTree, AStar, Routine) and Combat (CommandBookLoader).
"""

import pytest
from src.navigation.quadtree import Layout, Node
from src.navigation.astar import AStarPlanner
from src.navigation.components import Point, Label, Jump, RopeRegion, Wait
from src.navigation.routine import Routine
from src.combat.base import Move
from src.combat.loader import CommandBookLoader
from src.core.config import config
from src.core.context import context
from tests.doubles import RecordingInput


def test_quadtree_and_layout():
    layout = Layout("test_map", tolerance=2.0)
    assert layout.add(10.0, 10.0) is True
    # Too close point should not be added
    assert layout.add(10.5, 10.5) is False
    assert layout.add(30.0, 30.0) is True

    nearest = layout.find_nearest(11.0, 11.0)
    assert nearest is not None
    assert nearest.x == 10.0 and nearest.y == 10.0


def test_astar_planner():
    layout = Layout("test_map", tolerance=1.0)
    layout.add(0.0, 0.0)
    layout.add(10.0, 0.0)
    layout.add(20.0, 0.0)

    planner = AStarPlanner(layout)
    path = planner.plan((0.0, 0.0), (20.0, 0.0))
    assert len(path) >= 2


def test_routine_components_and_csv():
    routine = Routine("test_routine")
    success = routine.load_csv("resources/routines/sample.csv")
    assert success is True
    assert len(routine) > 0

    # Test stepping
    curr_idx = routine.index
    routine.step()
    assert routine.index == curr_idx + 1


def test_command_book_loader():
    cb = CommandBookLoader.load("resources/command_books/default.py")
    assert cb is not None
    assert "attack" in cb.commands
    assert "skill1" in cb.commands
    assert cb.buffs is not None


def test_routine_rope_management_and_yaml_persistence(tmp_path):
    routine = Routine("rope_test")
    rope = routine.add_rope(x=120.0, y_top=140.0, y_bottom=205.0, require_jump=True)
    assert rope in context.ropes

    best = routine.find_best_rope(curr_x=115.0, curr_y=212.0, target_y=145.0, target_x=125.0)
    assert best is rope

    rope_file = tmp_path / "test.ropes.yaml"
    assert routine.save_ropes(str(rope_file)) is True

    routine2 = Routine("rope_test_reload")
    assert routine2.load_ropes(str(rope_file)) is True
    assert len(routine2.ropes) == 1
    assert routine2.ropes[0].x == pytest.approx(120.0)
    assert routine2.ropes[0].y_top == pytest.approx(140.0)


def test_closed_loop_move_horizontal_down_and_rope():
    config.switch_profile("mscw_modern", persist=False)
    context.routine = Routine("move_test")
    context.routine.add_rope(x=120.0, y_top=140.0, y_bottom=210.0, require_jump=False)
    context.set_facing(None)

    rec = RecordingInput()
    prev_jump_horiz = config.get("navigation.use_jump_for_horizontal", False)
    prev_single_plat = config.get("navigation.single_platform_mode", True)

    try:
        # 1a. Strict single-platform mode refuses climb, down-jump, and horizontal jump
        config.set("navigation.single_platform_mode", True)
        config.set("navigation.use_jump_for_horizontal", True)
        context.player_pos = (100.0, 210.0)
        Move(107.0, 210.0, rec).execute()
        assert any(ev[0] == "down" and ev[1] == "d" for ev in rec.events)
        assert not any(ev[0] == "down" and ev[1] == "space" for ev in rec.events)

        rec.events.clear()
        context.player_pos = (120.0, 208.0)
        Move(120.0, 145.0, rec).execute()  # climb blocked
        assert not any(ev[0] == "down" and ev[1] == "w" for ev in rec.events)

        rec.events.clear()
        context.player_pos = (100.0, 180.0)
        Move(100.0, 200.0, rec).execute()  # down-jump blocked
        assert not any(ev[0] == "down" and ev[1] == "space" for ev in rec.events)

        # 1b. Multi-platform walk vs jump when single_platform_mode is disabled
        config.set("navigation.single_platform_mode", False)
        rec.events.clear()
        config.set("navigation.use_jump_for_horizontal", False)
        context.player_pos = (100.0, 210.0)
        Move(107.0, 210.0, rec).execute()
        assert any(ev[0] == "down" and ev[1] == "d" for ev in rec.events)
        assert not any(ev[0] == "down" and ev[1] == "space" for ev in rec.events)
        assert context.facing_direction == "right"

        rec.events.clear()
        config.set("navigation.use_jump_for_horizontal", True)
        context.player_pos = (100.0, 210.0)
        Move(107.0, 210.0, rec).execute()
        assert any(ev[0] == "down" and ev[1] == "space" for ev in rec.events)
        assert context.facing_direction == "right"
        assert len(rec.held) == 0

        # 2. Down jump path (dy=+20)
        rec.events.clear()
        context.player_pos = (100.0, 180.0)
        Move(100.0, 200.0, rec).execute()
        seq = [(ev[0], ev[1]) for ev in rec.events if ev[1] in ("s", "space")]
        assert ("down", "s") in seq and ("down", "space") in seq
        assert len(rec.held) == 0

        # 3. Upward climb using aligned ladder (dy=-40, require_jump=False)
        rec.events.clear()
        context.player_pos = (120.0, 208.0)
        Move(120.0, 145.0, rec).execute()
        assert any(ev[0] == "down" and ev[1] == "w" for ev in rec.events)
        assert len(rec.held) == 0
    finally:
        config.set("navigation.use_jump_for_horizontal", prev_jump_horiz)
        config.set("navigation.single_platform_mode", prev_single_plat)

    context.routine = None
    context.set_ropes([])


def test_single_platform_trial_uses_one_walk_step_within_frame_budget(monkeypatch):
    from src.combat import base
    from src.combat.physics import PhysicsController
    from src.core.context import AppContext

    state = AppContext()
    state.player_pos = (155.0, 154.5)
    monkeypatch.setattr(base, "context", state)
    get = config.get
    settings = {"navigation.single_platform_mode": True, "keybindings.left": "left"}
    monkeypatch.setattr(config, "get", lambda key, default=None: settings.get(key, get(key, default)))
    input_ctrl = RecordingInput()
    physics = PhysicsController(input_ctrl)
    waits = []
    monkeypatch.setattr(physics, "_wait_ms", lambda duration, **kwargs: waits.append(duration))

    Move(18.5, 154.5, input_ctrl, physics).execute(walk_budget_ms=95)

    assert waits == [95]
    assert [(kind, key) for kind, key, *_ in input_ctrl.events] == [("down", "left"), ("up", "left")]
    assert not input_ctrl.held


def test_adjust_reuses_physics_and_updates_facing():
    from src.combat.base import Adjust

    config.switch_profile("mscw_modern", persist=False)
    rec = RecordingInput()
    context.player_pos = (100.0, 200.0)
    context.set_facing(None)
    Adjust(104.0, 200.0, rec).execute()
    assert any(ev[0] == "down" and ev[1] == "d" for ev in rec.events)
    assert context.facing_direction == "right"
    assert len(rec.held) == 0


def test_dual_mode_navigator_reach_only_offcenter_and_guards(tmp_path, monkeypatch):
    from src.combat.hunting_strategy import DualModeNavigator
    from src.core.context import DetectionBox

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    cb = CommandBookLoader.load("resources/command_books/beginner.py")
    rec = RecordingInput()
    cb.input_ctrl = rec
    nav = DualModeNavigator(rec, cb)

    # Save/reset context cleanly
    context.is_running = True
    context.is_paused = False
    context.routine = Routine("reach_test")
    context.routine.sequence = [Point(120.0, 150.0)]
    context.routine.index = 0
    context.set_ropes([])
    context.player_pos = (115.0, 150.0)
    context.window_rect = {"left": 0, "top": 0, "width": 1920, "height": 1080}

    try:
        # 1. Player clamped near left wall (NOT at screen center 960)
        context.set_player_screen_pos(200.0, 580.0)
        context.set_facing("right")

        # Far mob near screen center + upper-platform mob above reach -> both unreachable -> cruise!
        far_center_mob = DetectionBox("mob", 0.9, (880, 540, 940, 585), (910, 562), 710.0)
        upper_mob = DetectionBox("mob", 0.9, (180, 360, 230, 410), (205, 385), 195.0)
        context.detected_mobs = [far_center_mob, upper_mob]
        assert nav._try_engage_nearby_mobs() is False

        # Mob directly to the LEFT within reach (x2=140 >= 200-135=65) -> turn 'a' & attack 'ctrl'
        near_left_mob = DetectionBox("mob", 0.9, (90, 540, 140, 585), (115, 562), 85.0)
        context.detected_mobs = [far_center_mob, near_left_mob]
        rec.events.clear()
        assert nav._try_engage_nearby_mobs() is True
        keys = [ev[1] for ev in rec.events if ev[0] == "down"]
        assert "a" in keys
        assert "ctrl" in keys
        assert context.facing_direction == "left"

        # 2. Anti-starvation cap prevents infinite camping at one spot
        prev_cap = config.get("combat.max_stationary_attacks", 4)
        config.set("combat.max_stationary_attacks", 2)
        nav._stationary_attack_count = 2
        assert nav._try_engage_nearby_mobs() is False
        config.set("combat.max_stationary_attacks", prev_cap)

        # 3. Single-platform guard auto-pauses when dropped below platform with no bridging rope
        prev_mode = config.get("navigation.patrol_mode", "generic")
        config.set("navigation.patrol_mode", "routine")
        context.detected_mobs = []
        context.player_pos = (115.0, 195.0)  # py - ty = 45 > 16 tolerance
        nav.cycle()
        assert context.is_paused is True
        config.set("navigation.patrol_mode", prev_mode)
    finally:
        context.is_running = False
        context.is_paused = False
        context.detected_mobs = []
        context.set_player_screen_pos(0.0, 0.0)
        context.routine = None
        context.set_facing(None)


def test_generic_patrol_strategy_platform_bounds_mob_approach_and_cliff_turnaround(tmp_path, monkeypatch):
    from src.combat.hunting_strategy import DualModeNavigator
    from src.core.context import DetectionBox

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    config.set("navigation.patrol_mode", "generic")
    config.set("navigation.generic_patrol.cliff_margin_px", 4.5)
    config.set("navigation.generic_patrol.same_platform_y_tolerance_px", 42.0)
    config.set("navigation.generic_patrol.adapt_on_drop", True)
    config.set("navigation.single_platform_guard", False)
    config.set("combat.buffs_enabled", False)
    config.set("combat.attack_cooldown_sec", 0.0)

    cb = CommandBookLoader.load("resources/command_books/beginner.py")
    rec = RecordingInput()
    cb.input_ctrl = rec
    nav = DualModeNavigator(rec, cb)

    context.is_running = True
    context.is_paused = False
    context.window_rect = {"left": 0, "top": 0, "width": 1280, "height": 720}
    context.set_current_platform_bounds((20.0, 80.0, 58.0))
    context.player_pos = (50.0, 58.0)
    context.set_player_screen_pos(600.0, 420.0)
    context.set_facing("right")
    context.detected_mobs = []

    try:
        # 1. Dry-run analysis never sends inputs and populates full decision telemetry
        rec.events.clear()
        dry = nav.analyze_dry_run()
        assert dry["patrol_mode"] == "generic"
        assert dry["execution_mode"] == "dry_run"
        assert dry["safe_bounds"] == [24.5, 75.5]
        assert len(rec.events) == 0

        # 2. Live cruise moves right cleanly without EVER emitting jump key ('space')
        nav.cycle()
        assert rec.held == {"d"}
        assert not any(ev[1] == "space" for ev in rec.events)

        # 3. Approaching right cliff safety margin flips smoothly to 'left' ('a')
        context.player_pos = (76.0, 58.0)
        rec.events.clear()
        nav.cycle()
        assert rec.held == {"a"}
        assert "turnaround_cliff_margin_right" in context.get_decision_analysis()["state"]

        # 4. Off-platform mob (dy=+130 > 42) and across-gap mob are skipped cleanly while patrolling
        off_plat_mob = DetectionBox("mob", 0.92, (480, 530, 520, 570), (500, 550), 164.0)
        across_gap_mob = DetectionBox("mob", 0.90, (50, 405, 90, 435), (70, 420), 530.0)
        context.player_pos = (32.0, 58.0)
        context.detected_mobs = [off_plat_mob, across_gap_mob]
        nav.cycle()
        dec = context.get_decision_analysis()
        reasons = {s["reason"] for s in dec["skipped_mobs"]}
        assert "off_platform_y" in reasons
        assert "across_platform_gap" in reasons

        # 5. Same-platform distant mob within platform span pulls player toward mob without jumping
        same_plat_right = DetectionBox("mob", 0.93, (820, 402, 860, 438), (840, 420), 240.0)
        context.player_pos = (45.0, 58.0)
        context.detected_mobs = [same_plat_right]
        rec.events.clear()
        nav.cycle()
        assert rec.held == {"d"}
        assert not any(ev[1] == "space" for ev in rec.events)
        assert context.get_decision_analysis()["state"] == "approach_right"

        # 6. Mob in weapon reach releases held movement and presses primary attack key
        in_reach_mob = DetectionBox("mob", 0.95, (650, 400, 700, 440), (675, 420), 75.0)
        context.detected_mobs = [in_reach_mob]
        rec.events.clear()
        nav.cycle()
        assert len(rec.held) == 0
        assert any(ev[0] == "down" and ev[1] == "ctrl" for ev in rec.events)

        # 7. Drop adapt updates platform anchor when guard is OFF; Drop guard pauses when ON
        context.detected_mobs = []
        context.player_pos = (45.0, 92.0)  # +34px drop > 16px tolerance
        nav.cycle()
        assert context.is_paused is False

        config.set("navigation.single_platform_guard", True)
        context.player_pos = (45.0, 130.0)  # +38px drop with guard ON
        nav.cycle()
        assert context.is_paused is True
        assert len(rec.held) == 0
    finally:
        nav.reset_patrol_state()
        config.switch_profile("mscw_modern", persist=False)
        context.is_running = False
        context.is_paused = False
        context.detected_mobs = []
        context.set_current_platform_bounds(None)
        context.set_player_screen_pos(0.0, 0.0)
        context.set_decision_analysis({})
        context.set_facing(None)


def test_command_books_dynamic_profile_switch_and_buff_scheduling():
    from src.combat.hunting_strategy import DualModeNavigator

    rec = RecordingInput()
    cb_beg = CommandBookLoader.load("resources/command_books/beginner.py", rec)
    cb_def = CommandBookLoader.load("resources/command_books/default.py", rec)

    # Start in modern profile (jump='space'), then switch to classic (jump='alt') WITHOUT reloading
    config.switch_profile("mscw_modern", persist=False)
    rec.events.clear()
    cb_beg.execute("jumpattack")
    assert any(ev[1] == "space" for ev in rec.events)

    config.switch_profile("mscw_classic", persist=False)
    rec.events.clear()
    cb_beg.execute("jumpattack")
    assert any(ev[1] == "alt" for ev in rec.events)

    # Default CommandBook + JobBuff triggered cleanly inside DualModeNavigator.cycle(), respecting buffs_enabled
    config.set("keybindings.buff_1", "9")
    cb_def.buffs.last_cast = 0.0
    nav = DualModeNavigator(rec, cb_def)
    context.is_running = True
    context.is_paused = False
    context.detected_mobs = []
    context.routine = None
    prev_buffs = config.get("combat.buffs_enabled", True)
    try:
        config.set("combat.buffs_enabled", False)
        rec.events.clear()
        nav.cycle()
        assert not any(ev[1] == "9" for ev in rec.events)

        config.set("combat.buffs_enabled", True)
        rec.events.clear()
        nav.cycle()
        assert any(ev[0] == "down" and ev[1] == "9" for ev in rec.events)
    finally:
        config.set("combat.buffs_enabled", prev_buffs)
        context.is_running = False
        context.is_paused = False
        config.switch_profile("mscw_modern", persist=False)


def test_wait_is_interruptible_on_pause():
    import threading
    import time

    context.is_running = True
    context.is_paused = False
    t = threading.Thread(target=lambda: (time.sleep(0.08), setattr(context, "is_paused", True)), daemon=True)
    t.start()
    start = time.time()
    try:
        Wait(1.0).execute()
        elapsed = time.time() - start
        assert elapsed < 0.35
    finally:
        context.is_running = False
        context.is_paused = False


def test_dual_mode_navigator_sub_attack_finisher(tmp_path, monkeypatch):
    import numpy as np
    from src.combat.hunting_strategy import DualModeNavigator
    from src.core.context import DetectionBox

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    cb = CommandBookLoader.load("resources/command_books/beginner.py")
    rec = RecordingInput()
    cb.input_ctrl = rec
    nav = DualModeNavigator(rec, cb)

    prev_cfg = {
        "finisher.enabled": config.get("combat.finisher.enabled", False),
        "finisher.hp_threshold_pct": config.get("combat.finisher.hp_threshold_pct", 25.0),
        "finisher.after_primary_hits": config.get("combat.finisher.after_primary_hits", 2),
        "attack_cooldown_sec": config.get("combat.attack_cooldown_sec", 0.35),
        "max_stationary_attacks": config.get("combat.max_stationary_attacks", 4),
        "key_attack": config.get("keybindings.attack", "ctrl"),
        "key_sub": config.get("keybindings.sub_attack", "c"),
    }

    context.is_running = True
    context.is_paused = False
    context.routine = Routine("finisher_test")
    context.routine.sequence = [Point(120.0, 150.0)]
    context.routine.index = 0
    context.set_ropes([])
    context.player_pos = (118.0, 150.0)
    context.window_rect = {"left": 0, "top": 0, "width": 1280, "height": 720}
    context.set_player_screen_pos(400.0, 500.0)
    context.set_facing("right")

    try:
        config.set("keybindings.attack", "ctrl")
        config.set("keybindings.sub_attack", "c")
        config.set("combat.finisher.enabled", True)
        config.set("combat.finisher.hp_threshold_pct", 25.0)
        config.set("combat.finisher.after_primary_hits", 2)
        config.set("combat.attack_cooldown_sec", 0.0)
        config.set("combat.max_stationary_attacks", 8)

        mob_a = DetectionBox("mob", 0.95, (430, 460, 474, 505), (452, 482), 55.0)
        mob_b = DetectionBox("mob", 0.95, (320, 460, 364, 505), (342, 482), 61.0)

        # 1. Visual HP bar <= 25% triggers sub-attack immediately on first swing
        frame_low_hp = np.full((720, 1280, 3), 180, dtype=np.uint8)
        frame_low_hp[441:446, 429:475] = (15, 15, 15)
        frame_low_hp[442:445, 430:436] = (30, 230, 30)  # 6/44 = 13.6%
        frame_low_hp[442:445, 436:474] = (20, 20, 20)
        context.latest_frame = frame_low_hp
        context.detected_mobs = [mob_a]
        rec.events.clear()
        assert nav._try_engage_nearby_mobs() is True
        down_keys = [ev[1] for ev in rec.events if ev[0] == "down"]
        assert "c" in down_keys and "ctrl" not in down_keys

        # 2. No visible HP bar -> fallback counter fires primary twice on mob_b, then sub-attack on 3rd
        context.latest_frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
        context.detected_mobs = [mob_b]
        for expected_key in ("ctrl", "ctrl", "c"):
            rec.events.clear()
            assert nav._try_engage_nearby_mobs() is True
            down_keys = [ev[1] for ev in rec.events if ev[0] == "down"]
            assert expected_key in down_keys

        # 3. Switching target resets hit streak back to primary
        context.detected_mobs = [mob_a]
        rec.events.clear()
        assert nav._try_engage_nearby_mobs() is True
        assert any(ev[0] == "down" and ev[1] == "ctrl" for ev in rec.events)

        # 4. Disabling combat.finisher.enabled forces primary even when HP bar is low
        config.set("combat.finisher.enabled", False)
        context.latest_frame = frame_low_hp
        rec.events.clear()
        assert nav._try_engage_nearby_mobs() is True
        down_keys = [ev[1] for ev in rec.events if ev[0] == "down"]
        assert "ctrl" in down_keys and "c" not in down_keys
    finally:
        config.set("combat.finisher.enabled", prev_cfg["finisher.enabled"])
        config.set("combat.finisher.hp_threshold_pct", prev_cfg["finisher.hp_threshold_pct"])
        config.set("combat.finisher.after_primary_hits", prev_cfg["finisher.after_primary_hits"])
        config.set("combat.attack_cooldown_sec", prev_cfg["attack_cooldown_sec"])
        config.set("combat.max_stationary_attacks", prev_cfg["max_stationary_attacks"])
        config.set("keybindings.attack", prev_cfg["key_attack"])
        config.set("keybindings.sub_attack", prev_cfg["key_sub"])
        context.is_running = False
        context.is_paused = False
        context.detected_mobs = []
        context.latest_frame = None
        context.set_player_screen_pos(0.0, 0.0)
        context.routine = None
        context.set_facing(None)


def test_generic_patrol_strategy_platform_bounds_mob_approach_and_cliff_turnaround(tmp_path, monkeypatch):
    from src.combat.hunting_strategy import DualModeNavigator
    from src.core.context import DetectionBox

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    config.set("navigation.patrol_mode", "generic")
    config.set("navigation.generic_patrol.cliff_margin_px", 4.5)
    config.set("navigation.generic_patrol.same_platform_y_tolerance_px", 42.0)
    config.set("navigation.generic_patrol.adapt_on_drop", True)
    config.set("navigation.single_platform_guard", False)
    config.set("combat.buffs_enabled", False)
    config.set("combat.attack_cooldown_sec", 0.0)

    cb = CommandBookLoader.load("resources/command_books/beginner.py")
    rec = RecordingInput()
    cb.input_ctrl = rec
    nav = DualModeNavigator(rec, cb)

    context.is_running = True
    context.is_paused = False
    context.window_rect = {"left": 0, "top": 0, "width": 1280, "height": 720}
    context.set_current_platform_bounds((20.0, 80.0, 58.0))
    context.player_pos = (50.0, 58.0)
    context.set_player_screen_pos(600.0, 420.0)
    context.set_facing("right")
    context.detected_mobs = []

    try:
        # 1. Dry-run analysis never sends inputs and populates full decision telemetry
        rec.events.clear()
        dry = nav.analyze_dry_run()
        assert dry["patrol_mode"] == "generic"
        assert dry["execution_mode"] == "dry_run"
        assert dry["safe_bounds"] == [24.5, 75.5]
        assert len(rec.events) == 0

        # 2. Live cruise moves right cleanly without EVER emitting jump key ('space')
        nav.cycle()
        assert rec.held == {"d"}
        assert not any(ev[1] == "space" for ev in rec.events)

        # 3. Approaching right cliff safety margin flips smoothly to 'left' ('a')
        context.player_pos = (76.0, 58.0)
        rec.events.clear()
        nav.cycle()
        assert rec.held == {"a"}
        assert "turnaround_cliff_margin_right" in context.get_decision_analysis()["state"]

        # 4. Off-platform mob (dy=+130 > 42) and across-gap mob are skipped cleanly while patrolling
        off_plat_mob = DetectionBox("mob", 0.92, (480, 530, 520, 570), (500, 550), 164.0)
        across_gap_mob = DetectionBox("mob", 0.90, (50, 405, 90, 435), (70, 420), 530.0)
        context.player_pos = (32.0, 58.0)
        context.detected_mobs = [off_plat_mob, across_gap_mob]
        nav.cycle()
        dec = context.get_decision_analysis()
        reasons = {s["reason"] for s in dec["skipped_mobs"]}
        assert "off_platform_y" in reasons
        assert "across_platform_gap" in reasons

        # 5. Same-platform distant mob within platform span pulls player toward mob without jumping
        same_plat_right = DetectionBox("mob", 0.93, (820, 402, 860, 438), (840, 420), 240.0)
        context.player_pos = (45.0, 58.0)
        context.detected_mobs = [same_plat_right]
        rec.events.clear()
        nav.cycle()
        assert rec.held == {"d"}
        assert not any(ev[1] == "space" for ev in rec.events)
        assert context.get_decision_analysis()["state"] == "approach_right"

        # 6. Mob in weapon reach releases held movement and presses primary attack key
        in_reach_mob = DetectionBox("mob", 0.95, (650, 400, 700, 440), (675, 420), 75.0)
        context.detected_mobs = [in_reach_mob]
        rec.events.clear()
        nav.cycle()
        assert len(rec.held) == 0
        assert any(ev[0] == "down" and ev[1] == "ctrl" for ev in rec.events)

        # 7. Drop adapt updates platform anchor when guard is OFF; Drop guard pauses when ON
        context.detected_mobs = []
        context.player_pos = (45.0, 92.0)  # +34px drop > 16px tolerance
        nav.cycle()
        assert context.is_paused is False

        config.set("navigation.single_platform_guard", True)
        context.player_pos = (45.0, 130.0)  # +38px drop with guard ON
        nav.cycle()
        assert context.is_paused is True
        assert len(rec.held) == 0
    finally:
        nav.reset_patrol_state()
        config.switch_profile("mscw_modern", persist=False)
        context.is_running = False
        context.is_paused = False
        context.detected_mobs = []
        context.set_current_platform_bounds(None)
        context.set_player_screen_pos(0.0, 0.0)
        context.set_decision_analysis({})
        context.set_facing(None)


def test_auto_loot_periodic_and_yolo_same_platform_item_pickup(tmp_path, monkeypatch):
    from src.combat.hunting_strategy import DualModeNavigator
    from src.core.context import DetectionBox

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    config.set("navigation.patrol_mode", "generic")
    config.set("navigation.generic_patrol.cliff_margin_px", 4.0)
    config.set("navigation.generic_patrol.same_platform_y_tolerance_px", 50.0)
    config.set("navigation.single_platform_guard", False)
    config.set("combat.buffs_enabled", False)
    config.set("combat.auto_loot.enabled", True)
    config.set("combat.auto_loot.interval_sec", 0.30)
    config.set("combat.auto_loot.yolo_seek_enabled", True)
    config.set("combat.auto_loot.max_seek_distance_px", 320.0)
    config.set("combat.auto_loot.pickup_reach_x_px", 48.0)
    config.set("combat.auto_loot.burst_taps", 3)
    config.set("keybindings.loot", "v")

    cb = CommandBookLoader.load("resources/command_books/beginner.py")
    rec = RecordingInput()
    cb.input_ctrl = rec
    nav = DualModeNavigator(rec, cb)

    context.is_running = True
    context.is_paused = False
    context.lie_detector_active = False
    context.window_rect = {"left": 0, "top": 0, "width": 1280, "height": 720}
    context.set_current_platform_bounds((20.0, 80.0, 58.0))
    context.player_pos = (50.0, 58.0)
    context.set_player_screen_pos(600.0, 420.0)
    context.set_facing("right")
    context.detected_mobs = []
    context.detected_items = []

    try:
        # 1. Periodic loot taps custom loot key ('v') while cruising without ever pressing jump ('space')
        rec.events.clear()
        nav.last_loot_time = 0.0
        nav.cycle()
        assert any(ev[0] == "down" and ev[1] == "v" for ev in rec.events)
        assert not any(ev[1] == "space" for ev in rec.events)

        # 2. Off-platform item (dy=+140) and across-gap item are safely ignored (falls back to patrol)
        off_plat_item = DetectionBox("item", 0.90, (590, 545, 615, 570), (602, 558), 138.0)
        across_gap_item = DetectionBox("item", 0.91, (40, 405, 68, 433), (54, 419), 546.0)
        context.player_pos = (32.0, 58.0)
        context.detected_items = [off_plat_item, across_gap_item]
        nav.cycle()
        assert context.get_decision_analysis()["state"] == "patrol_right"

        # 3. Same-platform item within max_seek_distance approaches on foot without jumping
        seek_item = DetectionBox("item", 0.92, (745, 408, 775, 438), (760, 423), 160.0)
        context.player_pos = (45.0, 58.0)
        context.detected_items = [seek_item]
        rec.events.clear()
        nav.cycle()
        assert rec.held == {"d"}
        assert context.get_decision_analysis()["state"] == "approach_item_right"
        assert not any(ev[1] == "space" for ev in rec.events)

        # 4. Item inside pickup reach releases walking and executes 3-tap burst, then enters per-cluster cooldown
        close_item = DetectionBox("item", 0.95, (606, 408, 634, 436), (620, 422), 20.0)
        context.detected_items = [close_item]
        rec.events.clear()
        nav.cycle()
        assert len(rec.held) == 0
        loot_presses = [ev for ev in rec.events if ev[0] == "down" and ev[1] == "v"]
        assert len(loot_presses) == 3

        # Immediate next tick must NOT re-stall on the same unlootable cluster (cooldown active)
        rec.events.clear()
        nav.cycle()
        assert context.get_decision_analysis()["state"].startswith("patrol_")

        # 5. Lie detector active safeguard freezes movement and loot actions cleanly
        context.lie_detector_active = True
        nav._hold_direction("d")
        rec.events.clear()
        nav.cycle()
        assert len(rec.held) == 0
        assert context.get_decision_analysis()["state"] == "lie_detector_alert_paused"
    finally:
        nav.reset_patrol_state()
        config.switch_profile("mscw_modern", persist=False)
        context.is_running = False
        context.is_paused = False
        context.lie_detector_active = False
        context.detected_mobs = []
        context.detected_items = []
        context.set_current_platform_bounds(None)
        context.set_player_screen_pos(0.0, 0.0)
        context.set_decision_analysis({})
        context.set_facing(None)


def test_injured_mob_priority_and_unresponsive_stationary_false_mob_blacklist(tmp_path, monkeypatch):
    from src.combat.hunting_strategy import DualModeNavigator
    from src.core.config import config
    from src.core.context import DetectionBox

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    config.set("navigation.patrol_mode", "generic")
    config.set("navigation.enable_dynamic_hunting", True)
    config.set("combat.attack_reach_x", 100)
    config.set("combat.attack_reach_up", 40)
    config.set("combat.attack_reach_down", 50)
    config.set("combat.attack_cooldown_sec", 0.0)
    config.set("combat.unresponsive_mob_max_hits", 2)
    config.set("combat.unresponsive_mob_ignore_sec", 8.0)
    config.set("combat.auto_loot.enabled", True)
    config.set("combat.auto_loot.yolo_seek_enabled", True)

    cb = CommandBookLoader.load("resources/command_books/beginner.py")
    rec = RecordingInput()
    cb.input_ctrl = rec
    nav = DualModeNavigator(rec, cb)

    context.is_running = True
    context.is_paused = False
    context.lie_detector_active = False
    context.set_current_platform_bounds((20.0, 90.0, 58.0))
    context.player_pos = (50.0, 58.0)
    context.set_player_screen_pos(600.0, 420.0)
    context.set_facing("right")

    try:
        # 1. Injured mob (with hp_ratio / hp_bar_locked) is prioritized over a closer uninjured mob AND over items
        close_full_mob = DetectionBox("mob", 0.90, (535, 395, 575, 435), (555, 415), 45.0, hp_ratio=None)
        farther_injured_mob = DetectionBox(
            "mob", 0.85, (665, 395, 705, 435), (685, 415), 85.0, status="hp_bar_locked", hp_ratio=0.55
        )
        nearby_item = DetectionBox("item", 0.95, (605, 410, 630, 435), (618, 422), 18.0)
        context.detected_mobs = [close_full_mob, farther_injured_mob]
        context.detected_items = [nearby_item]

        rec.events.clear()
        nav.cycle()
        da = context.get_decision_analysis()
        assert da["state"].startswith("attack_")
        assert da["selected_target"]["dx_screen"] == pytest.approx(85.0)
        assert da["selected_target"]["hp_ratio"] == pytest.approx(0.55)

        # 2. Stationary X false-mob (e.g. item misclassified as mob, no HP bar, no X movement) is blacklisted after 2 hits
        context.detected_items = []
        false_mob = DetectionBox("mob", 0.75, (640, 398, 676, 434), (658, 416), 58.0, hp_ratio=None, is_moving_x=False)
        context.detected_mobs = [false_mob]

        # Hit 1
        nav.last_hunt_time = 0.0
        nav.cycle()
        assert context.get_decision_analysis()["state"].startswith("attack_")

        # Hit 2
        nav.last_hunt_time = 0.0
        nav.cycle()
        assert context.get_decision_analysis()["state"].startswith("attack_")

        # 3rd cycle: still stationary at X=658 with no HP bar -> blacklisted and resumes patrol instead of infinite swinging!
        nav.last_hunt_time = 0.0
        nav.cycle()
        da3 = context.get_decision_analysis()
        assert da3["state"].startswith("patrol_")
        assert any(m.get("reason") == "unresponsive_stationary_item_or_decor" for m in da3["skipped_mobs"])
    finally:
        nav.reset_patrol_state()
        config.switch_profile("mscw_modern", persist=False)
        context.is_running = False
        context.is_paused = False
        context.detected_mobs = []
        context.detected_items = []
        context.set_current_platform_bounds(None)
        context.set_player_screen_pos(0.0, 0.0)
        context.set_decision_analysis({})
        context.set_facing(None)


def test_pre_attack_tight_deadzone_overlap_and_turn_delay(tmp_path, monkeypatch):
    from src.combat.hunting_strategy import DualModeNavigator
    from src.core.config import config
    from src.core.context import DetectionBox, context

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))

    class _SeqInput:
        def __init__(self) -> None:
            self.seq: list[tuple[str, str]] = []

        def key_down(self, key: str) -> None:
            self.seq.append(("down", str(key)))

        def key_up(self, key: str) -> None:
            self.seq.append(("up", str(key)))

        def press(self, key: str, down_time: float = 0.05) -> None:
            self.seq.append(("press", str(key)))

        def release_all(self) -> None:
            self.seq.append(("release_all", "*"))

    sleeps: list[float] = []
    monkeypatch.setattr("src.combat.hunting_strategy.time.sleep", lambda s: sleeps.append(float(s)))

    seq_in = _SeqInput()
    nav = DualModeNavigator(seq_in)

    prev_dz = config.get("combat.facing_deadzone_px", 3.0)
    prev_delay = config.get("combat.turn_before_attack_delay_ms", 45)
    prev_left = config.get("keybindings.left", "left")
    prev_right = config.get("keybindings.right", "right")
    prev_atk = config.get("keybindings.attack", "ctrl")
    try:
        config.switch_profile("mscw_modern", persist=False)
        config.set("navigation.patrol_mode", "generic")
        config.set("combat.facing_deadzone_px", 3.0)
        config.set("combat.turn_before_attack_delay_ms", 45)
        config.set("keybindings.left", "left")
        config.set("keybindings.right", "right")
        config.set("keybindings.attack", "ctrl")
        config.set("combat.auto_loot.enabled", False)

        context.is_running = True
        context.is_paused = False
        context.set_player_pos(80.0, 90.0)
        context.set_current_platform_bounds((20.0, 140.0, 90.0))
        context.set_player_screen_pos(600.0, 420.0)
        context.set_facing("right", source="visual", confidence=0.90)

        # 1. Point-blank mob slightly behind player (-8px, well within old 18px blind zone)
        close_behind = DetectionBox("mob", 0.90, (574, 398, 610, 434), (592, 416), 8.0)
        context.detected_mobs = [close_behind]
        nav.last_hunt_time = 0.0
        seq_in.seq.clear()
        sleeps.clear()

        nav.cycle()
        # Must turn LEFT BEFORE attacking, wait turn settle delay (45ms), never hit facing right
        assert ("press", "left") in seq_in.seq
        assert ("press", "ctrl") in seq_in.seq
        assert seq_in.seq.index(("press", "left")) < seq_in.seq.index(("press", "ctrl"))
        assert any(abs(s - 0.045) < 1e-4 for s in sleeps)
        assert context.facing_direction == "left"

        # 2. Exact center overlap (dx_screen == 0px <= 3px deadzone) for a mob previously seen on the right
        nav._track_last_dx[9] = 22.0
        overlapped_mob = DetectionBox("mob", 0.92, (582, 398, 618, 434), (600, 416), 4.0, track_id=9)
        context.set_facing("left", source="visual", confidence=0.88)
        context.detected_mobs = [overlapped_mob]
        nav.last_hunt_time = 0.0
        seq_in.seq.clear()
        sleeps.clear()

        nav.cycle()
        assert ("press", "right") in seq_in.seq
        assert seq_in.seq.index(("press", "right")) < seq_in.seq.index(("press", "ctrl"))
        assert context.facing_direction == "right"
    finally:
        nav.reset_patrol_state()
        config.set("combat.facing_deadzone_px", prev_dz)
        config.set("combat.turn_before_attack_delay_ms", prev_delay)
        config.set("keybindings.left", prev_left)
        config.set("keybindings.right", prev_right)
        config.set("keybindings.attack", prev_atk)
        config.switch_profile("mscw_modern", persist=False)
        context.is_running = False
        context.is_paused = False
        context.detected_mobs = []
        context.set_current_platform_bounds(None)
        context.set_player_screen_pos(0.0, 0.0)
        context.set_decision_analysis({})
        context.set_facing(None)


def test_patrol_mode_off_strict_assist_only_and_watchdog_disabled(tmp_path, monkeypatch):
    import time
    from src.combat.hunting_strategy import DualModeNavigator
    from src.core.context import DetectionBox
    from src.safety.watchdog import Watchdog

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    config.set("navigation.patrol_mode", "off")
    config.set("navigation.enable_dynamic_hunting", True)
    config.set("combat.auto_loot.enabled", True)
    config.set("combat.buffs_enabled", True)
    config.set("combat.buff_scheduler.entries", [
        {
            "id": "custom_speed_pill",
            "name": "Speed Pill",
            "duration_sec": 60.0,
            "cooldown_sec": 0.0,
            "hotkey": "5",
            "enabled": True,
        }
    ])
    config.set("safety.rune_solver.enabled", True)
    config.set("safety.watchdog.enabled", True)
    config.set("safety.watchdog.stuck_threshold", 0.01)

    cb = CommandBookLoader.load("resources/command_books/beginner.py")
    rec = RecordingInput()
    cb.input_ctrl = rec
    nav = DualModeNavigator(rec, cb)
    wd = Watchdog()

    context.is_running = True
    context.is_paused = False
    context.is_capturing = True
    context.lie_detector_active = False
    context.rune_active = True
    context.rune_pos = (40.0, 40.0)
    context.set_current_platform_bounds((20.0, 80.0, 58.0))
    context.player_pos = (50.0, 58.0)
    context.set_player_screen_pos(600.0, 420.0)
    context.detected_mobs = [DetectionBox("mob", 0.95, (620, 400, 660, 440), (640, 420), 40.0)]
    context.detected_items = [DetectionBox("item", 0.95, (605, 410, 625, 430), (615, 420), 15.0)]
    context.last_move_time = time.time() - 999.0

    try:
        # Watchdog unstuck recovery stays completely disabled while patrol_mode == "off"
        assert wd.check() is False

        rec.events.clear()
        nav.cycle()

        pressed = [ev[1] for ev in rec.events if ev[0] == "down"]
        assert pressed == ["5"]
        assert len(rec.held) == 0

        dec = context.get_decision_analysis()
        assert dec["patrol_mode"] == "off"
        assert dec["state"] == "patrol_off_assist_only"

        # Captureless tick_buffs_only() also triggers timed buffs cleanly without vision
        context.is_capturing = False
        nav.buff_scheduler.reset_timers()
        rec.events.clear()
        nav.tick_buffs_only()
        pressed_nocap = [ev[1] for ev in rec.events if ev[0] == "down"]
        assert pressed_nocap == ["5"]
    finally:
        nav.reset_patrol_state()
        config.set("combat.buff_scheduler.entries", [])
        config.switch_profile("mscw_modern", persist=False)
        context.is_running = False
        context.is_paused = False
        context.is_capturing = False
        context.rune_active = False
        context.detected_mobs = []
        context.detected_items = []
        context.set_current_platform_bounds(None)
        context.set_player_screen_pos(0.0, 0.0)
        context.set_decision_analysis({})
        context.set_active_buff_bonuses(0.0, 0.0, [])


def test_timed_buff_scheduler_math_spacing_preset_dedup_and_profile_isolation(tmp_path, monkeypatch):
    from src.combat.buff_scheduler import TimedBuffEntry, TimedBuffScheduler, effective_recast_interval
    from src.combat.hunting_strategy import DualModeNavigator

    # 1. Effective interval boundary math
    assert effective_recast_interval(120.0, 0.0, 2.0) == pytest.approx(118.0)
    assert effective_recast_interval(2.0, 0.0, 2.0) == pytest.approx(2.0)
    assert effective_recast_interval(30.0, 45.0, 2.0) == pytest.approx(45.0)
    assert effective_recast_interval(0.0, 0.0, 2.0) == pytest.approx(0.0)

    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=True)
    config.set("combat.buffs_enabled", True)
    config.set("combat.buff_scheduler.pre_cast_sec", 2.0)
    # Default stagger interval is 800ms (avoids game animation lock swallowing second 100s buff)
    assert config.get("combat.buff_scheduler.cast_interval_ms") == 800
    config.set("combat.buff_scheduler.entries", [])

    rec = RecordingInput()
    cb = CommandBookLoader.load("resources/command_books/assassin.py", rec)
    sched = TimedBuffScheduler()

    try:
        # 2. Import job presets idempotently + isolate across profiles
        added, updated = sched.import_job_presets(cb)
        assert (added, updated) == (1, 0)
        assert sched.import_job_presets(cb) == (0, 0)

        haste_key = config.get("keybindings.buff_1", "1")
        entries = sched.get_entries()
        assert len(entries) == 1
        assert entries[0].preset_key == "haste"

        config.switch_profile("classic_cn", persist=True)
        assert sched.get_entries() == []
        config.switch_profile("mscw_modern", persist=True)
        assert len(sched.get_entries()) == 1

        # 3. Sequential non-blocking cast spacing (800ms default) + CommandBook.last_casts sync + status telemetry
        custom_entry = TimedBuffEntry(
            id="custom_booster",
            name="Booster Pill",
            duration_sec=100.0,
            cooldown_sec=0.0,
            hotkey="6",
            enabled=True,
            speed_bonus=15.0,
        )
        entries[0].duration_sec = 100.0
        entries.append(custom_entry)
        saved = sched.save_entries(entries)

        rec.events.clear()
        first_batch = sched.tick(rec, command_book=cb, now=100.0)
        assert [e.id for e in first_batch] == [saved[0].id]
        assert cb.buffs.last_casts["haste"] == pytest.approx(100.0)

        # Within 800ms spacing (e.g. 200ms and 500ms) -> defers second 100s buff cleanly without sleeping
        assert sched.tick(rec, command_book=cb, now=100.20) == []
        assert sched.tick(rec, command_book=cb, now=100.50) == []

        # After >= 800ms -> casts second due buff and records active timer
        second_batch = sched.tick(rec, command_book=cb, now=100.85)
        assert [e.id for e in second_batch] == ["custom_booster"]
        assert [ev[1] for ev in rec.events if ev[0] == "down"] == [haste_key, "6"]

        st = sched.get_entry_status(saved[1], now=110.85)
        assert st["state"] == "active"
        assert st["remaining_sec"] == pytest.approx(90.0)
        assert st["recast_in_sec"] == pytest.approx(88.0)

        # Dynamic custom cast_interval_ms change takes effect immediately
        config.set("combat.buff_scheduler.cast_interval_ms", 250)
        assert TimedBuffScheduler._cast_spacing_sec() == pytest.approx(0.25)

        # Focus-blocked input controller suppresses tick cleanly without consuming timers
        rec.set_input_blocker(lambda: True)
        assert sched.tick(rec, command_book=cb, now=300.0) == []
        rec.set_input_blocker(None)

        # 4. Planner ownership suppresses CommandBook.buffs double-cast AND disabled-preset ghost-cast
        import time
        nav = DualModeNavigator(rec, cb)
        updated_entries = nav.buff_scheduler.get_entries()
        updated_entries[0].enabled = False
        nav.buff_scheduler.save_entries(updated_entries)
        nav.buff_scheduler._last_casts["custom_booster"] = time.time()
        cb.buffs.last_cast = 0.0
        cb.buffs.last_casts.clear()

        rec.events.clear()
        nav._sync_buffs_and_bonuses()
        assert rec.events == []
        assert context.active_buff_speed_bonus == pytest.approx(15.0)
        assert "Booster Pill" in context.active_buff_names
    finally:
        config.set("combat.buff_scheduler.entries", [])
        config.switch_profile("mscw_modern", persist=False)
        context.set_active_buff_bonuses(0.0, 0.0, [])
        context.is_running = False
        context.is_paused = False


