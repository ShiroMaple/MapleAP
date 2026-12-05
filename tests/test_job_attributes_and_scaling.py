"""
Unit and UI tests for:
1. Dynamic Speed% / Jump% kinematics scaling (100% baseline + combat buff modifiers).
2. Inheritable Job CommandBooks (`Thief` -> `Assassin` Haste buff & `JumpThrow` / 跳镖).
3. One-shot unbuffed `CHARACTER STAT` OCR state-machine & `RapidOCR` integration.
4. Empirical attack reach sampling, multi-signal auto hit-probe, and DebugCanvas border drag.
5. MainWindow layout (Job panel moved into bottom dock, top bar simplified, Chinese/English UI).
"""

from __future__ import annotations
import os
import sys
import time
from typing import List, Set, Tuple
import numpy as np
import pytest

from src.combat.jump_throw import (
    JumpThrowMacroGuard,
    execute_jump_throw_combo,
)
from src.combat.loader import CommandBookLoader, apply_job_to_runtime, save_job_attack_reach
from src.combat.physics import PhysicsController
from src.combat.hunting_strategy import DualModeNavigator
from src.combat.reach_calibrator import AttackReachCalibrator, detect_attack_hit
from src.core.config import config
from src.core.context import DetectionBox, context
from src.core.i18n import i18n
from src.gui.qt_compat import QApplication, Qt
from src.gui.main_window import MainWindow
from src.input.windows import MSAP_INPUT_EXTRA_INFO, key_name_to_vks


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if not app:
        app = QApplication(sys.argv)
    return app
from src.input.base import BaseInput
from src.vision.stat_checker import CharacterStatChecker, OcrTextBox, parse_stat_panel_boxes


class RecordingInput(BaseInput):
    """Captures exact keyboard & mouse events cleanly for verification."""

    def __init__(self) -> None:
        self.events: List[Tuple[str, str, Set[str]]] = []
        self.clicks: List[Tuple[int, int, str]] = []
        self.held: Set[str] = set()

    def key_down(self, key: str) -> None:
        self.held.add(key)
        self.events.append(("down", key, set(self.held)))

    def key_up(self, key: str) -> None:
        self.held.discard(key)
        self.events.append(("up", key, set(self.held)))

    def press(self, key: str, down_time=None) -> None:
        self.key_down(key)
        self.key_up(key)

    def click(self, target, button="left") -> None:
        self.clicks.append((int(target[0]), int(target[1]), str(button)))

    def release_all(self) -> None:
        for k in list(self.held):
            self.key_up(k)


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path, monkeypatch):
    orig_user = config.user_path
    orig_profile = config.get("active_profile", "mscw_modern")
    orig_lang = i18n.current_language
    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    config.switch_profile("mscw_modern", persist=False)
    config.set("combat.character_stats.base_speed_pct", 100.0)
    config.set("combat.character_stats.base_jump_pct", 100.0)
    config.set("combat.character_stats.max_speed_pct", 140.0)
    config.set("combat.character_stats.max_jump_pct", 123.0)
    config.set("combat.jobs", {})
    config.set("combat.jump_throw.hotkey", "")
    config.set("combat.jump_throw.attack_delay_ms", 25)
    config.set("combat.jump_throw.repeat_interval_ms", 620)
    context.clear_manual_buffs()
    context.reach_drag_edit_enabled = False
    yield
    context.is_running = False
    context.is_paused = False
    context.detected_mobs = []
    context.clear_manual_buffs()
    context.reach_drag_edit_enabled = False
    i18n.set_language(orig_lang)
    config.user_path = orig_user
    config.switch_profile(orig_profile, persist=False)


def test_physics_scaling_speed_and_jump_kinematics():
    rec = RecordingInput()
    phys = PhysicsController(rec)

    # 1. Baseline 100% / 100%
    assert phys.effective_walk_speed_px_per_sec() == pytest.approx(14.0)
    assert phys.effective_jump_apex_ms() == pytest.approx(400.0)
    assert phys.effective_jump_airtime_ms() == pytest.approx(740.0)
    assert phys.effective_takeoff_base_dx() == pytest.approx(7.0)
    assert phys.solve_jump_params(7.0, is_same_facing=True).regime == "coast"

    # 2. Apply Haste-like bonuses (+40% Speed, +23% Jump) via runtime buff context
    context.set_active_buff_bonuses(40.0, 23.0, ["haste"])
    assert phys.effective_walk_speed_px_per_sec() == pytest.approx(19.6)
    assert phys.effective_jump_apex_ms() == pytest.approx(492.0)
    assert phys.effective_jump_airtime_ms() == pytest.approx(910.2)
    # 7.0 * 1.40 * 1.23 = 12.054 px -> 12.0 px jump now resolves cleanly inside coast regime
    assert phys.effective_takeoff_base_dx() == pytest.approx(12.054)
    plan = phys.solve_jump_params(12.0, is_same_facing=True)
    assert plan.regime == "coast"

    # 3. Respect configured upper caps (e.g. 140% Speed / 123% Jump)
    config.set("combat.character_stats.base_speed_pct", 120.0)
    context.set_active_buff_bonuses(50.0, 40.0, ["overflow"])
    eff_s, eff_j = context.get_effective_stats()
    assert eff_s == pytest.approx(140.0)
    assert eff_j == pytest.approx(123.0)


def test_job_inheritance_thief_and_assassin_buff_and_jump_throw():
    available = [jid for jid, _ in CommandBookLoader.list_available_jobs()]
    assert "beginner" in available
    assert "thief" in available
    assert "assassin" in available
    assert "_base" not in available

    rec = RecordingInput()
    cb_thief = CommandBookLoader.load("resources/command_books/thief.py", rec)
    cb_assassin = CommandBookLoader.load("resources/command_books/assassin.py", rec)
    assert cb_thief is not None and cb_assassin is not None

    # 2nd-job Assassin inherits `jump_throw` feature & `jumpthrow` command directly from Thief
    assert [f.key for f in cb_thief.job_features] == ["jump_throw"]
    assert [f.key for f in cb_assassin.job_features] == ["jump_throw"]
    assert "jumpthrow" in cb_assassin.commands
    assert len(cb_assassin.buff_specs) == 1
    assert cb_assassin.buff_specs[0].key == "haste"

    # Apply assassin job, configure target inside reach, verify Haste casts & scales stats + triggers jumpthrow
    apply_job_to_runtime(cb_assassin)
    assert config.get("combat.attack_reach_x") == pytest.approx(440.0)

    context.is_running = True
    context.is_paused = False
    context.player_screen_pos = (500.0, 400.0)
    context.facing_direction = "right"
    context.detected_mobs = [
        DetectionBox(class_name="mob", confidence=0.9, bbox=(650, 360, 700, 400), center=(675, 380))
    ]

    nav = DualModeNavigator(rec, cb_assassin)
    cb_assassin.buffs.last_casts.clear()
    cb_assassin.buffs.last_cast = 0.0
    rec.events.clear()
    nav.cycle()

    # Should press Haste buff (`3`), then execute JumpThrow (`space` before `ctrl`)
    keys_pressed = [ev[1] for ev in rec.events if ev[0] == "down"]
    assert "3" in keys_pressed
    assert "space" in keys_pressed and "ctrl" in keys_pressed
    assert keys_pressed.index("space") < keys_pressed.index("ctrl")
    assert context.active_buff_speed_bonus == pytest.approx(40.0)
    assert context.active_buff_jump_bonus == pytest.approx(23.0)

    # Disabling `jump_throw` smoothly reverts attack selection to regular `attack`
    config.set("combat.jobs.assassin.features.jump_throw", False)
    assert cb_assassin.resolve_attack_action() == "attack"


def test_stat_checker_ocr_state_machine_and_real_screenshot():
    # 1. Verify layout-relative OCR row parsing cleanly extracts SPEED & JUMP
    boxes = [
        OcrTextBox("CHARACTER STAT", 0.99, 10, 10, 120, 26),
        OcrTextBox("DETAIL", 0.95, 130, 350, 180, 370),
        OcrTextBox("SPEED", 0.99, 278, 302, 317, 317),
        OcrTextBox("108%", 1.00, 364, 301, 410, 318),
        OcrTextBox("JUMP", 1.00, 279, 327, 311, 342),
        OcrTextBox("104%", 1.00, 363, 324, 411, 345),
    ]
    spd, jmp, detail_pt = parse_stat_panel_boxes(boxes)
    assert spd == pytest.approx(108.0)
    assert jmp == pytest.approx(104.0)
    assert detail_pt == (155, 360)

    # 2. Verify end-to-end auto-open + dynamic DETAIL click + close state machine
    class FakeCapturer:
        window_handle = 42

        def find_window(self):
            return 42

        def focus_window(self, hwnd):
            return True

        def get_window_rect(self, hwnd):
            return {"left": 100, "top": 200, "width": 1280, "height": 720}

        def grab(self):
            return np.zeros((720, 1280, 3), dtype=np.uint8)

    stages = [
        [],  # Frame 0: Panel closed
        [OcrTextBox("DETAIL", 0.98, 300, 400, 360, 424)],  # Frame 1: Opened panel without DETAIL expanded
        [
            OcrTextBox("SPEED", 0.99, 420, 310, 465, 326),
            OcrTextBox("115%", 0.99, 510, 310, 550, 326),
            OcrTextBox("JUMP", 0.99, 420, 336, 460, 352),
            OcrTextBox("107%", 0.99, 510, 336, 550, 352),
        ],  # Frame 2: Expanded DETAIL with Speed & Jump visible
    ]
    stage_idx = {"i": 0}

    def fake_ocr(_frame):
        i = min(stage_idx["i"], len(stages) - 1)
        stage_idx["i"] += 1
        return stages[i]

    config.set("keybindings.ability", "y")
    context.is_capturing = False
    rec = RecordingInput()
    checker = CharacterStatChecker(ocr_runner=fake_ocr, sleep_fn=lambda _s: None)
    res = checker.check_unbuffed_stats(FakeCapturer(), rec, save=True)

    assert res.success is True
    assert res.toggled_panel is True
    assert res.detail_clicked is True
    assert res.speed_pct == pytest.approx(115.0)
    assert res.jump_pct == pytest.approx(107.0)
    # Opened and restored closed using dynamic `ability` hotkey (`y`), clicked DETAIL at window offset + center
    down_keys = [ev[1] for ev in rec.events if ev[0] == "down"]
    assert down_keys == ["y", "y"]
    assert rec.clicks == [(100 + 330, 200 + 412, "left")]
    assert config.get("combat.character_stats.base_speed_pct") == pytest.approx(115.0)
    assert config.get("combat.character_stats.base_jump_pct") == pytest.approx(107.0)

    # 3. Also test real RapidOCR directly on uploaded MSCW screenshot when present in workspace artifact
    sample_png = r"C:\Users\shiro\.gemini\antigravity\brain\dd4b635f-a7ce-40da-a7e7-227387b5e9fe\.user_uploaded\media_1794625818665_f048a03d.png"
    if os.path.exists(sample_png):
        import cv2
        from src.vision.stat_checker import run_ocr_on_frame

        img = cv2.imread(sample_png)
        s_real, j_real, _ = parse_stat_panel_boxes(run_ocr_on_frame(img))
        assert s_real == pytest.approx(100.0)
        assert j_real == pytest.approx(100.0)


def test_reach_calibrator_nearest_sample_and_auto_hit_probe():
    context.window_rect = {"left": 0, "top": 0, "width": 1280, "height": 720}
    context.player_screen_pos = (400.0, 400.0)
    context.detected_mobs = [
        DetectionBox("mob", 0.9, bbox=(580, 355, 625, 402), center=(602, 378)),  # edge dx = 180
        DetectionBox("mob", 0.9, bbox=(380, 250, 420, 290), center=(400, 270)),  # above: 400 - 290 = 110
        DetectionBox("mob", 0.9, bbox=(385, 480, 425, 520), center=(405, 500)),  # below: 480 - 400 = 80
    ]

    rx = AttackReachCalibrator.sample_nearest_mob_reach("x", "thief", padding_px=6.0, save=True)
    rup = AttackReachCalibrator.sample_nearest_mob_reach("up", "thief", padding_px=6.0, save=True)
    rdn = AttackReachCalibrator.sample_nearest_mob_reach("down", "thief", padding_px=6.0, save=True)
    assert rx.success and rx.measured_px == pytest.approx(186.0)
    assert rup.success and rup.measured_px == pytest.approx(116.0)
    assert rdn.success and rdn.measured_px == pytest.approx(86.0)
    assert config.get("combat.jobs.thief.attack_reach_x") == pytest.approx(186.0)

    # Verify knockback hit detection & ROI flash detection
    target = DetectionBox("mob", 0.9, bbox=(550, 360, 590, 400), center=(570, 380))
    kb_mobs = [DetectionBox("mob", 0.9, bbox=(570, 360, 610, 400), center=(590, 380))]
    hit, reason = detect_attack_hit(None, [], target, kb_mobs, (400.0, 400.0))
    assert hit and reason == "knockback"

    pre = np.zeros((450, 700, 3), dtype=np.uint8)
    post = pre.copy()
    post[300:360, 545:595] = 180
    hit_roi, reason_roi = detect_attack_hit(pre, [post], target, [target], (400.0, 400.0), idle_roi_diff=1.0)
    assert hit_roi and reason_roi.startswith("roi_spike")

    # Verify auto_probe_reach_x steps inward & records hit upon vanish
    rec = RecordingInput()
    context.is_capturing = True
    context.latest_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    context.player_screen_pos = (400.0, 400.0)
    context.facing_direction = "right"
    context.detected_mobs = [DetectionBox("mob", 0.9, bbox=(540, 360, 580, 400), center=(560, 380))]

    class ProbeKillerInput(RecordingInput):
        def __init__(self) -> None:
            super().__init__()
            self.swings = 0

        def key_up(self, key: str) -> None:
            super().key_up(key)
            # Walking right brings stationary mob ~30px closer
            if key == str(config.get("keybindings.right", "d")) and context.detected_mobs:
                m = context.detected_mobs[0]
                x1, y1, x2, y2 = m.bbox
                context.detected_mobs = [DetectionBox("mob", 0.9, (x1 - 30, y1, x2 - 30, y2), (m.center[0] - 30, m.center[1]))]

        def press(self, key: str, down_time=None) -> None:
            super().press(key, down_time=down_time)
            if key == str(config.get("keybindings.attack", "ctrl")):
                self.swings += 1
                if self.swings >= 2:
                    context.detected_mobs = []

    killer = ProbeKillerInput()
    cal = AttackReachCalibrator(sleep_fn=lambda _s: None)
    probe_res = cal.auto_probe_reach_x(job_name="beginner", input_ctrl=killer, max_steps=4)
    assert probe_res.success is True
    assert probe_res.probes_attempted == 2
    assert probe_res.measured_px is not None and 110.0 <= probe_res.measured_px <= 125.0


def test_gui_bottom_job_panel_and_canvas_drag_edit(qapp):
    i18n.set_language("zh_CN")
    win = MainWindow()
    try:
        # 1. Verify Job selector relocated from top ribbon to dedicated bottom JobAttributePanel
        assert not hasattr(win, "combo_job")
        assert not hasattr(win, "lbl_job")
        assert hasattr(win, "job_panel")
        assert win.job_panel.lbl_job.text() == "职业:"

        # 2. Switching job updates CommandBook, Reach, and dynamic feature checkboxes
        idx_assassin = win.job_panel.combo_job.findData("assassin")
        assert idx_assassin >= 0
        win.job_panel.combo_job.setCurrentIndex(idx_assassin)
        qapp.processEvents()

        assert win.job_panel.spin_reach_x.value() == pytest.approx(440.0)
        assert "jump_throw" in win.job_panel._feature_checks
        assert "haste" in win.job_panel._buff_checks

        # 3. Toggling Haste manual buff preview recalculates effective physics readout live
        win.job_panel._buff_checks["haste"].setChecked(True)
        qapp.processEvents()
        assert "140%" in win.job_panel.lbl_effective_physics.text()
        assert "123%" in win.job_panel.lbl_effective_physics.text()
        assert "19.6" in win.job_panel.lbl_effective_physics.text()

        # 4. Collapsing Job panel hides cards smoothly
        win.job_panel.btn_collapse.click()
        qapp.processEvents()
        assert win.job_panel.is_collapsed is True
        assert win.job_panel.cards_container.isVisible() is False
        win.job_panel.btn_collapse.click()
        qapp.processEvents()
        assert win.job_panel.is_collapsed is False

        # 5. Editing reach on one job stays isolated per job when switching back to beginner
        win.job_panel.spin_reach_x.setValue(465.0)
        qapp.processEvents()
        idx_beg = win.job_panel.combo_job.findData("beginner")
        win.job_panel.combo_job.setCurrentIndex(idx_beg)
        qapp.processEvents()
        assert win.job_panel.spin_reach_x.value() == pytest.approx(135.0)

        win.job_panel.combo_job.setCurrentIndex(idx_assassin)
        qapp.processEvents()
        assert win.job_panel.spin_reach_x.value() == pytest.approx(465.0)

        # 6. Verify DebugCanvas interactive drag-handle geometry & reach update signal
        context.latest_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        context.player_screen_pos = (640.0, 388.0)
        win.tabs.setCurrentIndex(0)
        win.show()
        win.resize(1120, 820)
        win.job_panel.btn_drag_reach.setChecked(True)
        qapp.processEvents()
        win.grab()
        qapp.processEvents()

        # Simulate right-edge hit test & direct signal propagation to JobPanel + config persistence
        assert win.canvas._hit_test_reach_edge(640.0 + 465.0, 388.0) == "right"
        win.canvas.reach_edit_committed.emit(312.0, 95.0, 62.0)
        qapp.processEvents()
        assert win.job_panel.spin_reach_x.value() == pytest.approx(312.0)
        assert config.get("combat.jobs.assassin.attack_reach_x") == pytest.approx(312.0)

        # 7. Verify 25 MSCW advancement tree ordering, `[占位]` badges, and language re-translation
        combo_ids = [win.job_panel.combo_job.itemData(i) for i in range(win.job_panel.combo_job.count())]
        assert combo_ids == [
            "beginner",
            "warrior",
            "fighter",
            "crusader",
            "page",
            "white_knight",
            "spearman",
            "dragon_knight",
            "magician",
            "fp_wizard",
            "fp_mage",
            "il_wizard",
            "il_mage",
            "cleric",
            "priest",
            "bowman",
            "hunter",
            "ranger",
            "crossbowman",
            "sniper",
            "thief",
            "assassin",
            "hermit",
            "bandit",
            "chief_bandit",
            "default",
        ]
        idx_bandit = win.job_panel.combo_job.findData("bandit")
        idx_hermit = win.job_panel.combo_job.findData("hermit")
        assert win.job_panel.combo_job.itemText(idx_assassin) == "刺客 (Assassin · 2转)"
        assert win.job_panel.combo_job.itemText(idx_bandit) == "侠盗 (Bandit · 2转) [占位]"
        assert win.job_panel.combo_job.itemText(idx_hermit) == "隐士 (Hermit · 3转) [占位]"

        win.job_panel.combo_job.setCurrentIndex(idx_hermit)
        qapp.processEvents()
        assert "jump_throw" in win.job_panel._feature_checks
        assert "haste" in win.job_panel._buff_checks

        i18n.set_language("en_US")
        win.job_panel.retranslate_ui()
        assert win.job_panel.combo_job.itemText(idx_bandit) == "Bandit (2nd Job) [Placeholder]"
    finally:
        win.close()


def test_full_25_mscw_job_tree_mro_and_placeholder_semantics():
    entries = CommandBookLoader.list_job_entries()
    entry_map = {e.job_id: e for e in entries}
    assert len(entries) == 26

    # Verified vs placeholder expectations
    for verified_id in ("beginner", "thief", "assassin", "default"):
        assert entry_map[verified_id].is_placeholder is False

    placeholder_ids = [e.job_id for e in entries if e.is_placeholder]
    assert len(placeholder_ids) == 22

    rec = RecordingInput()

    # Hermit (3转) inherits Assassin Haste buff, 440px throw reach, and JumpThrow enabled
    cb_hermit = CommandBookLoader.load("resources/command_books/hermit.py", rec)
    assert cb_hermit is not None
    assert cb_hermit.is_placeholder is True
    assert cb_hermit.default_attack_reach["attack_reach_x"] == pytest.approx(440.0)
    assert cb_hermit.get_feature_states()["jump_throw"] is True
    assert [b.key for b in cb_hermit.buff_specs] == ["haste"]
    assert cb_hermit.resolve_attack_action() == "jumpthrow"

    # Bandit (2转 侠盗) & Chief Bandit (3转 豪侠) inherit Thief branch while defaulting JumpThrow OFF & melee reach
    for daggers_id in ("bandit", "chief_bandit"):
        cb_dag = CommandBookLoader.load(f"resources/command_books/{daggers_id}.py", rec)
        assert cb_dag is not None
        assert cb_dag.is_placeholder is True
        assert cb_dag.default_attack_reach["attack_reach_x"] == pytest.approx(135.0)
        assert cb_dag.get_feature_states()["jump_throw"] is False
        assert cb_dag.resolve_attack_action() == "attack"

    # Multi-tier skeleton jobs across Warrior / Magician / Bowman execute baseline attack cleanly
    for skeleton_id in ("crusader", "white_knight", "dragon_knight", "fp_mage", "il_mage", "priest", "ranger", "sniper"):
        cb_sk = CommandBookLoader.load(f"resources/command_books/{skeleton_id}.py", rec)
        assert cb_sk is not None
        assert cb_sk.is_placeholder is True
        rec.events.clear()
        assert cb_sk.execute(cb_sk.resolve_attack_action()) is True
        assert any(ev == ("down", "ctrl", {"ctrl"}) for ev in rec.events)


def test_jump_throw_combo_instant_takeoff_and_direction_concurrency():
    rec = RecordingInput()
    config.set("keybindings.jump", "space")
    config.set("keybindings.attack", "page down")
    config.set("combat.jump_throw.attack_delay_ms", 18)

    # Simulate user or AI holding 'left' arrow concurrently
    rec.key_down("left")
    rec.events.clear()

    # 1. Manual trigger hotkey ('a') stays decoupled: JumpThrow emits keybindings.attack ('page down')
    config.set("combat.jump_throw.hotkey", "a")
    cb_assassin = CommandBookLoader.load("resources/command_books/assassin.py", rec)
    assert cb_assassin is not None
    t0 = time.perf_counter()
    assert cb_assassin.execute("jumpthrow") is True
    elapsed = time.perf_counter() - t0

    downs = [ev[1] for ev in rec.events if ev[0] == "down"]
    ups = [ev[1] for ev in rec.events if ev[0] == "up"]
    assert downs == ["space", "page down"]
    assert set(ups) == {"space", "page down"}
    # Left directional key must remain physically/logically undisturbed
    assert "left" in rec.held
    assert "left" not in ups
    # Instant takeoff delay (~18ms + ~52ms hold), much faster than old apex delay (~100-210ms)
    assert 0.02 <= elapsed < 0.14

    # 2. Updating keybindings.attack dynamically reflects in JumpThrow output
    rec.events.clear()
    config.set("combat.jump_throw.hotkey", "")
    config.set("keybindings.attack", "ctrl")
    assert execute_jump_throw_combo(rec) is True
    downs_fallback = [ev[1] for ev in rec.events if ev[0] == "down"]
    assert downs_fallback == ["space", "ctrl"]
    assert "left" in rec.held


def test_jump_throw_macro_guard_interception_anti_mispress_and_hold_repeat():
    rec = RecordingInput()
    config.set("keybindings.jump", "alt")
    config.set("keybindings.attack", "page down")
    config.set("combat.jump_throw.attack_delay_ms", 5)
    config.set("combat.jump_throw.repeat_interval_ms", 160)

    state = {"active": True}
    phys_probe = {"a": None}
    guard = JumpThrowMacroGuard(
        input_provider=lambda: rec,
        is_active_fn=lambda: state["active"],
        vk_resolver=key_name_to_vks,
        physical_vk_down_fn=lambda vk: phys_probe["a"] if vk == 0x41 else None,
        install_os_hook=False,
    )
    try:
        guard.start(enabled=True, hotkey="a")
        vk_a = 0x41
        vk_c = 0x43
        vk_left = 0x25
        vk_lshift = 0xA0
        vk_lctrl = 0xA2
        vk_lalt = 0xA4

        # 1. Self-injected MSAP synthetic keys & injected events NEVER re-trigger macro
        assert guard.handle_hook_event(True, vk_a, is_injected=True) is False
        assert guard.handle_hook_event(True, vk_a, is_injected=False, extra_info=MSAP_INPUT_EXTRA_INFO) is False
        assert guard.handle_hook_event(True, vk_lalt, is_injected=False, extra_info=MSAP_INPUT_EXTRA_INFO) is False

        # 2. Unbound/other keys (e.g. 'c', 'left') always pass through untriggered
        assert guard.handle_hook_event(True, vk_c) is False
        assert guard.handle_hook_event(True, vk_left) is False
        assert len(rec.events) == 0

        # 3. Paused / unfocused gate (`active=False`) ignores trigger hotkey
        state["active"] = False
        assert guard.handle_hook_event(True, vk_a) is False
        assert guard.handle_hook_event(False, vk_a) is False
        state["active"] = True

        # 4. Standard anti-mispress: extra physical Shift/Ctrl/Alt modifiers block trigger
        assert guard.handle_hook_event(True, vk_lshift) is False
        assert guard.handle_hook_event(True, vk_a) is False
        assert guard.handle_hook_event(False, vk_a) is False
        assert guard.handle_hook_event(False, vk_lshift) is False

        assert guard.handle_hook_event(True, vk_lctrl) is False
        assert guard.handle_hook_event(True, vk_a) is False
        assert guard.handle_hook_event(False, vk_a) is False
        assert guard.handle_hook_event(False, vk_lctrl) is False
        assert len(rec.events) == 0

        # 5. Scheme-A pass-through (`suppress_raw=False`): 'a' passes through (returns False),
        # fires Jump + keybindings.attack ('alt' + 'page down') immediately, and repeats on hold cadence
        assert guard.handle_hook_event(True, vk_a) is False
        # Hardware auto-repeat KEYDOWN also passes through cleanly without double-stacking
        assert guard.handle_hook_event(True, vk_a) is False

        deadline = time.perf_counter() + 1.0
        while sum(1 for ev in rec.events if ev[0] == "down" and ev[1] == "page down") < 2 and time.perf_counter() < deadline:
            time.sleep(0.02)

        cycles_while_held = sum(1 for ev in rec.events if ev[0] == "down" and ev[1] == "page down")
        assert cycles_while_held >= 2
        downs = [ev[1] for ev in rec.events if ev[0] == "down"]
        assert downs[:4] == ["alt", "page down", "alt", "page down"]

        # Release 'a' -> pass-through KEYUP (returns False) & hold-repeat stops promptly
        assert guard.handle_hook_event(False, vk_a) is False
        count_at_release = sum(1 for ev in rec.events if ev[0] == "down" and ev[1] == "page down")
        time.sleep(0.26)
        assert sum(1 for ev in rec.events if ev[0] == "down" and ev[1] == "page down") == count_at_release

        # 6. Physical probe fail-safe stops hold-repeat if OS KEYUP was ever dropped
        rec.events.clear()
        phys_probe["a"] = True
        assert guard.handle_hook_event(True, vk_a) is False
        deadline = time.perf_counter() + 0.5
        while not any(ev[0] == "down" and ev[1] == "page down" for ev in rec.events) and time.perf_counter() < deadline:
            time.sleep(0.01)
        phys_probe["a"] = False
        time.sleep(0.28)
        assert sum(1 for ev in rec.events if ev[0] == "down" and ev[1] == "page down") == 1
        phys_probe["a"] = None

        # 7. Updating keybindings.attack dynamically reflects on manual trigger without re-hooking
        rec.events.clear()
        config.set("keybindings.attack", "ctrl")
        assert guard.handle_hook_event(True, vk_a) is False
        deadline = time.perf_counter() + 0.5
        while not any(ev[0] == "down" and ev[1] == "ctrl" for ev in rec.events) and time.perf_counter() < deadline:
            time.sleep(0.01)
        assert guard.handle_hook_event(False, vk_a) is False
        ctrl_downs = [ev[1] for ev in rec.events if ev[0] == "down"]
        assert ctrl_downs[:2] == ["alt", "ctrl"]
    finally:
        guard.stop()


def test_jump_throw_macro_guard_live_win32_hook_installs_and_tears_down():
    rec = RecordingInput()
    guard = JumpThrowMacroGuard(
        input_provider=lambda: rec,
        is_active_fn=lambda: False,
        vk_resolver=key_name_to_vks,
        install_os_hook=True,
    )
    try:
        guard.start(enabled=True, hotkey="a")
        if sys.platform == "win32":
            assert guard._pump_thread is not None and guard._pump_thread.is_alive()
            assert guard._hook_handle is not None
    finally:
        guard.stop()
        if sys.platform == "win32":
            assert guard._hook_handle is None


def test_gui_job_panel_jump_throw_controls_visibility_and_persistence(qapp):
    win = MainWindow()
    try:
        # 1. Non-thief Beginner job hides Jump-Throw trigger/timing controls
        idx_beg = win.job_panel.combo_job.findData("beginner")
        win.job_panel.combo_job.setCurrentIndex(idx_beg)
        qapp.processEvents()
        assert win.job_panel._jt_hotkey_btn is None
        assert win.job_panel._jt_delay_spin is None

        # 2. Assassin renders Jump-Throw hotkey badge + clear button + instant delay & cadence spinboxes
        idx_assassin = win.job_panel.combo_job.findData("assassin")
        win.job_panel.combo_job.setCurrentIndex(idx_assassin)
        qapp.processEvents()
        assert win.job_panel._jt_hotkey_btn is not None
        assert win.job_panel._jt_clear_btn is not None
        assert win.job_panel._jt_delay_spin is not None
        assert win.job_panel._jt_repeat_spin is not None

        # 3. Binding key & tweaking timings persists to active profile config and syncs badge
        win.job_panel._jt_hotkey_btn.hotkey_changed.emit("combat.jump_throw.hotkey", "a")
        win.job_panel._jt_delay_spin.setValue(35.0)
        win.job_panel._jt_repeat_spin.setValue(540.0)
        qapp.processEvents()

        assert config.get("combat.jump_throw.hotkey") == "a"
        assert config.get("combat.jump_throw.attack_delay_ms") == 35
        assert config.get("combat.jump_throw.repeat_interval_ms") == 540
        assert win.job_panel._jt_hotkey_btn.text() == "[A]"

        # 4. Clicking clear '×' resets hotkey cleanly
        win.job_panel._jt_clear_btn.click()
        qapp.processEvents()
        assert config.get("combat.jump_throw.hotkey") == ""
        assert win.job_panel._jt_hotkey_btn.key_name == ""
        assert win.job_panel._jt_hotkey_btn.text() == "[?]"
    finally:
        win.close()
