"""Exercise the Windows entry contract on the real Qt controls without game I/O."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
from unittest.mock import Mock

from src.core.config import config
from src.core.context import context
from src.core.i18n import i18n, tr
from src.gui import app, classic_panel, patrol_window
from src.gui.patrol_panel import PatrolPanel
from src.gui.patrol_window import PatrolWindow
from src.gui.qt_compat import QtCore, QtGui
from src.vision.player_identity import PlayerIdentity
from tests.test_patrol_window import FakeTransport, record_startup_prompts
from tools.classic_session import identity_key, validate_options


class Entry:
    def __init__(self):
        self.generation = 0
        self.cancelled = self.stopped = 0
        self.scans = []
        self.targets = []
        self.key_error = ""
        self.poller = SimpleNamespace(stop=self.stop)
        self.foreground = True

    def stop(self):
        self.stopped += 1

    def accepts_toggle(self):
        return self.foreground

    def scan(self):
        self.generation += 1
        self.scans.append(self.generation)

    def arm(self, target):
        self.targets.append(target)

    def cancel(self):
        self.generation += 1
        self.cancelled += 1


@pytest.fixture
def desktop_env(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_config", deepcopy(config._config))
    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    monkeypatch.setattr(i18n, "current_language", "zh_CN")
    for attr in ("is_running", "is_paused", "lie_detector_active"):
        monkeypatch.setattr(context, attr, False)
    assert config.switch_profile("classic_cn", persist=False)
    monkeypatch.setattr(classic_panel.patrol_platform, "is_windows", lambda: True)
    monkeypatch.setattr(patrol_window, "PatrolTransport", FakeTransport)
    monkeypatch.setattr(PatrolWindow, "track_character", lambda *_: None)
    return qapp


@pytest.fixture
def win(desktop_env, monkeypatch):
    prompts = record_startup_prompts(monkeypatch)
    w = PatrolWindow("classic_cn", desktop=False, remember=False, transport=FakeTransport(),
                     preview_factory=lambda: pytest.fail("No live capture"))
    w._entry = Entry()
    w.show()
    w._sync()
    desktop_env.processEvents()
    assert isinstance(w.panel, PatrolPanel) and w.panel.isVisible()
    assert w.panel.client_controls is w.classic and w.panel.form is w.classic.form
    assert len(w.findChildren(PatrolPanel)) == 1
    assert w.panel.run_mode_box.isVisible() and w.mode_switch.isVisible()
    assert w._available and w.run.isEnabled() and w.manual.isEnabled()
    assert w.panel.radio_read_only.isChecked() and not w.panel.radio_execute.isChecked()
    assert w.layout_box.isVisible() and w.panel.env_tabs.count() == 4
    yield w
    w.transport.busy = False
    w.close()
    w.deleteLater()
    desktop_env.processEvents()
    assert not prompts, "Starting or stopping the console must not present a confirmation dialog"


def identify(win, *, epoch=None, error=""):
    who = PlayerIdentity("刺客", "Demo", "assassin")
    target = SimpleNamespace(window=71, pid=21)
    win._identified(win._entry.generation if epoch is None else epoch, target, who, error)
    return target, who


def click(win, action):
    if action == "key":
        win._shortcut("toggle")
    else:
        win.run.click()


def complete(win, reason, **kwargs):
    win.transport.packet.emit(dict(kind="final", stop=reason, **kwargs))
    win.transport.busy = False
    win.transport.finished.emit(0)


@pytest.mark.parametrize("profile", ["mscw_classic", "mscw_modern", "classic_cn"])
def test_fresh_desktop_defaults_are_shared_and_do_not_send_input(profile, desktop_env, monkeypatch):
    assert config.switch_profile(profile, persist=False)
    entry = Mock(key_error="")
    monkeypatch.setattr(patrol_window, "DesktopEntry", lambda *_: entry)
    tx = FakeTransport()
    w = PatrolWindow(profile, desktop=True, transport=tx, preview_factory=lambda: pytest.fail("live capture"))
    try:
        assert w.panel.radio_execute.isChecked() and w.panel.radio_execute.isEnabled()
        assert w.panel.combo_record.currentData() == "final_tail"
        assert w.dashboard.hp._spin.value() == w.dashboard.mp._spin.value() == 50
        assert (w.classic.include_candidates if w._cn else w.panel.cb_candidates).isChecked()
        assert not w.panel.cb_timer.isChecked() and w.panel.spin_seconds.value() == 120
        assert not tx.starts and not w._deferred_args and not w._scan_mode
        w.panel.radio_read_only.setChecked(True)
        w._sync()
        w._sync()
        assert w.panel.radio_read_only.isChecked()
        assert not tx.starts and not entry.arm.called
    finally:
        w.close()
        w.deleteLater()
        desktop_env.processEvents()


def test_classic_disabled_legacy_settings_survive_then_reset_once(win, tmp_path):
    import json
    profile = win.classic
    legacy = tmp_path / "settings.json"
    legacy.write_text(json.dumps(dict(hp_enabled=False, hp_pct=60, mp_enabled=True,
                                      mp_pct=71, record=False, include_candidates=False)))
    assert profile.load_preferences(legacy)
    assert profile.hp_pct.value() == 0
    assert profile.mp_pct.value() == 71
    assert profile.combo_record.currentData() == "final_only" and not profile.include_candidates.isChecked()
    win.panel.radio_read_only.setChecked(True)
    win.panel.reset_preferences()
    defaults = win.panel.export_preferences()
    assert win.panel.spin_hp.value() == win.panel.spin_mp.value() == 50
    assert defaults["common"]["record_mode"] == "final_tail" and defaults["common"]["include_candidates"]
    win.panel.reset_preferences()
    assert defaults == win.panel.export_preferences()
    assert win.panel.radio_read_only.isChecked() and not win.transport.starts


def test_classic_bar_zero_disables_and_full_threshold_is_valid(win):
    controls = win.classic
    assert controls.hp_pct.value() == controls.mp_pct.value() == 50
    assert controls.hp_pct.isEnabled() and controls.mp_pct.isEnabled()
    assert win.dashboard.hp.isAncestorOf(controls.hp_key)
    assert win.dashboard.mp.isAncestorOf(controls.mp_pct)
    controls.hp_pct.setValue(100)
    controls.mp_pct.setValue(80)
    assert controls.hp_pct.value() == 100 and controls.mp_pct.value() == 80
    controls.mp_pct.setValue(0)
    assert controls.mp_pct.value() == 0
    win.run.click()
    assert not controls.hp_key.isEnabled() and not controls.mp_pct.isEnabled()
    identify(win)
    argv = win.transport.starts[0]
    options, _ = validate_options(argv[1:], config.profile_data("classic_cn"))
    assert options.hp_pct == 100 and options.mp_key is None and options.mp_pct is None
    complete(win, "paused")
    assert controls.hp_pct.isEnabled() and controls.mp_key.isEnabled()


@pytest.mark.parametrize("action", ["key", "mouse"])
@pytest.mark.parametrize("execute", [False, True])
def test_shared_permission_and_pause(win, action, execute, desktop_env):
    if execute:
        win.panel.radio_execute.click()
    win.classic.seconds.setValue(60)
    win.panel.cb_timer.setChecked(True)
    win.classic.combo_record.setCurrentIndex(win.classic.combo_record.findData("full"))
    win.classic.mp_pct.setValue(0)
    if action == "key":
        win.appearance.set_compact(True)
        desktop_env.processEvents()
    click(win, action)
    assert len(win._entry.scans) == 1 and not win.panel.run_mode_box.isEnabled()
    assert not win.profile_box.isEnabled()
    target, who = identify(win)
    if execute:
        assert win._entry.targets == [target] and not win.transport.starts
        assert win._deferred_args and win.classic._approved == tuple(win._deferred_args)
        win._start_focused()
        assert win.classic._approved is None
    else:
        assert not win._entry.targets
    assert len(win.transport.starts) == 1
    argv = win.transport.starts[0]
    assert argv[0] == "--classic-patrol"
    assert ("--execute" in argv) is execute and ("--read-only" in argv) is not execute
    options, _ = validate_options(argv[1:], config.profile_data("classic_cn"))
    assert options.execute is execute and options.read_only is not execute
    assert options.combat == "target" and options.seconds == 60 and options.record
    assert options.hp_key == win.classic.hp_key.key_name and options.mp_key is None
    assert options.range_px == win.classic.range_spin.value() and options.identity == identity_key(who)
    assert (options.window, options.pid) == (target.window, target.pid)
    assert win.mode_switch.active is win.run and win.manual.isEnabled()
    assert not win.run.isEnabled() and not win.panel.run_mode_box.isEnabled()
    if action == "key":
        grid = win.commands
        assert grid.getItemPosition(grid.indexOf(win.dashboard.authority)) == (1, 0, 1, 2)
        assert grid.getItemPosition(grid.indexOf(win.dashboard.note)) == (2, 0, 1, 2)
        assert grid.getItemPosition(grid.indexOf(win.takeover)) == (3, 1, 1, 1)
        assert win.capture.isVisible() and not win.capture.isEnabled()
    win.appearance.set_skin("pixel")
    win.appearance.toggle.click()
    if action == "key":
        win._shortcut("toggle")
    else:
        win.manual.click()
    assert win.transport.requests == ["pause"] and win.state == "stopping"
    assert not win.manual.isEnabled() and not win.profile_box.isEnabled()
    win._shortcut("toggle")
    assert len(win.transport.starts) == 1 and len(win._entry.scans) == 1
    complete(win, "paused")
    assert len(win._entry.scans) == 2 and win.classic.manual
    win._shortcut("stop")
    assert not win._locked and win.profile_box.isEnabled() and win.mode_switch.active is None
    assert win.run.isEnabled() and win.manual.isEnabled()
    assert len(win.transport.starts) == 1 and not win.transport.busy
    if action == "key":
        assert grid.getItemPosition(grid.indexOf(win.takeover)) == (3, 1, 1, 1)
        assert win.capture.isEnabled()


@pytest.mark.parametrize("phase", ["scan", "focus", "starting", "run"])
def test_f12_cancels_and_late_callbacks_are_inert(win, phase):
    win.panel.radio_execute.click()
    win._shortcut("toggle")
    generation = win._entry.generation
    if phase != "scan":
        identify(win)
        assert win._deferred_args and win._entry.targets
    if phase in ("starting", "run"):
        win._start_focused()
        assert win.state == "starting" and win.transport.busy
    if phase == "run":
        win.transport.packet.emit(dict(kind="classic", sent="attack", reason="target_attack"))
        assert win.state == "running"
    win._shortcut("stop")
    assert win._entry.generation > generation and win.classic._approved is None
    identify(win, epoch=generation)
    win._start_focused()
    assert win._deferred_args is None and not win._scan_mode
    if phase in ("starting", "run"):
        assert win.transport.requests == ["global_stop"] and win._global_stopping
        assert not win._locked and win.state == "stopping" and not win.takeover.isEnabled()
        assert not win.run.isEnabled() and not win.manual.isEnabled()
        win.transport.packet.emit(dict(kind="final", stop="global_stop"))
        win._shortcut("toggle")
        assert win.state == "stopping" and not win.profile_box.isEnabled() and win.transport.busy
        assert not win.takeover.isEnabled() and len(win.transport.starts) == 1
        win.transport.busy = False
        win.transport.finished.emit(0)
        assert win.classic.stop_reason == "global_stop"
    else:
        assert not win.transport.starts and not win.transport.requests
        if phase == "scan":
            assert not win._entry.targets
    assert win.state == "ended" and not win._global_stopping and not win._locked
    assert not win.takeover.isEnabled() and win.takeover.text() != tr("patrol_ui.ack")
    assert win.run.isEnabled() and win.profile_box.isEnabled() and not win.transport.busy
    previous = len(win.transport.starts)
    win.transport.packet.emit(dict(kind="classic", sent="attack", reason="target_attack"))
    assert win.state == "ended" and win.classic.row is None
    win._shortcut("toggle")
    assert len(win._entry.scans) == 2 and win._scan_mode == "execute"
    identify(win, epoch=generation)
    win._start_focused()
    assert not win._deferred_args and len(win.transport.starts) == previous
    identify(win)
    win._start_focused()
    assert len(win.transport.starts) == previous + 1


@pytest.mark.parametrize("reason", ["human_required", "appearance_alert", "lie_detector"])
def test_real_alert_remains_locked_until_worker_exit_and_explicit_ack(win, reason):
    win.panel.radio_execute.click()
    win.run.click()
    identify(win)
    win._start_focused()
    win.transport.packet.emit(dict(kind="final", stop=reason))
    assert win._locked and not win.takeover.isEnabled() and win.transport.busy
    win._shortcut("stop")
    assert not win.transport.requests and win._locked
    win.transport.busy = False
    win.transport.finished.emit(0)
    assert win.takeover.isEnabled() and win.takeover.text() == tr("patrol_ui.ack")
    win._shortcut("stop")
    win._shortcut("toggle")
    assert win._locked and not win.run.isEnabled() and not win.manual.isEnabled()
    win.takeover.click()
    assert not win._locked and win.run.isEnabled() and not win.transport.busy
    assert len(win.transport.starts) == 1 and len(win._entry.scans) == 1


def test_readonly_remains_safe_if_execution_unavailable_or_permission_changes(win):
    win._entry.key_error = "unavailable"
    win._sync()
    assert win.run.isEnabled() and not win.panel.radio_execute.isEnabled()
    win._entry.foreground = False
    win._shortcut("toggle")
    assert not win._entry.scans
    win._entry.foreground = True
    win._shortcut("toggle")
    identify(win)
    assert "--read-only" in win.transport.starts[0]
    complete(win, "completed")
    win._entry.key_error = ""
    win._sync()
    win._shortcut("toggle")
    win.panel.radio_execute.setChecked(True)  # Simulate a stale external UI update.
    identify(win)
    assert len(win.transport.starts) == 1 and not win._entry.targets
    assert win.state == "failed"


@pytest.mark.parametrize("changed", ["permission", "args", "interlock", "hotkeys"])
def test_execute_is_bound_to_exact_arguments_and_permission_at_focus(win, monkeypatch, changed):
    win.panel.radio_execute.click()
    win.run.click()
    identify(win)
    assert win._deferred_args and not win.transport.busy
    if changed == "permission":
        win.panel.radio_read_only.setChecked(True)
    elif changed == "args":
        win._deferred_args[win._deferred_args.index("--window") + 1] = "11"
    elif changed == "hotkeys":
        win._entry.key_error = "unavailable"
    else:
        monkeypatch.setattr(context, "is_paused", True)
    win._start_focused()
    win._start_focused()
    assert not win.transport.starts and win.state == "failed"


@pytest.mark.parametrize("locale", ["zh_CN", "zh_TW", "en_US"])
def test_stale_frame_recovers_without_restarting_or_showing_false_attack(win, locale, monkeypatch):
    monkeypatch.setattr(i18n, "current_language", locale)
    win._translate()
    win.panel.radio_execute.click()
    win._shortcut("toggle")
    identify(win)
    win._start_focused()
    win.appearance.set_compact(True)
    dash = win.dashboard
    def frame(sent, **extra):
        win.transport.packet.emit(dict(kind="classic", sent=sent, action="attack",
                                       reason="target_attack", elapsed=3.45, **extra))
    for _ in range(3):
        frame("await_fresh", timing={"frame_age_ms": 460})
    assert dash.decision.text() == tr("patrol_ui.cn_act_await_fresh")
    assert "460" in dash.detail.toolTip() and dash.decision.property("tone") == "warn"
    assert dash.history.toPlainText().count(tr("patrol_ui.cn_act_await_fresh")) == 1
    assert win.mode_switch.active is win.run and not win._locked and win.state == "running"
    frame("attack", hold={"walk_expired": 1, "recoveries": 1})
    assert dash.decision.text() == tr("patrol_ui.cn_act_attack")
    assert "walk_expired=1" in dash.feedback.toolTip()
    assert dash.decision.property("tone") == "normal" and not win._locked
    assert len(win.transport.starts) == 1 and not win.transport.requests
    assert tr("patrol_ui.cn_resumed") in dash.history.toPlainText()
    frame("potion_mp_unconfigured")
    assert "unconfigured" not in dash.feedback.text()
    frame("potion_hp_cooldown")
    assert "_cooldown" not in dash.feedback.text()
    frame("wait_ocr")
    assert dash.detail.text() == tr("patrol_ui.cn_ocr_detail")
    frame("await_fresh")
    complete(win, "stale_frame", detail="recovery_timeout:frame_too_old", elapsed=7.5)
    assert dash.decision.text() == tr("patrol_ui.ended")
    assert tr("patrol_ui.cn_recovery_timeout") in dash.note.text()
    assert "recovery_timeout:" not in dash.note.text()
    assert "recovery_timeout:frame_too_old" in dash.history.toPlainText()
    assert win.mode_switch.active is None and len(win.transport.starts) == 1
    assert dash.preview.idle and dash.preview.text() == tr("patrol_ui.preview_hint")


def test_focus_loss_freezes_last_frame_until_fresh_start(win, tmp_path):
    win.panel.radio_execute.click()
    win.run.click()
    identify(win)
    win._start_focused()
    win.transport.packet.emit(dict(kind="classic_ready", output=str(tmp_path), left=5, right=20))
    data = QtCore.QBuffer()
    data.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
    frame = QtGui.QPixmap(128, 72)
    frame.fill(QtGui.QColor("#477E40"))
    assert frame.save(data, "JPEG")
    win.transport.packet.emit(dict(kind="preview", jpeg=bytes(data.data().toBase64()).decode()))
    dash = win.dashboard
    assert not dash.preview.frame_badge and not dash.preview.idle
    original = win._picture.toImage()
    win.transport.packet.emit(dict(kind="final", stop="focus"))
    win._shortcut("toggle")
    assert win.state == "stopping" and not win.run.isEnabled() and not win.manual.isEnabled()
    win.transport.busy = False
    win.transport.finished.emit(0)
    assert len(win.transport.starts) == 1 and not win.transport.requests
    assert dash.note.text() == tr("patrol_ui.cn_rsn_focus")
    assert dash.preview.idle and dash.tabs.tabText(0) == tr("patrol_ui.cn_last_frame")
    assert dash.preview.frame_badge == tr("patrol_ui.cn_last_frame")
    win.appearance.set_compact(True)
    assert not dash.preview.grab().isNull()
    assert win._picture.toImage() == original and win.hud_fields["offline_save"].isEnabled()
    win.run.click()
    assert win._picture is None and not dash.preview.frame_badge and win.output is None
    assert not win.hud_fields["offline_save"].isEnabled() and not dash.folder.isEnabled()


def test_user_cancels_pending_execute_and_window_error_blocks_retry(win):
    win.panel.radio_execute.click()
    win.run.click()
    target, _ = identify(win)
    assert win._deferred_args and win._entry.targets == [target] and win.manual.isEnabled()
    win.manual.click()
    win._start_focused()
    assert win.run.isEnabled() and not win.transport.starts and not win.transport.requests
    assert win.classic._approved is None and win._deferred_args is None
    assert win.classic.message == tr("patrol_ui.cn_cancelled")
    win.run.click()
    identify(win, error="window changed")
    win._start_focused()
    assert win.state == "failed" and not win.transport.starts
    assert win.dashboard.decision.text() == tr("patrol_ui.failed")
    assert "window changed" in win.dashboard.note.text()


def test_missing_assets_do_not_fall_back_to_a_different_profile(win):
    win._asset_error = "classic_cn"
    win._sync()
    win._shortcut("toggle")
    win.run.click()
    assert not win.run.isEnabled() and not win.panel.run_mode_box.isEnabled()
    assert not win._entry.scans and not win.transport.starts
    assert tr("patrol_ui.assets_missing") in win.dashboard.note.text()


def test_profile_switch_cancels_old_window_and_rejects_busy_transition(desktop_env):
    desktop = app.Desktop()
    old = desktop.window
    old._entry = entry = Entry()
    old._sync()
    try:
        old._target = SimpleNamespace(window=3, pid=7)
        old._shortcut("toggle")
        desktop.select("mscw_modern")
        assert desktop.window is old and old._scan_mode
        old._shortcut("toggle")
        assert not old._scan_mode
        desktop.select("mscw_modern")
        assert old._entry is None and old._target is None and not old._identity
        assert entry.stopped == 1 and entry.cancelled >= 2
        assert desktop.window.profile == "mscw_modern" and desktop.window.panel.job_picker.isVisible()
        desktop.select("classic_cn")
        assert desktop.window.panel.radio_read_only.isChecked()
        assert desktop.window is not old and not desktop.window.transport.busy
    finally:
        desktop.window.close()
        desktop_env.processEvents()


@pytest.mark.parametrize("profile", ["mscw_classic", "mscw_modern", "classic_cn"])
def test_health_panel_defaults_and_safe_key_selection(profile, desktop_env, monkeypatch):
    from src.gui.patrol_health import HealthExitDialog
    from src.gui.patrol_state import Round
    from src.safety.health_pause import HealthPause

    assert config.switch_profile(profile, persist=False)
    tx = FakeTransport()
    w = PatrolWindow(profile, desktop=False, remember=False, transport=tx,
                     preview_factory=lambda: pytest.fail("No live capture"))
    try:
        control = w.panel.health_pause
        assert control.read() == HealthPause(True, 10, town_key="=")
        assert "--town-key" not in control.read().arguments()
        draft = HealthExitDialog(control)
        draft.spin.setValue(17)
        assert draft.action.findData("hide") >= 0 if not w._cn else draft.action.findData("hide") < 0
        draft.action.setCurrentIndex(draft.action.findData("town"))
        assert draft.key.key_name == "=" and draft.save.isEnabled()
        assert draft.candidate.arguments()[-2:] == ["--town-key", "="]
        for bad in ("", "f7", "f8", "f12", w.classic.hp_key.key_name if w._cn else w.panel.hk_hp.key_name):
            draft.key.set_key_name(bad)
            draft.refresh()
            assert not draft.save.isEnabled()
        draft.key.set_key_name("7")
        draft.refresh()
        assert draft.save.isEnabled()
        draft.reject()
        assert control.read() == HealthPause(True, 10, town_key="=")
        draft = HealthExitDialog(control)
        draft.spin.setValue(17)
        draft.action.setCurrentIndex(draft.action.findData("town"))
        draft.key.set_key_name("7")
        draft.commit()
        assert control.read() == HealthPause(True, 17, "town", "7")
        if w._cn:
            target, identity = SimpleNamespace(window=123, pid=1), PlayerIdentity("刺客", "Demo", "assassin")
            args = w.classic.build_args("execute", target, identity)
        else:
            args = w.panel.arguments()
            manual = Round.prepare(profile, args).manual_arguments()
            for flag in ("--hp-stop-pct", "--hp-stop-action", "--town-key"):
                assert manual[manual.index(flag)+1] == args[args.index(flag)+1]
        assert args[args.index("--hp-stop-pct")+1] == "17"
        assert args[args.index("--hp-stop-action")+1] == "town"
        assert args[args.index("--town-key")+1] == "7"
        draft.check.setChecked(False)
        draft.commit()
        assert not control.read().enabled
        args = w.classic.build_args("execute", target, identity) if w._cn else w.panel.arguments()
        assert "--no-hp-stop" in args and "--town-key" not in args and "--hp-stop-action" not in args
        assert not tx.starts
        draft.close()
    finally:
        w.close()
        w.deleteLater()
        desktop_env.processEvents()



def test_cn_shared_controls_and_keyboard_presets_reach_real_validator(win):
    panel, ctrl = win.panel, win.classic
    who = PlayerIdentity("刺客", "Demo", "assassin")
    target = SimpleNamespace(window=31, pid=32)
    assert win.capture_key == "F7" and win.sample_player.isVisible() and win.dashboard.layers.isVisible()
    assert panel._env_order == ["stationary", "same", "paired", "auto"]
    assert all(panel.env_tabs.isTabVisible(i) for i in range(4))
    assert (ctrl.attack_key.key_name, ctrl.hp_key.key_name, ctrl.mp_key.key_name) == ("a", "shift", "end")
    assert panel._effective_triggers(panel._active_job()) == ("c", "v")
    assert panel._effective_pet_food_key(panel._active_job()) == "5"
    panel.radio_execute.click()
    panel.cb_one_shot.setChecked(True)
    win.actions_menu["show_evidence"].setChecked(True)
    win.actions_menu["record_incidents"].setChecked(True)
    base = config.profile_data("classic_cn")
    for layout, attack, jump in (("classic", "a", "alt"), ("modern", "q", "space"), ("classic", "a", "alt")):
        win.layout_box.setCurrentIndex(win.layout_box.findData(layout))
        win._switch_layout()
        assert ctrl.layout_name == layout and ctrl.attack_key.key_name == attack
        for i, mode in enumerate(panel._env_order):
            panel.env_tabs.setCurrentIndex(i)
            if mode == "stationary":
                panel._env_widgets[mode].cb_return.setChecked(True)
            args = ctrl.build_args("execute", target, who)
            options, resolved = validate_options(args[1:], base)
            keys = resolved["keybindings"]
            assert (keys["attack"], keys["jump"]) == (attack, jump)
            assert options.attack == attack and options.range_px == 400
            assert options.buff_key == ["1", "2"] and options.buff_interval_sec == [300, 100]
            assert options.show_evidence and options.incident_clips
            if mode == "stationary":
                assert options.stationary and options.stationary_return and not options.one_shot
            else:
                assert options.floor_strategy == mode and options.one_shot
            if mode in ("same", "paired"):
                edit = ctrl.build_args("edit", target, who)
                parsed, _ = validate_options(edit[1:], base)
                assert parsed.floor_strategy == mode and not parsed.show_evidence
        assert base["keybindings"]["attack"] == "a"


def test_cn_manual_handoff_rechecks_window_and_can_be_stopped(win):
    win.panel.radio_execute.click()
    win.panel.cb_timer.setChecked(True)
    win.actions_menu["record_incidents"].setChecked(True)
    win.panel.combo_record.setCurrentIndex(win.panel.combo_record.findData("final_tail"))
    win.manual.click()
    identify(win)
    win._start_focused()
    args, _ = validate_options(win.transport.starts[-1][1:], config.profile_data("classic_cn"))
    assert args.manual and args.seconds == 0 and args.combat == "walk"
    assert not any((args.hp_key, args.mp_key, args.pet_food_key))
    assert (args.low_trigger, args.high_trigger, args.jump_key) == ("c", "v", "alt")
    assert args.hp_stop_pct == 10
    win.transport.packet.emit(dict(kind="classic", sent="wait", reason="manual"))
    assert args.incident_clips and win.dashboard.mark.isVisible()
    win._shortcut("toggle")
    complete(win, "paused")
    assert win._scan_mode == "execute" and not win.classic.manual
    who = PlayerIdentity("刺客", "Demo", "assassin")
    win._identified(win._entry.generation, SimpleNamespace(window=71, pid=22), who, "")
    win._start_focused()
    assert win.state == "failed" and len(win.transport.starts) == 1


def test_cn_live_thresholds_and_one_shot_do_not_split_recording(win, monkeypatch):
    sent = []
    monkeypatch.setattr(win.transport, "update_settings", lambda v: sent.append(v) or True, raising=False)
    win.run.click()
    identify(win)
    win.transport.packet.emit(dict(kind="classic", sent="wait", reason="manual"))
    win.panel.cb_one_shot.click()
    win.panel.spin_hp.setValue(0)
    win._apply_live_changes()
    assert sent[-1].hp_pct == 0 and sent[-1].one_shot
    win.panel.spin_hp.setValue(62)
    win._apply_live_changes()
    assert sent[-1].hp_pct == 62 and not win.transport.requests
    assert len(win.transport.starts) == 1


def test_cn_runtime_editor_waits_for_release_and_rechecks_before_manual(win):
    win.run.click()
    identify(win)
    win.transport.packet.emit(dict(kind="classic", sent="wait", reason="manual"))
    assert win.classic.edit.isEnabled()
    win.classic.edit.click()
    assert win.transport.requests == ["pause"] and len(win.transport.starts) == 1
    complete(win, "paused")
    assert win._scan_mode == "edit"
    identify(win)
    assert win.transport.starts[-1][:2] == ["--classic-patrol", "--edit"]
    complete(win, "saved", left=20, right=40)
    assert win._scan_mode == "read-only" and win.classic.manual
    identify(win)
    assert "--manual" in win.transport.starts[-1]


def test_cn_live_edits_rearm_only_on_a_confirmed_pause(win):
    win.run.click()
    identify(win)
    win.transport.packet.emit(dict(kind="classic", sent="wait", reason="manual"))
    assert win.panel.cb_one_shot.isEnabled() and win.panel.spin_hp.isEnabled()
    win.panel.cb_one_shot.click()
    win._apply_live_changes()
    assert win.transport.requests == ["pause"]
    complete(win, "paused")
    identify(win)
    assert "--one-shot" in win.transport.starts[-1]
    win.transport.packet.emit(dict(kind="classic", sent="wait", reason="manual"))
    win.panel.cb_one_shot.click()
    win._apply_live_changes()
    win._shortcut("stop")
    complete(win, "global_stop")
    assert not win._scan_mode and len(win._entry.scans) == 2


def test_cn_old_preferences_migrate_once_into_scoped_store(win, tmp_path, monkeypatch):
    import json
    from src.gui.patrol_preferences import PatrolPreferences
    old = tmp_path / "classic_preferences.json"
    path = tmp_path / "patrol_preferences.json"
    monkeypatch.setattr(classic_panel, "default_classic_prefs_path", lambda: old)
    old.write_text(json.dumps(dict(hp_enabled=False, mp_pct=73, attack_key="x",
                                  seconds=90, record_mode="full", town_key="", hp_stop_action="stop")))
    prefs = PatrolPreferences(win.panel, path=path)
    prefs.import_classic_legacy(win.classic)
    store = json.loads(path.read_text("utf8"))
    assert store["common"]["timer_enabled"] and store["common"]["seconds"] == 90
    assert set(store["clients"]) == {"classic_cn"}
    active = store["characters"]["classic_cn:assassin:assassin_default"]
    assert active["hp_pct"] == 0 and active["mp_pct"] == 73
    assert active["layouts"]["classic"]["attack_binding"] == "x"
    old.write_text(json.dumps(dict(seconds=30)))
    prefs.import_classic_legacy(win.classic)
    assert store == json.loads(path.read_text("utf8"))


def test_cn_desktop_only_reports_attempted_starts_and_not_preview_or_edit(win):
    win.transport.observation_profile = win.profile
    win.transport.entry_failure = Mock()
    identify(win, error="没有找到游戏窗口。")
    win.transport.entry_failure.assert_not_called()
    win.panel.radio_execute.click()
    win.run.click()
    identify(win, error="未读到国服职业或角色名，请检查左下角状态栏。")
    win.transport.entry_failure.assert_called_once()
    mode, execute, error, _ = win.transport.entry_failure.call_args.args
    assert mode == "patrol" and execute is True and "国服职业" in error
    assert win.state == "failed" and not win.transport.starts
    win.transport.entry_failure.reset_mock()
    win.classic.mode = "edit"
    win._entry_failed("没有找到游戏窗口。")
    win.transport.entry_failure.assert_not_called()
