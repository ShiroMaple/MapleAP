"""Exercise the Windows entry contract on the real Qt controls without game I/O."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.core.config import config
from src.core.context import context
from src.core.i18n import i18n, tr
from src.gui import app, classic_panel
from src.gui.patrol_panel import PatrolPanel
from src.gui.patrol_window import PatrolWindow
from src.gui.qt_compat import QMessageBox, QtCore, QtGui
from src.vision.player_identity import PlayerIdentity
from tests.test_patrol_window import FakeTransport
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
    monkeypatch.setattr(PatrolWindow, "track_character", lambda *_: None)
    return qapp


@pytest.fixture
def win(desktop_env, monkeypatch):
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
    assert w._available and w.run.isEnabled() and not w.manual.isEnabled()
    assert w.panel.radio_read_only.isChecked() and not w.panel.radio_execute.isChecked()
    assert not w.layout_box.isVisible() and w.panel.env_tabs.count() == 1
    monkeypatch.setattr(QMessageBox, "question", lambda *_: pytest.fail("Unexpected execute dialog"))
    yield w
    w.transport.busy = False
    w.close()
    w.deleteLater()
    desktop_env.processEvents()


def identify(win, *, epoch=None, error=""):
    who = PlayerIdentity("火枪手", "Demo", "gunslinger")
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


@pytest.mark.parametrize("action", ["key", "mouse"])
@pytest.mark.parametrize("execute", [False, True])
def test_shared_permission_and_pause(win, action, execute, monkeypatch, desktop_env):
    dialog = []

    def confirm(_parent, _title, body, buttons, default):
        assert default == QMessageBox.StandardButton.No and win._confirming
        dialog.append(body)
        return QMessageBox.StandardButton.Yes

    if execute:
        win.panel.radio_execute.click()
        monkeypatch.setattr(QMessageBox, "question", confirm)
    win.classic.seconds.setValue(60)
    win.classic.hp_enabled.setChecked(True)
    win.classic.record.setChecked(True)
    if action == "key":
        win.appearance.set_compact(True)
        desktop_env.processEvents()
    click(win, action)
    assert len(win._entry.scans) == 1 and not win.panel.run_mode_box.isEnabled()
    assert not win.profile_box.isEnabled()
    target, who = identify(win)
    if execute:
        assert len(dialog) == 1 and win._entry.targets == [target]
        assert not win.transport.starts
        win._start_focused()
    else:
        assert not dialog and not win._entry.targets
    assert len(win.transport.starts) == 1
    argv = win.transport.starts[0]
    assert argv[0] == "--classic-patrol"
    assert ("--execute" in argv) is execute and ("--read-only" in argv) is not execute
    options, _ = validate_options(argv[1:], config.profile_data("classic_cn"))
    assert options.execute is execute and options.read_only is not execute
    assert options.combat == "target" and options.seconds == 60 and options.record
    assert options.hp_key == win.classic.hp_key.key_name and options.mp_key is None
    assert options.range_px == 0 and options.identity == identity_key(who)
    assert (options.window, options.pid) == (target.window, target.pid)
    assert win.mode_switch.active is win.run and win.manual.isEnabled()
    assert not win.run.isEnabled() and not win.panel.run_mode_box.isEnabled()
    if action == "key":
        grid = win.commands
        assert grid.getItemPosition(grid.indexOf(win.takeover)) == (1, 0, 1, 2)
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
    assert not win._locked and win.profile_box.isEnabled() and win.mode_switch.active is None
    assert win.run.isEnabled() and not win.manual.isEnabled()
    assert len(win.transport.starts) == 1 and not win.transport.busy
    if action == "key":
        assert grid.getItemPosition(grid.indexOf(win.takeover)) == (1, 1, 1, 1)


@pytest.mark.parametrize("phase", ["scan", "confirm", "focus", "run"])
def test_f12_cancels_and_late_callbacks_are_inert(win, phase, monkeypatch):
    def confirm(*_):
        if phase == "confirm":
            win._shortcut("stop")
        return QMessageBox.StandardButton.Yes

    win.panel.radio_execute.click()
    monkeypatch.setattr(QMessageBox, "question", confirm)
    win._shortcut("toggle")
    generation = win._entry.generation
    if phase != "scan":
        identify(win)
    if phase == "run":
        win._start_focused()
    if phase != "confirm":
        win._shortcut("stop")
    identify(win, epoch=generation)
    win._start_focused()
    assert win._deferred_args is None and not win._scan_mode
    if phase == "run":
        assert win.transport.requests == ["takeover"] and win._locked
        complete(win, "global_stop")
        win._shortcut("stop")
        win._shortcut("toggle")
        assert win._locked and len(win.transport.starts) == 1
        win.takeover.click()
        assert not win._locked and not win.transport.busy
    else:
        assert not win.transport.starts and not win.transport.requests
        if phase != "focus":
            assert not win._entry.targets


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


@pytest.mark.parametrize("changed", ["permission", "args", "interlock"])
def test_confirmed_execute_is_bound_to_exact_arguments(win, monkeypatch, changed):
    win.panel.radio_execute.click()
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    win.run.click()
    identify(win)
    assert win._deferred_args and not win.transport.busy
    if changed == "permission":
        win.panel.radio_read_only.setChecked(True)
    elif changed == "args":
        win._deferred_args[win._deferred_args.index("--window") + 1] = "11"
    else:
        monkeypatch.setattr(context, "is_paused", True)
    win._start_focused()
    assert not win.transport.starts and win.state == "failed"


@pytest.mark.parametrize("locale", ["zh_CN", "zh_TW", "en_US"])
def test_stale_frame_recovers_without_restarting_or_showing_false_attack(win, locale, monkeypatch):
    monkeypatch.setattr(i18n, "current_language", locale)
    win._translate()
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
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
    assert dash.preview.idle and dash.preview.text() == tr("patrol_ui.inspect_hint")


def test_focus_loss_freezes_last_frame_until_fresh_start(win, monkeypatch, tmp_path):
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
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


def test_user_declines_execute_and_window_error_blocks_retry(win, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.No)
    win.panel.radio_execute.click()
    win.run.click()
    identify(win)
    win._start_focused()
    assert win.run.isEnabled() and not win._entry.targets and not win.transport.starts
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
