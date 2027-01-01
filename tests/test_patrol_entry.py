"""No native capture, activation, hotkeys, window queries or game input in these tests."""
from copy import deepcopy
from pathlib import Path
import json
from unittest.mock import Mock

import pytest
import yaml

from src.core.config import config
from src.core.context import context
from src.gui import patrol_entry, patrol_window
from src.gui.patrol_entry import DesktopKeys, DesktopEntry, Target
from src.gui.patrol_options import load_profile_spec
from src.gui.patrol_state import Round
from src.gui.patrol_window import PatrolWindow, label
from src.gui.qt_compat import QtCore, Signal, QMessageBox, Qt
from src.vision.player_identity import PlayerIdentity
from tools import patrol_assist
from tools.patrol_handoff import AutomaticSession, StartupHandoff

ROOT = Path(__file__).resolve().parents[1]
PROFILE = "mscw_classic"
GAME = Target(46, 780)
JOBS = (("magician", "shiftgolf"), ("assassin", "assassin_main"))
HERO = PlayerIdentity("Assassin", "NewName42", "assassin", "assassin_main", .99)



def _profile():
    return yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())


def test_desktop_hotkey_edges_and_stop_wins():
    held = set()
    guard = Mock()
    guard._resolve_hotkey_vk.side_effect = [9, 8]
    guard._is_key_pressed.side_effect = held.__contains__
    keys = DesktopKeys(dict(toggle="one", stop="two"), guard)
    held.add(8)
    assert keys.poll() is None
    held.clear()
    assert keys.poll() is None
    held.add(8)
    assert keys.poll() == "toggle" and keys.poll() is None
    held.clear()
    assert keys.poll() is None
    held.update([8, 9])
    assert keys.poll() == "stop" and keys.poll() is None
    held.remove(9)
    assert keys.poll() is None


def test_capture_shortcut_uses_physical_edges_and_yields_to_mode_and_stop(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(patrol_entry, "sys", SimpleNamespace(platform="win32"))
    for profile in ("mscw_classic", "mscw_modern", "classic_cn"):
        choices = patrol_entry.capture_keys(config.profile_data(profile))
        assert next(iter(choices)) == "f7" and "f11" not in choices
        assert choices["f7"] == 0x76 and choices["pause"] == 0x13
    held = {choices["f7"]}
    guard = Mock()
    guard._resolve_hotkey_vk.side_effect = [9, 8]
    guard._is_key_pressed.side_effect = held.__contains__
    keys = DesktopKeys(dict(toggle="one", stop="two"), guard)
    keys.set_capture(choices["f7"])
    assert keys.poll() is None
    for chord, action in ((set(), "capture"), ({8}, "toggle"), ({8, 9}, "stop")):
        held.clear()
        assert keys.poll() is None
        held.update(chord | {choices["f7"]})
        assert keys.poll() == action and keys.poll() is None
        held.difference_update(chord)
        assert keys.poll() is None
    keys.set_capture(0)
    held.clear()
    assert keys.poll() is None
    held.add(choices["f7"])
    assert keys.poll() is None


@pytest.mark.parametrize("profile", ("mscw_classic", "mscw_modern", "classic_cn"))
def test_capture_prefers_f7_and_skips_occupied_shortcuts(profile, monkeypatch):
    from types import SimpleNamespace
    import sys
    options = config.profile_data(profile)
    monkeypatch.setattr(patrol_entry, "sys", SimpleNamespace(platform="darwin"))
    members = {name: SimpleNamespace(value=SimpleNamespace(vk=code))
               for name, code in (("f7", 0x62), ("f13", 0x69))}
    monkeypatch.setitem(sys.modules, "pynput.keyboard", SimpleNamespace(Key=SimpleNamespace(__members__=members)))
    assert patrol_entry.capture_keys(options) == {"f7": 0x62, "f13": 0x69}
    options["desktop_hotkeys"]["toggle"] = "F7"
    assert patrol_entry.capture_keys(options) == {"f13": 0x69}
    options["desktop_hotkeys"]["toggle"] = "f8"
    options["keybindings"]["attack"] = "F7"
    assert patrol_entry.capture_keys(options) == {"f13": 0x69}
    monkeypatch.setattr(patrol_entry, "sys", SimpleNamespace(platform="win32"))
    assert next(iter(patrol_entry.capture_keys(options))) == "pause"
    options["keybindings"]["attack"] = "ctrl"
    options.setdefault("safety", {})["focus_guard"] = {"terminate_hotkey": "F7"}
    assert "f7" not in patrol_entry.capture_keys(options)


@pytest.mark.parametrize("assignment", (
    {"keybindings": {"timed_buffs": {"keys": {"haste": "f7"}}}},
    {"keybindings": {"exit_hide": {"key": "F7"}}},
    {"vision": {"pet_food": {"key": "F7"}}},
    {"loadout": {"character": {"buff_keys": {"booster": "F7"}}}},
    {"loadout": {"character": {"keybindings": {"attack": "F7"}}}},
    {"patrol_desktop": {"hp_stop_action": "town", "town_key": "F7"}},
))
def test_capture_shortcut_yields_to_nested_actions(assignment, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(patrol_entry, "sys", SimpleNamespace(platform="win32"))
    options = config.profile_data("classic_cn")
    options.update(assignment)
    assert next(iter(patrol_entry.capture_keys(options))) == "pause"


def test_cn_preview_shortcut_on_mac_cannot_toggle_patrol(monkeypatch, qapp):
    from types import SimpleNamespace
    import sys
    keys = Mock()
    keys.poll.side_effect = ["toggle", "capture"]
    monkeypatch.setattr(patrol_entry, "DesktopKeys", lambda *_: keys)
    monkeypatch.setattr(patrol_entry.patrol_platform, "is_windows", lambda: False)
    monkeypatch.setattr(patrol_entry, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setitem(sys.modules, "Quartz", SimpleNamespace(CGPreflightListenEventAccess=lambda: True))
    entry = DesktopEntry(None, config.profile_data("classic_cn"), [])
    entry.poller.stop()
    results = []
    entry.shortcut.connect(results.append)
    entry._poll()
    entry._poll()
    assert results == ["capture"]


class Transport(QtCore.QObject):
    packet = Signal(object)
    log = Signal(str)
    finished = Signal(int)

    def __init__(self):
        super().__init__()
        self.start_args = []
        self.commands = []
        self.busy = False

    def start(self, args):
        assert not self.busy
        self.busy = True
        self.start_args.append(args)

    def request(self, command):
        self.commands.append(command)

    def finish(self, reason):
        support = json.loads(self.start_args[-1][-1])
        support.pop("foreground_prepared", None)
        self.packet.emit(dict(kind="final", reason=reason, support=support, elapsed=0.0))
        self.busy = False
        self.finished.emit(0)


class Entry(QtCore.QObject):
    scanned = Signal(int, object, object, str)
    focused = Signal()
    failed = Signal(str)
    shortcut = Signal(str)
    key_error = ""
    generation = 0

    def __init__(self, parent, profile, characters):
        super().__init__(parent)
        self.poller = Mock()
        self.arm = Mock()

    def scan(self, frame=None):
        self.generation += 1

    def cancel(self):
        self.generation += 1

    def found(self, identity=HERO):
        self.scanned.emit(self.generation, GAME, identity, "")

    def accepts_toggle(self):
        return True


@pytest.fixture
def gui(qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "_config", deepcopy(config._config))
    monkeypatch.setattr(config, "user_path", str(tmp_path / "user.yaml"))
    assert config.switch_profile(PROFILE)
    for field in ("is_running", "is_paused", "lie_detector_active"):
        monkeypatch.setattr(context, field, False)
    monkeypatch.setattr(patrol_window, "DesktopEntry", Entry)
    monkeypatch.setattr(patrol_window, "_notify_windows_stop", lambda *_: None)
    monkeypatch.setattr(QMessageBox, "question", Mock(return_value=QMessageBox.StandardButton.Yes))
    tx = Transport()
    win = PatrolWindow(PROFILE, transport=tx, desktop=True)
    yield win, win._entry, tx
    tx.busy = False
    win.close()
    win.deleteLater()
    qapp.processEvents()


@pytest.mark.parametrize("execute", [False, True])
def test_automatic_scan_switches_job_then_waits_for_focus_before_worker(gui, execute):
    win, entry, tx = gui
    assert win.panel.select_job("magician")
    if not execute:
        win.panel.radio_read_only.setChecked(True)
    win.run.click()
    assert win._scan_mode == "auto" and not tx.busy
    entry.found()
    entry.arm.assert_called_once_with(GAME)
    assert not tx.busy and win.panel._active_job().job == "assassin"
    assert HERO.name in win.dashboard.identity.text() and HERO.name in win.panel.lbl_char.text()
    assert win.dashboard.authority_row.indexOf(win.panel.run_mode_box) >= 0
    entry.focused.emit()
    assert tx.busy and len(tx.start_args) == 1
    args = tx.start_args[0]
    assert args[args.index("--job") + 1] == "assassin"
    assert ("--execute" in args) is execute and ("--jump-macros" in args) is execute
    assert json.loads(args[-1])["foreground_prepared"] is True
    tx.finish("focus")
    assert tx.busy and tx.start_args[-1][0] == "--manual-assist"
    assert win.mode_switch.active is win.manual
    entry.shortcut.emit("toggle")
    assert tx.commands == ["pause"]
    tx.finish("paused")
    assert not tx.busy and entry.arm.call_count == 2
    entry.focused.emit()
    assert tx.busy and win.mode_switch.active is win.run
    assert not QMessageBox.question.called


@pytest.mark.parametrize("phase", ["scan", "focus", "worker", "handoff"])
def test_global_stop_discards_late_scan_focus_and_transitions(gui, phase):
    win, entry, tx = gui
    entry.shortcut.emit("toggle")
    if phase != "scan":
        entry.found()
    if phase in ("worker", "handoff"):
        entry.focused.emit()
        if phase == "handoff":
            entry.shortcut.emit("toggle")
    epoch = entry.generation
    entry.shortcut.emit("stop")
    entry.scanned.emit(epoch, GAME, HERO, "")
    entry.focused.emit()
    if phase in ("worker", "handoff"):
        assert tx.commands[-1] == "global_stop"
        assert not win.takeover.isEnabled()
        tx.finish("global_stop")
        assert not win._locked and win.state == "ended"
    assert not tx.busy and win.plan is None
    assert len(tx.start_args) == int(phase in ("worker", "handoff"))
    assert win.profile_box.isEnabled() and win.mode_switch.active is None


def test_capture_requires_foreground_and_obeys_stop(gui):
    win, entry, tx = gui
    win.preview_factory = Mock()
    win.capture_key = "F7"
    entry.accepts_toggle = Mock(return_value=False)
    entry.shortcut.emit("capture")
    win.preview_factory.assert_not_called()
    entry.accepts_toggle.return_value = True
    entry.shortcut.emit("capture")
    source = win.preview_factory.return_value
    source.start.assert_called_once()
    assert win._monitor and label("preview_off") in win.capture.text()
    entry.shortcut.emit("capture")
    source.stop.assert_called_once()
    assert not win._monitor and label("preview_on") in win.capture.text()
    entry.shortcut.emit("capture")
    entry.shortcut.emit("stop")
    assert not win._monitor and win.source is None and not tx.start_args
    win.capture_actions[""].trigger()
    entry.shortcut.emit("capture")
    assert not win.capture_key and not win._monitor


@pytest.mark.parametrize("manual", [False, True])
def test_f8_uses_worker_capture_without_second_grabber(gui, manual):
    win, entry, tx = gui
    win.preview_factory = Mock()
    win.capture_key = "F7"
    entry.shortcut.emit("toggle")
    if manual:
        entry.shortcut.emit("toggle")
    entry.found()
    if not manual:
        entry.focused.emit()
    assert tx.busy and win._active_mode == ("manual" if manual else "auto")
    assert not win.capture.isHidden() and not win.capture.isEnabled()
    assert label("preview_off") in win.capture.text()
    assert win.capture.toolTip() == label("capture_required")
    entry.shortcut.emit("capture")
    assert tx.busy and not tx.commands
    entry.shortcut.emit("stop")
    tx.finish("global_stop")
    assert win.capture.isEnabled() and label("preview_on") in win.capture.text()
    assert not win._monitor and win.source is None
    win.preview_factory.assert_not_called()


def test_f8_during_delayed_activation_cancels_the_transfer(gui):
    win, entry, tx = gui
    win.run.click()
    entry.found()
    entry.shortcut.emit("toggle")
    entry.focused.emit()
    assert tx.busy and len(tx.start_args) == 1 and tx.start_args[0][0] == "--manual-assist"


def test_visible_switch_slides_both_ways_across_worker_handoffs(gui, qapp):
    win, entry, tx = gui
    win.show()
    qapp.processEvents()
    win.run.click()
    entry.found()
    entry.focused.emit()
    qapp.processEvents()
    switch = win.mode_switch
    for previous, selected in ((win.run, win.manual), (win.manual, win.run)):
        entry.shortcut.emit("toggle")
        assert switch.active is previous and switch.thumb.isVisible()
        tx.finish("paused")
        assert switch.active is selected
        assert switch.slide.state() == QtCore.QAbstractAnimation.State.Running
        assert switch.slide.startValue() == previous.geometry()
        assert switch.slide.endValue() == selected.geometry()
        assert previous.property("overThumb") is True
        switch.slide.setCurrentTime(switch.slide.duration())
        assert switch.thumb.geometry() == selected.geometry()
        assert selected.property("overThumb") and not previous.property("overThumb")


def test_stop_after_identity_invalidates_late_activation_without_prompt(gui):
    win, entry, tx = gui
    win.run.click()
    entry.found()
    entry.shortcut.emit("stop")
    entry.focused.emit()
    assert win.plan is None and not tx.start_args and not QMessageBox.question.called


def test_rejected_toggle_binding_does_not_start_automation(gui):
    win, entry, tx = gui
    btn = win.panel.hk_pet_food
    before = btn.key_name
    btn.start_recording()
    entry.shortcut.emit("toggle")
    event = Mock()
    event.key.return_value = Qt.Key.Key_F8
    event.text.return_value = ""
    btn.keyPressEvent(event)
    assert btn.key_name == before and not btn.is_recording
    entry.shortcut.emit("toggle")
    assert not tx.start_args and not win._scan_mode


def test_stopped_preview_rejects_late_identity(gui):
    win, entry, _ = gui
    win._preview_scanning = True
    entry.scan()
    epoch = entry.generation
    win._stop_preview()
    entry.scanned.emit(epoch, GAME, HERO, "")
    assert not win._preview_scanning and win._identity is None


def test_mismatch_and_focus_failure_do_not_execute(gui):
    win, entry, tx = gui
    win.run.click()
    entry.found(PlayerIdentity("Mystery", "Uncalibrated"))
    assert not tx.start_args and not QMessageBox.question.called
    assert win.state == "failed" and "Uncalibrated" in win.dashboard.identity.text()
    assert label("identity_unverified") in win.dashboard.identity.text()
    win.run.click()
    entry.found()
    entry.failed.emit("changed")
    entry.focused.emit()
    assert win.state == "failed" and win.plan is None and not tx.start_args


def test_foreground_lost_even_before_worker_ready_is_not_reclaimed():
    observer = Mock(resume_support=dict(profile=PROFILE, job="assassin", character="assassin_main",
                                       window=GAME.window, pid=GAME.pid, foreground_prepared=True))
    auto = AutomaticSession(observer, PROFILE, dict(job=dict(job="assassin"),
                            character=dict(character="assassin_main")), GAME.window, GAME.pid)
    with pytest.raises(StartupHandoff) as e:
        auto.check("focus")
    assert e.value.reason == "focus"


@pytest.mark.parametrize("cancel", [False, True])
def test_cursor_retry_respects_global_stop_and_requires_new_frame(qapp, monkeypatch, cancel):
    profile = _profile()
    w, h = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    cap = Mock(hwnd=GAME.window)
    cap.find_window.return_value = GAME.window
    cap.grab_frame.side_effect = [Mock(shape=(h, w, 3)), Mock(shape=(h, w, 3))]
    monkeypatch.setattr(patrol_entry, "sys", Mock(platform="stub"))
    monkeypatch.setattr(patrol_entry, "DesktopKeys", Mock())
    monkeypatch.setattr(patrol_entry.patrol_platform, "create_capturer", Mock(return_value=cap))
    monkeypatch.setattr(patrol_entry.patrol_platform, "window_pid", Mock(return_value=GAME.pid))
    monkeypatch.setattr(patrol_entry, "identify_player", Mock(side_effect=[None, HERO]))
    pool = Mock()
    pool.start.side_effect = lambda fn: fn()
    monkeypatch.setattr(patrol_entry, "QtCore", Mock(QThreadPool=Mock(globalInstance=lambda: pool)))
    entry = DesktopEntry(None, profile, JOBS)
    entry.poller.stop()
    pause = Mock(side_effect=lambda _: entry.cancel() if cancel else None)
    monkeypatch.setattr(patrol_entry, "sleep", pause)
    events = []
    entry.scanned.connect(lambda *args: events.append(args))
    entry.scan()
    pause.assert_called_once()
    assert cap.grab_frame.call_count == (1 if cancel else 2)
    assert events == ([] if cancel else [(entry.generation, GAME, HERO, "")])
    cap.focus_window.assert_not_called()


def test_desktop_activates_only_once_and_only_matching_window(qapp, monkeypatch):
    # Stub native adapters before even constructing a controller.
    monkeypatch.setattr(patrol_entry, "DesktopKeys", Mock())
    monkeypatch.setattr(patrol_entry, "sys", Mock(platform="stub"))
    monkeypatch.setattr(patrol_entry, "QApplication", Mock(applicationState=Mock(return_value=Qt.ApplicationState.ApplicationActive)))
    cap = Mock()
    cap.find_window.return_value = GAME.window
    monkeypatch.setattr(patrol_entry.patrol_platform, "create_capturer", lambda *_, **kw: cap)
    pid = Mock(return_value=GAME.pid)
    monkeypatch.setattr(patrol_entry.patrol_platform, "window_pid", pid)
    front = Mock(return_value=False)
    monkeypatch.setattr(Target, "in_front", front)
    entry = DesktopEntry(None, _profile(), JOBS)
    entry.poller.stop()
    seen = []
    entry.focused.connect(lambda: seen.append(True))
    entry.failed.connect(lambda msg: seen.append(False))
    entry.arm(GAME)
    assert entry.timer.interval() == 1000
    cap.focus_window.assert_not_called()
    entry.timer.stop()
    entry._focus()
    entry._focus()
    cap.focus_window.assert_called_once_with(GAME.window)
    front.return_value = True
    entry._focus()
    assert seen == [True]
    entry.arm(GAME)
    pid.return_value += 1
    entry._focus()
    entry.cancel()
    assert seen == [True, False]
    cap.focus_window.assert_called_once()


@pytest.mark.parametrize("logical,override,actual", [
    ("jump+a", "", "a"), ("jump+a", "b", "b"), ("jump+ctrl", "", "ctrl"),
    ("jump+ctrl", "g", "g")
])
def test_manual_and_auto_share_attack_and_trigger_bindings(logical, override, actual):
    args = ["--profile", PROFILE, "--job", "assassin", "--character", "assassin_main",
            "--attack-key", logical, "--unlimited", "--jump-macros", "--low-trigger", "j",
            "--high-trigger", "k", "--execute"]
    if override:
        args += ["--attack-binding", override]
    plan = Round.prepare(PROFILE, args)
    raw = _profile()
    opts = patrol_assist._parse_args(plan.manual_arguments()[1:])
    _, manual = patrol_assist._resolve_manual_profile(raw, opts)
    auto = patrol_assist.load_macro_config(raw, plan.job, plan.character, attack_key=logical,
                                          attack_binding=override or None, low_trigger="j", high_trigger="k")
    assert manual == auto
    assert auto["attack_key"] == actual and auto["triggers"] == {"normal": "j", "high": "k"}
