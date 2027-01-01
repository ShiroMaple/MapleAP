"""Offline checks of the CN adapter and the shared patrol desktop."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import yaml

from src.core.config import config
from src.core.i18n import i18n, tr
from src.gui import classic_panel
from src.gui.classic_panel import ClassicPanel
from src.gui.patrol_dashboard import PatrolDashboard
from src.gui.patrol_preferences import PatrolPreferences
from src.gui.qt_compat import QMessageBox, Qt, QtCore, QtGui, QWidget
from src.gui.theme import MIN_UI_FONT_PX, apply_dark_theme
from src.safety.health_pause import HealthPause
from tools import classic_session, patrol_platform


def _make_cn_profile(*, with_v19: bool = True) -> dict:
    prof = deepcopy(config.profile_data("classic_cn"))
    if not with_v19:
        prof.pop("classic_combat", None)
        prof.pop("classic_supply", None)
        prof["classic_patrol"].pop("max_duration_sec", None)
    return prof


class _FakeEntry:
    def __init__(self) -> None:
        self.key_error = ""
        self.scans = 0
        self.armed: list[object] = []

    def scan(self) -> None:
        self.scans += 1

    def arm(self, target) -> None:
        self.armed.append(target)


class _FakeHost(QWidget):
    def __init__(self, *, remember: bool = False) -> None:
        super().__init__()
        self.resize(1160, 800)
        self.profile = "classic_cn"
        self._remember = remember
        self.transport = SimpleNamespace(busy=False)
        self._scan_mode = None
        self._deferred_args = None
        self._locked = False
        self._closing = False
        self._monitor = False
        self._offline = False
        self._offline_path = None
        self._manager = None
        self._identity = None
        self._read_error = ""
        self._asset_error = ""
        self._confirming = False
        self._stop_epoch = 0
        self._global_stopping = False
        self._interlock = False
        self.state = "ready"
        self.output = None
        self.tools = QWidget(self)
        self.draft_button = QWidget(self)
        self.hud_fields = {"offline_open": QWidget(self)}
        self.dashboard = PatrolDashboard(self)
        self._entry = _FakeEntry()
        self.classic = None
        self.logs: list[str] = []
        self.errors: list[str] = []
        self.launched: list[list[str]] = []
        self.vitals: list[tuple[object, object]] = []

    def _interlock_active(self) -> bool:
        return self._interlock

    def check_assets(self) -> bool:
        return not self._asset_error

    def _sync(self) -> None:
        if self.classic is not None:
            self.classic.sync()

    def _stop_preview(self) -> None:
        pass

    def _entry_failed(self, error: str) -> None:
        self.errors.append(error)
        if self.classic is not None:
            self.classic.message = error
        self._scan_mode = self._deferred_args = None
        self.state = "failed"
        self._log(error)
        self._sync()

    def _start_focused(self) -> None:
        args, self._deferred_args = self._deferred_args, None
        if args is not None:
            self.launched.append(list(args))

    def _apply_preview_payload(self, _jpeg) -> None:
        pass

    def _log(self, text: str) -> None:
        self.logs.append(text)

    def _paint_vitals(self, hp, mp) -> None:
        self.vitals.append((hp, mp))
        for gauge, name, val in ((self.dashboard.hp, "HP", hp), (self.dashboard.mp, "MP", mp)):
            gauge.setValue(round(val) if val is not None else 0)
            gauge.setFormat(name + ("  —" if val is None else f"  {val:.0f}%"))


def _make_panel(qapp, monkeypatch, tmp_path, *, with_v19: bool = True, windows: bool = True,
                prefs_path: Path | None = None, lang: str = "zh_CN"):
    prof = _make_cn_profile(with_v19=with_v19)
    monkeypatch.setattr(i18n, "current_language", lang)
    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    monkeypatch.setattr(patrol_platform, "is_windows", lambda: windows)
    monkeypatch.setattr("src.gui.classic_spec.pet_source", lambda *_: "none")

    orig_profile_data = config.profile_data

    def _profile_data(name: str):
        if name == "classic_cn":
            return deepcopy(prof)
        return orig_profile_data(name)

    monkeypatch.setattr(config, "profile_data", _profile_data)
    host = _FakeHost(remember=prefs_path is not None)
    panel = ClassicPanel(host, prefs_path=prefs_path)
    from src.gui.patrol_panel import PatrolPanel
    host.classic = panel
    host.panel = PatrolPanel(host.profile, host, client_controls=panel)
    panel.sync()
    return host, panel, prof


def _target():
    return SimpleNamespace(window=1001, pid=2002)


def _identity(job: str = "assassin", name: str = "测试角色", job_text: str = "刺客"):
    return SimpleNamespace(job=job, name=name, job_text=job_text, matched=False, hud={})


def _record(button, key, text=""):
    button.start_recording()
    button.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, int(key),
                                       Qt.KeyboardModifier.NoModifier, text))


def test_defaults_and_combat_mode_args_contract(qapp, monkeypatch, tmp_path):
    host, panel, _prof = _make_panel(qapp, monkeypatch, tmp_path)
    try:
        assert panel.current_combat_mode() == "target"
        assert panel.include_candidates.isChecked() is True
        assert host.panel._active_job().job == "assassin"
        assert panel.range_spin.value() == _prof["classic_combat"]["job_ranges_px"]["assassin"]
        assert panel.range_spin.maximum() == 600
        assert panel.hp_pct is host.panel.spin_hp and panel.mp_pct is host.panel.spin_mp
        assert panel.hp_pct.value() == panel.mp_pct.value() == 50
        assert not host.panel.cb_timer.isChecked() and not panel.seconds.isEnabled()
        assert panel.combo_record.currentData() == "final_tail"
        assert panel.attack_key.isEnabled() is True
        assert panel.range_spin.isEnabled() is True
        assert panel.include_candidates.isEnabled() is True

        # The shared controls provide this job's range, keys and supply levels.
        args = panel.build_args("read-only", _target(), _identity())
        assert args[0] == "--classic-patrol"
        assert "--read-only" in args
        assert args[args.index("--combat") + 1] == "target"
        assert args[args.index("--attack") + 1] == "a"
        assert args[args.index("--range-px") + 1] == "400"
        assert "--include-candidates" in args
        assert args[args.index("--hp-key") + 1] == "shift"
        assert args[args.index("--mp-key") + 1] == "end"
        assert args[args.index("--hp-stop-pct") + 1] == "10"
        assert "--town-key" not in args and panel.health_pause.read().town_key == "="
        assert args[args.index("--record-mode") + 1] == "final_tail"
        assert args[args.index("--seconds") + 1] == "0"
        assert "--record" not in args
        panel.combo_record.setCurrentIndex(panel.combo_record.findData("full"))
        assert "--record" in panel.build_args("read-only", _target(), _identity())

        # Target mode with range override, candidates, custom attack key and final frame only.
        _record(panel.attack_key, Qt.Key.Key_X, "x")
        panel.range_spin.setValue(420)
        panel.include_candidates.setChecked(True)
        panel.combo_record.setCurrentIndex(panel.combo_record.findData("final_only"))
        args = panel.build_args("execute", _target(), _identity())
        assert "--execute" in args
        assert args[args.index("--combat") + 1] == "target"
        assert args[args.index("--attack") + 1] == "x"
        assert args[args.index("--range-px") + 1] == "420"
        assert "--include-candidates" in args
        assert "--record" not in args
        assert args[args.index("--record-mode") + 1] == "final_only"

        # The walk diagnostic omits attack parameters without altering shared settings.
        panel.combat_mode.setCurrentIndex(panel.combat_mode.findData("walk"))
        assert panel.current_combat_mode() == "walk"
        walk_args = panel.build_args("execute", _target(), _identity())
        assert walk_args[walk_args.index("--combat") + 1] == "walk"
        assert "--attack" not in walk_args
        assert "--range-px" not in walk_args
        assert "--include-candidates" not in walk_args
        assert panel.attack_key.key_name == "x"
        assert panel.range_spin.value() == 420

        # Timed mode keeps attack key but omits range & candidates.
        panel.combat_mode.setCurrentIndex(panel.combat_mode.findData("timed"))
        assert panel.attack_key.isEnabled() is True
        timed_args = panel.build_args("read-only", _target(), _identity())
        assert timed_args[timed_args.index("--combat") + 1] == "timed"
        assert timed_args[timed_args.index("--attack") + 1] == "x"
        assert "--range-px" not in timed_args
        assert "--include-candidates" not in timed_args
        for argv in (args, walk_args, timed_args):
            classic_session.validate_options(argv[1:], _prof)
    finally:
        host.close()


def test_supply_validation_preflight_and_mscw_isolation(qapp, monkeypatch, tmp_path):
    host, panel, prof = _make_panel(qapp, monkeypatch, tmp_path)
    mscw_before = deepcopy(config.profile_data("mscw_classic"))
    cn_before = deepcopy(config.raw.get("classic_controls"))
    validated_calls: list[tuple[list[str], dict]] = []

    def _stub_validate(argv, profile):
        validated_calls.append((list(argv), deepcopy(profile)))

    monkeypatch.setattr(classic_session, "validate_options", _stub_validate, raising=False)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **kw: QMessageBox.StandardButton.No)
    try:
        assert panel.hp_key.key_name == "shift" and panel.hp_pct.value() == 50
        assert panel.mp_key.key_name == "end" and panel.mp_pct.value() == 50
        assert panel.hp_key.isEnabled() and panel.mp_key.isEnabled()

        # Edit keys & enable both supplies without mutating YAML or MSCW.
        _record(panel.attack_key, Qt.Key.Key_X, "x")
        _record(panel.hp_key, Qt.Key.Key_PageUp)
        panel.hp_pct.setValue(65)
        _record(panel.mp_key, Qt.Key.Key_Home)
        panel.mp_pct.setValue(45)
        assert config.profile_data("mscw_classic") == mscw_before
        assert config.raw.get("classic_controls") == cn_before
        assert not (tmp_path / "config_user.yaml").exists()

        args = panel.build_args("execute", _target(), _identity())
        assert args[args.index("--hp-key") + 1] == "page up"
        assert args[args.index("--hp-pct") + 1] == "65"
        assert args[args.index("--mp-key") + 1] == "home"
        assert args[args.index("--mp-pct") + 1] == "45"
        panel.mp_pct.setValue(0)
        disabled = panel.build_args("execute", _target(), _identity())
        assert "--mp-key" not in disabled and "--mp-pct" not in disabled
        panel.mp_pct.setValue(45)

        # Preflight calls tools.classic_session.validate_options with --classic-patrol stripped.
        panel.identified("read-only", _target(), _identity(), "")
        assert len(validated_calls) == 1
        assert validated_calls[0][0][0] == "--read-only"
        assert "--classic-patrol" not in validated_calls[0][0]
        assert len(host.launched) == 1

        # hp_pct <= hp_stop_pct (10) shows warning and blocks execution even if validator is a no-op.
        panel.hp_pct.setValue(10)
        panel.identified("execute", _target(), _identity(), "")
        assert host._entry.armed == []
        assert host.errors and "10" in host.errors[-1]

        # validate_options raising ValueError blocks launch & confirmation dialog.
        panel.hp_pct.setValue(60)
        prompts = []
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **kw: prompts.append(a) or QMessageBox.StandardButton.Yes)

        def _reject(_argv, _profile):
            raise ValueError("preflight rejected: key conflict")

        monkeypatch.setattr(classic_session, "validate_options", _reject, raising=False)
        panel.identified("execute", _target(), _identity(), "")
        assert prompts == []
        assert host._entry.armed == []
        assert host.errors[-1] == "preflight rejected: key conflict"

        # A manual preset may differ from the actual HUD identity.
        monkeypatch.setattr(classic_session, "validate_options", _stub_validate, raising=False)
        assert host.panel.select_job("warrior")
        host.panel.job_picker.job_selected.emit("warrior")
        panel.identified("read-only", _target(), _identity(job="brawler"), "")
        assert len(host.launched) == 2
        opts = classic_session._args(host.launched[-1][1:])
        assert opts.skill_job == "warrior"
        assert opts.identity == classic_session.identity_key(_identity(job="brawler"))
    finally:
        host.close()


def test_thief_can_borrow_assassin_without_changing_identity(qapp, monkeypatch, tmp_path):
    host, panel, profile = _make_panel(qapp, monkeypatch, tmp_path)
    try:
        who = _identity("thief", job_text="飞侠")
        p = host.panel
        # An old unbound assassin draft had a potion threshold equal to its stop line.
        assert p.select_job("assassin")
        p.spin_hp.setValue(10)
        p.set_identity(who)
        assert panel.identify_job(who) and p._active_job().job == "thief"
        p.job_picker.job_selected.emit("assassin")
        assert panel.identify_job(who) and p._active_job().job == "assassin"
        assert who.name in p.lbl_char.text() and who.job_text in p.lbl_char.text()
        p.radio_execute.setChecked(True)
        panel.manual = True
        argv = panel.build_args("execute", _target(), who)
        opts, _ = classic_session.validate_options(argv[1:], profile)
        assert opts.manual and opts.skill_job == "assassin"
        assert opts.low_trigger and opts.high_trigger and opts.attack
        assert not opts.buff_key and p.spin_hp.value() == 50
        p.spin_hp.setValue(65)
        assert opts.identity == classic_session.identity_key(who) == p._active_job().character
        with pytest.raises(ValueError):
            classic_session.validate_options(argv[1:] + ["--skill-job", "unknown"], profile)
        p.job_picker.automatic.click()
        assert not panel.pinned and p._active_job().job == "thief"
        p.job_picker.job_selected.emit("assassin")
        panel.manual = False
        assert panel.identify_job(who)
        opts, _ = classic_session.validate_options(panel.build_args("execute", _target(), who)[1:], profile)
        assert opts.skill_job == "assassin" and opts.identity == classic_session.identity_key(who)
        assert opts.hp_pct == 65
        assert panel.identify_job(_identity("thief", "另一角色"))
        assert not panel.pinned and p._active_job().job == "thief"
        assert not panel.identify_job(_identity("unknown"))
        assert not panel.identify_job(_identity("thief", ""))
    finally:
        host.close()


@pytest.mark.parametrize("reason,expected", [
    ("health_unreadable", "cn_hp_unreadable"), ("hp_low", "cn_hp_low")])
def test_cn_health_stop_distinguishes_lost_reading(qapp, monkeypatch, tmp_path, reason, expected):
    host, panel, _ = _make_panel(qapp, monkeypatch, tmp_path)
    try:
        panel.receive(dict(kind="final", stop="health", detail=reason))
        assert tr("patrol_ui." + expected) in panel.message and reason in panel.message
    finally:
        host.close()


def test_optional_duration_and_execute_without_confirmation(qapp, monkeypatch, tmp_path):
    host, panel, _prof = _make_panel(qapp, monkeypatch, tmp_path)
    monkeypatch.setattr(classic_session, "validate_options", lambda _a, _p: None, raising=False)
    prompts: list[tuple[str, str, object, object]] = []
    answers = iter((QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes))

    def _ask(_parent, title, text, buttons, default):
        prompts.append((title, text, buttons, default))
        return next(answers)

    monkeypatch.setattr(QMessageBox, "question", _ask)
    try:
        host.panel.cb_timer.setChecked(True)
        for duration in (300, 1800, 7200):
            panel.seconds.setValue(duration)
            args = panel.build_args("execute", _target(), _identity())
            assert args[args.index("--seconds") + 1] == str(duration)
        host.panel.cb_timer.setChecked(False)
        assert not panel.seconds.isEnabled()

        _record(panel.hp_key, Qt.Key.Key_Insert)
        panel.hp_pct.setValue(60)
        panel.range_spin.setValue(380)

        panel.identified("execute", _target(), _identity(), "")
        assert not prompts
        assert len(host._entry.armed) == 1
        assert host._deferred_args[0] == "--classic-patrol"
        assert "insert" in host._deferred_args and "60" in host._deferred_args
        assert host._deferred_args[host._deferred_args.index("--seconds") + 1] == "0"

        host._entry.armed.clear()
        host._deferred_args = None
        host._global_stopping = True
        panel.identified("execute", _target(), _identity(), "")
        assert host._entry.armed == [] and host._deferred_args is None
    finally:
        host.close()


def test_non_windows_and_offline_edit_only(qapp, monkeypatch, tmp_path):
    host, panel, _prof = _make_panel(qapp, monkeypatch, tmp_path, windows=False)
    try:
        assert panel.selected_mode() is None
        panel.start_selected()
        assert not host.launched
        assert panel.edit.isEnabled() is False
        assert not panel.available

        host._offline = True
        host._offline_path = str(tmp_path / "shot.png")
        panel.sync()
        assert panel.edit.isEnabled() is True
        assert panel.selected_mode() is None
        panel.start_selected()
        assert not host.launched
        panel.start("execute")
        assert host.launched == []
        panel.start("edit")
        assert host.launched == [["--classic-patrol", "--edit", "--image", host._offline_path]]
    finally:
        host.close()


def test_preferences_save_restore_privacy_and_no_autostart(qapp, monkeypatch, tmp_path):
    prefs = tmp_path / "patrol_preferences.json"
    host1, panel1, _prof = _make_panel(qapp, monkeypatch, tmp_path)
    try:
        stored = PatrolPreferences(host1.panel, path=prefs)
        _record(panel1.attack_key, Qt.Key.Key_X, "x")
        panel1.range_spin.setValue(450)
        panel1.include_candidates.setChecked(True)
        _record(panel1.hp_key, Qt.Key.Key_Insert)
        panel1.hp_pct.setValue(62)
        _record(panel1.mp_key, Qt.Key.Key_Home)
        panel1.mp_pct.setValue(48)
        panel1.health_pause.apply(HealthPause(True, 17, "town", "equals"))
        host1.panel.cb_timer.setChecked(True)
        panel1.seconds.setValue(1800)
        panel1.combo_record.setCurrentIndex(panel1.combo_record.findData("final_only"))
        assert stored.flush() and prefs.is_file()
        saved = json.loads(prefs.read_text(encoding="utf-8"))
        assert saved["characters"]["classic_cn:assassin:assassin_default"]["town_key"] == "="
        for private_key in ("name", "character", "character_name", "identity", "job", "image", "path", "output", "window", "pid"):
            assert f'"{private_key}":' not in json.dumps(saved)
    finally:
        host1.close()

    host2, panel2, _prof = _make_panel(qapp, monkeypatch, tmp_path)
    try:
        loaded = PatrolPreferences(host2.panel, path=prefs)
        assert loaded.restore() and not loaded.last_warnings
        assert host2._entry.scans == 0 and host2._entry.armed == [] and host2.launched == []
        assert panel2.attack_key.key_name == "x"
        assert panel2.range_spin.value() == 450
        assert host2.panel.cb_timer.isChecked() and panel2.seconds.value() == 1800
        assert panel2.include_candidates.isChecked() is True
        assert panel2.hp_pct.value() == 62 and panel2.hp_key.key_name == "insert"
        assert panel2.mp_pct.value() == 48 and panel2.mp_key.key_name == "home"
        assert panel2.combo_record.currentData() == "final_only"
        assert panel2.health_pause.read() == HealthPause(True, 17, "town", "=")
        panel2._validate_ui_guards()
        args = panel2.build_args("execute", _target(), _identity())
        assert args[args.index("--town-key")+1] == "="
        classic_session.validate_options(args[1:], _prof)
        assert host2.panel.select_job("warrior")
        assert panel2.health_pause.read() == HealthPause(True, 10, town_key="=")
        assert host2.panel.select_job("assassin")
        assert loaded.reset() and panel2.health_pause.read() == HealthPause(True, 10, town_key="=")
    finally:
        host2.close()


def test_legacy_settings_preserve_explicit_keys_and_reject_unsafe_data(qapp, monkeypatch, tmp_path):
    path = tmp_path / "classic_preferences.json"
    data = dict(version=1, combat_mode="timed", hp_enabled=True, hp_key="insert", hp_pct=62,
                mp_enabled=False, mp_key="home", mp_pct=40, attack_key="ctrl",
                hp_stop_enabled=True, hp_stop_pct=15, hp_stop_action="town", town_key="7",
                character_name="SecretIGN", image_path="/tmp/private.png", seconds=300, range_px=450)
    path.write_text(json.dumps(data), encoding="utf-8")
    host, panel, _ = _make_panel(qapp, monkeypatch, tmp_path, prefs_path=path)
    try:
        assert panel.current_combat_mode() == "timed" and panel.attack_key.key_name == "ctrl"
        assert panel.hp_key.key_name == "insert" and panel.hp_pct.value() == 62
        assert panel.mp_key.key_name == "home" and panel.mp_pct.value() == 0
        assert panel.health_pause.read() == HealthPause(True, 15, "town", "7")
        assert panel.seconds.value() == 300 and host.panel.cb_timer.isChecked()
        assert panel.range_spin.value() == 450
        exported = json.dumps(host.panel.export_preferences())
        assert "SecretIGN" not in exported and "private.png" not in exported
        assert not host._entry.scans and not host.launched and not host._entry.armed
    finally:
        host.close()

    data.pop("town_key")
    data.update(hp_pct=10, range_px=99999, seconds=999999)
    path.write_text(json.dumps(data), encoding="utf-8")
    host, panel, _ = _make_panel(qapp, monkeypatch, tmp_path, prefs_path=path)
    try:
        assert panel.health_pause.read() == HealthPause(True, 10, town_key="=")
        assert panel.range_spin.value() <= panel.range_spin.maximum() == 600
        with pytest.raises(ValueError):
            panel._validate_ui_guards()
        assert not host._entry.scans and not host.launched and not host._entry.armed
    finally:
        host.close()


def test_scroll_and_capture_conflicts_are_bidirectional(qapp, monkeypatch, tmp_path):
    from src.gui.patrol_health import HealthExitDialog
    host, panel, profile = _make_panel(qapp, monkeypatch, tmp_path)
    try:
        dialog = HealthExitDialog(panel.health_pause)
        dialog.action.setCurrentIndex(dialog.action.findData("town"))
        assert dialog.key.key_name == "=" and dialog.save.isEnabled()
        for key in (Qt.Key.Key_F7, Qt.Key.Key_F8, Qt.Key.Key_F12, Qt.Key.Key_Shift, Qt.Key.Key_End,
                    Qt.Key.Key_A, Qt.Key.Key_1, Qt.Key.Key_C, Qt.Key.Key_V):
            _record(dialog.key, key)
            assert not dialog.save.isEnabled()
        _record(dialog.key, Qt.Key.Key_Equal, "=")
        assert dialog.save.isEnabled() and dialog.key.text() == "[=]"
        dialog.commit()
        panel._validate_ui_guards()
        for button in (panel.attack_key, panel.hp_key, panel.mp_key):
            previous = button.key_name
            for key in (Qt.Key.Key_F7, Qt.Key.Key_Equal):
                _record(button, key)
                assert button.key_name == previous
        args = panel.build_args("execute", _target(), _identity())
        _, runtime = classic_session.validate_options(args[1:], profile)
        assert runtime["classic_controls"]["keybindings"]["town"] == "="
        assert not host.launched and not host._entry.armed
    finally:
        host.close()


def test_classic_packet_rendering_and_final_reasons(qapp, monkeypatch, tmp_path):
    host, panel, _prof = _make_panel(qapp, monkeypatch, tmp_path)
    try:
        host.transport.busy = True
        panel.mode = "read-only"
        panel.receive({
            "kind": "classic",
            "frame": 15,
            "elapsed": 125.7,
            "action": "attack",
            "reason": "target_attack",
            "sent": "dry_attack",
            "hp": 80.0,
            "mp": 55.0,
            "xy": [72.0, 60.0],
            "player": [640, 420],
            "detected": 3,
            "target": {"species": "blue_snail", "dx": 95, "dy": -4, "score": 0.91},
            "stop": None,
        })
        d = host.dashboard
        assert "00:02:05" in d.caption.text()
        assert d.clock.text() == "00:02:05"
        assert d.decision.text() == tr("patrol_ui.cn_act_attack")
        assert tr("patrol_ui.cn_dry_tag") in d.feedback.text()
        assert tr("patrol_ui.cn_rsn_target_attack") in d.detail.text()
        assert "blue_snail" in d.target.text() and "+95" in d.target.text() and "0.91" in d.target.text()
        assert "3" in d.recent.toolTip() and "(640, 420)" in d.recent.toolTip()
        assert d.hp.value() == 80 and d.mp.value() == 55

        for action in ("attack", "potion_hp", "potion_mp", "face_left", "face_right", "left", "right", "wait", "stop"):
            for prefix in ("", "dry_"):
                panel.receive({
                    "kind": "classic", "action": action, "sent": prefix + action,
                    "reason": "no_target", "target": None, "detected": 0, "player": None, "elapsed": 2.0,
                })
                assert d.decision.text() == tr("patrol_ui.cn_act_" + action)
                assert d.target.text() == tr("patrol_ui.cn_no_target")

        for rsn in (
            "target_attack", "target_face", "approach", "attack_cooldown",
            "no_target", "player_missing", "restore_hp", "restore_mp",
            "timed_attack", "patrol_left", "turn_right", "outside_left",
        ):
            panel.receive({"kind": "classic", "action": "wait", "sent": "wait", "reason": rsn, "elapsed": 1.0})
            assert tr("patrol_ui.cn_rsn_" + rsn) in d.detail.text()

        panel.receive({"kind": "final", "stop": "human_required", "elapsed": 61.0, "detail": "lie_detector_warning"})
        assert host._locked is True
        assert tr("patrol_ui.cn_rsn_human_required") in panel.message
        assert "00:01:01" in panel.message
        assert "lie_detector_warning" in panel.message
    finally:
        host.close()


def test_interim_yaml_missing_new_sections_degrades_gracefully(qapp, monkeypatch, tmp_path):
    host, panel, _prof = _make_panel(qapp, monkeypatch, tmp_path, with_v19=False)
    try:
        assert host.panel._spec.error and host.panel.lbl_unavailable.toolTip()
        assert not panel.available and panel.selected_mode() is None
        assert not host.panel.radio_execute.isEnabled() and not panel.seconds.isEnabled()
        assert panel.hp_key.key_name == "" and panel.mp_key.key_name == ""
        panel.start_selected()
        assert not host._entry.scans and not host.launched and not host._entry.armed
        with pytest.raises(ValueError):
            panel._validate_ui_guards()
    finally:
        host.close()


@pytest.mark.parametrize("lang", ["zh_CN", "zh_TW", "en_US"])
def test_three_language_translation_fonts_and_no_outdated_copy(qapp, monkeypatch, tmp_path, lang):
    apply_dark_theme(qapp)
    host, panel, _prof = _make_panel(qapp, monkeypatch, tmp_path, lang=lang)
    try:
        panel.translate()
        for text in (
            host.panel.lbl_char.text(),
            panel.combat_mode.itemText(0),
            panel.combat_mode.itemText(1),
            panel.combat_mode.itemText(2),
            host.panel.lbl_hp.text(),
            host.panel.lbl_mp.text(),
            panel.status.text(),
            tr("patrol_ui.hud_status"),
        ):
            assert text and not text.startswith("patrol_ui.") and not text.startswith("cn_")

        for action in classic_panel._ACTION_KEYS:
            label, dry = classic_panel._action_text("dry_" + action)
            assert dry and label and not label.startswith("cn_")
        assert classic_panel._action_text("buff_2") == (tr("patrol_ui.cn_act_buff", number=2), False)
        for reason in classic_panel._REASON_KEYS:
            assert not classic_panel._reason_text(reason).startswith("cn_")

        for outdated in ("120", "不补药", "不補藥", "No automatic potions", "No target detection", "不能索敌"):
            assert outdated not in tr("patrol_ui.cn_native")
            assert outdated not in tr("patrol_ui.hud_status")

        css_pat = re.compile(r"font-size\s*:\s*(\d+(?:\.\d+)?)\s*px", re.IGNORECASE)
        for widget in [panel, *panel.findChildren(QWidget)]:
            for m in css_pat.finditer(widget.styleSheet() or ""):
                assert float(m.group(1)) >= MIN_UI_FONT_PX, widget.objectName()
            font = widget.font()
            if font.pixelSize() > 0:
                assert font.pixelSize() >= MIN_UI_FONT_PX, widget.objectName()
            else:
                assert font.pointSizeF() >= (MIN_UI_FONT_PX * 0.75), widget.objectName()
    finally:
        host.close()


def test_cn_i18n_keys_parity_across_locales():
    root = Path(classic_panel.__file__).resolve().parents[2] / "resources" / "i18n"
    cn_sets = {}
    for code in ("zh_CN", "zh_TW", "en_US"):
        data = yaml.safe_load((root / f"{code}.yaml").read_text(encoding="utf-8"))
        patrol_ui = data["patrol_ui"]
        cn_sets[code] = {k for k in patrol_ui if k.startswith("cn_")}
    assert cn_sets["zh_CN"] == cn_sets["zh_TW"] == cn_sets["en_US"]
    assert "cn_mode_target" in cn_sets["zh_CN"]
    assert "cn_rsn_target_attack" in cn_sets["zh_CN"]
    assert "cn_act_potion_hp" in cn_sets["zh_CN"]
