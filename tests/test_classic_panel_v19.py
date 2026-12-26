"""Offline unit & UI tests for the upgraded CN single-platform ClassicPanel (V0.19)."""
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
from src.gui.qt_compat import QMessageBox, QWidget
from src.gui.theme import MIN_UI_FONT_PX, apply_dark_theme
from tools import classic_session, patrol_platform


def _make_cn_profile(*, with_v19: bool = True) -> dict:
    prof = deepcopy(config.profile_data("classic_cn"))
    if with_v19:
        prof["classic_combat"] = {"max_range_px": 600}
        prof["classic_supply"] = {"hp_key": "insert", "mp_key": "home", "hp_pct": 60, "mp_pct": 50}
        prof["classic_patrol"]["max_duration_sec"] = 86400
    else:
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


def _identity(job: str = "brawler", name: str = "测试角色", job_text: str = "拳手"):
    return SimpleNamespace(job=job, name=name, job_text=job_text, matched=False, hud={})


def test_defaults_and_combat_mode_args_contract(qapp, monkeypatch, tmp_path):
    host, panel, _prof = _make_panel(qapp, monkeypatch, tmp_path)
    try:
        assert panel.current_combat_mode() == "target"
        assert panel.include_candidates.isChecked() is False
        assert panel.range_spin.value() == 0
        assert panel.range_spin.maximum() == 600
        assert panel.hp_enabled.isChecked() is False
        assert panel.mp_enabled.isChecked() is False
        assert panel.seconds.value() == 0
        assert panel.seconds.maximum() == 86400
        assert not panel.record.isChecked()
        assert panel.attack_key.isEnabled() is True
        assert panel.range_spin.isEnabled() is True
        assert panel.include_candidates.isEnabled() is True

        # Zero range delegates to the job. Candidates and supply are opt-in.
        args = panel.build_args("read-only", _target(), _identity())
        assert args[0] == "--classic-patrol"
        assert "--read-only" in args
        assert args[args.index("--combat") + 1] == "target"
        assert args[args.index("--attack") + 1] == "ctrl"
        assert args[args.index("--range-px") + 1] == "0"
        assert "--include-candidates" not in args
        assert "--hp-key" not in args and "--mp-key" not in args
        assert args[args.index("--seconds") + 1] == "0"
        assert "--record" not in args
        panel.record.setChecked(True)
        assert "--record" in panel.build_args("read-only", _target(), _identity())

        # Target mode with range override, candidates, custom attack key, and no record.
        panel.attack_key.set_key_name("z")
        panel.range_spin.setValue(420)
        panel.include_candidates.setChecked(True)
        panel.record.setChecked(False)
        args = panel.build_args("execute", _target(), _identity())
        assert "--execute" in args
        assert args[args.index("--combat") + 1] == "target"
        assert args[args.index("--attack") + 1] == "z"
        assert args[args.index("--range-px") + 1] == "420"
        assert "--include-candidates" in args
        assert "--record" not in args

        # Walk mode disables attack/range/candidates while preserving their values.
        panel.combat_mode.setCurrentIndex(panel.combat_mode.findData("walk"))
        assert panel.current_combat_mode() == "walk"
        assert panel.attack_key.isEnabled() is False
        assert panel.range_spin.isEnabled() is False
        assert panel.include_candidates.isEnabled() is False
        walk_args = panel.build_args("execute", _target(), _identity())
        assert walk_args[walk_args.index("--combat") + 1] == "walk"
        assert "--attack" not in walk_args
        assert "--range-px" not in walk_args
        assert "--include-candidates" not in walk_args
        assert panel.attack_key.key_name == "z"
        assert panel.range_spin.value() == 420

        # Timed mode keeps attack key but omits range & candidates.
        panel.combat_mode.setCurrentIndex(panel.combat_mode.findData("timed"))
        assert panel.attack_key.isEnabled() is True
        assert panel.range_spin.isEnabled() is False
        assert panel.include_candidates.isEnabled() is False
        timed_args = panel.build_args("read-only", _target(), _identity())
        assert timed_args[timed_args.index("--combat") + 1] == "timed"
        assert timed_args[timed_args.index("--attack") + 1] == "z"
        assert "--range-px" not in timed_args
        assert "--include-candidates" not in timed_args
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
        assert panel.hp_key.key_name == "insert" and panel.hp_pct.value() == 60
        assert panel.mp_key.key_name == "home" and panel.mp_pct.value() == 50
        assert panel.hp_key.isEnabled() is False and panel.mp_key.isEnabled() is False

        # Edit keys & enable both supplies without mutating YAML or MSCW.
        panel.attack_key.set_key_name("x")
        panel.hp_enabled.setChecked(True)
        panel.hp_key.set_key_name("page up")
        panel.hp_pct.setValue(65)
        panel.mp_enabled.setChecked(True)
        panel.mp_key.set_key_name("end")
        panel.mp_pct.setValue(45)
        assert config.profile_data("mscw_classic") == mscw_before
        assert config.raw.get("classic_controls") == cn_before
        assert not (tmp_path / "config_user.yaml").exists()

        args = panel.build_args("execute", _target(), _identity())
        assert args[args.index("--hp-key") + 1] == "page up"
        assert args[args.index("--hp-pct") + 1] == "65"
        assert args[args.index("--mp-key") + 1] == "end"
        assert args[args.index("--mp-pct") + 1] == "45"

        # Preflight calls tools.classic_session.validate_options with --classic-patrol stripped.
        panel.identified("read-only", _target(), _identity(), "")
        assert len(validated_calls) == 1
        assert validated_calls[0][0][0] == "--read-only"
        assert "--classic-patrol" not in validated_calls[0][0]
        assert len(host.launched) == 1

        # hp_pct <= hp_stop_pct (35) shows warning and blocks execution even if validator is a no-op.
        panel.hp_pct.setValue(35)
        assert "35" in panel.supply_hint.text()
        panel.identified("execute", _target(), _identity(), "")
        assert host._entry.armed == []
        assert host.errors and "35" in host.errors[-1]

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

        # Manual job verification rejects mismatched OCR identity.
        monkeypatch.setattr(classic_session, "validate_options", _stub_validate, raising=False)
        panel.job.setCurrentIndex(panel.job.findData("warrior"))
        panel.identified("read-only", _target(), _identity(job="brawler"), "")
        assert len(host.launched) == 1
        assert "职业" in host.errors[-1]
    finally:
        host.close()


def test_duration_presets_and_execute_confirmation(qapp, monkeypatch, tmp_path):
    host, panel, _prof = _make_panel(qapp, monkeypatch, tmp_path)
    monkeypatch.setattr(classic_session, "validate_options", lambda _a, _p: None, raising=False)
    prompts: list[tuple[str, str, object, object]] = []
    answers = iter((QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes))

    def _ask(_parent, title, text, buttons, default):
        prompts.append((title, text, buttons, default))
        return next(answers)

    monkeypatch.setattr(QMessageBox, "question", _ask)
    try:
        panel.btn_dur_5m.click()
        assert panel.seconds.value() == 300
        panel.btn_dur_30m.click()
        assert panel.seconds.value() == 1800
        panel.btn_dur_unlimited.click()
        assert panel.seconds.value() == 0
        panel.seconds.setValue(7200)
        assert panel.seconds.value() == 7200

        panel.hp_enabled.setChecked(True)
        panel.hp_key.set_key_name("insert")
        panel.hp_pct.setValue(60)
        panel.attack_key.set_key_name("a")
        panel.range_spin.setValue(380)
        panel.seconds.setValue(0)

        # First decline -> not armed.
        panel.identified("execute", _target(), _identity(), "")
        assert host._entry.armed == [] and host._deferred_args is None
        assert len(prompts) == 1
        _title, body, buttons, default = prompts[0]
        assert buttons == (QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        assert default == QMessageBox.StandardButton.No
        for expected in ("Left", "Right", "A", "380 px", "Ins", "60%", "不限时", "F12", "同层索敌"):
            assert expected in body

        # Confirm Yes -> arms target and sets deferred args.
        panel.identified("execute", _target(), _identity(), "")
        assert len(host._entry.armed) == 1
        assert host._deferred_args is not None
        assert host._deferred_args[0] == "--classic-patrol"

        # Stop-epoch change during confirmation cancels arming.
        host._entry.armed.clear()
        host._deferred_args = None

        def _stop_and_yes(_parent, _title, _text, _buttons, _default):
            host._stop_epoch += 1
            return QMessageBox.StandardButton.Yes

        monkeypatch.setattr(QMessageBox, "question", _stop_and_yes)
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
        assert "Windows" in panel.status.text()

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
    prefs = tmp_path / "classic_preferences.json"
    host1, panel1, _prof = _make_panel(qapp, monkeypatch, tmp_path, prefs_path=prefs)
    try:
        panel1.combat_mode.setCurrentIndex(panel1.combat_mode.findData("timed"))
        panel1.attack_key.set_key_name("z")
        panel1.range_spin.setValue(450)
        panel1.include_candidates.setChecked(True)
        panel1.hp_enabled.setChecked(True)
        panel1.hp_key.set_key_name("insert")
        panel1.hp_pct.setValue(62)
        panel1.mp_enabled.setChecked(True)
        panel1.mp_key.set_key_name("home")
        panel1.mp_pct.setValue(48)
        panel1.seconds.setValue(1800)
        panel1.record.setChecked(False)
        assert prefs.is_file()
        saved = json.loads(prefs.read_text(encoding="utf-8"))
        for private_key in ("name", "character", "character_name", "identity", "job", "image", "path", "output", "window", "pid"):
            assert private_key not in saved
    finally:
        host1.close()

    # Inject private keys + unsafe HP threshold; restore must drop private keys and never autostart.
    raw = json.loads(prefs.read_text(encoding="utf-8"))
    raw["character_name"] = "SecretIGN"
    raw["image_path"] = "/tmp/private.png"
    raw["hp_pct"] = 20  # <= hp_stop_pct (35)
    raw["range_px"] = 99999
    raw["seconds"] = 999999
    prefs.write_text(json.dumps(raw), encoding="utf-8")

    host2, panel2, _prof = _make_panel(qapp, monkeypatch, tmp_path, prefs_path=prefs)
    try:
        assert host2._entry.scans == 0 and host2._entry.armed == [] and host2.launched == []
        assert panel2.current_combat_mode() == "timed"
        assert panel2.attack_key.key_name == "z"
        assert panel2.range_spin.value() == 600
        assert panel2.seconds.value() == 86400
        assert panel2.include_candidates.isChecked() is True
        assert panel2.hp_enabled.isChecked() is False  # unsafe threshold blocked on restore
        assert panel2.mp_enabled.isChecked() is True
        assert panel2.record.isChecked() is False
        panel2.save_preferences()
        cleaned = json.loads(prefs.read_text(encoding="utf-8"))
        assert "character_name" not in cleaned and "image_path" not in cleaned
    finally:
        host2.close()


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
        assert "3" in d.recent.text() and "(640, 420)" in d.recent.text()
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
        assert panel.range_spin.maximum() == 0 and panel.range_spin.value() == 0
        assert panel.range_spin.isEnabled() is False
        assert panel.seconds.maximum() == 0 and panel.seconds.value() == 0
        assert panel.seconds.isEnabled() is False
        assert panel.btn_dur_5m.isEnabled() is False
        assert panel.btn_dur_30m.isEnabled() is False
        assert panel.hp_key.key_name == "" and panel.mp_key.key_name == ""
        assert panel.hp_pct.value() == 0 and panel.mp_pct.value() == 0
        assert panel.hp_enabled.isChecked() is False and panel.mp_enabled.isChecked() is False
        # Blind enable without key fails validation clearly.
        panel.hp_enabled.setChecked(True)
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
            panel.who.text(),
            panel.combat_mode.itemText(0),
            panel.combat_mode.itemText(1),
            panel.combat_mode.itemText(2),
            panel.hp_enabled.text(),
            panel.mp_enabled.text(),
            panel.status.text(),
            tr("patrol_ui.hud_status"),
        ):
            assert text and not text.startswith("patrol_ui.") and not text.startswith("cn_")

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
