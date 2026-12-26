"""Offline regression tests for V0.15 auto/manual modes, handoffs, timer, and live map edits."""
from __future__ import annotations

import base64
from copy import deepcopy
from datetime import datetime, timedelta
import json
from pathlib import Path
from time import monotonic

import pytest

from src.core.config import config
from src.core.context import context
from src.core.i18n import i18n
from src.gui import patrol_state, patrol_window
from src.gui.patrol_session import append_resume_support, format_args_for_log, validate_support
from src.gui.patrol_state import Round, execution_kind
from src.gui.patrol_window import PatrolWindow, clock_text, feedback_text, label
from src.gui.qt_compat import QImage, QMessageBox, QtCore, Signal
from src.gui.theme import MIN_UI_FONT_PX


class FakeTransport(QtCore.QObject):
    packet = Signal(object)
    log = Signal(str)
    finished = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.busy = False
        self.starts: list[list[str]] = []
        self.requests: list[str] = []

    def start(self, args: list[str]) -> None:
        assert not self.busy, "only one worker process may run at a time"
        self.starts.append(list(args))
        self.busy = True

    def request(self, command: str) -> bool:
        self.requests.append(command)
        return self.busy

    def complete(self, reason: str, *, code: int = 0, elapsed: float = 1.0,
                 support: dict | None = None, hide: dict | None = None,
                 send_final: bool = True) -> None:
        self.packet.emit({"kind": "stopping", "reason": reason})
        if send_final:
            final: dict = {"kind": "final", "reason": reason, "elapsed": elapsed}
            if support is not None:
                final["support"] = support
            if hide is not None:
                final["hide"] = hide
            self.packet.emit(final)
        self.busy = False
        self.finished.emit(code)


class FakePreview:
    def __init__(self) -> None:
        self.started = self.stopped = 0
        self.running = False

    def start(self) -> None:
        self.started += 1
        self.running = True

    def stop(self) -> None:
        self.stopped += 1
        self.running = False


def _flag(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def _support(*, profile: str = "mscw_classic", job: str = "assassin",
             character: str = "assassin_main", window: int = 1001, pid: int = 2002) -> dict:
    return {
        "profile": profile,
        "job": job,
        "character": character,
        "window": window,
        "pid": pid,
        "timers": {"haste": 12.5},
    }


def _tiny_jpeg_b64() -> str:
    img = QImage(8, 8, QImage.Format.Format_RGB888)
    img.fill(0x224466)
    buf = QtCore.QBuffer()
    buf.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
    assert img.save(buf, "JPEG")
    return base64.b64encode(bytes(buf.data())).decode("ascii")


def _select_job(win: PatrolWindow, job: str) -> None:
    win.panel.job_tabs.setCurrentIndex(win.panel._job_order.index(job))


def _select_env(win: PatrolWindow, mode: str) -> None:
    win.panel.env_tabs.setCurrentIndex(win.panel._env_order.index(mode))


def _base_args(*, execute: bool = False, unlimited: bool = False, seconds: int = 120,
               job: str = "assassin", character: str = "assassin_main",
               attack_key: str = "jump+a", disable_buffs: tuple[str, ...] = (),
               jump_macros: bool = False, edit_bounds: bool = False,
               include_candidates: bool = False) -> list[str]:
    args = [
        "--profile", "mscw_classic",
        "--job", job,
        "--character", character,
        "--attack-key", attack_key,
        "--floor-strategy", "same",
        *(["--edit-bounds"] if edit_bounds else []),
        "--attack-reach", "400",
        "--hp-pct", "60",
        "--mp-pct", "50",
        *(["--unlimited"] if unlimited else ["--seconds", str(seconds)]),
        "--final-only",
        "--no-tail",
        "--no-pet-food",
        *[tok for bid in disable_buffs for tok in ("--disable-buff", bid)],
        *(["--jump-macros"] if jump_macros else []),
        *(["--include-candidates"] if include_candidates else []),
        "--execute" if execute else "--read-only",
    ]
    return args


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "_config", deepcopy(config._config))
    monkeypatch.setattr(config, "user_path", str(tmp_path / "config_user.yaml"))
    monkeypatch.setattr(i18n, "current_language", "zh_CN")
    for attr, val in (("is_running", False), ("is_paused", False), ("lie_detector_active", False),
                      ("latest_frame", None), ("latest_frame_monotonic", None), ("latest_frame_seq", 0)):
        monkeypatch.setattr(context, attr, val)
    monkeypatch.setattr(patrol_state, "get_runtime_root", lambda: tmp_path)
    ticks = iter(range(1, 1000))

    class _Clock:
        @staticmethod
        def now() -> datetime:
            return datetime(2026, 12, 26, 19, 0, 0) + timedelta(seconds=next(ticks))

    monkeypatch.setattr(patrol_state, "datetime", _Clock)
    monkeypatch.setattr(patrol_window, "preview_source",
                        lambda: (_ for _ in ()).throw(AssertionError("must not open real capture")))
    monkeypatch.setattr(patrol_window.QtGui.QDesktopServices, "openUrl",
                        lambda _url: (_ for _ in ()).throw(AssertionError("must not open launcher")))
    return tmp_path


def _make_window(env, profile: str = "mscw_classic"):
    transport, preview = FakeTransport(), FakePreview()
    return PatrolWindow(profile, transport=transport, preview_factory=lambda: preview), transport, preview


def _cleanup(win: PatrolWindow, transport: FakeTransport) -> None:
    transport.busy = False
    win.close()


def test_session_support_validation_and_log_redaction():
    valid = _support()
    clean = validate_support(valid, profile="mscw_classic", job="assassin", character="assassin_main")
    assert clean == valid
    valid["timers"]["haste"] = 99.0
    assert clean["timers"]["haste"] == 12.5  # detached copy

    # Reject identity mismatch, bad window/pid, bools, NaN, and window/pid change.
    for bad in (
        None,
        "oops",
        {**clean, "profile": "classic_cn"},
        {**clean, "job": "magician"},
        {**clean, "character": "other"},
        {**clean, "window": 0},
        {**clean, "window": -1},
        {**clean, "window": True},
        {**clean, "window": 1.5},
        {**clean, "pid": 0},
        {**clean, "pid": False},
        {**clean, "timers": {"x": float("nan")}},
    ):
        with pytest.raises(ValueError):
            validate_support(bad, profile="mscw_classic", job="assassin", character="assassin_main")

    with pytest.raises(ValueError):
        validate_support(
            {**clean, "window": 9999},
            profile="mscw_classic", job="assassin", character="assassin_main", expected=clean,
        )
    with pytest.raises(ValueError):
        validate_support(
            {**clean, "pid": 9999},
            profile="mscw_classic", job="assassin", character="assassin_main", expected=clean,
        )

    args = append_resume_support(["--manual-assist", "--profile", "mscw_classic"], clean)
    assert args[-2] == "--resume-support"
    assert json.loads(args[-1]) == clean
    redacted = format_args_for_log(args)
    assert "<resume-support>" in redacted
    assert '"window"' not in redacted and '"timers"' not in redacted


def test_round_timer_variants_and_strict_manual_whitelist(env):
    with pytest.raises(ValueError):
        Round.prepare("mscw_classic", [*_base_args(unlimited=True), "--seconds", "60"])
    with pytest.raises(ValueError):
        Round.prepare("mscw_classic", [tok for tok in _base_args(seconds=60) if tok not in ("--seconds", "60")])
    with pytest.raises(ValueError):
        Round.prepare("mscw_classic", _base_args(execute=False, jump_macros=True))
    with pytest.raises(ValueError):
        Round.prepare("mscw_classic", _base_args(seconds=0))

    unlimited_plan = Round.prepare(
        "mscw_classic",
        _base_args(execute=True, unlimited=True, disable_buffs=("haste", "booster"),
                   jump_macros=True, include_candidates=True),
    )
    assert unlimited_plan.duration is None
    seg, _ = unlimited_plan.segment(None, resume=True)
    assert "--unlimited" in seg and "--seconds" not in seg
    with pytest.raises(ValueError):
        unlimited_plan.segment(10)

    manual_args = unlimited_plan.manual_arguments()
    assert manual_args == [
        "--manual-assist", "--profile", "mscw_classic",
        "--job", "assassin", "--character", "assassin_main",
        "--execute",
        "--disable-buff", "haste",
        "--disable-buff", "booster",
        "--jump-macros",
    ]
    for forbidden in (
        "--scene", "--output", "--seconds", "--unlimited", "--attack-key", "--attack-reach",
        "--hp-pct", "--mp-pct", "--floor-strategy", "--stationary", "--final-only", "--no-tail",
        "--strike-samples", "--skip-aligned-turn", "--include-candidates", "--no-pet-food",
        "--predict-attacks", "--one-shot", "--platform-atlas", "--edit-bounds",
    ):
        assert forbidden not in manual_args

    ro_plan = Round.prepare("mscw_classic", _base_args(execute=False, seconds=90, disable_buffs=("haste",)))
    assert ro_plan.manual_arguments() == [
        "--manual-assist", "--profile", "mscw_classic",
        "--job", "assassin", "--character", "assassin_main",
        "--read-only",
        "--disable-buff", "haste",
    ]


def test_standalone_manual_confirm_feedback_vitals_and_no_synthetic_decision(qapp, env, monkeypatch):
    prompts: list[tuple[str, str]] = []
    buttons = QMessageBox.StandardButton
    answers = iter((buttons.No, buttons.Yes))

    def _ask(_parent, title, text, choices, default):
        assert choices == (buttons.Yes | buttons.No) and default == buttons.No
        prompts.append((title, text))
        return next(answers)

    monkeypatch.setattr(patrol_window.QMessageBox, "question", _ask)
    win, transport, _ = _make_window(env)
    try:
        args = _base_args(execute=True, seconds=180, disable_buffs=("haste",), jump_macros=True)
        monkeypatch.setattr(win.panel, "arguments", lambda: list(args))
        win.panel.radio_execute.setChecked(True)

        # Interlock blocks standalone manual.
        monkeypatch.setattr(context, "lie_detector_active", True)
        win.manual.click()
        assert prompts == [] and transport.starts == [] and win._problem == label("interlock")
        monkeypatch.setattr(context, "lie_detector_active", False)

        # Declining confirmation stays standby.
        win.manual.click()
        assert len(prompts) == 1 and transport.starts == [] and win.plan is None and win.state == "ready"
        assert "haste" in prompts[0][1] and label("confirm_manual_macros_on") in prompts[0][1]
        assert "4" in prompts[0][1]

        # Accepting starts manual mode with strict whitelist and no --resume-support.
        win.manual.click()
        assert len(prompts) == 2 and len(transport.starts) == 1
        assert transport.starts[0] == [
            "--manual-assist", "--profile", "mscw_classic", "--job", "assassin",
            "--character", "assassin_main", "--execute", "--disable-buff", "haste", "--jump-macros",
        ]
        assert win.state == "manual_starting"
        assert win.manual.property("activeMode") is True and win.run.property("activeMode") is False
        assert win.run.text() == label("auto_mode") and win.manual.text() == label("manual_start")

        jpeg = _tiny_jpeg_b64()
        transport.packet.emit({"kind": "manual", "focused": False})
        assert win.state == "manual_waiting" and win.dashboard.decision.text() == label("manual_waiting")
        selected = win.dashboard.target.text()
        assert "C/V" in selected and "快速镖" in selected and "轻功" not in selected

        transport.packet.emit({"kind": "manual", "focused": True, "decision": {"hp": 77.2, "mp": 44.8}, "preview": jpeg})
        assert win.state == "manual_active" and win.dashboard.decision.text() == label("manual_active")
        assert win.dashboard.detail.text() == label("manual_active_detail")
        assert win.dashboard.tabs.tabText(0) == label("live")
        assert win.dashboard.hp.value() == 77 and win.dashboard.mp.value() == 45
        assert win.dashboard.target.text() == selected and win._decision is None
        assert win._picture is not None and not win._picture.isNull()

        for sent, expected in (
            ("macro_normal", label("macro_normal")),
            ("macro_high", label("macro_high")),
            ("buff_booster", label("buff_booster")),
            ("buff_custom", label("buff_cast", buff="custom")),
        ):
            transport.packet.emit({"kind": "assist", "sent": sent})
            assert win.dashboard.feedback.text() == expected
            assert win._decision is None and win.dashboard.target.text() == selected
        assert win.dashboard.recent.text() == label("assist_counts", buffs=2, throws=2)
        transport.packet.emit({"kind": "manual", "focused": False})
        transport.packet.emit({"kind": "decision", "row": {"hp": 88, "mp": 30}})
        assert win.dashboard.hp.format() == "HP  —" and win.dashboard.mp.format() == "MP  —"
        assert win.dashboard.tabs.tabText(0) == label("last_frame")

        # Malformed manual packet triggers close interlock.
        transport.packet.emit({"kind": "manual", "focused": "yes"})
        assert transport.requests[-1] == "close"
        transport.complete("interlock", code=1, send_final=False)
        assert win.state == "failed" and win.plan is None
    finally:
        _cleanup(win, transport)


def test_manual_execution_without_any_selected_helpers(qapp, env, monkeypatch):
    monkeypatch.setattr(patrol_window.QMessageBox, "question", lambda *a, **kw: QMessageBox.StandardButton.Yes)
    win, transport, _ = _make_window(env)
    try:
        _select_job(win, "magician")
        win.panel.radio_execute.setChecked(True)
        win.manual.click()
        transport.packet.emit({"kind": "manual", "focused": True})
        assert win.dashboard.detail.text() == label("manual_active_empty")
        assert win.dashboard.target.text() == "—"
    finally:
        _cleanup(win, transport)


def test_auto_manual_execute_transitions_support_guard_and_log_redaction(qapp, env, monkeypatch):
    prompts: list[str] = []
    buttons = QMessageBox.StandardButton

    def _ask(_parent, _title, text, _choices, _default):
        prompts.append(text)
        return buttons.Yes

    monkeypatch.setattr(patrol_window.QMessageBox, "question", _ask)
    win, transport, _ = _make_window(env)
    try:
        monkeypatch.setattr(win.panel, "arguments", lambda: _base_args(execute=True, seconds=100, jump_macros=True))
        win.panel.radio_execute.setChecked(True)
        win.run.click()
        assert len(prompts) == 1 and len(transport.starts) == 1
        snap = _support()
        transport.packet.emit({"kind": "running", "start": monotonic()})
        transport.packet.emit({"kind": "preview", "jpeg": _tiny_jpeg_b64()})
        # Auto execution receipt for physical jump macros.
        transport.packet.emit({"kind": "execution", "row": {"frame": 12, "sent": "macro_high"}})
        assert execution_kind({"sent": "macro_high"}, win.plan) == "macro_high"
        assert label("macro_high") in win.dashboard.feedback.text()
        assert label("macro_high") in win.dashboard.recent.text()

        # Explicit auto -> manual reuses execute permission without prompting again.
        win.manual.click()
        assert transport.requests[-1] == "pause" and len(prompts) == 1
        assert len(transport.starts) == 1  # waits for final + finished
        transport.complete("paused", elapsed=4.2, support=snap, hide={"confirmed": True})
        assert len(transport.starts) == 2 and len(prompts) == 1
        manual_args = transport.starts[1]
        assert manual_args[:1] == ["--manual-assist"] and "--resume-support" in manual_args
        assert json.loads(_flag(manual_args, "--resume-support")) == snap
        assert win._remaining == 95
        assert win._picture is not None and not win._picture.isNull()  # old auto preview retained
        history = win.dashboard.history.toPlainText()
        assert "<resume-support>" in history and '"window"' not in history
        assert not Path(config.user_path).exists()

        # Manual elapsed never subtracts auto remaining time; returning to auto in same round does not re-confirm.
        transport.packet.emit({"kind": "manual", "focused": True})
        win.run.click()
        assert transport.requests[-1] == "pause" and len(prompts) == 1
        transport.complete("paused", elapsed=0, support=snap)
        assert len(prompts) == 1 and len(transport.starts) == 3
        auto_args = transport.starts[2]
        assert _flag(auto_args, "--seconds") == "95"
        assert json.loads(_flag(auto_args, "--resume-support")) == snap

        # Focus-loss without support in execute mode refuses auto-starting manual assist.
        transport.packet.emit({"kind": "running", "start": monotonic()})
        transport.complete("focus", elapsed=1.0, support=None)
        assert win.state == "paused" and win.reason == "focus"
        assert win._problem == label("support_missing") and len(transport.starts) == 3
        assert win.dashboard.detail.text() == label("support_missing")
    finally:
        _cleanup(win, transport)


def test_active_and_protected_pause_require_reconfirm(qapp, env, monkeypatch):
    prompts: list[str] = []
    buttons = QMessageBox.StandardButton
    answers = iter((buttons.Yes, buttons.No, buttons.Yes, buttons.Yes))

    def _ask(_parent, _title, text, _choices, _default):
        prompts.append(text)
        return next(answers)

    monkeypatch.setattr(patrol_window.QMessageBox, "question", _ask)
    win, transport, _ = _make_window(env)
    try:
        monkeypatch.setattr(win.panel, "arguments", lambda: _base_args(execute=True, seconds=100))
        win.panel.radio_execute.setChecked(True)
        # Initial execute start confirms once.
        win.run.click()
        assert len(prompts) == 1 and len(transport.starts) == 1
        snap = _support()
        transport.packet.emit({"kind": "running", "start": monotonic()})

        # Protected pause (health) must explicitly confirm before resuming auto.
        transport.complete("health", elapsed=1.0, support=snap)
        assert win.state == "paused" and win.reason == "health"
        win.run.click()  # declined
        assert len(prompts) == 2 and len(transport.starts) == 1 and win.state == "paused"
        win.run.click()  # accepted
        assert len(prompts) == 3 and len(transport.starts) == 2

        # Active pause via internal _run() must also explicitly confirm before resuming auto.
        transport.packet.emit({"kind": "running", "start": monotonic()})
        win._run()
        assert transport.requests[-1] == "pause"
        transport.complete("paused", elapsed=1.0, support=snap)
        assert win.state == "paused" and win.plan is not None
        win.run.click()
        assert len(prompts) == 4, "resuming after active pause must require explicit confirmation"
    finally:
        _cleanup(win, transport)


def test_window_change_blocks_manual_assist_and_user_pause_beats_focus(qapp, env, monkeypatch):
    monkeypatch.setattr(patrol_window.QMessageBox, "question", lambda *a, **kw: QMessageBox.StandardButton.Yes)
    win, transport, _ = _make_window(env)
    try:
        monkeypatch.setattr(win.panel, "arguments", lambda: _base_args(execute=True, seconds=60))
        win.run.click()
        snap = _support(window=1001, pid=2002)
        transport.packet.emit({"kind": "running", "start": monotonic()})
        # Explicit user pause via internal _run() beats simultaneous focus reason.
        win._run()
        transport.complete("focus", elapsed=1.0, support=snap)
        assert win.state == "paused" and len(transport.starts) == 1

        # Resume, then simulate changed window id in final.support on focus loss.
        win.run.click()
        transport.packet.emit({"kind": "running", "start": monotonic()})
        transport.complete("focus", elapsed=1.0, support=_support(window=9999, pid=2002))
        assert win.state == "paused" and win._support_blocked is True
        assert win._problem == label("support_invalid") and len(transport.starts) == 2
        assert win.dashboard.detail.text() == label("support_invalid")
        assert not win.manual.isEnabled() and not win.run.isEnabled() and win.takeover.isEnabled()
        win._run()
        assert len(transport.starts) == 2

        # Subsequent explicit manual click must also refuse while window mismatch latched.
        win.manual.click()
        assert len(transport.starts) == 2 and win._problem == label("support_invalid")
    finally:
        _cleanup(win, transport)


def test_unlimited_timer_and_normal_end_retains_worker_preview(qapp, env, monkeypatch):
    win, transport, preview = _make_window(env)
    try:
        win.panel.radio_read_only.setChecked(True)
        assert not win.panel.cb_timer.isChecked() and win.panel.lbl_disk.isHidden()
        win.panel.combo_record.setCurrentIndex(win.panel.combo_record.findData("full"))
        assert not win.panel.lbl_disk.isHidden()
        win.panel.cb_timer.setChecked(True)
        assert win.panel.lbl_disk.isHidden()
        win.panel.cb_timer.setChecked(False)
        assert not win.panel.lbl_disk.isHidden()
        win._tick()
        assert win.dashboard.clock.text() == label("unlimited")

        monkeypatch.setattr(win.panel, "arguments", lambda: _base_args(execute=False, unlimited=True))
        win.run.click()
        assert "--unlimited" in transport.starts[0] and "--seconds" not in transport.starts[0]
        assert win.plan.duration is None and win._remaining is None

        started = monotonic() - 5.0
        transport.packet.emit({"kind": "running", "start": started})
        transport.packet.emit({"kind": "preview", "jpeg": _tiny_jpeg_b64()})
        win._tick()
        assert win.dashboard.clock.text().startswith("∞ ")

        # Active pause retains worker preview; global stop while paused clears plan in one click.
        win._run()
        transport.complete("paused", elapsed=5.0)
        assert win.state == "paused" and preview.started == 1
        assert win._picture is not None and not win._picture.isNull()
        win._tick()
        assert win._picture is not None and not win._picture.isNull()
        win.takeover.click()
        assert win.state == "ended" and win.plan is None
    finally:
        _cleanup(win, transport)


def test_timer_counts_only_total_automatic_duration(qapp, env, monkeypatch):
    win, transport, _ = _make_window(env)
    try:
        win.panel.radio_read_only.setChecked(True)
        monkeypatch.setattr(win.panel, "arguments", lambda: _base_args(seconds=30))
        win.run.click()
        for _ in range(4):
            transport.packet.emit({"kind": "running", "start": monotonic()})
            transport.complete("focus", elapsed=.2, support=_support())
            assert win._remaining == 29 and win._active_mode == "manual"
            transport.packet.emit({"kind": "manual", "focused": True})
            win.run.click()
            transport.complete("paused", elapsed=91.5, support=_support())
            assert _flag(transport.starts[-1], "--seconds") == "29"
        assert win._auto_elapsed == pytest.approx(.8)
    finally:
        _cleanup(win, transport)


def test_live_annotation_session_lock_and_atlas_updates(qapp, env, monkeypatch, tmp_path):
    from tests.test_platform_atlas import _base_atlas_dict, _make_world, _save_atlas

    lock_calls: list[tuple[bool, bool]] = []
    win, transport, _ = _make_window(env)
    try:
        def _set_locked(locked: bool, *, allow_map: bool = False) -> None:
            lock_calls.append((locked, allow_map))

        win.panel.set_session_locked = _set_locked
        win.panel.radio_read_only.setChecked(True)
        _select_job(win, "assassin")
        _select_env(win, "same")
        monkeypatch.setattr(win.panel, "arguments", lambda: _base_args(execute=False, seconds=90, edit_bounds=True))

        win._sync()
        assert lock_calls[-1] == (False, False)

        # Auto running allows map edit.
        win.run.click()
        assert lock_calls[-1] == (True, True)
        snap = _support()
        transport.packet.emit({"kind": "running", "start": monotonic()})

        # Valid atlas A -> switch to B -> invalid C / wrong profile keeps B -> clear removes flag.
        world = _make_world(w=1366, h=796)
        raw_atlas = _base_atlas_dict(world, size=(1366, 796))
        raw_atlas["profile"] = "mscw_classic"
        atlas_a = _save_atlas(tmp_path, raw_atlas, "a.json")
        atlas_b = _save_atlas(tmp_path, raw_atlas, "b.json")
        wrong_profile = _save_atlas(tmp_path, {**raw_atlas, "profile": "classic_cn"}, "wrong.json")

        # Draw while running stops old segment first, attaches --resume-support, strips --edit-bounds on save,
        # and returns to manual assist without restarting auto!
        win._annotate("same")
        assert transport.requests[-1] == "pause" and len(transport.starts) == 1
        assert lock_calls[-1] == (True, False)  # switching locks map edits
        transport.complete("focus", elapsed=3.0, support=snap)
        assert len(transport.starts) == 2
        ann_args = transport.starts[1]
        assert ann_args[0] == "--annotate-only"
        assert json.loads(_flag(ann_args, "--resume-support")) == snap
        assert "<resume-support>" in win.dashboard.history.toPlainText()
        assert lock_calls[-1] == (True, False)  # annotating locks map edits

        transport.packet.emit({"kind": "annotating"})
        transport.packet.emit({
            "kind": "annotation_saved", "mode": "same",
            "bounds": {"left": 10, "right": 140, "patrol_left": 24, "patrol_right": 131.5},
        })
        transport.busy = False
        transport.finished.emit(0)
        assert "--edit-bounds" not in win.plan.arguments
        assert len(transport.starts) == 3 and transport.starts[2][0] == "--manual-assist"
        assert json.loads(_flag(transport.starts[2], "--resume-support")) == snap
        assert win.state == "manual_starting" and win._remaining == 87
        assert label("annotation_saved_same", left="24", right="131.5") in win.dashboard.history.toPlainText()
        transport.packet.emit({"kind": "manual", "focused": True})
        assert lock_calls[-1] == (True, True)  # manual running allows map edits

        # Updating the manual session must not restart automatic movement.
        edit = win.panel._env_widgets["same"].edit_atlas
        for path in (atlas_a, atlas_b):
            win.panel._commit_atlas_value(str(path))
            assert not win._atlas_error
            assert win.plan.atlas_path == edit.text() == str(path)
        for path in (tmp_path / "missing.json", wrong_profile):
            win.panel._commit_atlas_value(str(path))
            assert win.plan.atlas_path == edit.text() == str(atlas_b)
            assert label("atlas_invalid") in win.dashboard.note.text()
        assert len(transport.starts) == 3 and win._active_mode == "manual"

        win.run.click()
        transport.complete("paused", elapsed=0, support=snap)
        assert _flag(transport.starts[-1], "--platform-atlas") == str(atlas_b)
        transport.packet.emit({"kind": "running", "start": monotonic()})
        # Even if the focus event is delayed, a live map change stops the old plan.
        win.panel._clear_atlas()
        assert "--platform-atlas" not in win.plan.arguments
        assert win.state == "stopping" and win._pending == ("manual", None)
        transport.complete("paused", elapsed=1.0, support=snap)
        assert transport.starts[-1][0] == "--manual-assist"
        transport.packet.emit({"kind": "manual", "focused": False})

        # Cancel/failure during annotation keeps round and returns to manual.
        win._annotate("same")
        transport.complete("paused", elapsed=0, support=snap)
        assert transport.starts[-1][0] == "--annotate-only"
        transport.packet.emit({"kind": "error", "reason": "browser_closed", "message": "closed"})
        transport.busy = False
        transport.finished.emit(1)
        assert transport.starts[-1][0] == "--manual-assist" and win.plan is not None
        assert label("annotation_failed") in win.dashboard.detail.text()

        # Protection pause (health) disallows map edits and ignores draw & atlas changes.
        transport.complete("health", elapsed=0, support=snap)
        assert win.state == "paused" and win.reason == "health"
        assert lock_calls[-1] == (True, False)
        before_starts = len(transport.starts)
        win._annotate("same")
        win._on_atlas_changed(str(atlas_a))
        assert len(transport.starts) == before_starts and "--platform-atlas" not in win.plan.arguments
    finally:
        _cleanup(win, transport)


def test_takeover_cancels_pending_transition_and_rename_i18n(qapp, env, monkeypatch):
    for lang, expected_takeover in (
        ("zh_CN", "全局停机"),
        ("zh_TW", "全域停機"),
        ("en_US", "Global stop"),
    ):
        monkeypatch.setattr(i18n, "current_language", lang)
        assert label("takeover") == expected_takeover
        for key in (
            "auto_mode", "auto_start", "manual_start", "manual_waiting", "manual_active",
            "unlimited", "macro_normal", "macro_high", "support_missing", "support_invalid",
        ):
            assert label(key) != key

    monkeypatch.setattr(i18n, "current_language", "zh_CN")
    win, transport, _ = _make_window(env)
    try:
        win.panel.radio_read_only.setChecked(True)
        win.show()
        for btn in (win.run, win.manual, win.takeover):
            assert btn.font().pixelSize() >= MIN_UI_FONT_PX or btn.font().pointSizeF() >= 9
        assert win.run.text() == label("auto_mode") and win.manual.text() == label("manual_start")

        # Request auto -> manual, then hit global stop before final arrives.
        win.run.click()
        transport.packet.emit({"kind": "running", "start": monotonic()})
        win.manual.click()
        assert win._pending == ("manual", None) and win.state == "stopping"
        win.takeover.click()
        assert win._pending is None and win._locked is True and transport.requests[-1] == "takeover"
        transport.complete("human_required", elapsed=1.0, support=_support())
        assert win.state == "locked" and win.plan is None and len(transport.starts) == 1
        assert win.run.isEnabled() is False and win.manual.isEnabled() is False

        # Ack unlocks and clears the stopped round; re-entrancy guard blocks during confirm.
        win.takeover.click()
        assert win._locked is False and win.state == "ended" and win.plan is None
        win._confirming = True
        win._run()
        win._manual()
        win._annotate("same")
        win._confirming = False
        assert len(transport.starts) == 1

        # Deadline during transition ends round instead of spawning manual.
        win.panel.cb_timer.setChecked(True)
        win.panel.spin_seconds.setValue(30)
        win.run.click()
        transport.packet.emit({"kind": "running", "start": monotonic()})
        win.manual.click()
        transport.complete("paused", elapsed=win._remaining, support=_support())
        assert win.state == "ended" and win.plan is None and len(transport.starts) == 2

        # Save committed before lock logs saved notice while remaining locked.
        _select_job(win, "assassin")
        _select_env(win, "same")
        win._annotate("same")
        transport.packet.emit({"kind": "annotation_saved", "mode": "same",
                               "bounds": {"patrol_left": 15, "patrol_right": 85}})
        transport.packet.emit({"kind": "error", "reason": "appearance_alert", "message": "alert"})
        transport.busy = False
        transport.finished.emit(1)
        assert win.state == "locked" and win._locked is True
        assert label("annotation_saved_same", left="15", right="85") in win.dashboard.history.toPlainText()
    finally:
        _cleanup(win, transport)


def test_feedback_text_known_and_custom_buffs():
    assert feedback_text("macro_normal") == label("macro_normal")
    assert feedback_text("macro_high") == label("macro_high")
    assert feedback_text("buff_haste") == label("buff_haste")
    assert feedback_text("buff_shield") == label("buff_cast", buff="shield")
    assert clock_text(0) == "00:00:00"
