"""Cover real preparation, route, HUD, observer and key release without touching a game."""
import json
import os
from types import SimpleNamespace

import cv2
import pytest

from src.core.config import config
from src.core.i18n import tr
from src.decision import patrol_bounds as pb
from src.decision.classic_patrol import ClassicRoute
from src.gui.patrol_window import PatrolWindow
from src.gui.patrol_state import Round
from src.gui.qt_compat import Qt
from src.vision import classic_hud
from src.vision.player_identity import PlayerIdentity, identify_player
from tests.test_classic_patrol import _make_cn_client
from tests.test_classic_actuator import FakeObserver, RecordingInput
from tests.test_patrol_window import FakeTransport
from tests.test_patrol_panel import _press_hotkey
from tools import classic_session as cs, patrol_assist as pa
from tools.classic_actuator import ClassicActuator


@pytest.mark.parametrize("mode,layout,jump,attack", [
    ("jump+a", "mscw_classic", "alt", "a"),
    ("ctrl", "mscw_classic", "alt", "ctrl"),
    ("jump+q", "mscw_modern", "space", "q"),
])
def test_panel_to_manual_worker(qapp, mode, layout, jump, attack):
    win = PatrolWindow(layout, transport=FakeTransport())
    try:
        assert win.panel.select_job("assassin")
        page = win.panel._job_widgets["assassin"]
        if mode == "ctrl":
            _press_hotkey(page.hk_attack, Qt.Key.Key_Control)
            page.cb_jump_basic.setChecked(False)
        plan = Round.prepare(layout, win.panel.arguments())
        assert plan.trigger == mode
        args = pa._parse_args(plan.manual_arguments()[1:])
        _, macro = pa._resolve_manual_profile(config.profile_data(layout), args)
        assert macro["triggers"] == {"normal": "c", "high": "v"}
        assert (macro["jump_key"], macro["attack_key"]) == (jump, attack)
        win.plan = plan
        win._active_mode = "manual"
        win.transport.busy = True
        win._packet(dict(kind="manual", focused=True))
        win._packet(dict(kind="macro_feedback", status="rejected", reason="cooldown",
                         mode="normal", remaining_ms=167))
        assert "167" in win.dashboard.feedback.text()
        assert not win._manual_throws
        win._packet(dict(kind="assist", sent="macro_high"))
        assert win._manual_throws == 1
    finally:
        win.transport.busy = False
        win.close()


def test_hid_only_trigger_arm_release_and_repeat(monkeypatch):
    from tests.test_patrol_assist import _FakeHarness
    import sys
    _FakeHarness(monkeypatch, key_map={"a": 0, "c": 8, "v": 9})
    quartz = sys.modules["Quartz"]
    quartz.kCGEventSourceStateHIDSystemState = 1
    quartz.kCGEventSourceStateCombinedSessionState = 0
    down = {8}
    quartz.CGEventSourceKeyState = lambda source, vk: source == 1 and vk in down
    reader = pa.macro_reader({"triggers": {"normal": "c", "high": "v"}}, [101, 109])
    assert reader() is None
    down.clear()
    assert reader() is None
    down.add(8)
    assert reader() == reader() == "normal"
    down.add(9)
    assert reader() == "high"
    reader.reset()
    assert reader() is None


def test_pirate_ocr_and_client_isolation(monkeypatch):
    profile = config.profile_data("classic_cn")
    cfg = profile["vision"]["player_identity"]
    frame = _make_cn_client(profile)
    monkeypatch.setattr(classic_hud, "_has_dark_hud_text", lambda *a: True)
    monkeypatch.setattr(classic_hud, "_run_ocr", lambda *a, **kw: [])
    expected = dict(pirate="海盗", brawler="拳手", gunslinger="火枪手", marauder="斗士",
                    outlaw="大副", buccaneer="冲锋队长", corsair="船长")
    assert set(cfg["english_labels"]) == set(expected)
    for job, label in expected.items():
        monkeypatch.setattr(classic_hud, "_join_boxes", lambda *a: label)
        assert classic_hud._read_identity(frame, cfg)[:2] == (label, job)
        assert cfg["english_labels"][job] == job.title()
        monkeypatch.setattr(classic_hud, "_join_boxes", lambda *a: job.title())
        assert classic_hud._read_identity(frame, cfg)[1] == job
    mscw = config.profile_data("mscw")["vision"]["player_identity"]["job_labels"]
    for job, localized in expected.items():
        assert mscw[job] == job.title() != localized


@pytest.mark.parametrize("mode", ["--execute", "--read-only"])
def test_cn_single_platform_worker_turns_and_stops(monkeypatch, tmp_path, mode):
    profile = config.profile_data("classic_cn")
    monkeypatch.setattr(cs, "get_runtime_root", lambda: str(tmp_path))
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    player = PlayerIdentity("海盗", "Player99", "pirate")
    uid = cs.identity_key(player)
    monkeypatch.setattr(cs, "identify_player", lambda *a: player)
    monkeypatch.setattr(cs, "edit_bounds", lambda *a, **kw: pytest.fail("no editor in live run"))
    route = ClassicRoute(profile)
    frame = _make_cn_client(profile)
    sample = route.read(frame)
    bounds = pb.Bounds(32, 120, sample.xy[1], 1, 46, 102, 3)
    obs = FakeObserver()
    obs.decision = lambda *a, **k: None
    inputs = RecordingInput()
    frames = iter([_make_cn_client(profile, marker_xy=(x, 60)) for x in (72, 72, 81, 101, 102, 98, 46, 56)]
                  + [_make_cn_client(profile, title_variant=1)])
    monkeypatch.setattr(cs, "_open_source", lambda *_: (SimpleNamespace(grab_frame=lambda: next(frames)), frame))

    def fake_platform(*a, **kw):
        return ClassicActuator(*a, **kw, window_finder=lambda: (51, 7), hotkey_probe=lambda _: False,
                               front_probe=lambda *_: True, ocr_runner=lambda _: [],
                               input_controller=inputs if mode == "--execute" else None)

    args = [mode, "--identity", uid, "--window", "51", "--pid", "7", "--seconds", "4", "--record"]
    # A regression in the bounds check must never construct a live actuator.
    monkeypatch.setattr(cs, "ClassicActuator", lambda *a, **kw: pytest.fail("actuator before bounds"))
    with pytest.raises(ValueError, match="范围"):
        cs.run_classic(args, observer=obs)
    pb.save_bounds("classic_cn", uid, sample, bounds, route.options)
    monkeypatch.setattr(cs, "ClassicActuator", fake_platform)
    cs.run_classic(args, observer=obs)
    assert obs.events[-1][0] == "final" and obs.events[-1][1]["stop"] == "map_changed"
    assert not inputs.held
    trial = next(tmp_path.rglob("trial.jsonl"))
    rows = [json.loads(line) for line in trial.read_text().splitlines()]
    assert rows[3]["xy"][0] == 100 and rows[3]["reason"] == "patrol_right"
    assert rows[4]["xy"][0] == 102 and rows[4]["reason"] == "turn_left"
    assert {"turn_left", "turn_right"} <= {r["reason"] for r in rows}
    assert {r["sent"] for r in rows} >= ({"left", "right"} if mode == "--execute" else {"dry_left", "dry_right"})
    assert (trial.parent / rows[0]["image"]).is_file()
    assert bool(inputs.events) == (mode == "--execute")


def test_offline_image_cannot_authorize_input(monkeypatch, tmp_path, qapp):
    for action in ("--execute", "--read-only"):
        with pytest.raises(ValueError, match="截图"):
            cs._args([action, "--image", "dummy.png"])
    win = PatrolWindow("classic_cn", transport=FakeTransport())
    try:
        win._offline = True
        win._offline_path = str(tmp_path / "dummy.png")
        win._sync()
        assert not win.run.isEnabled() and not win.panel.radio_execute.isEnabled()
        win.classic.start("execute")
        assert not win.transport.busy
        win.classic.edit.click()
        assert win.transport.starts == [["--classic-patrol", "--edit", "--image", win._offline_path]]
        assert not win.profile_box.isEnabled()
        win._stop_all()
        assert win.transport.requests == ["global_stop"]
    finally:
        win.transport.busy = False
        win.close()


def test_real_cn_hud_to_guarded_session(monkeypatch, tmp_path):
    if not os.environ.get("CN"):
        pytest.skip("provide the original CN screenshot")
    profile = config.profile_data("classic_cn")
    full = cv2.imread(os.environ["CN"])
    frame = classic_hud._normalize_client_frame(full, profile)
    player = identify_player(frame, profile, ())
    uid = cs.identity_key(player)
    route = ClassicRoute(profile)
    sample = route.read(frame)
    monkeypatch.setattr(cs, "get_runtime_root", lambda: str(tmp_path))
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    pb.save_bounds("classic_cn", uid, sample, pb.Bounds(75, 128, sample.xy[1], 1, 82, 118, 3), route.options)
    monkeypatch.setattr(cs, "_open_source", lambda *_: (SimpleNamespace(grab_frame=lambda: frame), frame))
    monkeypatch.setattr(cs, "ClassicActuator", lambda *a, **kw: ClassicActuator(*a, **kw, hotkey_probe=lambda _: False))
    obs = FakeObserver()
    obs.decision = lambda *a, **k: None
    cs.run_classic(["--read-only", "--identity", uid, "--window", "1", "--pid", "2", "--seconds", "3"], observer=obs)
    assert obs.events[-1][1]["stop"] in ("deadline", "completed"), obs.events[-1]
    rows = [json.loads(line) for line in next(tmp_path.rglob("trial.jsonl")).read_text().splitlines()]
    assert any(r["sent"] == "dry_left" for r in rows)


def test_classic_desktop_only_starts_verified_target_and_honours_stop(monkeypatch, qapp):
    from src.gui import classic_panel, patrol_window
    transport = FakeTransport()
    win = PatrolWindow("classic_cn", transport=transport)
    states = []
    entry = SimpleNamespace(key_error="", scan=lambda: states.append("scan"),
                            arm=states.append, cancel=lambda: None, generation=4)
    who = PlayerIdentity("火枪手", "Player99", "gunslinger")
    target = SimpleNamespace(window=51, pid=7)
    try:
        win._entry = entry
        monkeypatch.setattr(classic_panel.patrol_platform, "is_windows", lambda: True)
        monkeypatch.setattr(win, "check_assets", lambda: True)
        monkeypatch.setattr(win, "track_character", lambda identity: None)
        from src.gui.qt_compat import QMessageBox
        monkeypatch.setattr(QMessageBox, "question", lambda *_: pytest.fail("unexpected modal"))
        win._sync()
        panel = win.classic
        assert win.panel.radio_read_only.isChecked()
        win.panel.radio_execute.click()
        assert win.panel.radio_execute.isChecked()
        win.panel.job_picker.job_selected.emit("pirate")
        assert panel.pinned and win.panel._active_job().job == "pirate"
        win.run.click()
        win._identified(4, target, who, "")
        assert not transport.busy and states == ["scan", target]
        req = cs._args(win._deferred_args[1:])
        assert req.skill_job == "pirate" and req.identity == cs.identity_key(who)
        win._shortcut("stop")
        win.panel.job_picker.job_selected.emit("gunslinger")
        assert win.panel._active_job().job == "gunslinger"
        win.run.click()
        win._identified(4, target, who, "")
        assert states[-1] == target and not transport.busy
        win._shortcut("stop")
        win._start_focused()
        assert not transport.busy
        win.run.click()
        win._identified(4, target, who, "")
        win._start_focused()
        assert transport.busy and not win.profile_box.isEnabled()
        req = cs._args(transport.starts[-1][1:])
        assert req.execute and req.identity == cs.identity_key(who)
        assert req.combat == "target" and req.attack == "a" and req.seconds == 0
        assert not req.record and req.record_mode == panel.combo_record.currentData() == "final_tail"
        assert (req.window, req.pid) == (target.window, target.pid)
        win._packet(dict(kind="classic", action="right", sent="right", reason="turn_right", xy=[80, 60]))
        assert "(80, 60)" in win.dashboard.recent.toolTip()
        assert win.dashboard.target.text() == tr("patrol_ui.cn_no_target")
        win._shortcut("stop")
        assert transport.requests == ["global_stop"]
        win._packet(dict(kind="final", stop="human_required"))
        transport.busy = False
        win._finished(0)
        assert win._locked and not win.run.isEnabled() and not win.panel.run_mode_box.isEnabled()
    finally:
        transport.busy = False
        win._entry = None
        win.close()


def test_mac_handoff_with_recent_cast_and_live_buff_clocks(monkeypatch):
    """Replay the handoff shape in the desktop log, with fake Quartz and fake input."""
    from threading import Thread
    from time import monotonic, sleep
    from tests.test_patrol_assist import _FakeHarness, _FakeObserver, _base_argv, _wait_until
    from src.decision.buff_timers import BuffTimers

    mac = _FakeHarness(monkeypatch, focused=False)
    now = monotonic()
    timers = BuffTimers({"haste": 300., "booster": 100.})
    timers.restore({"next_due": {"haste": now + 237., "booster": now + 44.}, "blocked_until": now - 55.})
    support = pa.make_support("mscw_classic", "assassin", "assassin_main",
                              mac.window_id, mac.pid, timers, now - .1)
    obs = _FakeObserver(support)
    args = _base_argv("--jump-macros", mode="--execute")
    worker = Thread(target=pa.run_manual, args=(args,), kwargs={"observer": obs}, daemon=True)
    worker.start()
    try:
        assert _wait_until(lambda: {"focused": False} in obs.of_kind("manual"), timeout=2)
        mac.key_states[8] = True
        mac.focused = True
        assert _wait_until(lambda: any(p["reason"] == "not_armed" for p in obs.of_kind("macro_feedback")), timeout=2)
        assert not obs.of_kind("assist")
        mac.key_states[8] = False
        sleep(.08)
        mac.key_states[8] = True
        assert _wait_until(lambda: {"sent": "macro_normal"} in obs.of_kind("assist"), timeout=2)
        mac.key_states[8] = False
        mac.key_states[9] = True
        assert _wait_until(lambda: {"sent": "macro_high"} in obs.of_kind("assist"), timeout=2)
        mac.key_states[9] = False
        assert [call for call in mac.keys.calls if call[0] == "down"] == [("down", "alt"), ("down", "a")] * 2
    finally:
        obs.set_stop("paused")
        worker.join(2)
    assert not worker.is_alive() and not mac.keys.held


def test_timed_attack_only_after_walk_and_never_at_turn(tmp_path, monkeypatch):
    profile = config.profile_data("classic_cn")
    profile["classic_patrol"].update(attack_interval_sec=.01, frame_interval_sec=.025)
    route = ClassicRoute(profile)
    sample = route.read(_make_cn_client(profile))
    bounds = pb.Bounds(32, 120, sample.xy[1], 1, 46, 102, 3)
    obs = FakeObserver()
    obs.decision = lambda *a, **k: None
    inputs = RecordingInput()
    frames = iter([_make_cn_client(profile, marker_xy=(x, 60)) for x in (72, 74, 82, 86, 102, 97)]
                  + [_make_cn_client(profile, hp_ratio=profile["classic_controls"]["health"]["hp_stop_pct"] / 200)])
    controller = ClassicActuator(profile, 5, 8, obs, execute=True, input_controller=inputs,
                                 window_finder=lambda: (5, 8), front_probe=lambda *_: True,
                                 hotkey_probe=lambda _: False, ocr_runner=lambda _: [])
    args = SimpleNamespace(attack="ctrl", record=False, execute=True, seconds=10)
    with controller:
        reason, _ = cs._loop(args, obs, SimpleNamespace(grab_frame=lambda: next(frames)), route,
                             sample, bounds, controller, tmp_path)
    assert reason == "health" and not inputs.held
    rows = [json.loads(line) for line in (tmp_path / "trial.jsonl").read_text().splitlines()]
    assert len([r for r in rows if r["sent"] == "attack"]) == 1
    assert rows[4]["reason"] == "turn_left" and rows[4]["sent"] == "left"
