"""Offline integration. No game process, desktop capture or OS input is used."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core.asset_pack import _approve_shared_poses, source_index
from src.core.config import config
from src.core.template_library import TemplateLibrary
from src.decision import patrol_bounds as pb
from src.decision.classic_combat import ClassicCombat
from src.decision.classic_patrol import ClassicRoute
from src.vision.classic_scene import ClassicScene
from src.vision.player_identity import PlayerIdentity
from tests.test_classic_actuator import FakeObserver, RecordingInput, _make_actuator, _confirm_ocr
from tests.test_classic_patrol import _make_cn_client
from tests.test_classic_player import _draw_hud_name, _draw_name
from tools import classic_session as session
from tools.classic_actuator import ClassicActuator

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.getenv("CN", str(ROOT / "build/qa/classic_cn.png")))


def _arguments(*more, execute=False):
    return ["--execute" if execute else "--read-only", "--window", "21", "--pid", "17",
            "--identity", "demo", "--seconds", "0", "--combat", "target", "--attack", "ctrl", *more]


def test_preflight_respects_runtime_and_local_supplies():
    p = config.profile_data("classic_cn")
    for value in (0, 120, 300, 1800, 18000):
        args = _arguments("--hp-key", "insert", "--hp-pct", "60", "--mp-key", "home", "--mp-pct", "50")
        args[args.index("--seconds") + 1] = str(value)
        options, runtime = session.validate_options(args, p)
        assert options.seconds == value
        assert runtime["classic_controls"]["keybindings"]["potion_mp"] == "home"
    assert "potion_mp" not in p["classic_controls"]["keybindings"]
    assert session.check_platform()["jobs"] == len(p["vision"]["player_identity"]["job_labels"])


@pytest.mark.parametrize("bad", [
    ("--hp-key", "insert"), ("--hp-pct", "60"), ("--mp-key", "1", "--mp-pct", "0"),
    ("--hp-key", "ins", "--hp-pct", "35"), ("--hp-key", "ctrl", "--hp-pct", "55"),
    ("--mp-key", "f8", "--mp-pct", "50"), ("--hp-key", "f12", "--hp-pct", "60"),
    ("--range-px", "601"), ("--range-px", "-1"), ("--seconds", "-1"), ("--seconds", "86401"),
    ("--attack", "ctrl+a"), ("--combat", "walk"), ("--combat", "timed", "--include-candidates"),
])
def test_unusable_controls_fail_before_any_capture(bad):
    with pytest.raises(ValueError):
        session.validate_options(_arguments(*bad), config.profile_data("classic_cn"))


def test_review_is_pose_specific(tmp_path):
    index, _ = source_index(ROOT)
    rows = index["entries"]
    original = next(r for r in rows if r["id"] == "red_snail")["profiles"]
    assert len(original["classic_cn"]["poses"]) < len(original["mscw"]["poses"])
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"version": 1, "profile": "classic_cn", "verified": {
        "red_snail": {"evidence": "different image", "poses": ["0"*64]}}}))
    with pytest.raises(ValueError, match="changed"):
        _approve_shared_poses(rows, path, "classic_cn")


@pytest.mark.skipif(not SOURCE.is_file(), reason="Supply CN screenshot via CN environment variable")
def test_cn_original_layer_filter_and_measured_platforms():
    p = config.profile_data("classic_cn")
    frame = cv2.imread(str(SOURCE))
    route = ClassicRoute(p)
    sample = route.read(frame)
    assert sample.xy == (102, 80) and route.surface_bounds(sample) is None
    probe = session.classic_probe(p)
    expected = {41: (48, 98), 56: (42, 104), 71: (37, 109), 90: (14, 132)}
    for y, span in expected.items():
        b = route.surface_bounds(pb.MiniSample(sample.crop, (80, y), sample.signature))
        assert (b.patrol_left, b.patrol_right) == span
    # Inserting a true gap must not bridge to a second ledge.
    crop = sample.crop.copy()
    crop[:, 85:89] = 0
    b = route.surface_bounds(pb.MiniSample(crop, (60, 90), sample.signature))
    assert b.right < 85
    scene = ClassicScene(frame, p, probe)
    me, near = scene.read(frame)
    assert abs(me.x - 738) <= 4 and abs(me.y - 405) <= 2
    all_hits = probe.detect(frame[31:799, 1:1367])
    assert len(all_hits) == 10
    assert {r["species"] for r in all_hits} == {"slime", "blue_snail", "red_snail"}
    bounds = pb.Bounds(75, 128, 80, 1, 82, 118, 3)
    combat = ClassicCombat(p, "thief")
    for hits in (near, all_hits):
        assert combat.plan(me, hits, "left", "patrol_left", 102, bounds, 1.) == ("left", "patrol_left", None)


def _fixture(profile):
    rows = TemplateLibrary().entries("classic_cn")
    slug = next(row for row in rows if row["id"] == "red_snail")
    sprite = cv2.imread(slug["poses"][0]["path"], cv2.IMREAD_UNCHANGED)
    h, w = sprite.shape[:2]
    fg = (sprite[:, :, 3] != 0) & np.any(sprite[:, :, :3] != [0, 255, 0], axis=2)

    def make(x, *, mob=None, fy=400, player=True, grass=False, **kw):
        frame = _make_cn_client(profile, marker_xy=(x, 60), **kw)
        _draw_hud_name(frame, profile, "Test9")
        if player:
            _draw_name(frame, "Test9", 480, 407, pill_bg=(40, 40, 40))
        if grass:
            l, t, *_ = profile["vision"]["minimap"]["manual_bounds"]
            frame[t+64, l+25:l+130] = (51, 153, 85)
            frame[t+65, l+25:l+130] = (17, 68, 85)
        if mob is not None:
            col = int(mob - w/2)
            frame[fy-h:fy, col:col+w][fg] = sprite[:, :, :3][fg]
        return frame
    return make


@pytest.mark.parametrize("execute", [True, False])
def test_full_cn_loop_endpoints_targets_supply_and_layer_stop(monkeypatch, tmp_path, execute):
    # Use the real templates, detector, locator, route, actuator and JSON writer.
    # Only window/keyboard/identity/OCR interfaces are replaced; frames are scripted.
    p = config.profile_data("classic_cn")
    make = _fixture(p)
    who = PlayerIdentity("火枪手", "Test9", "gunslinger")
    key = session.identity_key(who)
    observer = FakeObserver()
    observer.decision = lambda *a, **k: None
    inputs = RecordingInput()
    scripted = [
        make(72), make(72), make(74, mob=590, fy=250),  # startup and different floor
        make(76, mob=185), make(74, mob=395),           # approach, throw
        make(74, mob=395), make(74, mob=605),           # cooldown, turn
        make(74, mob=605, hp_ratio=.50, mp_ratio=.20),
        make(74, mob=605, hp_ratio=.50, mp_ratio=.20),
        make(74, player=False), make(78, mob=645), make(85),
        make(102), make(99, mob=1280), make(75), make(46), make(51),
        make(54, title_variant=1),
    ]
    iterator = iter(scripted)
    start = make(72)
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    monkeypatch.setattr(session, "get_runtime_root", lambda: str(tmp_path))
    monkeypatch.setattr(session, "identify_player", lambda *a: who)
    monkeypatch.setattr(session, "_open_source", lambda *_: (SimpleNamespace(grab_frame=lambda: next(iterator)), start))
    route = ClassicRoute(p)
    pb.save_bounds("classic_cn", key, route.read(start), pb.Bounds(32, 120, 60, 1, 46, 102, 3), route.options)

    def make_actuator(*a, **kw):
        return ClassicActuator(*a, **kw, window_finder=lambda: (21, 17), hotkey_probe=lambda _: False,
                               front_probe=lambda *_: True, ocr_runner=lambda _: [],
                               input_controller=inputs if execute else None)

    monkeypatch.setattr(session, "ClassicActuator", make_actuator)
    args = _arguments("--range-px", "180", "--hp-key", "insert", "--mp-key", "home",
                      "--hp-pct", "60", "--mp-pct", "45", execute=execute)
    args[args.index("--identity")+1] = key
    session.run_classic(args, observer=observer)
    folder = next(tmp_path.rglob("trial.jsonl")).parent
    summary = json.loads((folder / "summary.json").read_text())
    rows = [json.loads(line) for line in (folder / "trial.jsonl").read_text().splitlines()]
    assert summary["stop"] == "map_changed" and summary["frames"] == len(scripted)
    assert summary["arrivals"] == {"left": 1, "right": 1} and summary["bounds_source"] == "saved"
    assert summary["range_px"] == 180 and summary["seconds"] == 0
    assert not list(folder.glob("*.jpg"))
    assert rows[2]["target"] is None and rows[2]["action"] == "right"
    assert rows[3]["reason"] == "approach" and rows[3]["action"] == "left"
    assert rows[4]["target"]["species"] == "red_snail" and rows[4]["action"] == "attack"
    assert rows[5]["reason"] == "attack_cooldown" and rows[6]["action"] == "face_right"
    assert [r["action"] for r in rows[7:9]] == ["potion_hp", "potion_mp"]
    assert rows[9]["reason"] == "player_missing" and rows[9]["action"] == "right"
    assert rows[12]["action"] == rows[13]["action"] == "left" and rows[15]["action"] == "right"
    assert all(r["target"] and abs(r["target"]["dy"]) <= 32 for r in rows if r["action"] == "attack")
    assert not inputs.held
    if execute:
        assert {("down", k) for k in ("home", "insert", "ctrl", "left", "right")} <= set(inputs.events)
    else:
        assert not inputs.events and "dry_attack" in summary["sent"] and "attack" not in summary["sent"]


@pytest.mark.parametrize("event", ["try_key_down", "try_key_up"])
def test_rejected_windows_events_are_not_silent(event):
    """RecordingInput replaces Windows; no real SendInput is linked in this test."""
    keys = RecordingInput()
    setattr(keys, event, lambda key: False)
    p = config.profile_data("classic_cn")
    frame = _make_cn_client(p)
    act, _, clock, _ = _make_actuator(execute=True, profile=p, input_ctrl=keys)
    with act:
        _confirm_ocr(act, clock, frame)
        clock.advance(.08)
        sent, halt = act.step(frame, clock(), "face_left", 90., 80.)
        assert halt == "input_error" and event[4:] in act.stop_detail
        assert not keys.held and keys.release_all_calls
        if event == "try_key_down":
            assert sent == "stop" and not any(kind == "down" for kind, _ in keys.events)


def test_edge_bait_cannot_reverse_a_turn_one_pixel_later():
    p = config.profile_data("classic_cn")
    c = ClassicCombat(p, "thief")
    b = pb.Bounds(32, 120, 60, 1, 46, 102, 3)
    player = SimpleNamespace(x=500, y=400)
    bait = {"box":[764, 364, 798, 400], "species":"red_snail", "score":.95}
    for step in (0, 1, 2, 3):
        # The mob stands still in world coordinates while the camera moves left.
        box = [v + (16*step if i%2 == 0 else 0) for i,v in enumerate(bait["box"])]
        assert c.plan(player, [dict(bait, box=box)], "left", "patrol_left",
                      101-step, b, step/10)[:2] == ("left", "patrol_left")


def test_existing_manual_layer_cannot_be_bypassed_by_autodetection(monkeypatch, tmp_path):
    p = config.profile_data("classic_cn")
    make = _fixture(p)
    r = ClassicRoute(p)
    who = PlayerIdentity("弓箭手", "Test9", "bowman")
    key = session.identity_key(who)
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    monkeypatch.setattr(session, "get_runtime_root", lambda: str(tmp_path))
    frame = make(72, grass=True)
    sm = r.read(frame)
    assert r.surface_bounds(sm) is not None
    other = pb.MiniSample(sm.crop, (72, 32), sm.signature)
    pb.save_bounds("classic_cn", key, other, pb.Bounds(49, 114, 32, 1, 56, 105, 3), r.options)
    assert pb.load_bounds("classic_cn", key, sm, r.options) is None
    assert pb.has_map_bounds("classic_cn", key, sm, r.options)
    monkeypatch.setattr(session, "identify_player", lambda *a: who)
    monkeypatch.setattr(session, "_open_source", lambda *_: (None, frame))
    monkeypatch.setattr(session, "ClassicActuator", lambda *a,**k: pytest.fail("must not arm"))
    args = _arguments(execute=True)
    args[args.index("--identity")+1] = key
    with pytest.raises(ValueError, match="绘制"):
        session.run_classic(args, observer=FakeObserver())


def test_cn_hotkey_and_checks_stay_on_guarded_panel(monkeypatch, qapp):
    from src.gui.patrol_window import PatrolWindow
    from src.gui.qt_compat import QtWidgets as W
    from tests.test_v018_integration import FakeTransport
    from tools import patrol_platform

    tx = FakeTransport()
    win = PatrolWindow("classic_cn", transport=tx)
    log = []
    monkeypatch.setattr(patrol_platform, "is_windows", lambda: True)
    monkeypatch.setattr(W.QMessageBox, "information", lambda *a: log.append(a[2]))
    try:
        entry = SimpleNamespace(key_error="", scan=lambda: log.append("scan"), cancel=lambda: log.append("cancel"),
                                accepts_toggle=lambda: False)
        win._entry = entry
        win._sync()
        win.show_checks()
        assert "14" in log[-1]
        win._shortcut("toggle")
        assert not win._scan_mode
        entry.accepts_toggle = lambda: True
        win._shortcut("toggle")
        assert log[-1] == "scan" and win._scan_mode == "execute" and not tx.starts
        win._shortcut("toggle")
        assert log[-1] == "cancel" and not win._scan_mode and not tx.starts
        tx.busy = True
        win.classic.mode = "execute"
        win._shortcut("toggle")
        assert tx.requests == ["pause"] and not tx.starts
        win._locked = True
        win._shortcut("toggle")
        assert tx.requests == ["pause"] and win._locked
    finally:
        tx.busy = False
        win._entry = None
        win.close()
