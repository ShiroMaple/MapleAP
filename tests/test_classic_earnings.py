"""Isolated Classic CN HUDs, review consent and desktop accounting. No live capture."""
from contextlib import nullcontext
import json
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.core.config import config
from src.core.game_profiles import apply_classic_layout
from src.core.profile_archive import ArchiveError, ProfileArchive
from src.earnings.offline import analyze_recording, AnalysisError
from src.earnings.reader import EarningsReader
from src.earnings.session import reader_for
from src.earnings.wallet import WalletCalibration, WalletError, load_wallet, read_wallet_png
from src.vision import classic_hide
from tests.test_earnings_reader import _hud, _draw


@pytest.fixture
def cn():
    return config.profile_data("classic_cn")


def _window(cn, frame):
    profile = cn["vision"]["player_identity"]
    w, h = profile["native_window_size"]
    x, y = profile["client_offset"]
    result = np.zeros((h, w, 3), np.uint8)
    result[y:y+frame.shape[0], x:x+frame.shape[1]] = frame
    return result


@pytest.mark.parametrize("layout", ("classic", "modern"))
def test_clients_use_separate_huds_and_both_verified_key_presets(cn, layout):
    mscw = "mscw_" + layout
    cw = config.profile_data(mscw)
    local = apply_classic_layout(cn, layout)
    first = reader_for("classic_cn", local)
    other = reader_for(mscw, cw)
    frame = _hud(cn["earnings"], "100578", "21.47", "13")
    assert first.enabled and other.enabled
    if layout == "modern":
        for data, selection in ((local, "classic_cn"), (cw, mscw)):
            changed = dict(data, keybindings=dict(data["keybindings"], attack="u"))
            assert reader_for(selection, changed).enabled
    assert not reader_for("classic_cn", cw).enabled
    assert not reader_for(mscw, local).enabled
    assert not other.read(other.prepare(frame))
    for image in (frame, _window(cn, frame)):
        packet = first.prepare(image)
        assert sum(c.nbytes for c in packet) < 7000
        assert all(not np.shares_memory(c, image) for c in packet)
        assert first.read(packet) == dict(exp=100578, exp_percent=21.47, level=13)
    assert first.prepare(frame[1:]) is None
    frame[:, :100] = 0
    assert first.read(first.prepare(frame)) == dict(exp=100578, exp_percent=21.47)
    frame[-20:] = 0
    assert not first.read(first.prepare(frame))


_BOXES = [(100, 100, 80, 19), (100, 130, 130, 19)]


def _coins(cfg, amount="1234", dx=0):
    frame = _hud(cfg, "100578", "21.47", "13")
    frame[100:119, 100+dx:180+dx] = 255
    cv2.putText(frame, "COIN", (104+dx, 114), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1, cv2.LINE_8)
    frame[130:149, 100+dx:230+dx] = 255
    x = 108+dx
    for d in amount:
        x = _draw(frame[135:142], x, cfg["experience"]["digits"][d], 0)+2
    return frame


def _save(path, frame):
    cv2.imencode(".png", frame)[1].tofile(str(path))
    return path


def _lesson(cn, tmp_path, root):
    calibrate = WalletCalibration(cn, root=root)
    path = _save(tmp_path / "sample.png", _window(cn, _coins(cn["earnings"])))
    assert calibrate.needs_regions
    with pytest.raises(WalletError, match="regions"):
        calibrate.select(path)
    crop = calibrate.select(path, choose_regions=lambda _: _BOXES)
    assert crop.shape == (19, 130, 3)
    with pytest.raises(WalletError, match="confirmed"):
        calibrate.save("1234")
    assert not root.exists()
    assert calibrate.save("1,234", confirmed=True) == tuple("1234")
    assert not calibrate.needs_regions
    return calibrate


def test_local_wallet_moved_anchor_unknown_digit_ambiguity_and_no_cross_client(cn, tmp_path, monkeypatch):
    from src.earnings import wallet
    monkeypatch.setattr(wallet.sys, "platform", "win32")
    cfg, root = cn["earnings"], tmp_path / "wallet"
    session = _lesson(cn, tmp_path, root)
    data = load_wallet(cn, root=root)
    assert set(data["digits"]) == set("1234") and data["profile"] == "classic_cn"
    assert not load_wallet(config.profile_data("mscw_classic"), root=root)
    reader = EarningsReader(cfg, wallet=data)
    for shift in range(8):
        im = _coins(cfg, "2341", shift)
        assert reader.read(reader.prepare(im))["meso"] == 2341
    assert read_wallet_png(cn, _save(tmp_path / "new.png", im), root=root) == 2341
    im[300:319, 100:180] = im[100:119, 107:187]
    assert "meso" not in reader.read(reader.prepare(im))
    missing = _coins(cfg, "2456")
    assert "meso" not in reader.read(reader.prepare(missing))
    assert reader.wallet_status == "digit"
    session.select(_save(tmp_path / "missing.png", missing))
    with pytest.raises(WalletError, match="conflict"):
        session.check("2444")
    session.save("2456", confirmed=True)
    assert read_wallet_png(cn, tmp_path / "missing.png", root=root) == 2456
    session.reset(confirmed=True)
    assert not load_wallet(cn, root=root)


def test_classic_wallet_ui_requires_two_valid_rectangles(cn, qapp, tmp_path):
    from src.gui.patrol_wallet_dialog import _WalletRegions, WalletCalibrationDialog
    parent = WalletCalibrationDialog(cn, root=tmp_path / "wallet")
    dialog = _WalletRegions(_coins(cn["earnings"]), cn["earnings"]["local_wallet"], parent)
    try:
        dialog._selected(0, 0, 1, 1)
        assert not dialog.next.isEnabled()
        for box in _BOXES:
            dialog._selected(*box)
            assert dialog.next.isEnabled()
            dialog._next()
        assert dialog.result() and dialog.regions == _BOXES
    finally:
        dialog.close()
        parent.close()
        parent.deleteLater()
        qapp.processEvents()


def test_optional_cn_wallet_and_reviewed_icon_migrate_without_other_files(cn, tmp_path, monkeypatch):
    original, dest = tmp_path / "old", tmp_path / "new"
    root = original / "config/wallet"
    _lesson(cn, tmp_path, root)
    monkeypatch.setattr(classic_hide, "get_runtime_root", lambda: original)
    profile = apply_classic_layout(cn, "modern")
    image = np.indices((16, 16)).sum(axis=0).astype(np.uint8) % 2 * 255
    icon = classic_hide.ClassicHide(profile, "thief", "4", np.repeat(image[:, :, None], 3, axis=2))
    icon.save()
    (icon.path.parent / "unrelated.json").write_text("{}")
    store = ProfileArchive(dest)
    assert store.preview(original)["files"] == 1
    archive = tmp_path / "pack.zip"
    ProfileArchive(original).export(archive, include_wallet=True)
    plan = store.preview(archive, include_wallet=True)
    assert plan["files"] == 2 and plan["wallet"]
    store.apply(archive, token=plan["token"], include_wallet=True)
    monkeypatch.setattr(classic_hide, "get_runtime_root", lambda: dest)
    assert np.array_equal(classic_hide.ClassicHide.load(profile, "thief").icon, icon.icon)
    assert load_wallet(cn, root=dest / "config/wallet") == load_wallet(cn, root=root)
    src = root / "classic_cn.json"
    data = json.loads(src.read_text())
    data["digits"]["1"], data["digits"]["2"] = data["digits"]["2"], data["digits"]["1"]
    src.write_text(json.dumps(data))
    assert store.preview(original, include_wallet=True)["protected"] == ["config/wallet/classic_cn.json"]
    data["profile"] = "mscw_classic"
    src.write_text(json.dumps(data))
    with pytest.raises(ArchiveError):
        store.preview(original, include_wallet=True)
    saved = json.loads(icon.path.read_text())
    for malformed in (dict(job="assassin"), dict(extra="path"), dict(pixels=""), dict(layout="classic")):
        icon.path.write_text(json.dumps(dict(saved, **malformed)))
        with pytest.raises(ArchiveError):
            store.preview(original)


def _record(path, cfg, route):
    rows = []
    for i in range(19):
        row = dict(frame=i+1, elapsed=i/2, frame_time=i/2, action="wait", sent="idle", reason=route)
        if i % 2 == 0:
            row["image"] = f"frame_{i+1:06d}.jpg"
            image = _hud(cfg, "608" if i < 9 else "632", "14.47" if i < 9 else "15.04", "13")
            cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 100])[1].tofile(str(path/row["image"]))
        rows.append(json.dumps(row))
    summary = dict(route_mode=route, execute=False, version="0.30.1", record_mode="full", frames=len(rows))
    (path/"summary.json").write_text(json.dumps(summary), "utf8")
    (path/"trial.jsonl").write_text("\n".join(rows)+"\n", "utf8")


@pytest.mark.parametrize("route,mode", [("manual", "manual"), ("stationary", "stationary"), ("same", "patrol")])
def test_cn_recording_recounts_only_sampled_frames(cn, tmp_path, route, mode):
    _record(tmp_path, cn["earnings"], route)
    report = analyze_recording(tmp_path, selection="classic_cn", profile=cn)
    assert report["mode"] == mode and report["offline"] and report["version"] == "0.30.1"
    assert report["earnings"]["exp_gain"] == 24
    assert report["reader"]["prepared"] == 10 and report["reader"]["reused"] == 8
    assert report["earnings"]["quality"]["gaps"] == 0
    (tmp_path/"trial.json").write_text("{}")
    with pytest.raises(AnalysisError, match="profile"):
        analyze_recording(tmp_path, selection="classic_cn", profile=cn)


@pytest.mark.parametrize("manual", [True, False])
def test_bound_automatic_and_manual_loops_share_existing_capture(tmp_path, monkeypatch, manual):
    from src.telemetry import runtime
    from src.vision.player_identity import PlayerIdentity
    from tests.test_classic_modes import _merged_profile, _fixture, _args, FakeObserver, TARGET
    from tools import classic_session as session
    from tools.classic_actuator import ClassicActuator
    frame = _fixture(_merged_profile())(72, mob=590)
    source = iter([frame] * 4)
    who = PlayerIdentity("火枪手", "Test9", "gunslinger")
    observer, monitor = FakeObserver(), Mock()
    observer.decision = lambda *_a, **_kw: None
    monkeypatch.setattr(session, "get_runtime_root", lambda: str(tmp_path))
    monkeypatch.setattr(session, "identify_player", lambda *_: who)
    monkeypatch.setattr(runtime, "observe_run", lambda **kw: nullcontext(monitor))
    cap = SimpleNamespace(grab_frame=lambda: next(source, None))
    monkeypatch.setattr(session, "_open_source", lambda *_: (cap, frame))
    monkeypatch.setattr(session, "ClassicActuator", lambda *a, **kw: ClassicActuator(
        *a, **kw, window_finder=lambda: (21, 17), hotkey_probe=lambda _: False, ocr_runner=lambda _: []))
    argv = _args("--manual", execute=False) if manual else _args("--stationary", *TARGET, execute=False)
    argv[argv.index("--identity")+1] = session.identity_key(who)
    session.run_classic([*argv, "--record"], observer=observer)
    journal, = tmp_path.rglob("trial.jsonl")
    rows = [json.loads(line) for line in journal.read_text(encoding="utf8").splitlines()]
    assert len(rows) == 4
    for i, row in enumerate(rows, 1):
        assert row["image"] == f"frame_{i:06d}.jpg"
        assert (journal.parent / row["image"]).stat().st_size > 0
    summary = json.loads((journal.parent / "summary.json").read_text(encoding="utf8"))
    assert summary["full_recording"] == dict(captured=4, saved=4, failed=False, dropped=0, write_failures=0)
    assert monitor.start_accounting.call_count == 1
    assert monitor.accounting.focus.call_args_list[0].args[0] is True
    offered = monitor.accounting.offer.call_args_list
    assert 0 < len(offered) <= 4
    assert all(call.args[0] is frame and 0 <= call.kwargs["load"] <= 2 for call in offered)


def test_draft_for_cn_modern_does_not_replace_classic_or_legacy(cn, tmp_path):
    from src.core.character_registry import character_draft
    from src.gui.patrol_tools import DesktopTools
    from src.vision.player_identity import PlayerIdentity
    who = PlayerIdentity("飞侠", "Test", "thief")
    profile = apply_classic_layout(cn, "modern")
    host = SimpleNamespace(_cn=True, classic=SimpleNamespace(profile_data=profile))
    assert DesktopTools._tool_profile(host) is profile

    def draft(p, **kw):
        return character_draft("classic_cn", who, p, root=tmp_path, **kw)

    draft(cn)
    path = next((tmp_path/"config/characters").glob("*.json"))
    data = json.loads(path.read_text())
    data["layouts"] = dict(default=dict(attack="p"))
    path.write_text(json.dumps(data))
    assert draft(cn) == {"attack": "p"}
    assert draft(profile)["attack"] == profile["keybindings"]["attack"]
    draft(profile, bindings={"attack": "n"})
    assert draft(cn) == {"attack": "p"} and draft(profile) == {"attack": "n"}
    draft(cn, bindings={"attack": "b"})
    assert draft(cn) == {"attack": "b"} and draft(profile) == {"attack": "n"}


def test_preview_and_history_use_the_same_cn_group_as_bound_worker_only():
    from src.gui.patrol_preview_meter import current_character
    from src.vision.player_identity import PlayerIdentity
    from tools.classic_session import identity_key
    who = PlayerIdentity("飞侠", "Test", "thief")
    other = PlayerIdentity("飞侠", "Other", "thief")
    job = SimpleNamespace(character=identity_key(who))
    host = SimpleNamespace(profile="classic_cn", panel=SimpleNamespace(_active_job=lambda: job))
    assert current_character(host, other) is None
    assert current_character(host, who) == identity_key(who)
    host._offline = True
    assert current_character(host, who) is None


@pytest.mark.parametrize("classic", [True, False])
def test_indexed_attacks_appear_in_playback_and_validate_exact_clock(tmp_path, classic):
    from src.core.patrol_images import TailImages, BackgroundSamples
    from src.replay.review_source import ReviewSource
    writer = BackgroundSamples if classic else TailImages
    frames = writer(tmp_path, True, dict(tail_frames=24, tail_sec=3))
    rows = []
    for i in range(1, 12):
        capture = np.full((32, 32, 3), i, np.uint8)
        frames.capture(i, capture, i/10)
        if i == 1:
            frames.strikes.append((dict(frame=1), .12))
        frames.record(i, capture)
        rows.append(dict(frame=i, action="wait", sent="idle", time=i/10, frame_time=i/10))
    if classic:
        frames.drain()
    end = frames.finish()
    samples = frames.sample_index(end)
    assert samples and all(s["frame"] != end and s["time"] == s["frame"]/10 for s in samples)
    assert frames.sample_index(end, samples) == []
    if classic:
        path = tmp_path / "summary.json"
        record = dict(record_mode="strikes", samples=samples, final_frame=end)
        (tmp_path / "trial.jsonl").write_text("\n".join(map(json.dumps, rows)))
    else:
        path = tmp_path / "trial.json"
        record = dict(samples=samples, rows=rows, stats=dict(final_frame=end, final_only=True))
    path.write_text(json.dumps(record))
    source = ReviewSource(tmp_path)
    assert not source.truncated and len(source.clips) == 1
    items = source.read_clip(source.clips[0]["id"])["frames"]
    assert [item["image"] for item in items] == [s["file"] for s in samples] + ["final.jpg"]
    assert all(source.read_image_bytes(item) for item in items)
    samples[0]["file"] = "../" + samples[0]["file"]
    path.write_text(json.dumps(record))
    assert ReviewSource(tmp_path).truncated


def test_sparse_auto_play_honors_times_but_never_substitutes_a_seek(qapp, cn, tmp_path):
    from src.gui.patrol_review import ReviewDialog
    from tests.test_review_window import _wait
    _record(tmp_path, cn["earnings"], "manual")
    # A missing referenced file is an actual fault, not an intentional skip.
    (tmp_path / "frame_000005.jpg").unlink()
    dialog = ReviewDialog(None, tmp_path)
    try:
        _wait(qapp, lambda: bool(dialog.frames))
        assert dialog._play_delta() == 2
        dialog._advance()
        dialog.pause()
        assert dialog.scrub.value() == 2 and dialog.screen._frame is not None
        assert dialog._play_delta() == 2
        dialog._advance()
        dialog.pause()
        assert dialog.scrub.value() == 4 and dialog.screen._frame is None
        dialog.seek(2)
        assert dialog.scrub.value() == 1 and dialog.screen._frame is None
        dialog.step(-1)
        assert dialog.scrub.value() == 0 and dialog.screen._frame is not None
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()

def test_writer_makes_snapshot_and_drops_without_blocking(tmp_path, monkeypatch):
    from threading import Event
    from src.core.patrol_images import FullFrameWriter

    gate = Event()
    memory = np.zeros((4, 5, 3), dtype=np.uint8)
    saved = []
    writer = FullFrameWriter(tmp_path, None, capacity=1)

    def slow(name, image):
        assert gate.wait(timeout=5)
        saved.append((name, int(image[0, 0, 0])))

    monkeypatch.setattr(writer, "write", slow)
    try:
        assert writer.offer("a.jpg", memory)
        memory.fill(255)
        assert not writer.offer("b.jpg", memory)
    finally:
        gate.set()
        stats = writer.finish()
    assert saved == [("a.jpg", 0)]
    assert stats == dict(captured=2, saved=1, dropped=1, write_failures=0, failed=False)


def test_disk_full_marks_failure_without_throwing_into_actor(tmp_path, monkeypatch):
    from src.core import patrol_images
    writer = patrol_images.FullFrameWriter(tmp_path, None)
    monkeypatch.setattr(patrol_images, "disk_usage", lambda path: SimpleNamespace(free=0))
    assert writer.offer("a.jpg", np.zeros((4, 5, 3), dtype=np.uint8))
    assert writer.finish() == dict(captured=1, saved=0, dropped=0, write_failures=1, failed=True)
    assert not (tmp_path/"a.jpg").exists()
