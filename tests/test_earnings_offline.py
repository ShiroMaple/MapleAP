"""Completed synthetic recordings only: no desktop, input, session or account."""
import json
from pathlib import Path
from threading import Event
import weakref

import cv2
import numpy as np
import pytest
import yaml

from src.earnings import offline
from src.earnings.offline import AnalysisError, analyze_recording
from src.earnings.report import clean_report
from src.replay.incidents import IncidentRecorder
from tests.test_earnings_reader import PROFILES, _hud


@pytest.fixture(autouse=True)
def local_glyphs_only(monkeypatch):
    monkeypatch.setattr("src.earnings.wallet.load_wallet", lambda _: {})


@pytest.fixture(scope="module")
def profile():
    return yaml.safe_load((PROFILES / "mscw.yaml").read_text(encoding="utf8"))


@pytest.fixture(scope="module")
def images(profile):
    blobs = []
    for value, percent in (("243,789", "36.15"), ("243,889", "36.16"),
                           ("343,889", "46.16"), ("344,089", "46.18")):
        frame = _hud(profile["earnings"], value, percent)
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 100])
        assert ok
        blobs.append(jpeg.tobytes())
    return blobs


def save(folder, payload):
    (folder / "trial.json").write_text(json.dumps(payload), encoding="utf8")


def make(folder, images, *, times=(10., 10.75, 11.875, 13.), ids=(1, 2, 3, 4),
         levels=(0, 0, 1, 1), **changes):
    rows = []
    for i, (frame, at, level) in enumerate(zip(ids, times, levels, strict=True)):
        row = dict(frame=frame, time=at, sent="idle", action="wait", character="PRIVATE")
        if i == 0:
            row.update(action="attack", sent="attack", press_time=at+.04 if at is not None else None)
        rows.append(row)
        if level is not None:
            (folder / f"{frame}.jpg").write_bytes(images[level])
    log = dict(profile="mscw_classic", floor_strategy="same", version="0.19.3",
               stats=dict(mode="execute", frames=len(rows)), rows=rows)
    log.update(changes)
    save(folder, log)
    return log


def run(folder, profile, **kwargs):
    kwargs.setdefault("selection", "mscw_classic")
    return analyze_recording(folder, profile=profile, **kwargs)


def fails(reason, *args, **kwargs):
    with pytest.raises(AnalysisError) as raised:
        run(*args, **kwargs)
    assert raised.value.reason == str(raised.value) == reason


def test_real_reader_uses_timestamps_once_keeps_one_decoded_frame_and_never_writes(
        tmp_path, images, profile, monkeypatch):
    make(tmp_path, images)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    progress = []
    weak = []
    original = offline.decode_image

    def decode(*args):
        assert not weak or weak[-1]() is None
        data = original(*args)
        weak.append(weakref.ref(data))
        return data

    monkeypatch.setattr(offline, "decode_image", decode)
    result = run(tmp_path, profile, progress=lambda done, total: progress.append((done, total)))
    assert len(weak) == 4 and all(item() is None for item in weak)
    assert progress == [(i, 4) for i in range(5)]
    assert result == clean_report(result) and "PRIVATE" not in json.dumps(result)
    assert result["offline"] and result["execute"] and result["final"]
    assert result["mode"] == "patrol" and result["version"] == "0.19.3"
    assert result["combat"]["planned"] == result["combat"]["sent"] == 1
    assert result["reader"]["prepared"] == 4 and result["reader"]["reads"] == result["reader"]["reused"] == 2
    assert result["reader"]["wallet_status"] == "inventory"
    values = result["earnings"]
    assert values["elapsed_sec"] == values["active_sec"] == values["quality"]["exp_coverage_sec"] == 3.
    assert values["exp_gain"] == 100 and values["exp_percent_gain"] == .01
    assert values["exp_per_hour"] == 120000 and values["quality"]["small_sample"]
    assert values["meso_change"] is None and not values["quality"]["partial"]
    assert result["id"] == run(tmp_path, profile)["id"]
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


@pytest.mark.parametrize("gap", ["number", "clock", "missing", "corrupt", "timestamp"])
def test_no_credit_across_unavailable_frames_or_time_discontinuities(tmp_path, profile, images, gap):
    ids = [1, 2, 3, 4, 5, 6, 7, 8]
    levels = [0, 0, 1, 1, 2, 2, 3, 3]
    times = list(range(10, 18))
    if gap == "number":
        ids[4:] = [9, 10, 11, 12]
    elif gap == "clock":
        times[4:] = [20, 21, 22, 23]
    else:
        ids.append(9)
        levels.insert(4, None if gap == "missing" else 2)
        times.insert(4, None if gap == "timestamp" else 13.5)
    make(tmp_path, images, times=times, ids=ids, levels=levels)
    if gap == "corrupt":
        (tmp_path / "5.jpg").write_bytes(b"BROKEN")
    result = run(tmp_path, profile)
    values = result["earnings"]
    assert values["exp_gain"] == 300 and values["exp_percent_gain"] == .03
    assert values["active_sec"] == values["quality"]["exp_coverage_sec"] == 6.
    assert values["elapsed_sec"] == times[-1]-times[0]
    assert values["quality"]["pauses"] == 1 and values["quality"]["partial"]
    assert any(point["gap"] for point in values["trend"])
    assert result["reader"]["prepared"] == 8
    assert values["quality"]["missing"] == len(ids)-8


def test_real_incident_overlap_never_double_counts_or_pairs_different_clocks(tmp_path, images, profile):
    log = make(tmp_path, images)
    recorder = IncidentRecorder(tmp_path, enabled=True, images=True)
    sample = cv2.imdecode(np.frombuffer(images[2], np.uint8), cv2.IMREAD_COLOR)
    recorder.capture(2, log["rows"][1]["time"], sample)
    recorder.mark()
    assert recorder.finish()["images"] == 1
    result = run(tmp_path, profile)
    assert result["reader"]["prepared"] == result["earnings"]["quality"]["samples"] == 4
    assert result["earnings"]["exp_gain"] == 100
    log["rows"][1]["time"] += .1
    save(tmp_path, log)
    fails("timeline", tmp_path, profile)


def test_tail_only_sharded_stationary_in_read_only_mode_is_explicitly_partial(tmp_path, images, profile):
    header = make(tmp_path, images, floor_strategy="stationary", stationary=True, execute=False,
                  stats=dict(mode="read_only", frames=4, final_only=True))
    parts = tmp_path / "rows"
    parts.mkdir()
    name = "rows/part-000001.jsonl"
    rows = header.pop("rows")
    (tmp_path / name).write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf8")
    header.update(row_shards=[dict(file=name, first_frame=1, last_frame=4, count=4)], row_count=4)
    header["tail"] = []
    for item in rows:
        idx = item["frame"]
        file = f"tail_{idx}.jpg"
        (tmp_path / f"{idx}.jpg").rename(tmp_path / file)
        header["tail"].append(dict(frame=idx, time=item["time"], file=file))
    save(tmp_path, header)
    report = run(tmp_path, profile, selection="mscw")
    assert report["profile"] == "mscw" and report["mode"] == "stationary"
    assert report["execute"] is False and report["combat"]["sent"] == 0
    assert report["earnings"]["quality"]["partial"] and report["earnings"]["exp_gain"] == 100


@pytest.mark.parametrize("changes,reason", [
    (dict(profile="classic_cn"), "profile"), (dict(profile="mscw_modern"), "profile"),
    (dict(profile=None), "profile"), (dict(game_version="other"), "profile"),
    (dict(keyboard_layout="modern"), "profile"), (dict(floor_strategy="unknown"), "mode"),
    (dict(stationary=True), "mode"), (dict(stats={}), "mode"),
    (dict(stats=dict(mode="execute"), execute=1), "mode"), (dict(mode="manual"), "mode"),
    (dict(version="PRIVATE"), "recording"), (dict(stats=dict(mode="execute", frames=8)), "recording"),
    (dict(row_shards=[dict(file="../private.jsonl")]), "recording"),
])
def test_unverified_recording_identity_is_rejected_before_any_pixel_read(
        tmp_path, images, profile, monkeypatch, changes, reason):
    make(tmp_path, images, **changes)
    monkeypatch.setattr(offline, "decode_image", lambda *_: pytest.fail("Unverified pixels"))
    fails(reason, tmp_path, profile)


def test_layout_or_mode_cannot_be_guessed_from_a_matching_image(tmp_path, images, profile):
    header = make(tmp_path, images)
    fails("profile", tmp_path, profile, selection="mscw_modern")
    fails("profile", tmp_path, dict(profile, keyboard_layout="modern"))
    fails("profile", tmp_path, dict(profile, earnings=None))
    del header["floor_strategy"]
    save(tmp_path, header)
    fails("mode", tmp_path, profile)


@pytest.mark.parametrize("times,reason", [
    ((1., 1., 2., 3.), "timeline"), ((1., 2., 1.9, 4.), "timeline"),
    ((None, None, None, None), "timeline"), ((1., 1.2, 1.4, 1.6), "coverage"),
    ((1., 1.1, 21., 21.1), "coverage"),
])
def test_real_contiguous_time_and_confirmed_coverage_required(tmp_path, images, profile, times, reason):
    make(tmp_path, images, times=times)
    fails(reason, tmp_path, profile)


def test_unavailable_dimensions_or_unreadable_hud_never_give_zero_gains(tmp_path, images, profile, monkeypatch):
    make(tmp_path, images, levels=[None]*4)
    fails("frames", tmp_path, profile)
    ok, wrong = cv2.imencode(".jpg", np.zeros((44, 65, 3), np.uint8))
    assert ok
    make(tmp_path, [wrong.tobytes()]*2)
    with monkeypatch.context() as patch:
        patch.setattr(offline, "decode_image", lambda *_: pytest.fail("Wrong layout decoded"))
        fails("frames", tmp_path, profile)
    w, h = profile["earnings"]["frame_size"]
    ok, blank = cv2.imencode(".jpg", np.zeros((h, w, 3), np.uint8))
    assert ok
    make(tmp_path, [blank.tobytes()]*2)
    fails("coverage", tmp_path, profile)


def test_unsafe_paths_and_oversize_files_are_rejected(tmp_path, images, profile, monkeypatch):
    make(tmp_path, images)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", lambda *_: pytest.fail("Unexpected I/O"))
        for folder in ("https://host/file", "//host/share", "\\\\host\\share", "/\\host/share", "../other"):
            fails("recording", folder, profile)
    monkeypatch.setattr(offline.recording, "_MAX_MANIFEST", 8)
    fails("recording", tmp_path, profile)


def test_cancellation_and_changed_journals_do_not_return_half_a_report(tmp_path, images, profile):
    make(tmp_path, images)
    cancel = Event()
    cancel.set()
    fails("cancelled", tmp_path, profile, cancel=cancel)
    cancel.clear()
    steps = []

    def progress(n, _total):
        steps.append(n)
        if n == 2:
            cancel.set()

    fails("cancelled", tmp_path, profile, cancel=cancel, progress=progress)
    assert steps == [0, 1, 2]

    def change(n, _total):
        if n == 1:
            (tmp_path / "trial.json").write_bytes(b"{}")

    fails("recording", tmp_path, profile, progress=change)
    assert not list(tmp_path.glob("*.tmp"))
