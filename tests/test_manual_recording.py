"""Manual recording tests use generated frames and never attach to a client."""
import json
from threading import Event, current_thread
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.manual_recording import ManualRecording
from src.core.patrol_images import TrialImages
from src.replay.records import summarize
from src.replay.review_source import ReviewSource
from tools.patrol_journal import iter_trial_rows


def recording(tmp_path, mode="full", **kwargs):
    return ManualRecording(tmp_path / "手动", mode=mode, profile="mscw_classic",
                           job="assassin", character="assassin_main", execute=True,
                           started=100., **kwargs)


def feed(rec, idx, *, stamp=None, **fields):
    row = dict(frame=idx, time=100. + idx / 10 if stamp is None else stamp,
               action="manual", phase="manual", hp=87., mp=44., **fields)
    rec.offer(row, np.full((48, 64, 3), idx % 255, dtype=np.uint8))


def manifest(rec):
    path = rec.output / "trial.json"
    return json.loads(path.read_text(encoding="utf8")), list(iter_trial_rows(path))


def playback(rec):
    source = ReviewSource(rec.output)
    assert source.clips and not source.truncated
    frames = [f for clip in source.clips for f in source.read_clip(clip["id"])["frames"]]
    for f in frames:
        assert source.read_image_bytes(f).startswith(b"\xff\xd8")
    return frames


def test_manual_full_timeline_and_unpaired_final_action(tmp_path):
    rec = recording(tmp_path)
    feed(rec, 1)
    feed(rec, 2, stamp=100.1, sent="macro_normal", press_time=100.1)
    feed(rec, 3)
    pending = [dict(sent="macro_high", press_time=100.35)]
    result = rec.finish("paused", 100.4, pending_actions=pending)
    assert result == rec.finish("paused", 100.4)
    assert result["saved"] == result["captured"] == result["rows"] == 3
    assert result["failed"] is False and result["dropped"] == 0
    log, rows = manifest(rec)
    assert log["manual"] and log["floor_strategy"] == "manual"
    assert log["record_mode"] == "full" and not log["stats"]["final_only"]
    assert log["pending_actions"] == pending and rows[1]["sent"] == "macro_normal"
    assert [r["time"] for r in rows] == [100.1, 100.1, 100.3]
    assert summarize(rec.output)["mode"] == "manual"
    frames = playback(rec)
    assert [f["image"] for f in frames] == ["1.jpg", "2.jpg", "3.jpg"]
    assert frames[1]["execution"]["sent"] == "macro_normal"


@pytest.mark.parametrize("mode,reason,expected", [
    ("final_only", "health", ["final.jpg"]),
    ("final_tail", "global_stop", ["final.jpg"]),
    ("final_tail", "health", ["tail_4.jpg", "tail_5.jpg", "final.jpg"]),
])
def test_final_and_abnormal_tail_are_bounded(tmp_path, mode, reason, expected):
    rec = recording(tmp_path, mode=mode, image_cfg=dict(tail_sec=2., tail_frames=3))
    for i in range(1, 7):
        feed(rec, i)
    result = rec.finish(reason, 100.7)
    assert not result["failed"] and result["final_frame"] == 6
    assert not (rec.output / "1.jpg").exists()
    assert [f["image"] for f in playback(rec)] == expected


def test_macro_samples_and_flush_are_viewable(tmp_path):
    rec = recording(tmp_path, "strikes", queue_size=16)
    for i in range(1, 12):
        if i == 2:
            feed(rec, i, actions=[dict(sent="macro_normal", press_time=100.18,
                                      attack_press_time=5000.18), dict(sent="buff_haste")])
        elif i == 10:
            feed(rec, i, sent="macro_high", press_time=100.99)
        else:
            feed(rec, i, sent="buff_haste")
    result = rec.finish("paused", 101.2)
    assert not result["failed"] and result["dropped"] == 0
    log, rows = manifest(rec)
    assert rows[1]["samples"][0]["offset_ms"] == 20
    assert [s["frame"] for s in rows[1]["samples"]] == [2, 4, 5, 7, 8]
    assert rows[9]["samples"][0]["file"] == "strike_10_10.jpg"
    assert not rows[0].get("samples") and log["strike_samples"]
    assert [f["frame"] for f in playback(rec)] == [2, 4, 5, 7, 8, 10, 11]


def test_saturated_jpeg_writer_preserves_sharded_rows_and_receipts(tmp_path, monkeypatch):
    entered, resume = Event(), Event()
    producer = current_thread()
    write = TrialImages.write

    def slow(self, name, image):
        assert current_thread() is not producer
        entered.set()
        assert resume.wait(4)
        write(self, name, image)

    monkeypatch.setattr(TrialImages, "write", slow)
    rec = recording(tmp_path, queue_size=1)
    try:
        feed(rec, 1)
        assert entered.wait(2)
        for i in range(2, 1001):
            feed(rec, i, sent="macro_normal" if i == 700 else "idle")
    finally:
        resume.set()
    result = rec.finish("paused", 201.)
    log, rows = manifest(rec)
    assert result["saved"] == 2
    assert result["dropped"] == log["stats"]["unsaved"] == 998
    assert len(log["row_shards"]) >= 2 and not result["failed"]
    assert len(rows) == 1000 and rows[699]["sent"] == "macro_normal"


def test_disk_error_is_reported_without_breaking_capture(tmp_path, monkeypatch):
    def fail(*_):
        attempts.append(True)
        raise OSError("disk full")

    def report(msg):
        feedback.append(msg)
        raise ValueError("broken observer")

    feedback, attempts = [], []
    monkeypatch.setattr(TrialImages, "write", fail)
    rec = recording(tmp_path, on_error=report)
    feed(rec, 1)
    feed(rec, 2)
    result = rec.finish("paused", 101.)
    log, rows = manifest(rec)
    assert result["failed"] and result["saved"] == 0
    assert result["errors"] == feedback == log["errors"] == ["disk full"]
    assert result["dropped"] == 2 and len(rows) == 2
    assert len(attempts) == 1
    with pytest.raises(FileExistsError):
        recording(tmp_path)


def test_low_disk_space_preserves_the_journal(tmp_path, monkeypatch):
    monkeypatch.setattr("src.core.manual_recording.disk_usage", lambda _: SimpleNamespace(free=0))
    rec = recording(tmp_path, "final_only")
    feed(rec, 1, sent="macro_normal")
    result = rec.finish("paused", 101.)
    assert result["failed"] and result["errors"] == ["Low disk space"]
    assert result["final_frame"] is None and not (rec.output / "final.jpg").exists()
    assert manifest(rec)[1][0]["sent"] == "macro_normal"


def test_manifest_write_error_is_explicit(tmp_path):
    feedback = []
    rec = recording(tmp_path, on_error=feedback.append)
    (rec.output / "trial.json").mkdir()
    feed(rec, 1)
    result = rec.finish("paused", 101.)
    assert result["failed"] and result["errors"] == feedback and len(feedback) == 1
    assert result["rows"] == result["saved"] == 1
