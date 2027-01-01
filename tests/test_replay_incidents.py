"""Incident capture is entirely offline: immutable synthetic frames and plain dictionaries."""
import json
from threading import Event
from time import perf_counter

import cv2
import numpy as np
import pytest

from src.replay import incidents_archive as archive
from src.replay.incidents import IncidentRecorder, read_clip, read_image_bytes, read_index


@pytest.fixture
def image():
    data = np.zeros((42, 60, 3), dtype=np.uint8)
    data[10:25, 10:30] = [30, 70, 120]
    data.flags.writeable = False
    return data


def packet(rec, n, *, at=None, image=None, sent="idle", **kwargs):
    t = n / 5 if at is None else at
    row = dict(frame=n, time=t, **kwargs)
    rec.capture(n, t, image)
    rec.decision(row)
    rec.execution(dict(row, sent=sent))


def kinds(tmp):
    return [t["kind"] for entry in read_index(tmp)["clips"] for t in entry["triggers"]]


def test_opt_in_and_no_normal_stop_recording(tmp_path, image):
    for enabled in (False, None, True):
        rec = IncidentRecorder(tmp_path, enabled=enabled, images=True)
        if not enabled:
            assert not rec.mark()
            packet(rec, 1, image=image, reason="late_scan")
        else:
            packet(rec, 1, image=image, action="wait", reason="warning_startup", position=None)
        result = rec.finish("deadline")
        assert result["clips"] == result["images"] == result["errors"] == 0
        assert result["enabled"] is bool(enabled)
        assert not result["pending"] and not rec.mark()
    assert not list(tmp_path.iterdir()) and not read_index(tmp_path)["clips"]


def test_metadata_only_never_encodes_pixels_or_copies_user_text(tmp_path, image, monkeypatch):
    calls = []
    monkeypatch.setattr(archive, "_jpeg", lambda im, quality: calls.append(im))
    rec = IncidentRecorder(tmp_path, enabled=True)
    assert rec.mark()
    row = dict(frame=1, time=8.2, hp=64, mp=70, reason="secret", key="secret", character="secret",
               position=[5, 7], target_species="secret", sent="superseded",
               timing={"capture_ms": 2.5, "secret": "secret", "backend": "secret"},
               player_evidence=dict(marker="direct", plate="secret", name="secret"))
    rec.capture(1, row["time"], image)
    rec.decision(row)
    rec.execution(dict(row, sent="secret"))
    row["position"][0] = 32
    row["timing"]["capture_ms"] = 999
    result = rec.finish("finished")
    assert not calls and not result["images"] and not result["peak_image_bytes"]
    assert result["frames"] == 1
    assert not list(tmp_path.rglob("*.jpg"))
    raw = b"".join(f.read_bytes() for f in tmp_path.rglob("*.json"))
    assert b"secret" not in raw
    frame, = read_clip(tmp_path, 1)["frames"]
    assert frame["missing"] == ["image"] and frame["image_status"] == "disabled"
    assert frame["decision"]["position"] == [5, 7]
    assert frame["decision"]["timing"]["capture_ms"] == 2.5
    assert "sent" not in frame["decision"]
    assert frame["decision"]["has_target"] and frame["execution"]["sent"] == "unknown"
    assert kinds(tmp_path) == ["user_mark"]


def test_join_before_and_after_decision_and_missing_records(tmp_path, image):
    rec = IncidentRecorder(tmp_path, enabled=True, images=True)
    pristine = image.copy()
    rec.execution(dict(frame=2, time=5.2, sent="potion_hp", press_time=5.34))
    rec.capture(1, 5.1, image)
    rec.capture(2, 5.2, image)
    rec.decision(dict(frame=2, time=5.2, supply="potion_hp", hp=41, position=[4, 6]))
    assert rec.mark()
    rec.decision(dict(frame=4, time=5.4, action="attack", reason="late_scan"))
    rec.capture(5, 5.5, image)
    rec.execution(dict(frame=5, time=5.5, sent="superseded"))
    stats = rec.finish("manual")
    assert stats["clips"] == 1 and stats["frames"] == 4 and stats["images"] == 3
    assert stats["errors"] == stats["dropped"] == 0
    assert np.array_equal(image, pristine) and not image.flags.writeable
    entry, = read_index(tmp_path)["clips"]
    assert (entry["start_frame"], entry["end_frame"], entry["start_time"], entry["end_time"]) == (1, 5, 5.1, 5.5)
    raw = read_clip(tmp_path, entry["id"])
    assert raw["gaps"] == [{"first": 3, "last": 3}]
    a, b, d, e = raw["frames"]
    assert set(a["missing"]) == {"decision", "execution"}
    assert not b["missing"] and b["execution"]["press_time"] == 5.34
    assert set(d["missing"]) == {"capture", "image", "execution"}
    assert e["missing"] == ["decision"]
    assert kinds(tmp_path) == ["user_mark", "late_scan"]
    jpeg = read_image_bytes(tmp_path, b["image"])
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == image.shape
    assert stats["bytes"] == sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file())


def test_overlay_projection_limits_and_shape_rechecked_after_reordering(tmp_path, image):
    rec = IncidentRecorder(tmp_path, enabled=True, images=False)
    valid = dict(targets=[[0, 2, 60, 42]] * 29, floor=[1, 60, 10, 26],
                 reach=[20, 8.5, 0], position=[5, 6], target=[59, 41], facing="back", planned_side="left")
    rec.decision(dict(frame=1, time=1.), overlay=dict(valid, name="secret", attack_key="secret"))
    rec.capture(1, 1., image)
    rec.mark()
    rec.capture(2, 1.2, image)
    rec.decision(dict(frame=2, time=1.2, overlay=dict(
        targets=[[50, 20, 61, 30], [8, 2, 8, 3], [-1, 0, 1, 1], [1, 2, 3, 4]],
        floor=[7, 9, 10, 42], position=[60, 1], target=[True, 1],
        reach=[5, float("nan"), 2], facing="secret", planned_side="back",
    )))
    rec.finish()
    first, second = read_clip(tmp_path, 1)["frames"]
    assert first["decision"]["overlay"] == dict(valid, targets=valid["targets"][:24])
    assert second["decision"]["overlay"] == dict(targets=[[1, 2, 3, 4]])
    assert b"secret" not in (tmp_path / "incidents/000001.json").read_bytes()


def test_neighbor_merge_bounded_pre_and_post_separate_distant_marks(tmp_path):
    rec = IncidentRecorder(tmp_path, enabled=True, grace_ms=110, pre_sec=.5, post_sec=.5, queue_size=256)
    for n in range(1, 24):
        packet(rec, n, at=n / 4, decision_ms=125 if n == 6 else 60)
        if n in (9, 20):
            rec.mark()
    result = rec.finish()
    assert result["clips"] == 2 and result["dropped"] == 0
    a, b = read_index(tmp_path)["clips"]
    assert (a["start_frame"], a["end_frame"]) == (4, 11)
    assert (b["start_frame"], b["end_frame"]) == (18, 22)
    assert kinds(tmp_path) == ["late_scan", "user_mark", "user_mark"]


def test_automatic_triggers_are_based_on_joined_rows_not_action_alone(tmp_path):
    rec = IncidentRecorder(tmp_path, enabled=True, hp_stop_pct=25, idle_sec=.35)
    for n in (1, 2):
        rec.execution(dict(frame=n, time=n / 5, sent="supply_discarded"))
        rec.decision(dict(frame=n, time=n / 5, hp=37, supply="potion_hp"))
    for n in (3, 4, 5):
        packet(rec, n, action="attack", eligible=True, sent="idle")
    packet(rec, 6, reason="position_recovery", position=None)
    packet(rec, 7, reason="bounds_off_layer", player_evidence={"marker": "off_layer"})
    packet(rec, 8, hp=25)
    rec.finish("patrol_bounds_off_layer", stop_timing=dict(frame=8))
    assert set(kinds(tmp_path)) == {"hp_rejected", "attack_idle", "position_lost", "floor_drop", "health_low", "stop"}
    assert read_clip(tmp_path, 1)["frames"][-1]["stop"]["reason"] == "patrol_bounds_off_layer"


@pytest.mark.parametrize("sent", ["attack", "attack_cooldown", "cooldown", "face_unconfirmed",
                                   "buff_wait", "dry_attack", "potion_hp", "unknown", None])
def test_no_idle_alert_for_legitimate_wait_or_missing_execution(tmp_path, sent):
    rec = IncidentRecorder(tmp_path, enabled=True)
    for i in range(1, 9):
        row = dict(frame=i, time=i * .2, eligible=True, action="attack")
        rec.decision(row)
        if sent is not None:
            rec.execution(dict(row, sent=sent))
    result = rec.finish()
    assert result["clips"] == 0 and not result["errors"]


def test_no_false_alerts_for_supply_recovery_unconfirmed_eligibility_or_actual_press(tmp_path):
    rec = IncidentRecorder(tmp_path, enabled=True)
    packet(rec, 1, supply="potion_hp", sent="supply_discarded")
    packet(rec, 2, supply="potion_hp", sent="potion_hp")
    packet(rec, 3, supply="potion_hp", sent="superseded")
    for n in range(4, 10):
        packet(rec, n, action="attack", eligible=False)
    for n in range(10, 17):
        packet(rec, n, action="attack", eligible=True, attack_press_time=n / 5)
    for n in range(17, 21):
        packet(rec, n, eligible=True, action="attack", reason="cooldown")
    assert rec.finish()["clips"] == 0


@pytest.mark.parametrize("value,status", [(14.5, "health_low"), (None, "health_unreadable")])
def test_unpublished_stop_frame_has_no_invented_receipt(tmp_path, image, value, status):
    rec = IncidentRecorder(tmp_path, enabled=True, images=True, hp_stop_pct=25)
    packet(rec, 1, image=image)
    rec.capture(2, .4, image)
    result = rec.finish("health", stop_timing=dict(frame=2, hp=value, status=status, timing={"health_ms": .4}))
    assert result["clips"] == 1 and rec.finish("finished") == result
    assert set(kinds(tmp_path)) == {status, "stop"}
    last = read_clip(tmp_path, 1)["frames"][-1]
    assert last["stop"]["status"] == status and last["stop"]["timing"]["health_ms"] == .4
    assert last["image"] and set(last["missing"]) == {"decision", "execution"}


def test_capture_memory_and_storage_budget_even_for_cropped_views(tmp_path, image):
    huge = np.zeros((300, 300, 3), dtype=np.uint8)
    rec = IncidentRecorder(tmp_path, enabled=True, images=True, max_memory_bytes=image.nbytes, max_bytes=2048)
    rec.capture(1, 1., huge[:40, :45])
    rec.mark()
    rec.capture(2, 1.2, image)
    rec.capture(3, 1.3, image)
    stats = rec.finish()
    assert stats["peak_image_bytes"] <= image.nbytes and stats["shed_images"] >= 2
    assert stats["clips"] == 1 and stats["bytes"] <= 2048
    assert read_clip(tmp_path, 1)["frames"][0]["image_status"] == "memory"
    tiny = tmp_path / "tiny"
    tiny.mkdir()
    rec = IncidentRecorder(tiny, enabled=True, images=True, max_bytes=10)
    packet(rec, 1, image=image, reason="late_scan")
    stats = rec.finish()
    assert stats["full"] and not stats["clips"] and not list(tiny.iterdir())


def test_clip_and_frame_count_caps_with_continuous_triggers(tmp_path, image):
    rec = IncidentRecorder(tmp_path, enabled=True, images=True, max_clips=2, max_frames=3)
    for n in range(1, 13):
        packet(rec, n, reason="late_scan", image=image)
    stats = rec.finish()
    assert stats["full"] and stats["clips"] == 2 and stats["frames"] == 6
    assert not rec.mark() and not rec.capture(13, 3., image)
    assert all(c["count"] == 3 for c in read_index(tmp_path)["clips"])
    for i in (1, 2):
        assert all(not f["missing"] for f in read_clip(tmp_path, i)["frames"])


def test_blocked_writer_does_not_block_producers_or_lose_reserved_stop(tmp_path, image, monkeypatch):
    blocked, release = Event(), Event()
    real = archive._jpeg

    def stalled(frame, quality):
        blocked.set()
        assert release.wait(4)
        return real(frame, quality)

    monkeypatch.setattr(archive, "_jpeg", stalled)
    rec = IncidentRecorder(tmp_path, enabled=True, images=True, queue_size=8,
                           max_memory_bytes=4 * image.nbytes, pre_sec=0., post_sec=0.)
    packet(rec, 1, image=image, reason="late_scan")
    rec.capture(2, 1., image)
    try:
        assert blocked.wait(2)
        start = perf_counter()
        for n in range(3, 503):
            packet(rec, n, at=n / 2, image=image)
        assert rec.mark()
        stats = rec.finish("health", stop_timing={"frame": 502, "status": "health_low"}, timeout=.02)
        assert perf_counter() - start < 1.
        assert stats["pending"] and stats["dropped"] > 1000 and stats["queue_peak"] <= 8
        assert stats["peak_image_bytes"] <= 4 * image.nbytes
    finally:
        release.set()
        final = rec.finish(timeout=4)
    assert not final["pending"] and not final["errors"]
    assert set(kinds(tmp_path)) == {"late_scan", "user_mark", "health_low", "stop"}


def test_disk_failure_isolated_and_no_overwriting_existing_archive(tmp_path, image, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(archive.os, "replace", lambda *_: (_ for _ in ()).throw(OSError("secret")))
        rec = IncidentRecorder(tmp_path, enabled=True, images=True)
        packet(rec, 1, image=image, reason="late_scan")
        result = rec.finish()
    assert result["errors"] == 1 and result["clips"] == 0 and not read_index(tmp_path)["clips"]
    directory = tmp_path / "incidents"
    assert not list(directory.iterdir())
    prior = directory / "index.json"
    prior.write_bytes(b"untouched")
    rec = IncidentRecorder(tmp_path, enabled=True, images=True)
    packet(rec, 1, image=image, reason="late_scan")
    assert rec.finish()["errors"] == 1
    assert prior.read_bytes() == b"untouched"


def test_readers_reject_path_escape_and_reproject_untrusted_json(tmp_path):
    base = tmp_path / "incidents"
    base.mkdir()
    outside = tmp_path / "private.jpg"
    outside.write_bytes(b"\xff\xd8secret\xff\xd9")
    for name in ("../private.jpg", str(outside), "000001_1.jpg:other", "https://example.invalid", None):
        assert read_image_bytes(tmp_path, name) is None
    index = base / "index.json"
    index.write_text(json.dumps({"schema": 1, "clips": [dict(id=1, file="../private.jpg", count=1,
                                                              start_frame=1, end_frame=1)]}))
    assert not read_index(tmp_path)["clips"]
    clip = base / "000001.json"
    clip.write_text(json.dumps(dict(schema=1, id=1, triggers=[dict(kind="secret", frame=1, time=1)],
                                    frames=[dict(frame=1, time=1, image="../private.jpg",
                                                 decision={"action": "secret", "name": "secret"},
                                                 execution={"sent": "secret", "key": "secret"})])))
    data = read_clip(tmp_path, 1)
    assert not data["triggers"] and "secret" not in json.dumps(data)
    assert not data["frames"][0]["image"]
    for value in ("../private", 0, True, 65, -1):
        assert not read_clip(tmp_path, value)["frames"]
    clip.write_bytes(b"{}" * (archive.MAX_MANIFEST//2 + 1))
    assert not read_clip(tmp_path, 1)["frames"]
