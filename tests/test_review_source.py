"""Read-only playback from temporary recordings with synthetic JPEGs."""
import json
from pathlib import Path
import stat
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.replay import review_source as review
from src.replay.incidents import IncidentRecorder
from src.replay.review_source import ReviewSource


@pytest.fixture
def jpg():
    ok, data = cv2.imencode(".jpg", np.zeros((49, 53, 3), np.uint8))
    assert ok
    return data.tobytes()


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf8")


def lines(path, *data):
    path.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf8")


def record(folder, n=7):
    writer = IncidentRecorder(folder, enabled=True, images=True)
    writer.capture(n, n / 10, np.full((43, 63, 3), 128, np.uint8))
    writer.decision(dict(frame=n, time=n / 10, hp=83, action="wait", overlay=dict(position=[23, 20])))
    writer.mark()
    assert writer.finish("manual")["images"] == 1


def only(source):
    entry, = source.clips
    return source.read_clip(entry["id"])


def test_mixed_uses_new_first_and_keeps_the_whole_recording(tmp_path, jpg):
    record(tmp_path)
    save(tmp_path / "trial.json", dict(stats={"final_only": False}, rows=[
        dict(frame=4, time=.4, name="PRIVATE", reason="late_scan", sent="idle", position=[23, 17]),
        dict(frame=7, time=.7, hp=67, action="attack", sent="attack", press_time=.76,
             key="PRIVATE", target_species="PRIVATE", facing="right", side="left", position=[20, 39],
             inference=dict(target_pos=[14, 34]), platform=dict(left=0, right=51, x=20, feet=42)),
    ]))
    for n in (4, 7):
        (tmp_path / f"{n}.jpg").write_bytes(jpg)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    src = ReviewSource(tmp_path)
    assert not src.truncated
    first, second = src.clips
    assert first["id"] == 1 and first["kind"] == "incident" and first["part"] == 1
    assert second["id"] > 64 and second["kind"] == "recording" and second["part"] == 1
    incident, = src.read_clip(1)["frames"]
    full = src.read_clip(second["id"])
    assert full["gaps"] == [dict(first=5, last=6)]
    a, b = full["frames"]
    assert [r["frame"] for r in (a, b)] == [4, 7]
    assert b["decision"]["overlay"] == dict(facing="right", planned_side="left", position=[20, 39],
                                             target=[14, 34], floor=[0, 51, 20, 42])
    assert "sent" not in b["decision"] and b["execution"]["press_time"] == .76
    assert incident["decision"]["hp"] == 83 and b["decision"]["hp"] == 67
    assert src.read_image_bytes(incident) not in (None, jpg)
    assert src.read_image_bytes(a) == src.read_image_bytes(b) == jpg
    assert [t["kind"] for t in full["triggers"]] == ["late_scan"]
    assert "PRIVATE" not in json.dumps([src.clips, full, incident])
    b["image"] = "PRIVATE"
    assert src.read_clip(second["id"])["frames"][1]["image"] == "7.jpg"
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_real_ids_sparse_chapters_and_cross_boundary_gaps(tmp_path):
    key = review._CHAPTER
    ids = [*range(13, 13 + key), 20 + key, 21 + key]
    save(tmp_path / "trial.json", dict(rows=[dict(frame=i, time=i / 10) for i in reversed(ids)]))
    src = ReviewSource(tmp_path)
    a, b = src.clips
    assert a["count"] == key and b["count"] == b["part"] == 2
    assert (a["start_frame"], a["end_frame"]) == (13, 12 + key)
    assert (b["start_time"], b["end_time"]) == (ids[-2] / 10, ids[-1] / 10)
    assert [f["frame"] for c in src.clips for f in src.read_clip(c["id"])["frames"]] == ids
    assert src.read_clip(b["id"])["gaps"] == [dict(first=13 + key, last=19 + key)]
    assert not src.truncated


def test_sharded_tail_preserves_captures_without_a_decision_and_the_actual_stop_frame(tmp_path, jpg):
    folder = tmp_path / "rows"
    folder.mkdir()
    lines(folder / "part-000002.jsonl", dict(frame=95, time=2.5, action="attack", sent="superseded"),
          dict(frame=98, time=2.8, action="attack"))
    save(tmp_path / "trial.json", dict(
        row_shards=[dict(file="rows/part-000001.jsonl", first_frame=1, last_frame=80),
                    dict(file="rows/part-000002.jsonl", first_frame=95, last_frame=98, count=2)],
        rows=[], stats=dict(final_only=True, final_frame=98),
        tail=[dict(frame=i, time=(i-70)/10, file=f"tail_{i}.jpg") for i in (95, 96, 98)],
        incident=dict(frame=96, time=2.6, stop="stale_result", image="incident.png"),
    ))
    for name in ("tail_95.jpg", "tail_96.jpg", "final.jpg"):
        (tmp_path / name).write_bytes(jpg)
    src = ReviewSource(tmp_path)
    clip = only(src)
    assert not src.truncated
    assert [t["kind"] for t in clip["triggers"]] == ["stop", "late_scan"]
    assert {t["frame"] for t in clip["triggers"]} == {96}
    a, b, c = clip["frames"]
    assert a["execution"]["sent"] == "superseded"
    assert b["missing"] == ["decision", "execution"] and b["stop"]["reason"] == "stale_result"
    assert c["image"] == "final.jpg" and c["missing"] == ["execution"]
    assert clip["gaps"] == [dict(first=97, last=97)]
    assert all(src.read_image_bytes(f) == jpg for f in clip["frames"])


def test_classic_jsonl_reads_only_explicit_images_and_preserves_clock(tmp_path, jpg):
    lines(tmp_path / "trial.jsonl",
          dict(frame=11, elapsed=0., player=None, xy=[23, 30], detected=None, hp=74, image="frame_000011.jpg"),
          dict(frame=12, elapsed=.19, frame_time=.21, detected=3, player=[17, 27], hp=72,
               timing=dict(frame_age_ms=35, actuator_ms=8), action="potion_hp", sent="potion_hp"),
          dict(frame=13, elapsed=.4, reason="marker_missing", stop="marker_missing", image="frame_000011.jpg"))
    for i in (11, 12):
        (tmp_path / f"frame_{i:06d}.jpg").write_bytes(jpg)
    src = ReviewSource(tmp_path)
    a, b, c = only(src)["frames"]
    assert src.truncated  # The third row claims another frame's image.
    assert src.read_image_bytes(a) == jpg and a["time"] == 0
    assert a["decision"]["minimap"] == [23, 30] and "has_position" not in a["decision"]
    assert b["time"] == .21 and b["decision"]["position"] == [17, 27]
    assert b["decision"]["supply"] == b["execution"]["sent"] == "potion_hp"
    assert b["decision"]["decision_ms"] == 35 and b["decision"]["timing"]["apply_ms"] == 8
    assert c["stop"]["reason"] == "marker_missing"
    assert b["missing"] == ["image"]
    assert not src.read_image_bytes(b) and not src.read_image_bytes(c)


def test_final_only_uses_recorded_id_and_does_not_fabricate_timestamps(tmp_path, jpg):
    save(tmp_path / "trial.json", dict(stats=dict(final_only=True, final_frame=19),
                                      rows=[dict(frame=12, time=.4)]))
    (tmp_path / "final.jpg").write_bytes(jpg)
    src = ReviewSource(tmp_path)
    frame, = only(src)["frames"]
    assert frame["frame"] == 19 and frame["time"] is None
    assert frame["missing"] == ["time", "decision", "execution"]
    assert src.read_image_bytes(frame) == jpg


def test_strike_image_requires_the_exact_sample_frame_and_generated_basename(tmp_path, jpg):
    name = "strike_7_10.jpg"
    (tmp_path / name).write_bytes(jpg)
    save(tmp_path / "trial.json", dict(tail=[dict(frame=10, file=name), dict(frame=11, file=name),
                                             dict(frame=12, file="../strike_7_12.jpg"),
                                             dict(frame=13, file="strike_0_13.jpg")],
                                      stats=dict(final_only=True), rows=[]))
    src = ReviewSource(tmp_path)
    first, *invalid = only(src)["frames"]
    assert src.truncated and src.read_image_bytes(first) == jpg
    assert len(invalid) == 3 and all(not f["image"] for f in invalid)
    assert src.read_image_bytes(dict(frame=11, image=name)) is None


def test_bad_tail_reference_or_metadata_disagreement_never_attaches_someone_elses_pixels(tmp_path, jpg):
    save(tmp_path / "trial.json", dict(tail=[dict(frame=1, file="unrelated.jpg", time=1.),
                                             dict(frame=2, file="tail_2.jpg", time=2.)],
                                      stats=dict(final_only=True), rows=[
                                          dict(frame=1, time=1., sent="idle"),
                                          dict(frame=2, time=2.1, sent="attack")]))
    (tmp_path / "unrelated.jpg").write_bytes(jpg)
    (tmp_path / "tail_2.jpg").write_bytes(jpg)
    src = ReviewSource(tmp_path)
    a, b = only(src)["frames"]
    assert src.truncated
    assert a["image"] is None and not src.read_image_bytes(a)
    assert b["time"] == 2. and "decision" in b["missing"] and src.read_image_bytes(b) == jpg


def test_bad_metadata_fallback_retains_good_jsonl_and_new_clips(tmp_path, jpg):
    record(tmp_path)
    (tmp_path / "trial.json").write_bytes(b'{"truncated":')
    (tmp_path / "trial.jsonl").write_bytes(b'{"frame":24,"elapsed":2.4}\nINVALID\n{"frame":27}\n')
    src = ReviewSource(tmp_path)
    assert src.truncated and len(src.clips) == 2
    assert src.clips[1]["file"] == "trial.jsonl"
    assert [i["frame"] for i in src.read_clip(src.clips[1]["id"])["frames"]] == [24, 27]
    for uid in (None, True, -1, 1.0, "1", 0, 2, 66):
        assert src.read_clip(uid)["frames"] == []
    (tmp_path / "incidents/000001_7.jpg").unlink()
    frame, = src.read_clip(1)["frames"]
    assert "image" in frame["missing"] and not src.read_image_bytes(frame)


def test_rejects_untrusted_names_changed_files_and_non_jpegs(tmp_path, jpg, monkeypatch):
    save(tmp_path / "trial.json", dict(rows=[dict(frame=3, time=3)]))
    name = tmp_path / "3.jpg"
    name.write_bytes(jpg)
    src = ReviewSource(tmp_path)
    assert not src.read_image_bytes(dict(frame=3, image="3.jpg"))
    frame, = only(src)["frames"]
    assert src.read_image_bytes(frame) == jpg
    for injected in (None, "3.jpg", [], dict(frame=True, image="3.jpg"), dict(frame=4, image="3.jpg"),
                     dict(frame=3, image="../3.jpg"), dict(frame=3, image="file:///raw.jpg"),
                     dict(frame=3, image="000001_3.jpg"), dict(frame=3, image=["3.jpg"])):
        assert not src.read_image_bytes(injected)
    with monkeypatch.context() as patch:
        patch.setattr(review, "_MAX_PIXELS", 100)
        assert not src.read_image_bytes(frame)
    with monkeypatch.context() as patch:
        patch.setattr(review.archive, "MAX_JPEG", len(jpg)-1)
        assert not src.read_image_bytes(frame)
    name.write_bytes(b"\xff\xd8broken\xff\xd9")
    assert not src.read_image_bytes(frame)
    name.unlink()
    assert not src.read_image_bytes(frame)
    assert "image" in only(src)["frames"][0]["missing"]


def test_bounded_journal_and_frame_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "_MAX_FRAMES", 2)
    lines(tmp_path / "trial.jsonl", *(dict(frame=n, elapsed=n) for n in (1, 2, 3)))
    src = ReviewSource(tmp_path)
    assert src.truncated and [f["frame"] for f in only(src)["frames"]] == [1, 2]
    monkeypatch.setattr(review, "_MAX_LINES", 1)
    src = ReviewSource(tmp_path)
    assert src.truncated and len(only(src)["frames"]) == 1
    monkeypatch.setattr(review, "_MAX_LINE", 8)
    src = ReviewSource(tmp_path)
    assert src.truncated and not src.clips
    monkeypatch.setattr(review, "_MAX_MANIFEST", 8)
    save(tmp_path / "trial.json", dict(rows=[dict(frame=3)]))
    src = ReviewSource(tmp_path)
    assert src.truncated and not src.clips


def test_only_valid_shards_and_no_arbitrary_path_reads(tmp_path, monkeypatch):
    folder = tmp_path / "rows"
    folder.mkdir()
    lines(folder / "part-000042.jsonl", dict(frame=1, time=.1))
    save(tmp_path / "trial.json", dict(row_shards=[
        dict(file="../private.jsonl"), dict(file="rows/../outside.jsonl"),
        dict(file="rows/part-000042.jsonl", count=1), dict(file="rows/part-000042.jsonl"),
        dict(file="secret.jsonl"), dict(file="https://host/path"), dict(file="\\\\host\\share")]))
    opened = []
    native = Path.open

    def spy(path, *args, **kwargs):
        opened.append(path.relative_to(tmp_path).as_posix())
        return native(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy)
    src = ReviewSource(tmp_path)
    assert src.truncated and only(src)["frames"][0]["frame"] == 1
    assert opened == ["trial.json", "rows/part-000042.jsonl"]


def test_remote_or_escaping_roots_are_rejected_before_io(monkeypatch):
    monkeypatch.setattr(Path, "lstat", lambda *_: pytest.fail("Unexpected I/O"))
    for value in ("\\\\server\\share\\run", "//server/share/run", "https://host/path", "../run"):
        assert ReviewSource(value).clips == []


@pytest.mark.parametrize("reparse", [False, True])
def test_rejects_symbolic_links_and_windows_junctions(tmp_path, jpg, monkeypatch, reparse):
    # Windows users may not have the developer-mode privilege to create a link.
    root = tmp_path / "parent" / "actual"
    root.mkdir(parents=True)
    save(root / "trial.json", dict(rows=[dict(frame=4)]))
    image = root / "4.jpg"
    image.write_bytes(jpg)
    native = Path.lstat
    replaced = {root.parent, image}

    def lstat(path):
        info = native(path)
        if path not in replaced:
            return info
        if reparse:
            return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return SimpleNamespace(st_mode=stat.S_IFLNK)

    monkeypatch.setattr(Path, "lstat", lstat)
    assert not ReviewSource(root).clips
    replaced.remove(root.parent)
    src = ReviewSource(root)
    f, = only(src)["frames"]
    assert "image" in f["missing"] and src.read_image_bytes(f) is None
