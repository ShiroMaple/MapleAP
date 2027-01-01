"""Local samples only. No patrol process, GUI, capture, network or input backend."""
from dataclasses import asdict, FrozenInstanceError
import json
from threading import Event

import cv2
import numpy as np
import pytest

from src.core import patrol_performance as perf


def _pixels():
    return np.random.default_rng(5432).integers(0, 256, size=(80, 128, 3), dtype=np.uint8)


def _write(path, image):
    ok, data = cv2.imencode(path.suffix, image)
    assert ok
    path.write_bytes(data.tobytes())


@pytest.mark.parametrize("name", ["frame_000001.jpg", "strike_12_14.jpg"])
def test_recording_sources_accept_classic_and_attack_samples(tmp_path, name):
    _write(tmp_path / name, _pixels())
    for other in ("frame_1.jpg", "frame_private.jpg", "strike_12_bad.jpg", "strike_0_2.jpg"):
        _write(tmp_path / other, _pixels())
    assert list(perf._files(tmp_path)) == [tmp_path / name]
    kind, frames = perf._sources(tmp_path, None)
    assert kind == "recording" and len(frames) == 1


def test_presets_only_expose_resource_controls_and_retain_defaults():
    assert perf.PRESETS == ("balanced", "low", "performance")
    base = perf.preset()
    assert asdict(base) == dict(name="balanced", vision_workers=6, opencv_threads=8,
                                preview_interval=.2, preview_max_edge=900, preview_quality=75,
                                incident_quality=82)
    for invalid in ("", "not_a_preset", None, 18, [], False):
        assert perf.preset(invalid) == base
    low, fast = perf.preset("low"), perf.preset("performance")
    assert low.vision_workers < base.vision_workers < fast.vision_workers
    assert low.opencv_threads <= base.opencv_threads
    assert low.preview_interval > base.preview_interval
    assert low.preview_max_edge < base.preview_max_edge
    assert low.incident_quality < base.incident_quality
    with pytest.raises(FrozenInstanceError):
        base.vision_workers = 0


@pytest.mark.parametrize("name,available,expected", [
    ("balanced", 18, [8]), ("low", 8, [2]), ("performance", 1, []), ("low", 0, []),
])
def test_worker_caps_only_reduce_opencv_threads(monkeypatch, name, available, expected):
    assigned = []
    monkeypatch.setattr(cv2, "getNumThreads", lambda: available)
    monkeypatch.setattr(cv2, "setNumThreads", assigned.append)
    assert perf.configure_worker(name) == perf.preset(name)
    assert assigned == expected


def test_real_offline_jobs_encode_per_preset_without_mutating_source_or_gui_settings(monkeypatch):
    frame = _pixels()
    original = frame.copy()
    changes = []
    qualities = []
    encode = cv2.imencode

    def spy(ext, image, flags):
        qualities.append(flags[1])
        return encode(ext, image, flags)

    monkeypatch.setattr(cv2, "setNumThreads", changes.append)
    monkeypatch.setattr(cv2, "imencode", spy)
    monkeypatch.setattr(cv2, "imwrite", lambda *_: pytest.fail("No benchmark image output"))
    progress = []
    result = perf.benchmark(frame, progress=lambda i, n: progress.append((i, n)), samples=3)
    assert not changes and np.array_equal(frame, original) and frame.flags.writeable
    assert not result["cancelled"] and result["source"] == "image"
    assert not result["isolated"]
    assert result["recommended"] in perf.PRESETS and result["samples"] == 3
    assert progress == [(n, 9) for n in range(10)]
    for name in perf.PRESETS:
        record = result["results"][name]
        opts = perf.preset(name)
        assert opts.preview_quality in qualities and opts.incident_quality in qualities
        assert record["vision_workers"] == opts.vision_workers and record["n"] == 3
        assert 0 <= record["p50_ms"] <= record["p95_ms"] <= record["p99_ms"]
        assert record["opencv_threads"] == cv2.getNumThreads()
        assert set(record["stages"]) == {"match", "preview", "encode"}
        assert all(record[key] == value for key, value in record["stages"]["match"].items())
        for stage in record["stages"].values():
            assert 0 <= stage["p50_ms"] <= stage["p95_ms"] <= stage["p99_ms"]
        assert record["cpu_ms"] >= 0 and record["encode_ms"] >= 0 and record["preview_ms"] >= 0
        assert record["preview_bytes"] > 0 and record["encode_bytes"] > 0
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("count,want", [(24, (12, 23, 24)), (100, (50, 95, 99))])
def test_percentiles_use_each_stage_distribution_not_one_sorted_frame(count, want):
    rows = [(i, 10*(count+1-i), 3*(i % count + 1), 100, 500) for i in range(1, count+1)]
    record = perf._summary(rows, 7_000_000*count, perf.preset(), 2)
    for name, multiplier in zip(("match", "preview", "encode"), (1, 10, 3)):
        assert record["stages"][name] == {f"p{q}_ms": x*multiplier for q, x in zip((50, 95, 99), want)}
    assert record["preview_ms"] == (count+1)*5 and record["encode_ms"] == (count+1)*1.5
    assert record["cpu_ms"] == 7 and record["opencv_threads"] == 2


@pytest.mark.parametrize("limit", [1, 4, 19])
def test_child_limits_are_reapplied_without_exceeding_initial_cap(monkeypatch, limit):
    caps = [limit]
    seen = []
    monkeypatch.setattr(cv2, "getNumThreads", lambda: caps[-1])
    monkeypatch.setattr(cv2, "setNumThreads", caps.append)

    def measure(pool, option, *_):
        assert caps[-1] == min(limit, option.opencv_threads)
        seen.append(option.name)
        return (3., 2., 1., 20, 40)

    monkeypatch.setattr(perf, "_measure", measure)
    data = perf._benchmark(_pixels(), None, None, 3, isolated=True)
    assert data["isolated"] and set(seen) == set(perf.PRESETS)
    for key, row in data["results"].items():
        assert row["opencv_threads"] == min(limit, perf.preset(key).opencv_threads)
        assert row["n"] == 3 and seen.count(key) == 6  # Three measured, three preheats.
    if limit > 2:
        assert caps.count(2) >= 2 and caps[-1] == 2


def test_private_protocol_rejects_extra_commands_paths_or_non_images_without_measurement(tmp_path, monkeypatch):
    other = tmp_path / "profile.yaml"
    other.write_bytes(b"private")
    monkeypatch.setattr(cv2, "setNumThreads", lambda *_: pytest.fail("Not a child"))
    monkeypatch.setattr(perf, "_sources", lambda *_: pytest.fail("Unexpected measurement"))
    invalid = [
        dict(samples=1, source=None), dict(source=None, samples=True), dict(source=None, samples=121),
        dict(source=None, samples=3, action="ignored"), dict(samples=3), dict(args=["--patrol-worker"]),
    ]
    for path in ("relative.png", "/\\remote/share", r"\\server\share", r"\\?\C:\file.png",
                 "https://invalid.example/frame.png", str(other), str(tmp_path/".."/"frame.jpg"),
                 str(tmp_path/"missing.jpg"), [], False, "\0"):
        invalid.append(dict(source=path, samples=3))
    assert perf.offline_main(["unexpected"]) == 2
    requests = [b"{", b" "*17000+b"\n", b"not json\n"]
    requests.extend(json.dumps(item).encode()+b"\n" for item in invalid)
    for line in requests:
        with pytest.raises(ValueError):
            perf._serve(line, lambda *_: pytest.fail("Unexpected output"))
    with pytest.raises(ValueError):
        perf.offline_request(other)
    assert json.loads(perf.offline_request(tmp_path, 4)) == {"source": str(tmp_path), "samples": 4}
    assert json.loads(perf.offline_request()) == {"source": None, "samples": 24}


def test_recording_uses_same_samples_for_all_presets_and_rotates_order(tmp_path, monkeypatch):
    run = tmp_path / "示例"
    run.mkdir()
    for i in range(1, 14):
        _write(run / f"tail_{i}.png", np.full((60, 60, 3), i, dtype=np.uint8))
    (run / "trial.json").write_text('{"name":"private","image":"../private.png"}')
    _write(run / "private.png", _pixels())
    seen = []

    def sample(pool, selected, frame, patches):
        assert not frame.flags.writeable
        seen.append((selected.name, int(frame[0, 0, 0])))
        return (12., 1., 2., 350, 600)

    monkeypatch.setattr(perf, "_measure", sample)
    result = perf.benchmark(run, samples=6)
    assert result["source"] == "recording" and result["source_frames"] == 4
    assert "private" not in json.dumps(result) and str(run) not in json.dumps(result)
    assert [name for name, _ in seen[:3]] == list(perf.PRESETS)
    assert [name for name, _ in seen[3::2]] == [
        "balanced", "low", "performance", "low", "performance", "balanced", "performance", "balanced", "low"]
    for name in perf.PRESETS:
        assert [v for mode, v in seen[3:] if mode == name] == [1, 5, 9, 13, 1, 5]


def test_local_png_and_incident_samples_empty_or_damaged_folder_falls_back(tmp_path):
    item = tmp_path / "非英文文件名.png"
    src = _pixels()
    _write(item, src)
    kind, frames = perf._sources(item, None)
    assert kind == "image" and np.array_equal(src, frames[0])
    (tmp_path / "1.jpg").write_bytes(b"invalid")
    kind, frames = perf._sources(tmp_path, None)
    assert kind == "synthetic" and frames[0].shape == (1024, 1024, 3)
    assert np.array_equal(frames[0], perf._sources(None, None)[1][0])
    sub = tmp_path / "incidents"
    sub.mkdir()
    _write(sub / "000001_42.jpg", src)
    kind, frames = perf._sources(tmp_path, None)
    assert kind == "recording" and len(frames) == 1 and frames[0].shape == src.shape


def test_benchmark_cancel_before_start_or_mid_round_never_recommends_a_partial_result(monkeypatch):
    cancel = Event()
    measured = []

    def sample(*args):
        measured.append(1)
        return (10., 2., 3., 100, 200)

    monkeypatch.setattr(perf, "_measure", sample)
    cancel.set()
    result = perf.benchmark(cancel=cancel)
    assert result["cancelled"] and result["recommended"] is None and not measured
    cancel.clear()
    result = perf.benchmark(_pixels(), cancel=cancel,
                            progress=lambda completed, total: cancel.set() if completed == 2 else None)
    assert result["cancelled"] and not result["results"] and result["recommended"] is None
    assert len(measured) == 5  # Three warm-up frames and two measured frames.


@pytest.mark.parametrize("source", ["https://invalid.example/frame.jpg", "//host/share", r"\\host\share"])
def test_refuses_remote_sources_before_filesystem_access(monkeypatch, source):
    monkeypatch.setattr(perf.Path, "is_file", lambda *_: pytest.fail("Unexpected network file access"))
    with pytest.raises(ValueError):
        perf._local(source)


def test_invalid_explicit_input_is_not_presented_as_a_measured_recording(tmp_path):
    corrupt = tmp_path / "manual.jpg"
    corrupt.write_bytes(b"bad")
    for value in (corrupt, tmp_path / "absent", np.zeros((5, 5), dtype=np.float32)):
        with pytest.raises(ValueError):
            perf.benchmark(value, samples=3)
    for count in (0, True, 121):
        with pytest.raises(ValueError):
            perf.benchmark(samples=count)


@pytest.mark.parametrize("low,fast,want", [
    ((10, 11, 4), (10, 10, 4), ("balanced", "default")),
    ((10, 11, 3), (11, 11, 4), ("low", "efficiency")),
    ((14, 16, 3), (8, 8, 4), ("performance", "latency")),
    ((18, 20, 2), (8, 8, 8), ("balanced", "default")),
])
def test_recommendation_requires_a_material_measured_gain(low, fast, want):
    def values(p50, p95, cpu):
        return dict(p50_ms=p50, p95_ms=p95, cpu_ms=cpu)

    assert perf._choose(dict(balanced=values(10, 10, 4), low=values(*low), performance=values(*fast))) == want
