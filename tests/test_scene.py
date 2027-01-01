import json
from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from src.capture.scene_sequence import Recorder, Sequence
from src.core.config import config
from src.core.context import AppContext, context
from src.scene.tracker import Observation, SceneTracker, Settings, assign
from src.scene.replay import FixedView, analyze


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_path", str(tmp_path/"no-user.yaml"))
    monkeypatch.setattr(config, "_config", {})
    assert config.switch_profile("mscw_classic", persist=False)
    return config.get("active_profile")


@pytest.fixture
def tracker(profile):
    return SceneTracker(Settings(**config.get("vision.detection.scene")))


def monster(x, y=80, species="one"):
    return Observation((x-10, y-20, x+10, y), .9, species)


def test_global_matching_can_reject_and_is_not_greedy():
    assert assign(np.array([[.10, .21], [.11, np.inf], [np.inf, np.inf]])) == {0: 1, 1: 0}
    assert not assign(np.empty((0, 2)))
    assert not assign(np.empty((2, 0)))


def test_reacquisition_after_short_occlusion_is_not_direct(tracker):
    first = tracker.step(1, 0, [monster(80), monster(100, species="other")])
    assert all(t["state"] == "tentative" for t in first["tracks"])
    tracker.step(2, .05, [monster(100, species="other"), monster(85)])
    hidden = tracker.step(3, .10, [monster(100, species="other")])
    lost = hidden["tracks"][0]
    assert not lost["observed"] and lost["state"] == "occluded"
    assert hidden["bands"][0]["observed"] == [2]
    assert hidden["bands"][0]["inferred"] == [1]
    assert lost["box"][0] > 75
    missing = tracker.step(4, .15, [])["tracks"][0]
    assert missing["strength"] < lost["strength"] and missing["state"] == "predicted"
    back = tracker.step(5, .2, [monster(100)])
    assert back["recovered"] == [1]
    assert back["tracks"][0]["observed"]
    assert len(first["tracks"][0]["trail"]) == 1
    assert len(back["tracks"][0]["trail"]) == 3


def test_tentative_drop_time_expiry_gap_and_reset(tracker):
    tracker.step(1, .01, [monster(20)])
    assert not tracker.step(2, .05, [])["tracks"]
    tracker.step(3, .1, [monster(20)])
    tracker.step(4, .2, [monster(20)])
    assert tracker.step(5, .36, [])["tracks"]
    assert not tracker.step(6, .56, [])["tracks"]
    assert tracker.step(7, 1.6, [monster(20)])["reset"]
    assert tracker.step(8, 1.65, [monster(20)], reset=True)["tracks"][0]["state"] == "tentative"
    for seq, t in ((8, 2.), (9, 1.64), (9, float("nan"))):
        with pytest.raises(ValueError):
            tracker.step(seq, t, [])


def test_crossing_tracks_levels_and_order(tracker):
    for i in range(10):
        observations = [monster(40+i*6), monster(95-i*6), monster(70, 200)]
        row = tracker.step(i, i/15, observations[::-1] if i % 2 else observations)
        assert len(row["bands"]) == 2
        assert len(row["tracks"]) == 3
    assert row["tracks"][0]["velocity"][0] > 0
    assert row["tracks"][1]["velocity"][0] < 0
    assert row["tracks"][0]["box"][0] > row["tracks"][1]["box"][0]
    assert tracker.step(10, .7, [monster(500)])["tracks"][-1]["id"] == 4


def test_static_camera_resets_after_translation_or_missing_features(profile):
    probe = FixedView(config.get("vision.detection.sample_studio"),
                      config.get("vision.detection.scene.camera_shift_px"))
    img = np.random.default_rng(42).integers(0, 256, (360, 600, 3), np.uint8)
    assert probe.inspect(img*0) == "uncertain"
    assert probe.inspect(img) == "reference"
    assert probe.inspect(img.copy()) == "stable"
    assert probe.inspect(np.roll(img, 12, axis=1)) != "stable"
    assert probe.inspect(img) == "reference"


def test_frame_tap_records_repeats_in_order_and_stops_at_limit(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    ctx = AppContext()
    img = np.zeros((40, 60, 3), np.uint8)
    rec = Recorder(tmp_path, "profile", (60, 40), max_frames=3)
    # A tight synthetic producer can publish all four images in a single
    # Windows clock tick. Model successive captures on the context only.
    ticks = iter(rec.started + i / 30 for i in range(4))
    monkeypatch.setattr(sys.modules[AppContext.__module__], "time",
                        SimpleNamespace(time=time.time, monotonic=lambda: next(ticks)))
    ctx.attach_recorder(rec)
    with pytest.raises(RuntimeError):
        ctx.attach_recorder(rec)
    for value in (0, 0, 55, 66):
        img.fill(value)
        ctx.update_frame(img, {}, window_handle=9)
    ctx.detach_recorder(rec)
    source = rec.finish()
    assert [row["seq"] for row in source.frames] == [1, 2, 3]
    assert source.frames[1]["captured"] > source.frames[0]["captured"]
    assert [source.read(i)[0, 0, 0] for i in range(3)] == [0, 0, 55]
    assert source.meta["stop"] == "limit"
    with pytest.raises(ValueError):
        Sequence(source.path, "other", (60, 40))
    (source.path/source.frames[0]["file"]).write_bytes(b"damaged")
    with pytest.raises(ValueError):
        source.read(0)
    source.frames[1]["seq"] += 1
    (source.path/"sequence.json").write_text(json.dumps(source.meta))
    with pytest.raises(ValueError):
        Sequence(source.path, "profile", (60, 40))


def test_recorder_rejects_identical_capture_timestamps(tmp_path):
    rec = Recorder(tmp_path, "profile", (60, 40))
    img = np.zeros((40, 60, 3), np.uint8)
    rec.offer(img, 1, rec.started, 1)
    rec.offer(img, 2, rec.started, 1)
    result = rec.finish()
    assert len(result.frames) == 1 and result.meta["stop"] == "gap"


@pytest.mark.parametrize("failure", ["window", "size", "gap", "duration", "stale", "overload"])
def test_stop_without_silent_frame_drops(tmp_path, failure):
    img = np.zeros((40, 60, 3), np.uint8)
    rec = Recorder(tmp_path, "profile", (60, 40))
    rec.offer(img, 1, rec.started, 1)
    if failure == "stale":
        rec.status(rec.started+6)
    else:
        if failure == "overload":
            for _ in range(12):
                assert rec.slots.acquire(timeout=1)
        rec.offer(img[1:] if failure == "size" else img, 3 if failure == "gap" else 2,
                  rec.started+(20 if failure == "duration" else .03), 2 if failure == "window" else 1)
    sequence = rec.finish()
    assert len(sequence.frames) == 1 and sequence.meta["stop"] == failure


def test_replay_never_publishes_into_live_context(tmp_path, profile, monkeypatch):
    from tools.mob_dataset import load_frames
    _, samples = load_frames([Path("benchmarks/mobs/fixtures.yaml")])
    image = samples[0].read()
    marker = [object()]
    monkeypatch.setattr(context, "detected_mobs", marker)
    rec = Recorder(tmp_path, profile, image.shape[1::-1])
    for i in range(3):
        rec.offer(image, 41+i, rec.started+.05*i, 42)
    source = rec.finish()
    report = analyze(source, tmp_path/"absent")
    assert report["warnings"] and set(report["stats"]) == {"v0.3"}
    assert context.detected_mobs is marker
    assert report["sequence_sha256"] == source.digest
    assert json.loads((source.path/"scene.json").read_text())["stats"] == report["stats"]
    assert all(len(r["streams"]["v0.3"]["direct"]) == len(r["streams"]["v0.3"]["tracks"])
               for r in report["frames"])
    assert not Path(config.user_path).exists()


def test_modal_recording_ownership_and_replay(tmp_path, profile, qapp, monkeypatch):
    from src.gui.scene_viewer import SceneViewer, engine
    calls = []

    def capture(on):
        calls.append(on)
        context.is_capturing = on

    for key in ("is_capturing", "is_running", "lie_detector_active"):
        monkeypatch.setattr(context, key, False)
    monkeypatch.setattr(context, "_frame_recorder", None)
    monkeypatch.setattr(engine, "start_capture", lambda: capture(True))
    monkeypatch.setattr(engine, "stop_capture", lambda: capture(False))
    monkeypatch.setattr(engine, "start", lambda: pytest.fail("automation not permitted"))
    dialog = SceneViewer(None, tmp_path/"missing")
    dialog.root = tmp_path
    dialog.show()
    context.is_running = True
    dialog.toggle()
    assert not calls and dialog.recorder is None
    context.is_running = False
    dialog.toggle()
    assert calls == [True]
    rec = dialog.recorder
    image = np.zeros((*dialog.size_px[::-1], 3), np.uint8)
    for i in range(3):
        rec.offer(image, i+1, rec.started+.05*i, 7)
    dialog.toggle()
    assert calls == [True, False] and context._frame_recorder is None
    dialog.future.result(timeout=10)
    dialog.tick()
    assert dialog.report and dialog.slider.maximum() == 2
    dialog.next.click()
    assert dialog.slider.value() == 1
    dialog.mode.setCurrentIndex(0)
    dialog.grab()
    context.is_capturing = True
    dialog.toggle()
    assert dialog.recorder is not None
    dialog.close()
    assert calls == [True, False] and context._frame_recorder is None
    assert context.is_capturing


def approach_overlay(tracker):
    cover = [(120, 45, 200, 90)]
    for i in range(5):
        tracker.step(i, .05*i, [monster(76+i*10)], overlays=cover)
    return cover


def test_hud_crossing_requires_verified_motion_and_observation(tracker):
    cover = approach_overlay(tracker)
    for i in range(5, 13):
        row = tracker.step(i, .05*i, [], overlays=cover)
        assert row["tracks"][0]["state"] == "masked"
        assert not row["tracks"][0]["observed"]
    row = tracker.step(13, .65, [monster(206)], overlays=cover)
    assert row["recovered"] == [1] and row["tracks"][0]["observed"]


@pytest.mark.parametrize("mode", ["no_overlay", "ambiguous", "wrong_floor", "behind", "reset"])
def test_hud_never_confirms_ambiguous_exit(tracker, mode):
    cover = approach_overlay(tracker)
    if mode == "no_overlay":
        cover = []
    for i in range(5, 13):
        tracker.step(i, .05*i, [], overlays=cover)
    obs = {"ambiguous": [monster(202), monster(210)], "behind": [monster(120)],
           "wrong_floor": [monster(206, 160)]}.get(mode, [monster(206)])
    row = tracker.step(13, .65, obs, overlays=cover, reset=mode=="reset")
    assert not row["recovered"]
    assert all(t["id"] != 1 for t in row["tracks"] if t["observed"])


def test_hud_does_not_extend_stationary_track(tracker):
    cover = [(120, 45, 200, 90)]
    for i in range(5):
        tracker.step(i, .05*i, [monster(118)], overlays=cover)
    for i in range(5, 14):
        row = tracker.step(i, .05*i, [], overlays=cover)
    assert not row["tracks"]


def test_static_reference_marking_and_control_view(profile, qapp, monkeypatch):
    from types import SimpleNamespace
    from dataclasses import asdict
    from src.gui.scene_viewer import SceneViewer
    from src.scene.aggregate import DensitySettings, aggregate

    cfg = DensitySettings.from_config(config)
    dialog = SceneViewer(None, None)
    image = np.zeros((*dialog.size_px[::-1], 3), np.uint8)
    stream = dict(direct=[], tracks=[], bands=[], reset=False, density=aggregate([], cfg))
    rows = [dict(captured=i, seq=i+1, view=v, streams={"v0.3": stream})
            for i, v in enumerate(("reference", "stable", "shift"))]
    dialog.sequence = SimpleNamespace(frames=rows, read=lambda i: image)
    dialog.report = dict(frames=rows, density_settings=asdict(cfg), sequence_sha256="same")
    dialog.slider.setRange(0, 2)
    dialog.mode.setCurrentIndex(1)
    dialog.show()
    dialog.mark.click()
    assert not dialog.slider.isEnabled()
    for x, y in ((100, 200), (900, 400), (900, 200), (500, 200)):
        dialog.canvas.picked.emit(x, y)
    assert dialog.reference.x == 500 and dialog.copy.isEnabled()
    assert dialog.cells["range"].text().endswith("0 → 0")
    assert dialog.canvas.reference and dialog.grab().width()
    dialog.slider.setValue(2)
    assert not dialog.canvas.reference and not dialog.copy.isEnabled()
    dialog.slider.setValue(1)
    assert dialog.canvas.reference
    dialog.mode.setCurrentIndex(0)
    assert not dialog.canvas.reference and not dialog.canvas.projections
    dialog.clear.click()
    assert not dialog.reference
    dialog.close()


def test_partial_support_expires_and_never_becomes_an_observation(tracker):
    weak = Observation(monster(80).box, .45, "one")
    assert not tracker.step(0, 0, [], weak=[weak])["tracks"]
    tracker.step(1, .05, [monster(80)])
    tracker.step(2, .10, [monster(80)])
    for i in range(3, 12):
        s = tracker.step(i, i*.05, [], weak=[weak])
        assert s["bands"][0]["observed"] == []
        assert len(s["tracks"][0]["trail"]) == 2
    assert s["tracks"][0]["state"] == "partial"
    assert not tracker.step(12, .61, [], weak=[weak])["tracks"]


@pytest.mark.parametrize("scenario", ["neighbor", "different", "weak_lost", "reset", "recovered"])
def test_partial_support_requires_current_unambiguous_evidence(tracker, scenario):
    direct = [monster(80), monster(85)] if scenario=="neighbor" else [monster(80)]
    weak = Observation(monster(82).box, .45, "two" if scenario=="different" else "one")
    tracker.step(1, 0, direct)
    tracker.step(2, .05, direct)
    for i in range(3, 10):
        tracker.step(i, .05*(i-1), [], weak=[weak])
    result = tracker.step(10, .46, [monster(80)] if scenario=="recovered" else [],
                          weak=[] if scenario=="weak_lost" else [weak], reset=scenario=="reset")
    if scenario=="recovered":
        assert result["recovered"] == [1] and len(result["tracks"]) == 1
        assert result["tracks"][0]["observed"]
    else:
        assert not result["tracks"]


def test_partial_box_only_guides_the_overlay_and_cannot_claim_visible_neighbor(tracker):
    support = Observation(monster(89).box, .45, "one")
    tracker.step(1, 0., [monster(80)])
    tracker.step(2, .05, [monster(80)])
    tracker.step(3, .1, [], weak=[support])
    view = tracker.step(4, .15, [], weak=[support])["tracks"][0]
    assert view["box"] == list(support.box)
    assert view["age"] == .1 and view["trail"][-1][0] == 80
    assert not view["observed"] and view["strength"] <= support.score
    other = monster(95, species="other")
    result = tracker.step(5, .2, [other], weak=[support])
    assert all(t["state"] != "partial" for t in result["tracks"])


@pytest.mark.parametrize("overlap", [False, True])
def test_partial_support_warning_only_when_thresholds_overlap(tmp_path, profile, monkeypatch, overlap):
    from tools.mob_dataset import load_frames
    from src.scene import replay

    partial = config.get("vision.detection.scene.partial_fraction")
    full = partial if overlap else config.get("vision.detection.template_benchmark.min_fraction")

    class Probe:
        settings = {"min_fraction": full}
        identity = {}

        def __init__(self, *args):
            pass

        def detect_with_support(self, image, threshold):
            assert threshold == partial
            return [], []

    monkeypatch.setattr(replay, "TemplateProbe", Probe)
    _, samples = load_frames([Path("benchmarks/mobs/fixtures.yaml")])
    image = samples[0].read()
    rec = Recorder(tmp_path, profile, image.shape[1::-1])
    rec.offer(image, 1, rec.started+.01, 42)
    report = analyze(rec.finish(), tmp_path)
    assert "external" in report["stats"]
    assert any("Partial template support disabled" in w for w in report["warnings"]) == overlap
