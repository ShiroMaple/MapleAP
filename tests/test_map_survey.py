"""No client, live inputs or user data. Verify both map delivery paths and persistence."""
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from src.core.config import config
from src.core.map_frames import decode_observation, encode_observation, PreviewMapper
from src.core.map_survey import MapSurvey
from src.gui.qt_compat import QtCore
from src.vision.map_observation import MapObservation, MapObserver
from tests.test_patrol_appearance import console, _flush
from tools.patrol_worker import PatrolObserver


def wait_for(check):
    deadline = time.monotonic() + 5
    while not check() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert check()


@pytest.fixture
def profile():
    return config.profile_data("mscw_classic")


def native():
    path = Path(__file__).parent / "fixtures/minimap/mscw_classic_window_screenshot.png"
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def observation(image, player=(30, 35), key="d"*64):
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.circle(mask, player, 6, 1, -1)
    marked = image.copy()
    marked[mask != 0] = [0, 255, 255]
    return MapObservation(key, marked, mask.astype(bool), player, image[:8, :32].copy())


def test_world_anchor_clean_fill_and_reversible_rebuild(tmp_path, profile):
    survey = MapSurvey(profile, root=tmp_path, enabled=True)
    plane = np.random.default_rng(73).integers(0, 135, (130, 228, 3), np.uint8)
    first = observation(plane[20:100, 40:180])
    key = first.map_id

    def collect(sample):
        return survey._collect(sample, survey._generation)

    assert collect(first)["world_xy"] == [30, 35]
    before = survey.preview(key)
    assert before["origin"] == [0, 0] and not before["image"][35, 30].any()
    assert survey.maps()[0]["coverage"] < 1.
    # Terrain stands still at the edge. The moving dot exposes the original terrain.
    r = collect(observation(plane[20:100, 40:180], (67, 20)))
    assert r["world_xy"] == [67, 20] and r["offset"] == [0, 0]
    assert np.array_equal(survey.preview(key)["image"][:, :, :3], plane[20:100, 40:180])
    # Only the viewport moves. Expansion left/up must not translate saved coordinates.
    r = collect(observation(plane[10:90, 20:160], (67, 20)))
    assert r["world_xy"] == [47, 10] and r["offset"] == [-20, -10]
    assert survey.preview(key)["origin"] == [-20, -10]
    survey.set_alias(key, "入口")
    modern = MapSurvey(config.profile_data("mscw_modern"), root=tmp_path, enabled=True)
    assert modern.maps()[0]["alias"] == "入口"
    assert MapSurvey(config.profile_data("classic_cn"), root=tmp_path).maps() == []
    assert modern._collect(first, 0)["world_xy"] == [30, 35]
    saved = survey.preview(key)["image"]
    rev, _, old = survey._store.read(key)
    survey.set_paused(key, True)
    assert collect(first)["reason"] == "paused"
    assert not survey._store.save(first, old, rev)
    survey.rebuild(key)
    assert survey.preview(key) is None and survey.maps()[0]["can_restore"]
    assert collect(first)["reason"] == "paused"
    survey.set_paused(key, False)
    assert collect(first)["offset"] == [0, 0]
    assert survey.preview(key)["origin"] == [0, 0]
    survey.restore(key)
    assert np.array_equal(survey.preview(key)["image"], saved)
    assert not survey.maps()[0]["can_restore"] and survey.maps()[0]["alias"] == "入口"
    with pytest.raises(ValueError):
        survey.set_alias(key, "A"*41)
    with pytest.raises(ValueError):
        survey.rebuild("../")
    with pytest.raises(ValueError):
        survey.restore(key)


def test_packet_is_small_scoped_and_does_not_include_original_markers(tmp_path, profile):
    sample = observation(np.full((80, 140, 3), 36, np.uint8))
    payload = json.loads(json.dumps(encode_observation("mscw", sample)))
    cfg = profile["vision"]["minimap"]["mosaic"]
    result = decode_observation("mscw", payload, cfg)
    assert np.array_equal(result.mask, sample.mask)
    assert not result.image[result.mask].any()
    assert np.array_equal(result.image[~result.mask], sample.image[~result.mask])
    for item in [dict(client="classic_cn"), dict(title="x"), dict(size=[1, 1]),
                 dict(player=[float("nan"), 0]), dict(size=[5000, 5000]), dict(map_id="abc")]:
        with pytest.raises(ValueError):
            decode_observation("mscw", dict(payload, **item), cfg)


def test_first_two_native_frames_then_handoff_and_stale_status(tmp_path, profile):
    instant = [10.]
    survey = MapSurvey(profile, root=tmp_path, clock=lambda: instant[0])
    frame = native()
    untouched = frame.copy()
    survey.submit(frame)
    assert survey._thread is None and not survey.maps()
    survey.set_enabled(True)
    try:
        survey.submit(frame)
        wait_for(lambda: survey.status()["reason"] == "busy")
        survey.submit(frame)
        assert not survey.maps()  # throttled
        instant[0] += 1
        survey.submit(frame)
        wait_for(lambda: survey.status()["reason"] == "ok")
        key = survey.status()["map_id"]
        sample = MapObserver(profile).read(frame)
        assert key == sample.map_id
        assert np.array_equal(frame, untouched)
        assert not survey.preview(key)["image"][sample.mask].any()
        mapper = PreviewMapper("mscw_classic", True, clock=lambda: instant[0])
        packet = mapper.sample(frame)
        assert mapper.sample(frame) is None
        instant[0] += 1
        survey.submit(packet=packet)
        wait_for(lambda: survey.status().get("confidence", 0) > 0.99)
        assert survey.status()["offset"] == [0, 0]
        instant[0] += 6
        assert survey.status()["reason"] == "waiting"
        assert survey.preview(key)["world_xy"] is None
        survey.submit(packet={"error": True})
        wait_for(lambda: survey.status()["reason"] == "error")
        survey.set_enabled(False)
        survey.submit(packet=packet)
        assert survey.status()["reason"] == "off"
    finally:
        survey.close()
    assert not survey._thread.is_alive()


def test_background_collection_with_concurrent_ui_edit_and_reopen(tmp_path, profile):
    instant = [20.]
    service = MapSurvey(profile, root=tmp_path, enabled=True, clock=lambda: instant[0])
    image = np.random.default_rng(42).integers(0, 128, (80, 140, 3), np.uint8)
    sample = observation(image)
    key = sample.map_id
    packet = encode_observation("mscw", sample)

    def advance(reason):
        instant[0] += 1
        service.submit(packet=packet)
        wait_for(lambda: service.status()["reason"] == reason)

    try:
        advance("busy")
        advance("ok")
        first = service.preview(key)["image"]
        service.set_alias(key, "入口")
        service.set_paused(key, True)
        advance("busy")
        advance("paused")
        assert service.maps()[0]["paused"]
        service.rebuild(key)
        service.set_paused(key, False)
        packet = encode_observation("mscw", observation(image, (83, 45)))
        advance("busy")
        advance("ok")
        assert not np.array_equal(first, service.preview(key)["image"])
        service.restore(key)
    finally:
        service.close()
    wait_for(lambda: not service._thread.is_alive())
    reopened = MapSurvey(profile, root=tmp_path, enabled=True)
    assert reopened.maps()[0]["alias"] == "入口"
    assert np.array_equal(first, reopened.preview(key)["image"])
    assert not list((tmp_path / "config/maps/survey").glob("*-wal"))


def test_worker_extracts_before_resize_and_yields_under_load(profile, monkeypatch):
    monkeypatch.setenv("MAPLEAP_MAPPING_PROFILE", "mscw_classic")
    monkeypatch.setenv("MAPLEAP_MAPPING", "1")
    frame = native()
    packets = []
    obs = PatrolObserver(emit=packets.append, preview_interval=0.01, encoder=lambda _: "encoded")
    obs.start()
    try:
        def preview(level):
            packets.clear()
            obs.decision({"frame": 5, "timing": {"load_level": level}}, frame)
            wait_for(lambda: any(m["kind"] == "preview" for m in packets))
            return next(m for m in packets if m["kind"] == "preview")
        assert "map_sample" not in preview(1)
        assert obs._handle_line(b"mapping_off") and "map_sample" not in preview(0)
        assert obs._handle_line(b"mapping_on")
        sample = preview(0)["map_sample"]
        assert sample["map_id"] == MapObserver(profile).read(frame).map_id
        assert obs._handle_line(b"ping") and obs.stop_reason() is None
    finally:
        obs.close()


@pytest.mark.parametrize("name", ["mscw_classic", "mscw_modern", "classic_cn"])
def test_map_manager_and_menu_share_toggle_and_client(console, qapp, name, monkeypatch, tmp_path):
    monkeypatch.setattr("src.core.map_survey.get_runtime_root", lambda: str(tmp_path))
    win = console(name, remember=True)
    assert win.collect_maps.isChecked() and win.maps_action.isEnabled()
    win.maps_action.trigger()
    _flush(qapp)
    dialog = win._map_dialog
    assert dialog.isVisible() and dialog.auto_collect.isChecked()
    dialog.auto_collect.click()
    assert not win.map_survey.enabled and not win.collect_maps.isChecked()
    assert not QtCore.QSettings().value("patrol/collect_maps", True, type=bool)
    win.collect_maps.trigger()
    assert dialog.auto_collect.isChecked()
    win.appearance.set_mode("dark")
    win.appearance.set_skin("pixel")
    _flush(qapp)
    assert not win.transport.busy and not win.source
    dialog.close()
    _flush(qapp)
