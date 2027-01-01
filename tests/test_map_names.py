"""Offline local map names, independent of patrol identification and keyboard layout."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
from threading import Event, current_thread
import time

import cv2
import numpy as np
import pytest

from src.core.config import config
from src.core.map_survey import MapSurvey
from src.vision import map_title_ocr as titles, stat_checker
from src.vision.map_observation import MapObservation, MapObserver
from src.vision.stat_checker import OcrTextBox

KEY = "b" * 64


def _strip(profile):
    _, _, w, h = profile["vision"]["minimap"]["map_title"]["box"]
    roi = np.zeros((h, w, 3), np.uint8)
    roi[5:11, 4:28:2] = 255
    roi[20:28, 4:44:2] = 255
    return roi


def _sample(profile):
    image = np.random.default_rng(73).integers(0, 135, (80, 140, 3), np.uint8)
    return MapObservation(KEY, image, np.zeros(image.shape[:2], bool), (30, 35), _strip(profile))


def _wait(service):
    limit = time.monotonic() + 5
    while not service.name_revision and time.monotonic() < limit:
        time.sleep(0.01)
    assert service.name_revision == 1
    return service.maps()[0]


def test_chinese_title_native_floor_and_uncertain_lines(monkeypatch):
    profile = config.profile_data("classic_cn")
    crop = _strip(profile)
    boxes = [OcrTextBox("射手训练场！", .94, 20, 55, 130, 74),
             OcrTextBox("金银岛", .93, 20, 25, 80, 40)]
    monkeypatch.setattr(stat_checker, "run_ocr_on_frame", lambda _: boxes)
    assert titles.read_archive_title(crop, profile) == "金银岛 · 射手训练场 I"
    crop[25, 42] = 0
    assert titles.read_archive_title(crop, profile) == "金银岛 · 射手训练场！"
    bottom = boxes.pop(0)
    assert titles.read_archive_title(crop, profile) is None  # area alone is incomplete
    boxes.insert(0, bottom)
    for score in (.10, float("nan")):
        boxes[0] = OcrTextBox("不确定", score, 20, 55, 130, 74)
        assert titles.read_archive_title(crop, profile) is None


def test_english_title_order_and_narrow_widget(monkeypatch):
    profile = config.profile_data("mscw_modern")
    cfg = profile["vision"]["minimap"]["map_title"]
    path = Path(__file__).parent / "fixtures/minimap/mscw_classic_sunset_sky.png"
    frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    crop, _ = titles._extract_title_roi(frame, cfg)
    assert crop.shape[1] < cfg["box"][2]

    def recognize(image):
        assert image.shape[1] == (crop.shape[1] + 2 * cfg["pad_px"]) * cfg["ocr_scale"]
        return [OcrTextBox("Sky", .93, 152, 70, 290, 130),
                OcrTextBox("Sunset", .97, 20, 71, 152, 131),
                OcrTextBox("Victoria Road", .98, 20, 20, 320, 72)]

    monkeypatch.setattr(stat_checker, "run_ocr_on_frame", recognize)
    assert titles.read_archive_title(crop, profile) == "Victoria Road · Sunset Sky"
    monkeypatch.setattr(stat_checker, "run_ocr_on_frame", lambda _: pytest.fail("Unexpected OCR"))
    for invalid in (None, crop[:-1], frame, crop[:, :, 0], np.zeros_like(crop), np.full_like(crop, 255)):
        assert titles.read_archive_title(invalid, profile) is None
    assert titles.read_archive_title(crop, dict(profile, game_language="zh_CN")) is None
    assert titles.read_archive_title(crop, dict(profile, game_version="classic_cn")) is None
    assert titles.read_archive_title(crop, config.profile_data("classic_cn")) is None


@pytest.mark.parametrize("profile_name", ["mscw_classic", "mscw_modern"])
def test_subway_area_suffix_in_archived_english_titles(monkeypatch, profile_name):
    profile = config.profile_data(profile_name)
    crop = _strip(profile)
    boxes = [OcrTextBox("Kerning City Subway", .998, 20, 24, 330, 70)]
    monkeypatch.setattr(stat_checker, "run_ocr_on_frame", lambda _: boxes)

    def read(location, score=.966):
        boxes[1:] = [OcrTextBox(location, score, 20, 75, 300, 120)]
        return titles.read_archive_title(crop, profile)

    for area in range(1, 5):
        location = f"Line 1 <Area {area}>"
        assert read(location) == f"Kerning City Subway · {location}"
    assert read("Transfer Area") == "Kerning City Subway · Transfer Area"
    assert read("Line 1 <Area 4>", .70) is None
    for malformed in ("Line 1 <Area 4", "Line 1 Area 4>", "Line 1 <Area ?>", "Line 1 <br>"):
        assert read(malformed) is None


@pytest.mark.parametrize("fixture, expected", [
    ("sunset_sky", "Victoria Road · Sunset Sky"),
    ("window_screenshot", "Victoria Road · The Hill East of Henesys"),
])
def test_real_minimap_ocr_on_native_observation(fixture, expected):
    pytest.importorskip("rapidocr_onnxruntime")
    profile = config.profile_data("mscw_classic")
    path = Path(__file__).parent / "fixtures/minimap" / f"mscw_classic_{fixture}.png"
    frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    sample = MapObserver(profile).read(frame)
    assert sample is not None
    assert titles.read_archive_title(sample.title, profile) == expected


def test_new_map_names_once_off_thread_without_changing_alias_or_revision(tmp_path, monkeypatch):
    profile = config.profile_data("mscw_classic")
    sample = _sample(profile)
    service = MapSurvey(profile, root=tmp_path, enabled=True)
    started, release = Event(), Event()
    calls = []

    def read(strip, calibration):
        calls.append(current_thread())
        assert np.array_equal(strip, sample.title)
        assert calibration is profile
        started.set()
        assert release.wait(5)
        return "Shallow Passage · Forbidden Entrance"

    monkeypatch.setattr(titles, "read_archive_title", read)
    monkeypatch.setattr(service._store, "unnamed_title", lambda _: pytest.fail("Read back new title"))
    try:
        revision = service._collect(sample, 0)["revision"]
        assert started.wait(2) and calls[0] is not current_thread()
        assert service.maps()[0]["naming"]
        service.set_alias(KEY, "自定义")
        assert service._collect(sample, 0)["reason"] == "ok"
        assert service.maps()[0]["alias"] == "自定义"
        release.set()
        row = _wait(service)
        assert row["auto_name"] == "Shallow Passage · Forbidden Entrance"
        assert row["alias"] == "自定义" and not row["naming"]
        assert service._store.state(KEY) == (revision, False)
        assert service._store.route_snapshot(KEY)[2] == "自定义"
        service.set_alias(KEY, "")
        assert service._store.route_snapshot(KEY)[2] == row["auto_name"]
    finally:
        release.set()
        service.close()
    other = MapSurvey(config.profile_data("mscw_modern"), root=tmp_path, enabled=True)
    try:
        assert other.maps()[0]["auto_name"] == row["auto_name"]
        assert other._collect(sample, 0)["reason"] == "ok"
        assert _wait(other)["auto_name"] == row["auto_name"]
        assert len(calls) == 1
        assert MapSurvey(config.profile_data("classic_cn"), root=tmp_path).maps() == []
    finally:
        other.close()


def test_old_database_backfills_while_disabled_with_alias_and_marks_intact(tmp_path, monkeypatch):
    profile = config.profile_data("classic_cn")
    service = MapSurvey(profile, root=tmp_path, enabled=True)
    monkeypatch.setattr(service, "_request_name", lambda *args: False)
    assert service._collect(_sample(profile), 0)["reason"] == "ok"
    service.set_alias(KEY, "训练")
    service.set_paused(KEY, True)
    store = service._store
    _, canvas, _ = store.route_snapshot(KEY)
    store.save_route(KEY, canvas, "hero", "single", 0, {"marks": [1, 2]})
    before = store.state(KEY)
    service.close()
    with closing(sqlite3.connect(store.path)) as db:
        db.execute("DROP TABLE map_names")
    old = MapSurvey(profile, root=tmp_path)
    monkeypatch.setattr(titles, "read_archive_title", lambda *_: "金银岛 · 射手训练场 I")
    try:
        assert old._store.route_snapshot(KEY)[2] == "训练"
        assert old.maps()[0]["naming"]
        row = _wait(old)
        assert old.status() == {"reason": "off"} and old._thread is None
        assert row["auto_name"] == "金银岛 · 射手训练场 I"
        assert row["paused"] and row["alias"] == "训练"
        assert old._store.state(KEY) == before
        assert old._store.load_route(KEY, canvas, "hero", "single") == (1, {"marks": [1, 2]})
    finally:
        old.close()


def test_close_discards_late_ocr_and_unstarted_jobs(tmp_path, monkeypatch):
    from dataclasses import replace

    profile = config.profile_data("classic_cn")
    service = MapSurvey(profile, root=tmp_path, enabled=True)
    started, release = Event(), Event()
    calls = []

    def delayed(*_):
        calls.append(True)
        started.set()
        release.wait(5)
        return "迟到的名称"

    monkeypatch.setattr(titles, "read_archive_title", delayed)
    try:
        sample = _sample(profile)
        assert service._collect(sample, 0)["reason"] == "ok"
        assert started.wait(2)
        assert service._collect(replace(sample, map_id="c" * 64), 0)["reason"] == "ok"
        namer = service._namer
        service.close()
    finally:
        release.set()
    namer.join(3)
    assert not namer.is_alive() and calls == [True]
    assert all(not row["auto_name"] for row in service._store.maps())


def test_missing_engine_does_not_break_capture_or_retry_on_every_refresh(tmp_path, monkeypatch):
    profile = config.profile_data("classic_cn")
    calls = []

    def unavailable(*args):
        calls.append(True)
        raise RuntimeError("offline OCR unavailable")

    monkeypatch.setattr(titles, "read_archive_title", unavailable)
    service = MapSurvey(profile, root=tmp_path, enabled=True)
    try:
        sample = _sample(profile)
        assert service._collect(sample, 0)["reason"] == "ok"
        assert not _wait(service)["naming"]
        for _ in range(3):
            assert service._collect(sample, 0)["reason"] == "ok"
            assert not service.maps()[0]["auto_name"]
        assert calls == [True] and service.preview(KEY) is not None
    finally:
        service.close()
