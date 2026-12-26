"""Offline tests for src.gui.template_sources."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.gui import template_sources as ts
from src.gui.template_sources import FILE_FILTER, MediaSource, discover_sources


def _write_img(path: Path, color: tuple[int, ...], ext: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    channels = len(color)
    img = np.full((16, 20, channels), color, dtype=np.uint8)
    ok, buf = cv2.imencode(ext or path.suffix, img)
    assert ok
    path.write_bytes(buf.tobytes())
    return path


def _write_video(path: Path, colors: list[tuple[int, int, int]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if path.suffix.lower() == ".mp4" else "MJPG"))
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (32, 24))
    assert writer.isOpened()
    try:
        for color in colors:
            writer.write(np.full((24, 32, 3), color, dtype=np.uint8))
    finally:
        writer.release()
    return path


def test_file_filter() -> None:
    assert ";;" in FILE_FILTER
    for token in ("*.png", "*.jpg", "*.mp4", "*.avi"):
        assert token in FILE_FILTER


def test_discover_default_roots_skips_packaging_and_orders_newest_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ts, "get_runtime_root", lambda: str(tmp_path))

    gui_run = tmp_path / "build" / "v015" / "gui" / "assassin" / "record_20261201"
    _write_img(gui_run / "1.jpg", (10, 20, 30))
    _write_img(gui_run / "final.jpg", (40, 50, 60))
    (gui_run / "trial.json").write_text("{broken json", encoding="utf-8")

    old_trial = tmp_path / "build" / "legacy_trial"
    _write_img(old_trial / "startup.jpg", (0, 0, 255))
    (old_trial / "run.log").write_text("ignored", encoding="utf-8")

    shot_dir = tmp_path / "screenshots"
    _write_img(shot_dir / "shot.png", (0, 255, 0))

    cap_dir = tmp_path / "captures" / "mobs" / "classic_cn" / "sess" / "frames"
    _write_img(cap_dir / "00000.png", (255, 0, 0))

    root_capture = _write_img(tmp_path / "capture-20261201-120000.png", (1, 2, 3))
    _write_img(tmp_path / "unrelated.png", (4, 5, 6))

    # Packaging / app bundle directories must be ignored.
    _write_img(tmp_path / "build" / "macos" / "Debug" / "MSAP Debug.app" / "Contents" / "icon.png", (9, 9, 9))
    _write_img(tmp_path / "build" / "msap" / "temp.png", (9, 9, 9))
    _write_img(tmp_path / "build" / "masp_buffer" / "temp.png", (9, 9, 9))
    _write_img(tmp_path / "build" / "pyinstaller" / "temp.png", (9, 9, 9))
    (tmp_path / "build" / "empty_dir").mkdir(parents=True)

    # Set distinct mtimes from oldest to newest.
    ordered = [old_trial, shot_dir, cap_dir, root_capture, gui_run]
    for idx, p in enumerate(ordered, start=1):
        ts_sec = 1_700_000_000 + idx * 100
        os.utime(p, (ts_sec, ts_sec))

    assert discover_sources() == list(reversed(ordered))
    assert discover_sources([]) == []


def test_discover_symlink_loop_broken_links_and_explicit_media(tmp_path: Path) -> None:
    scan = tmp_path / "scan"
    seq = scan / "序列目录"
    _write_img(seq / "1.png", (1, 2, 3))
    vid = _write_video(scan / "视频目录" / "测试片段.avi", [(0, 0, 200), (0, 200, 0)])
    ext_img = _write_img(tmp_path / "external" / "单图.png", (10, 20, 30, 128))
    empty = scan / "empty"
    empty.mkdir()

    # Broken symlink, symlink cycle, and duplicate symlink to same directory.
    try:
        (seq / "broken.png").symlink_to(tmp_path / "does_not_exist.png")
    except OSError:
        pytest.skip("No permission to create symbolic links")
    (seq / "loop").symlink_to(scan)
    (scan / "dup_seq").symlink_to(seq)
    (scan / "capture-broken.png").symlink_to(tmp_path / "missing.png")

    found = discover_sources([tmp_path / "nonexistent", empty, seq, seq, vid, ext_img, scan])
    assert set(found) == {seq, vid, ext_img}


def test_sparse_sequence_and_broken_trial_json(tmp_path: Path) -> None:
    seq = tmp_path / "稀疏帧_测试"
    _write_img(seq / "1.jpg", (10, 0, 0))
    _write_img(seq / "2.jpg", (20, 0, 0))
    _write_img(seq / "10.jpg", (100, 0, 0))
    _write_img(seq / "100.jpg", (200, 0, 0))
    _write_img(seq / "final.jpg", (250, 0, 0))
    (seq / "trial.json").write_text("{{{not valid", encoding="utf-8")
    (seq / "notes.txt").write_text("ignore me", encoding="utf-8")

    assert discover_sources([seq / "trial.json"]) == [seq]
    with MediaSource(seq / "trial.json") as src:
        assert src.count == 5
        assert [src.label(i) for i in range(src.count)] == ["1.jpg", "2.jpg", "10.jpg", "100.jpg", "final.jpg"]
        first = src.read(0)
        tenth = src.read(2)
        assert first.dtype == np.uint8 and first.shape == (16, 20, 3)
        assert int(first[0, 0, 0]) < int(tenth[0, 0, 0])
        with pytest.raises(ValueError):
            src.read(-1)
        with pytest.raises(ValueError):
            src.read(5)
        with pytest.raises(ValueError):
            src.label(True)  # type: ignore[arg-type]


def test_external_image_bgra_grayscale_and_chinese_path(tmp_path: Path) -> None:
    bgra_path = _write_img(tmp_path / "中文路径" / "透明图.png", (10, 20, 30, 128))
    with MediaSource(bgra_path) as src:
        assert src.count == 1
        assert src.label(0) == "透明图.png"
        frame = src.read(0)
        assert frame.dtype == np.uint8 and frame.shape == (16, 20, 4)
        assert tuple(int(v) for v in frame[0, 0]) == (10, 20, 30, 128)

    gray_path = tmp_path / "灰度.png"
    ok, buf = cv2.imencode(".png", np.full((8, 10), 77, dtype=np.uint8))
    assert ok
    gray_path.write_bytes(buf.tobytes())
    with MediaSource(gray_path) as src:
        frame = src.read(0)
        assert frame.dtype == np.uint8 and frame.shape == (8, 10, 3)
        assert tuple(int(v) for v in frame[0, 0]) == (77, 77, 77)


def test_video_source_chinese_path_read_seek_and_close(tmp_path: Path) -> None:
    vid_path = _write_video(
        tmp_path / "录像" / "测试.avi",
        [(0, 0, 255), (0, 255, 0), (255, 0, 0), (200, 200, 200)],
    )
    src = MediaSource(vid_path)
    assert src.count == 4
    assert src.label(0) == "#1"
    assert src.label(3) == "#4"

    f0 = src.read(0)
    f2 = src.read(2)
    f1 = src.read(1)
    assert f0.dtype == np.uint8 and f0.shape == (24, 32, 3)
    assert int(f0[0, 0, 2]) > 180 and int(f0[0, 0, 0]) < 60
    assert int(f2[0, 0, 0]) > 180 and int(f2[0, 0, 2]) < 60
    assert int(f1[0, 0, 1]) > 180

    src.close()
    src.close()  # idempotent
    with pytest.raises(ValueError):
        src.read(0)


def test_corrupt_empty_missing_and_unsupported_sources(tmp_path: Path) -> None:
    bad_img = tmp_path / "bad.jpg"
    bad_img.write_bytes(b"not an image")
    empty_img = tmp_path / "empty.png"
    empty_img.write_bytes(b"")
    bad_vid = tmp_path / "bad.mp4"
    bad_vid.write_bytes(b"not a video")
    txt = tmp_path / "readme.txt"
    txt.write_text("hi", encoding="utf-8")
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()

    # Discovery should never crash on corrupt or empty inputs.
    assert set(discover_sources([bad_img, empty_img, bad_vid, txt, empty_dir])) == {bad_img, empty_img, bad_vid}

    with MediaSource(bad_img) as src:
        with pytest.raises(ValueError):
            src.read(0)
    with MediaSource(empty_img) as src:
        with pytest.raises(ValueError):
            src.read(0)
    with pytest.raises(ValueError):
        MediaSource(bad_vid)
    with pytest.raises(ValueError):
        MediaSource(txt)
    with pytest.raises(ValueError):
        MediaSource(empty_dir)
    with pytest.raises(OSError):
        MediaSource(tmp_path / "missing.png")

    mixed_dir = tmp_path / "mixed"
    _write_img(mixed_dir / "1.png", (5, 15, 25))
    (mixed_dir / "2.png").write_bytes(b"corrupt")
    with MediaSource(mixed_dir) as src:
        assert src.count == 2
        assert src.read(0).shape == (16, 20, 3)
        with pytest.raises(ValueError):
            src.read(1)
