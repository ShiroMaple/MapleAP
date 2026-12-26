"""Tests for classic_cn HUD recognition, profile configuration, and fail-safe degradation.

No game launch, capture, input simulation, or GUI execution is performed.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import re
import threading
import time

import cv2
import numpy as np
import pytest
import yaml

from src.vision import classic_hud, stat_checker
from tools.patrol_platform import _validate_capture_size

ROOT = Path(__file__).resolve().parents[1]
# Keep the external sample name out of the public fixture.
SAMPLE_NAME_DIGEST = "ba10484c94be6ae321f00c630fc18246258a90f66db1d7b432ae1fc6e20c39c8"
PROFILE_PATH = ROOT / "config/profiles/classic_cn.yaml"
MSCW_PROFILE_PATH = ROOT / "config/profiles/mscw.yaml"
SAMPLE_PATH = ROOT / "build/qa/classic_cn.png"

EMPTY_HUD = {
    "job_text": "",
    "job": "",
    "name": "",
    "level": None,
    "hp": None,
    "mp": None,
    "hp_now": None,
    "hp_max": None,
    "mp_now": None,
    "mp_max": None,
    "map_name": "",
    "marker": None,
}


def _profile() -> dict:
    return yaml.safe_load(PROFILE_PATH.read_text(encoding="utf-8"))


def _draw_bordered_bar(frame: np.ndarray, box: list[int], fill_ratio: float, bgr: tuple[int, int, int]) -> None:
    x, y, w, h = box
    frame[y - 2 : y + h + 2, x - 2 : x + w + 2] = (0, 0, 0)
    frame[y - 1 : y + h + 1, x - 1 : x + w + 1] = (255, 255, 255)
    frame[y : y + h, x : x + w] = (183, 183, 183)
    fill_w = int(round(w * fill_ratio))
    if fill_w > 0:
        frame[y : y + h, x : x + fill_w] = bgr


def _make_synthetic_client(profile: dict, *, hp_ratio: float = 0.75, mp_ratio: float = 0.50) -> np.ndarray:
    w, h = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    frame = np.full((h, w, 3), 25, dtype=np.uint8)
    id_cfg = profile["vision"]["player_identity"]
    bars = profile["vision"]["health_bar"]
    mm = profile["vision"]["minimap"]

    # Dark HUD status bar with crisp bright glyph strokes (no hardcoded name).
    jx, jy, jw, jh = id_cfg["job_box"]
    nx, ny, nw, nh = id_cfg["name_box"]
    frame[jy : jy + jh, jx : jx + jw] = (75, 70, 62)
    frame[ny : ny + nh, nx : nx + nw] = (68, 63, 54)
    cv2.rectangle(frame, (jx + 6, jy + 3), (jx + 28, jy + 12), (245, 245, 245), -1)
    cv2.rectangle(frame, (nx + 6, ny + 3), (nx + 42, ny + 13), (245, 245, 245), -1)

    # Orange level badge with centered white stroke pixels.
    lx, ly, lw, lh = id_cfg["level_box"]
    frame[ly + 5 : ly + 19, lx + 6 : lx + 28] = (12, 130, 245)  # BGR orange
    frame[ly + 8 : ly + 16, lx + 12 : lx + 22] = (255, 255, 255)

    # Bordered HP/MP/EXP bars and white text strip ink pixels.
    _draw_bordered_bar(frame, bars["hp_box_px"], hp_ratio, (10, 15, 235))
    _draw_bordered_bar(frame, bars["mp_box_px"], mp_ratio, (240, 135, 0))
    _draw_bordered_bar(frame, bars["exp_box_px"], 0.15, (0, 230, 215))

    # Minimap title + bordered inner canvas + single bright yellow diamond marker.
    tx, ty, tw, th = mm["map_title"]["box"]
    frame[ty : ty + th, tx : tx + tw] = (204, 187, 153)
    cv2.rectangle(frame, (tx + 8, ty + 6), (tx + 46, ty + 16), (255, 255, 255), -1)

    mx, my, mw, mh = mm["manual_bounds"]
    frame[my - 1 : my + mh + 1, mx - 1 : mx + mw + 1] = (255, 255, 255)
    frame[my : my + mh, mx : mx + mw] = (42, 46, 52)
    # Bright yellow 4x4 marker centered at (50, 40) inside the canvas.
    frame[my + 38 : my + 42, mx + 48 : mx + 52] = (0, 255, 255)
    return frame


def test_classic_cn_profile_contract_and_isolation():
    profile = _profile()
    mscw = yaml.safe_load(MSCW_PROFILE_PATH.read_text(encoding="utf-8"))

    # Preserves target process and window identifiers.
    win = profile["window"]
    assert win["title"] == "冒险岛怀旧服"
    assert win["process"] == "Maplestory_Classic"
    assert win["width"] == 1366
    assert win["height"] == 768

    # Exposes native capture size for patrol_platform while keeping uncalibrated patrol off.
    assert profile["vision"]["detection"]["mob_appearance"]["frame_size"] == [1366, 768]
    sp = profile["navigation"]["single_platform"]
    assert sp["enabled"] is False
    assert sp["capture_sizes"]["windows"] == [[1366, 768]]
    assert sp["capture_sizes"]["win32"] == [[1366, 768]]
    _validate_capture_size(1366, 768, profile, "win32")
    with pytest.raises(ValueError, match="Unsupported"):
        _validate_capture_size(1365, 768, profile, "win32")

    # Updated CN-specific coordinates independent from mscw_classic.
    assert profile["vision"]["minimap"]["manual_bounds"] == [6, 72, 144, 118]
    assert profile["vision"]["health_bar"]["hp_box_px"] == [466, 747, 165, 16]
    assert profile["vision"]["health_bar"]["mp_box_px"] == [634, 747, 165, 16]
    assert profile["vision"]["health_bar"]["exp_box_px"] == [810, 747, 165, 16]
    assert profile["vision"]["player_identity"]["job_box"] != mscw["vision"]["player_identity"]["job_box"]
    assert profile["vision"]["player_identity"]["job_labels"]["thief"] == "飞侠"
    assert mscw["vision"]["player_identity"]["job_labels"]["thief"] == "Thief"

    # Never hardcode the sample character name in production code or profile config.
    for path in (PROFILE_PATH, ROOT / "src/vision/classic_hud.py"):
        words = re.findall(r"\w+", path.read_text(encoding="utf-8"))
        assert all(sha256(word.encode()).hexdigest() != SAMPLE_NAME_DIGEST for word in words)


@pytest.mark.skipif(not SAMPLE_PATH.is_file(), reason="Sample screenshot build/qa/classic_cn.png not present")
def test_read_classic_hud_real_screenshot_full_and_client():
    profile = _profile()
    full = cv2.imread(str(SAMPLE_PATH))
    assert full is not None and full.shape == (800, 1368, 3)
    ox, oy = profile["vision"]["player_identity"]["client_offset"]
    cw, ch = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    client = full[oy : oy + ch, ox : ox + cw]

    res_full = classic_hud.read_classic_hud(full, profile)
    res_client = classic_hud.read_classic_hud(client, profile)
    assert res_full == res_client

    assert res_full["job_text"] == "飞侠"
    assert res_full["job"] == "thief"
    assert sha256(res_full["name"].encode()).hexdigest() == SAMPLE_NAME_DIGEST
    assert res_full["level"] == 13
    assert res_full["hp_now"] == 458
    assert res_full["hp_max"] == 466
    assert res_full["hp"] == pytest.approx(458.0 * 100.0 / 466.0, abs=1.0)
    assert res_full["mp_now"] == 261
    assert res_full["mp_max"] == 261
    assert res_full["mp"] == pytest.approx(100.0, abs=0.5)
    assert "金银岛" in res_full["map_name"]
    assert "射手训练场 I" in res_full["map_name"]
    assert isinstance(res_full["marker"], tuple) and len(res_full["marker"]) == 2
    mx, my = res_full["marker"]
    assert isinstance(mx, int) and isinstance(my, int)
    mm_w, mm_h = profile["vision"]["minimap"]["manual_bounds"][2:]
    assert 0 <= mx < mm_w and 0 <= my < mm_h
    assert abs(mx - 102) <= 1 and abs(my - 80) <= 1


@pytest.mark.skipif(not SAMPLE_PATH.is_file(), reason="Sample screenshot build/qa/classic_cn.png not present")
def test_masked_bottom_hud_never_borrows_world_nameplates_or_chat():
    profile = _profile()
    full = cv2.imread(str(SAMPLE_PATH))
    ox, oy = profile["vision"]["player_identity"]["client_offset"]
    cw, ch = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    client = full[oy : oy + ch, ox : ox + cw].copy()

    # Erase only bottom HUD regions while leaving all world-space names and chat intact.
    for box_key in ("job_box", "name_box", "level_box"):
        x, y, w, h = profile["vision"]["player_identity"][box_key]
        client[y : y + h, x : x + w] = 0
    for bar_key in ("hp_box_px", "mp_box_px", "exp_box_px", "text_strip_box_px"):
        x, y, w, h = profile["vision"]["health_bar"][bar_key]
        client[y - 2 : y + h + 2, x - 2 : x + w + 2] = 0
    wx, wy, ww, wh = profile["vision"]["minimap"]["widget_bounds"]
    client[wy : wy + wh, wx : wx + ww] = 0

    assert classic_hud.read_classic_hud(client, profile) == EMPTY_HUD


def test_invalid_inputs_and_wrong_dimensions_return_empty():
    profile = _profile()
    assert classic_hud.read_classic_hud(None, profile) == EMPTY_HUD
    assert classic_hud.read_classic_hud(np.zeros((768, 1366), dtype=np.uint8), profile) == EMPTY_HUD
    assert classic_hud.read_classic_hud(np.zeros((768, 1366, 4), dtype=np.uint8), profile) == EMPTY_HUD
    assert classic_hud.read_classic_hud(np.zeros((720, 1280, 3), dtype=np.uint8), profile) == EMPTY_HUD
    assert classic_hud.read_classic_hud(np.zeros((768, 1365, 3), dtype=np.uint8), profile) == EMPTY_HUD
    assert classic_hud.read_classic_hud(np.zeros((768, 1366, 3), dtype=np.uint8), {}) == EMPTY_HUD
    assert classic_hud.read_classic_hud(np.zeros((768, 1366, 3), dtype=np.uint8), profile) == EMPTY_HUD
    assert classic_hud.read_classic_hud(np.full((768, 1366, 3), 255, dtype=np.uint8), profile) == EMPTY_HUD


def test_offline_ocr_serialization_dynamic_names_and_guards(monkeypatch):
    profile = _profile()
    frame = _make_synthetic_client(profile, hp_ratio=0.60, mp_ratio=0.40)

    state = {"active": 0, "max_active": 0, "calls": 0, "lock_held": True}
    guard = threading.Lock()
    poly = [[0, 0], [40, 0], [40, 16], [0, 16]]

    responses = [
        ([[poly, "战士", 0.99]], 0.01),
        ([[poly, "HeroCN_9", 0.97]], 0.01),
        ([[poly, "7", 0.98]], 0.01),
        (
            [
                ([[0, 0], [300, 0], [300, 20], [0, 20]], "HP [120/200]", 0.99),
                ([[520, 0], [820, 0], [820, 20], [520, 20]], "MP [40/100]", 0.99),
            ],
            0.01,
        ),
        ([[poly, "明珠港", 0.95]], 0.01),
    ]

    def _fake_engine(_img, **_kw):
        acquired = stat_checker._OCR_LOCK.acquire(blocking=False)
        if acquired:
            state["lock_held"] = False
            stat_checker._OCR_LOCK.release()
        with guard:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
            idx = state["calls"] % len(responses)
            state["calls"] += 1
        time.sleep(0.01)
        with guard:
            state["active"] -= 1
        return responses[idx]

    monkeypatch.setattr(stat_checker, "_get_ocr_engine", lambda: _fake_engine)

    # Deterministic single-threaded read verifies every field comes from OCR/pixels, not constants.
    first = classic_hud.read_classic_hud(frame, profile)
    assert first["job_text"] == "战士"
    assert first["job"] == "warrior"
    assert first["name"] == "HeroCN_9"
    assert first["level"] == 7
    assert first["hp"] == pytest.approx(60.0, abs=1.0)
    assert first["mp"] == pytest.approx(40.0, abs=1.0)
    assert first["hp_now"] == 120 and first["hp_max"] == 200
    assert first["mp_now"] == 40 and first["mp_max"] == 100
    assert first["map_name"] == "明珠港"
    assert first["marker"] == (50, 40)

    # Concurrent invocations must serialize cleanly via stat_checker._OCR_LOCK.
    with ThreadPoolExecutor(max_workers=2) as pool:
        conc_a, conc_b = list(pool.map(lambda _: classic_hud.read_classic_hud(frame, profile), range(2)))

    assert state["lock_held"] is True
    assert state["max_active"] == 1
    assert conc_a["marker"] == (50, 40)
    assert conc_b["marker"] == (50, 40)


def test_offline_edge_cases_degradation_and_ambiguity(monkeypatch):
    profile = _profile()
    frame = _make_synthetic_client(profile, hp_ratio=0.0, mp_ratio=1.0)

    # 1. OCR runtime failure keeps valid pixel bars (including genuine 0.0% empty HP) and marker.
    def _boom():
        raise RuntimeError("ocr runtime missing")

    monkeypatch.setattr(stat_checker, "_get_ocr_engine", _boom)
    degraded = classic_hud.read_classic_hud(frame, profile)
    assert degraded["job_text"] == ""
    assert degraded["job"] == ""
    assert degraded["name"] == ""
    assert degraded["level"] is None
    assert degraded["map_name"] == ""
    assert degraded["hp"] == 0.0
    assert degraded["mp"] == 100.0
    assert degraded["hp_now"] is None and degraded["hp_max"] is None
    assert degraded["marker"] == (50, 40)

    # 2. Ambiguous dual yellow dots and terrain-colored yellow-brown pixels yield marker=None.
    mx, my, _, _ = profile["vision"]["minimap"]["manual_bounds"]
    ambig = frame.copy()
    ambig[my + 20 : my + 24, mx + 20 : mx + 24] = (0, 255, 255)
    assert classic_hud.read_classic_hud(ambig, profile)["marker"] is None

    terrain_only = frame.copy()
    terrain_only[my + 38 : my + 42, mx + 48 : mx + 52] = (42, 46, 52)
    terrain_only[my + 30 : my + 34, mx + 30 : mx + 34] = (60, 175, 200)  # HSV ~ (22, 179, 200)
    assert classic_hud.read_classic_hud(terrain_only, profile)["marker"] is None

    # 3. Unknown job text, invalid name chars, out-of-range level, and mismatched bar OCR are rejected.
    poly = [[0, 0], [40, 0], [40, 16], [0, 16]]
    bad_responses = iter(
        [
            ([[poly, "未知职业", 0.99]], 0.01),
            ([[poly, "bad name!", 0.99]], 0.01),
            ([[poly, "999", 0.99]], 0.01),
            (
                [
                    ([[0, 0], [300, 0], [300, 20], [0, 20]], "HP [200/200]", 0.99),
                    ([[520, 0], [820, 0], [820, 20], [520, 20]], "MP [10/100]", 0.99),
                ],
                0.01,
            ),
            ([[poly, "低置信度", 0.30]], 0.01),
        ]
    )
    monkeypatch.setattr(stat_checker, "_get_ocr_engine", lambda: (lambda _img, **_kw: next(bad_responses)))
    bad = classic_hud.read_classic_hud(frame, profile)
    assert bad["job_text"] == "未知职业"
    assert bad["job"] == ""
    assert bad["name"] == ""
    assert bad["level"] is None
    assert bad["hp"] == 0.0 and bad["hp_now"] is None and bad["hp_max"] is None
    assert bad["mp"] == 100.0 and bad["mp_now"] is None and bad["mp_max"] is None
    assert bad["map_name"] == ""


def test_offline_name_trailing_artifact_trim_and_cjk_name(monkeypatch):
    profile = _profile()
    frame = _make_synthetic_client(profile)
    nx, ny, nw, nh = profile["vision"]["player_identity"]["name_box"]
    # Draw a separated cursor/icon artifact far right inside name_box.
    frame[ny + 4 : ny + 12, nx + nw - 12 : nx + nw - 6] = (255, 255, 255)

    captured_widths: list[int] = []
    poly = [[0, 0], [40, 0], [40, 16], [0, 16]]

    def _fake_engine(img, **_kw):
        captured_widths.append(img.shape[1])
        idx = len(captured_widths)
        if idx == 2:
            return ([[poly, "青风", 0.96]], 0.01)
        return ([], 0.01)

    monkeypatch.setattr(stat_checker, "_get_ocr_engine", lambda: _fake_engine)
    res = classic_hud.read_classic_hud(frame, profile)
    assert res["name"] == "青风"
    # Second OCR call (name_box) must be trimmed well below the full 220px * 4x width.
    assert captured_widths[1] < 300
