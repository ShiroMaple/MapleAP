"""Offline tests for classic_cn main-screen player nameplate localization.

No game launch, capture, input simulation, GUI execution, or per-frame OCR is used.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.vision import stat_checker
from src.vision.classic_player import ClassicPlayerLocator, PlayerPosition

ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = ROOT / "config/profiles/classic_cn.yaml"
MSCW_PROFILE_PATH = ROOT / "config/profiles/mscw.yaml"
SAMPLE_PATH = Path(os.getenv("CN", str(ROOT / "build/qa/classic_cn.png")))

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.42
_FONT_THICKNESS = 1


def _profile() -> dict:
    return yaml.safe_load(PROFILE_PATH.read_text(encoding="utf-8"))


def _make_base_client(profile: dict, bg_bgr: tuple[int, int, int] = (32, 38, 42)) -> np.ndarray:
    cw, ch = profile["vision"]["player_identity"]["frame_size"]
    frame = np.full((ch, cw, 3), bg_bgr, dtype=np.uint8)
    nx, ny, nw, nh = profile["vision"]["player_identity"]["name_box"]
    frame[ny : ny + nh, nx : nx + nw] = (68, 63, 54)
    return frame


def _wrap_native_window(client: np.ndarray, profile: dict) -> np.ndarray:
    nw, nh = profile["vision"]["player_identity"]["native_window_size"]
    ox, oy = profile["vision"]["player_identity"]["client_offset"]
    ch, cw = client.shape[:2]
    full = np.full((nh, nw, 3), (48, 48, 48), dtype=np.uint8)
    full[oy : oy + ch, ox : ox + cw] = client
    return full


def _draw_name(
    frame: np.ndarray,
    text: str,
    x: int,
    y_top: int,
    *,
    color: tuple[int, int, int] = (255, 255, 255),
    pill_bg: tuple[int, int, int] | None = None,
    pill_pad_x: int = 4,
    pill_pad_y: int = 3,
    line_type: int = cv2.LINE_AA,
) -> tuple[int, int, int, int]:
    (tw, th), _ = cv2.getTextSize(text, _FONT, _FONT_SCALE, _FONT_THICKNESS)
    if pill_bg is not None:
        fh, fw = frame.shape[:2]
        px1 = max(0, x - pill_pad_x)
        py1 = max(0, y_top - pill_pad_y)
        px2 = min(fw, x + tw + pill_pad_x)
        py2 = min(fh, y_top + th + pill_pad_y + 1)
        frame[py1:py2, px1:px2] = pill_bg
    cv2.putText(frame, text, (x, y_top + th), _FONT, _FONT_SCALE, color, _FONT_THICKNESS, line_type)
    # getTextSize includes blank rows above the actual ink. The locator's
    # reference is the first glyph row, not the font's full bounding box.
    mask = np.zeros((th + 1, tw), np.uint8)
    cv2.putText(mask, text, (0, th), _FONT, _FONT_SCALE, 255, _FONT_THICKNESS, line_type)
    return (x, y_top + int(np.where(mask > 128)[0].min()), tw, th)


def _draw_hud_name(
    frame: np.ndarray,
    profile: dict,
    text: str,
    *,
    trailing_artifact: bool = False,
) -> tuple[int, int, int, int]:
    nx, ny, nw, nh = profile["vision"]["player_identity"]["name_box"]
    frame[ny : ny + nh, nx : nx + nw] = (68, 63, 54)
    box = _draw_name(frame, text, nx + 4, ny + 3, color=(248, 248, 248))
    if trailing_artifact:
        art_x = box[0] + box[2] + 20
        if art_x + 8 < nx + nw:
            frame[ny + 4 : ny + 12, art_x : art_x + 6] = (245, 245, 245)
    return box


def _expected_feet(box: tuple[int, int, int, int], profile: dict) -> tuple[int, int]:
    cp_cfg = profile["vision"]["classic_player"]
    x, y, w, _ = box
    fx = int(round(x + w * 0.5 + cp_cfg["feet_offset_x"]))
    fy = int(round(y + cp_cfg["feet_offset_y"]))
    return (fx, fy)


def test_classic_player_profile_contract_and_no_hardcoding():
    profile = _profile()
    mscw = yaml.safe_load(MSCW_PROFILE_PATH.read_text(encoding="utf-8"))

    assert "classic_player" in profile["vision"]
    assert "classic_player" not in mscw["vision"]

    cp_cfg = profile["vision"]["classic_player"]
    assert cp_cfg["playable_top_y"] < cp_cfg["playable_max_y"] <= profile["vision"]["player_identity"]["frame_size"][1]
    assert isinstance(cp_cfg["template_scales"], list) and len(cp_cfg["template_scales"]) >= 1
    assert 0.0 < cp_cfg["min_score"] <= 1.0
    assert 0.0 < cp_cfg["min_margin"] <= 1.0
    assert isinstance(cp_cfg["feet_offset_x"], (int, float))
    assert isinstance(cp_cfg["feet_offset_y"], (int, float))

    src_text = (ROOT / "src/vision/classic_player.py").read_text(encoding="utf-8")
    assert "locator.yaml" not in src_text
    assert "build/qa-v019" not in src_text
    assert "_run_ocr" not in src_text
    assert "stat_checker" not in src_text


@pytest.mark.skipif(not SAMPLE_PATH.is_file(), reason="Supply the original CN screenshot via CN")
def test_locate_real_screenshot_and_occluded_name():
    profile = _profile()
    full = cv2.imread(str(SAMPLE_PATH))
    assert full is not None

    nw, nh = profile["vision"]["player_identity"]["native_window_size"]
    cw, ch = profile["vision"]["player_identity"]["frame_size"]
    ox, oy = profile["vision"]["player_identity"]["client_offset"]
    if full.shape[:2] == (nh, nw):
        client = full[oy : oy + ch, ox : ox + cw]
        loc_full = ClassicPlayerLocator(full, profile)
        pos_full = loc_full.locate(full)
    else:
        assert full.shape[:2] == (ch, cw)
        client = full
        pos_full = None

    loc_client = ClassicPlayerLocator(client, profile)
    pos_client = loc_client.locate(client)
    assert isinstance(pos_client, PlayerPosition)
    assert type(pos_client.x) is int and type(pos_client.y) is int
    assert isinstance(pos_client.score, float)
    assert abs(pos_client.x - 737) <= 8
    assert abs(pos_client.y - 405) <= 6

    if pos_full is not None:
        assert isinstance(pos_full, PlayerPosition)
        assert (pos_full.x, pos_full.y) == (pos_client.x, pos_client.y)
        assert pos_full.score == pytest.approx(pos_client.score, abs=1e-6)

    # Masking out the main player's nameplate must not falsely match any other player/mob/chat.
    masked_black = client.copy()
    masked_black[410:430, 708:772] = 0
    assert loc_client.locate(masked_black) is None

    masked_gray = client.copy()
    masked_gray[410:430, 708:772] = (60, 60, 60)
    assert loc_client.locate(masked_gray) is None


def test_synthetic_locate_client_and_full_window_and_trailing_hud_artifacts():
    profile = _profile()
    startup = _make_base_client(profile)
    _draw_hud_name(startup, profile, "HeroCN", trailing_artifact=True)
    locator = ClassicPlayerLocator(startup, profile)

    # World frame with true nameplate, distractors, colored NPC/chat, and minimap dot.
    client = startup.copy()
    target_box = _draw_name(client, "HeroCN", 500, 300, color=(255, 255, 255), pill_bg=(55, 55, 55))
    _draw_name(client, "OtherPlr", 260, 260, color=(255, 255, 255), pill_bg=(55, 55, 55))
    _draw_name(client, "BlueSnail", 820, 340, color=(255, 255, 255), pill_bg=(55, 55, 55))
    _draw_name(client, "HeroCN", 320, 420, color=(0, 255, 255), pill_bg=(55, 55, 55))
    _draw_name(client, "P: HeroCN ok", 40, 620, color=(255, 255, 255), pill_bg=(40, 40, 40))

    pos_client = locator.locate(client)
    pos_full = locator.locate(_wrap_native_window(client, profile))
    assert isinstance(pos_client, PlayerPosition)
    assert pos_full == pos_client

    exp_x, exp_y = _expected_feet(target_box, profile)
    assert abs(pos_client.x - exp_x) <= 2
    assert abs(pos_client.y - exp_y) <= 2
    assert pos_client.score >= profile["vision"]["classic_player"]["min_score"]

    # Works identically for an arbitrary different player name (no hardcoded identity).
    alt_start = _make_base_client(profile)
    _draw_hud_name(alt_start, profile, "Alpha7")
    alt_loc = ClassicPlayerLocator(alt_start, profile)
    alt_frame = alt_start.copy()
    alt_box = _draw_name(alt_frame, "Alpha7", 640, 280, color=(255, 255, 255), pill_bg=(50, 50, 50))
    alt_pos = alt_loc.locate(alt_frame)
    assert isinstance(alt_pos, PlayerPosition)
    alt_exp_x, alt_exp_y = _expected_feet(alt_box, profile)
    assert abs(alt_pos.x - alt_exp_x) <= 2
    assert abs(alt_pos.y - alt_exp_y) <= 2


def test_synthetic_filters_distractors_and_allows_cloud_backdrop_pill():
    profile = _profile()
    startup = _make_base_client(profile)
    _draw_hud_name(startup, profile, "HeroCN")
    locator = ClassicPlayerLocator(startup, profile)

    distractors = startup.copy()
    _draw_name(distractors, "HeroCN2", 400, 320, color=(255, 255, 255), pill_bg=(55, 55, 55))
    _draw_name(distractors, "XHeroCN", 650, 320, color=(255, 255, 255), pill_bg=(55, 55, 55))
    _draw_name(distractors, "Beta99", 900, 320, color=(255, 255, 255), pill_bg=(55, 55, 55))
    _draw_name(distractors, "HeroCN", 300, 430, color=(0, 255, 255), pill_bg=(55, 55, 55))
    _draw_name(distractors, "HeroCN", 550, 430, color=(90, 255, 90), pill_bg=(55, 55, 55))
    _draw_name(distractors, "HeroCN", 800, 430, color=(155, 155, 155), pill_bg=(55, 55, 55))
    # Bright white text directly on bright cloud with no dark pill must be rejected.
    distractors[410:460, 1020:1150] = (235, 235, 235)
    _draw_name(distractors, "HeroCN", 1050, 430, color=(255, 255, 255), pill_bg=None)
    # Chat line and minimap region containing exact name must be rejected.
    _draw_name(distractors, "P: HeroCN ok", 30, 620, color=(255, 255, 255), pill_bg=(40, 40, 40))
    _draw_name(distractors, "HeroCN", 20, 100, color=(255, 255, 255), pill_bg=(55, 55, 55))
    assert locator.locate(distractors) is None

    # Dark translucent pill sitting over a bright white cloud must still locate cleanly.
    cloudy = startup.copy()
    cloudy[250:360, 440:640] = (250, 250, 250)
    cloud_box = _draw_name(cloudy, "HeroCN", 500, 300, color=(255, 255, 255), pill_bg=(115, 115, 115))
    cloud_pos = locator.locate(cloudy)
    assert isinstance(cloud_pos, PlayerPosition)
    cx, cy = _expected_feet(cloud_box, profile)
    assert abs(cloud_pos.x - cx) <= 2
    assert abs(cloud_pos.y - cy) <= 2


def test_synthetic_occlusion_ambiguity_reacquisition_and_scale_tolerance():
    profile = _profile()
    startup = _make_base_client(profile)
    _draw_hud_name(startup, profile, "HeroCN")
    locator = ClassicPlayerLocator(startup, profile)

    # 1. Visible.
    f1 = startup.copy()
    box1 = _draw_name(f1, "HeroCN", 320, 260, pill_bg=(55, 55, 55))
    p1 = locator.locate(f1)
    assert isinstance(p1, PlayerPosition)
    e1x, e1y = _expected_feet(box1, profile)
    assert abs(p1.x - e1x) <= 2 and abs(p1.y - e1y) <= 2

    # 2. Occluded.
    f2 = f1.copy()
    f2[250:290, 310:400] = 0
    assert locator.locate(f2) is None

    # 3. Ambiguous far-apart identical copies.
    f3 = f1.copy()
    _draw_name(f3, "HeroCN", 820, 320, pill_bg=(55, 55, 55))
    assert locator.locate(f3) is None

    # 4. Ambiguous close identical copies merged into one connected component.
    f4 = f1.copy()
    _draw_name(f4, "HeroCN", 320 + box1[2] + 6, 260, pill_bg=(55, 55, 55))
    assert locator.locate(f4) is None

    # 5. Re-acquired cleanly at a new location.
    f5 = startup.copy()
    box5 = _draw_name(f5, "HeroCN", 960, 420, pill_bg=(55, 55, 55))
    p5 = locator.locate(f5)
    assert isinstance(p5, PlayerPosition)
    e5x, e5y = _expected_feet(box5, profile)
    assert abs(p5.x - e5x) <= 2 and abs(p5.y - e5y) <= 2

    # 6. Slight HUD-vs-world raster scale difference (0.98 x 0.92).
    patch = np.full((26, box1[2] + 20, 3), (55, 55, 55), dtype=np.uint8)
    _draw_name(patch, "HeroCN", 10, 8, pill_bg=(55, 55, 55))
    scaled = cv2.resize(
        patch,
        (max(1, int(round(patch.shape[1] * 0.98))), max(1, int(round(patch.shape[0] * 0.92)))),
        interpolation=cv2.INTER_AREA,
    )
    f6 = startup.copy()
    sh, sw = scaled.shape[:2]
    f6[340 : 340 + sh, 600 : 600 + sw] = scaled
    p6 = locator.locate(f6)
    assert isinstance(p6, PlayerPosition)
    assert abs(p6.x - (600 + sw // 2)) <= 3
    assert abs(p6.y - (340 + 7 + profile["vision"]["classic_player"]["feet_offset_y"])) <= 3


def test_invalid_inputs_missing_config_and_zero_ocr(monkeypatch):
    def _forbid_ocr():
        raise AssertionError("OCR must never be invoked by ClassicPlayerLocator")

    monkeypatch.setattr(stat_checker, "_get_ocr_engine", _forbid_ocr)

    profile = _profile()
    startup = _make_base_client(profile)
    _draw_hud_name(startup, profile, "HeroCN")
    locator = ClassicPlayerLocator(startup, profile)

    assert locator.locate(None) is None
    assert locator.locate(np.zeros((768, 1366), dtype=np.uint8)) is None
    assert locator.locate(np.zeros((768, 1366, 4), dtype=np.uint8)) is None
    assert locator.locate(np.zeros((720, 1280, 3), dtype=np.uint8)) is None
    assert locator.locate(np.zeros((768, 1365, 3), dtype=np.uint8)) is None
    assert locator.locate(np.zeros((768, 1366, 3), dtype=np.uint8)) is None
    assert locator.locate(np.full((768, 1366, 3), 255, dtype=np.uint8)) is None

    # Blank HUD startup frame or missing/incomplete profile config safely yields None.
    blank_loc = ClassicPlayerLocator(_make_base_client(profile), profile)
    valid_frame = startup.copy()
    _draw_name(valid_frame, "HeroCN", 500, 300, pill_bg=(55, 55, 55))
    assert blank_loc.locate(valid_frame) is None

    assert ClassicPlayerLocator(startup, {}).locate(valid_frame) is None
    no_cp = copy.deepcopy(profile)
    del no_cp["vision"]["classic_player"]
    assert ClassicPlayerLocator(startup, no_cp).locate(valid_frame) is None

    bad_scales = copy.deepcopy(profile)
    bad_scales["vision"]["classic_player"]["template_scales"] = []
    assert ClassicPlayerLocator(startup, bad_scales).locate(valid_frame) is None
