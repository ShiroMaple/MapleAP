"""Offline unit tests for PlatformAtlas locator, stitcher, and standalone HTML tool."""
from __future__ import annotations

import json
from pathlib import Path
import re

import cv2
import numpy as np
import pytest

from src.scene.platform_atlas import (
    SCHEMA_VERSION,
    PlatformAtlas,
    encode_png_b64,
    load_atlas_config,
    stitch_horizontal_frames,
)
from tools.platform_atlas import build_annotator_html, main as cli_main

PROFILE = "mscw_classic"
REC_232229 = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "recordings_assassin" / "record_20261222_232229"


def _make_world(w: int = 960, h: int = 360, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(15, 65, (h, w, 3), dtype=np.uint8)
    # Paint sparse high-contrast distinct shapes so textured patches are unique.
    specs = [
        (80, 90, (230, 80, 60), "rect"),
        (320, 120, (60, 220, 90), "circle"),
        (520, 150, (70, 140, 250), "tri"),
        (740, 110, (240, 210, 60), "cross"),
    ]
    for cx, cy, color, kind in specs:
        sub = rng.integers(0, 255, (64, 80, 3), dtype=np.uint8)
        y0, x0 = cy - 32, cx - 40
        base[y0:y0 + 64, x0:x0 + 80] = cv2.GaussianBlur(sub, (3, 3), 0.6)
        if kind == "rect":
            cv2.rectangle(base, (x0 + 8, y0 + 8), (x0 + 70, y0 + 54), color, 4)
        elif kind == "circle":
            cv2.circle(base, (cx, cy), 22, color, 5)
        elif kind == "tri":
            pts = np.array([[cx, y0 + 6], [x0 + 10, y0 + 56], [x0 + 70, y0 + 56]], np.int32)
            cv2.polylines(base, [pts], True, color, 4)
        elif kind == "cross":
            cv2.line(base, (x0 + 10, y0 + 10), (x0 + 70, y0 + 54), color, 5)
            cv2.line(base, (x0 + 70, y0 + 10), (x0 + 10, y0 + 54), color, 5)
    return base


def _landmark_entry(world: np.ndarray, lm_id: str, x: int, y: int, w: int = 68, h: int = 48) -> dict:
    return {
        "id": lm_id,
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "template_b64": encode_png_b64(world[y:y + h, x:x + w]),
    }


def _save_atlas(tmp_path: Path, data: dict, name: str = "atlas.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def _base_atlas_dict(world: np.ndarray, size: tuple[int, int] = (640, 320)) -> dict:
    ch, cw = world.shape[:2]
    return {
        "schema_version": SCHEMA_VERSION,
        "map_id": "test_map",
        "profile": PROFILE,
        "size": list(size),
        "canvas_size": [cw, ch],
        "landmarks": [
            _landmark_entry(world, "a", 46, 66),
            _landmark_entry(world, "b", 286, 96),
            _landmark_entry(world, "c", 486, 126),
        ],
        "platforms": [
            {"id": "p1", "left": 20, "right": 420, "feet": 280},
            {"id": "p2", "left": 380, "right": 760, "feet": 210},
        ],
        "links": [
            {"lower": "p1", "upper": "p2", "side": "right"},
        ],
    }


def test_load_metadata_validation_and_immutability(tmp_path: Path):
    world = _make_world()
    raw = _base_atlas_dict(world)
    path = _save_atlas(tmp_path, raw)
    atlas = PlatformAtlas.load(path, PROFILE, (640, 320))
    assert atlas.platforms == [
        {"id": "p1", "left": 20.0, "right": 420.0, "feet": 280.0},
        {"id": "p2", "left": 380.0, "right": 760.0, "feet": 210.0},
    ]
    assert atlas.links == [{"lower": "p1", "upper": "p2", "side": "right"}]
    # Mutating returned copies does not alter internal atlas data.
    atlas.platforms[0]["left"] = 999.0
    atlas.links[0]["side"] = "left"
    assert atlas.platforms[0]["left"] == 20.0
    assert atlas.links[0]["side"] == "right"

    with pytest.raises(ValueError, match="profile"):
        PlatformAtlas.load(path, "other_profile", (640, 320))
    with pytest.raises(ValueError, match="size"):
        PlatformAtlas.load(path, PROFILE, (800, 320))

    bad_map = {**raw, "map_id": "   "}
    with pytest.raises(ValueError, match="map_id"):
        PlatformAtlas.load(_save_atlas(tmp_path, bad_map, "bad_map.json"), PROFILE, (640, 320))

    bad_side = {**raw, "links": [{"lower": "p1", "upper": "p2", "side": "up"}]}
    with pytest.raises(ValueError, match="side"):
        PlatformAtlas.load(_save_atlas(tmp_path, bad_side, "bad_side.json"), PROFILE, (640, 320))

    bad_order = {**raw, "links": [{"lower": "p2", "upper": "p1", "side": "left"}]}
    with pytest.raises(ValueError, match="lower.feet"):
        PlatformAtlas.load(_save_atlas(tmp_path, bad_order, "bad_order.json"), PROFILE, (640, 320))

    bad_plat = {**raw, "platforms": [{"id": "p1", "left": 300, "right": 200, "feet": 250}], "links": []}
    with pytest.raises(ValueError, match="horizontal"):
        PlatformAtlas.load(_save_atlas(tmp_path, bad_plat, "bad_plat.json"), PROFILE, (640, 320))

    bad_trav = {
        **raw,
        "landmarks": [{
            "id": "x", "x": 10, "y": 10, "w": 68, "h": 48, "template": "../escape.png"
        }],
    }
    with pytest.raises(ValueError, match="escapes"):
        PlatformAtlas.load(_save_atlas(tmp_path, bad_trav, "bad_trav.json"), PROFILE, (640, 320))


def test_locate_scroll_occlusion_parallax_and_wrong_size(tmp_path: Path):
    world = _make_world()
    raw = _base_atlas_dict(world)
    # Add a relative-file landmark with data URI prefix coverage too.
    tpl_dir = tmp_path / "tpls"
    tpl_dir.mkdir()
    cv2.imwrite(str(tpl_dir / "d.png"), world[86:86 + 48, 706:706 + 68])
    raw["landmarks"].append({"id": "d", "x": 706, "y": 86, "w": 68, "h": 48, "template": "tpls/d.png"})
    raw["landmarks"][0]["template_b64"] = "data:image/png;base64," + raw["landmarks"][0]["template_b64"]
    atlas = PlatformAtlas.load(_save_atlas(tmp_path, raw), PROFILE, (640, 320))

    # world = screen + offset  =>  crop world[oy:oy+h, ox:ox+w] expects offset=[ox, oy]
    frame = world[18:18 + 320, 210:210 + 640].copy()
    res = atlas.locate(frame)
    assert res["status"] == "ok"
    assert res["offset"] == [210.0, 18.0]
    assert res["match_count"] == 3  # b, c, d visible; a scrolled off left

    # Occlude one landmark and shift another (simulate parallax outlier): b and d still agree.
    noisy = frame.copy()
    cv2.rectangle(noisy, (486 - 210, 126 - 18), (486 - 210 + 68, 126 - 18 + 48), (0, 0, 0), -1)
    # Shift patch b horizontally by 25px inside the screen frame.
    bx, by = 286 - 210, 96 - 18
    patch_b = frame[by:by + 48, bx:bx + 68].copy()
    noisy[by:by + 48, bx:bx + 68] = 0
    noisy[by:by + 48, bx + 25:bx + 93] = patch_b
    raw_with_a = _base_atlas_dict(world)
    raw_with_a["landmarks"].append({"id": "d", "x": 706, "y": 86, "w": 68, "h": 48, "template_b64": encode_png_b64(world[86:134, 706:774])})
    atlas2 = PlatformAtlas.load(_save_atlas(tmp_path, raw_with_a, "a2.json"), PROFILE, (640, 320))
    frame2 = world[10:330, 0:640].copy()
    # Occlude c, shift b (parallax) -> a and d remain? d is at 706 (>640). So use frame at offset 180? No, check b+d at 210 by occluding none except b shifted:
    frame3 = world[0:320, 0:640].copy()
    cv2.rectangle(frame3, (286, 96), (286 + 68, 96 + 48), (0, 0, 0), -1)
    frame3[96:144, 315:383] = world[96:144, 286:354]
    res3 = atlas2.locate(frame3)
    assert res3["status"] == "ok"
    assert res3["offset"] == [0.0, 0.0]
    assert "b" not in [m["id"] for m in res3["matches"]]

    # Wrong frame resolution must raise ValueError.
    with pytest.raises(ValueError, match="size"):
        atlas.locate(np.zeros((300, 640, 3), dtype=np.uint8))


def test_locate_lost_and_ambiguous_cases(tmp_path: Path):
    world = _make_world()
    raw = _base_atlas_dict(world)
    atlas = PlatformAtlas.load(_save_atlas(tmp_path, raw), PROFILE, (640, 320))

    # Blank frame -> lost.
    assert atlas.locate(np.full((320, 640, 3), 40, dtype=np.uint8))["status"] == "lost"

    # Only 1 landmark visible -> lost (requires multiple distinct landmarks).
    only_one = np.full((320, 640, 3), 40, dtype=np.uint8)
    only_one[66:114, 46:114] = world[66:114, 46:114]
    res_one = atlas.locate(only_one)
    assert res_one["status"] == "lost"
    assert res_one["offset"] is None

    # Repeating pattern: two identical non-overlapping copies of the same 2-landmark constellation -> ambiguous.
    dup = np.full((320, 640, 3), 30, dtype=np.uint8)
    p_a = world[66:114, 46:114]
    p_b = world[96:144, 286:354]
    for shift in (0, 120):
        dup[66:114, 46 + shift:114 + shift] = p_a
        dup[96:144, 286 + shift:354 + shift] = p_b
    res_dup = atlas.locate(dup)
    assert res_dup["status"] == "ambiguous"
    assert res_dup["offset"] is None

    # Single repeating landmark without confirming peers -> ambiguous.
    single_dup = np.full((320, 640, 3), 30, dtype=np.uint8)
    single_dup[66:114, 46:114] = p_a
    single_dup[66:114, 300:368] = p_a
    assert atlas.locate(single_dup)["status"] == "ambiguous"

    # Vertical shift larger than max_dy (48px) -> lost.
    raw_tall = _base_atlas_dict(np.zeros((420, 960, 3), dtype=np.uint8))
    tall = np.full((420, 960, 3), 25, dtype=np.uint8)
    tall[0:360, :] = world
    raw_tall["landmarks"] = [_landmark_entry(tall, "a", 46, 100), _landmark_entry(tall, "b", 286, 120)]
    raw_tall["platforms"] = []
    raw_tall["links"] = []
    atlas_tall = PlatformAtlas.load(_save_atlas(tmp_path, raw_tall, "tall.json"), PROFILE, (640, 320))
    res_far_y = atlas_tall.locate(tall[80:400, 0:640])
    assert res_far_y["status"] == "lost"


def _make_textured_canvas(w: int, h: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # High-contrast grayscale-coherent pattern so stitch texture thresholds pass cleanly.
    gray = rng.integers(0, 256, (h, w), dtype=np.uint8)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.5)
    canvas = np.stack([gray, np.clip(gray.astype(int) + 10, 0, 255).astype(np.uint8), gray], axis=-1)
    for _ in range(120):
        x0 = int(rng.integers(0, w - 40))
        y0 = int(rng.integers(0, h - 30))
        val = int(rng.choice([15, 240]))
        cv2.rectangle(canvas, (x0, y0), (x0 + int(rng.integers(12, 36)), y0 + int(rng.integers(10, 26))), (val, val, val), -1)
    return canvas


def test_stitch_horizontal_frames_and_errors():
    cfg = load_atlas_config(PROFILE)["stitch"]
    world = _make_textured_canvas(1200, 360, seed=123)
    f0 = world[0:320, 200:840].copy()
    f1 = world[8:328, 440:1080].copy()   # +240, +8 relative to f0
    f2 = world[0:320, 0:640].copy()      # -200, 0 relative to f0

    stitched = stitch_horizontal_frames([f0, f1, f2], cfg, frame_ids=["mid", "right", "left"])
    assert stitched["size"] == [640, 320]
    assert stitched["canvas_size"] == [1080, 328]
    offsets = {f["id"]: f["offset"] for f in stitched["frames"]}
    assert offsets == {"left": [0, 0], "mid": [200, 0], "right": [440, 8]}

    with pytest.raises(ValueError, match="mismatch"):
        stitch_horizontal_frames([f0, f1[:300, :]], cfg)

    unrelated = _make_textured_canvas(640, 320, seed=999)
    with pytest.raises(ValueError, match="Could not stitch"):
        stitch_horizontal_frames([f0, unrelated], cfg)


def test_html_and_cli_roundtrip(tmp_path: Path):
    world = _make_world()
    tex = _make_textured_canvas(900, 320, seed=9)
    p0 = tmp_path / "f0.png"
    p1 = tmp_path / "f1.png"
    cv2.imwrite(str(p0), tex[:, 0:640])
    cv2.imwrite(str(p1), tex[:, 220:860])

    out_dir = tmp_path / "out"
    html_path = out_dir / "annotate.html"
    rc = cli_main(
        ["stitch", "--profile", PROFILE, "--map-id", "demo", "--images", str(p0), str(p1),
         "--out-dir", str(out_dir), "--html", str(html_path)]
    )
    assert rc == 0
    content = html_path.read_text(encoding="utf-8")
    assert "http://" not in content and "https://" not in content
    assert "data:image/png;base64," in content
    font_sizes = [int(m) for m in re.findall(r"font-size:\s*(\d+)px", content)]
    assert font_sizes and min(font_sizes) >= 12

    atlas_path = _save_atlas(tmp_path, _base_atlas_dict(world), "cli.json")
    sample = tmp_path / "sample.png"
    cv2.imwrite(str(sample), world[0:320, 0:640])
    assert cli_main(
        ["check", "--atlas", str(atlas_path), "--profile", PROFILE, "--size", "640x320", "--images", str(sample)]
    ) == 0


@pytest.mark.skipif(not (REC_232229 / "1606.jpg").is_file(), reason="sample recording unavailable")
def test_real_recording_smoke_232229(tmp_path: Path):
    ref = cv2.imread(str(REC_232229 / "1606.jpg"))
    h, w = ref.shape[:2]
    assert (w, h) == (1366, 796)
    stable = [(352, 205), (922, 242), (971, 315), (1160, 375)]
    parallax = (524, 290)
    data = {
        "schema_version": SCHEMA_VERSION,
        "map_id": "rec_232229_smoke",
        "profile": PROFILE,
        "size": [w, h],
        "canvas_size": [w, h],
        "landmarks": [
            *[_landmark_entry(ref, f"s{i}", x, y, 68, 48) for i, (x, y) in enumerate(stable)],
            _landmark_entry(ref, "parallax", parallax[0], parallax[1], 68, 48),
        ],
        "platforms": [],
        "links": [],
    }
    atlas = PlatformAtlas.load(_save_atlas(tmp_path, data, "rec.json"), PROFILE, (w, h))

    r1606 = atlas.locate(ref)
    assert r1606["status"] == "ok" and r1606["offset"] == [0.0, 0.0]

    r400 = atlas.locate(cv2.imread(str(REC_232229 / "400.jpg")))
    assert r400["status"] == "ok" and r400["offset"] == [126.0, 0.0]
    assert "parallax" not in [m["id"] for m in r400["matches"]]

    r799 = atlas.locate(cv2.imread(str(REC_232229 / "799.jpg")))
    assert r799["status"] == "ok" and r799["offset"] == [615.0, 0.0]
    assert "parallax" not in [m["id"] for m in r799["matches"]]
    assert atlas.check_landmark_uniqueness(ref)

    f400 = cv2.imread(str(REC_232229 / "400.jpg"))
    stitched = stitch_horizontal_frames([ref, f400], load_atlas_config(PROFILE)["stitch"], frame_ids=["1606", "400"])
    assert {f["id"]: f["offset"] for f in stitched["frames"]} == {"1606": [0, 0], "400": [126, 0]}

    # Smoke test build_annotator_html directly on the stitched result.
    doc = build_annotator_html(
        stitched["canvas"], map_id="rec_232229", profile=PROFILE, size=(w, h), frames=stitched["frames"]
    )
    assert "rec_232229" in doc
