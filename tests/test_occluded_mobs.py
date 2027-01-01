"""Offline tests for generic multi-type occluded monster matching."""
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pytest
import yaml

from src.vision.mob_templates import TemplateProbe, pose_directory, with_candidate_templates
from src.vision.occluded_mobs import deduplicate_occluded, validate_occluded_config

ROOT = Path(__file__).resolve().parents[1]
REC_MAIN = ROOT / "tests" / "fixtures" / "recordings_assassin" / "record_20261222_232229"
REC_PREV = ROOT / "tests" / "fixtures" / "recordings_assassin" / "record_20261222_230303"


def _paste(canvas, sprite, key, x, y, *, flip=False):
    if flip:
        sprite = cv2.flip(sprite, 1)
    h, w = sprite.shape[:2]
    mask = (sprite[:, :, 3] > 0) & np.any(sprite[:, :, :3] != key, axis=2)
    canvas[y:y + h, x:x + w][mask] = sprite[:, :, :3][mask]
    return [x, y, x + w, y + h]


def _veil(image, color_bgr, alpha):
    overlay = np.full_like(image, color_bgr, dtype=np.uint8)
    return cv2.addWeighted(image, 1.0 - alpha, overlay, alpha, 0.0)


def _jpeg_roundtrip(image, quality=85):
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert decoded is not None
    return decoded


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if not inter:
        return 0.0
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    ab = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-6)


@pytest.fixture(scope="module")
def env():
    profile = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf8"))
    base_detection = profile["vision"]["detection"]
    cand_detection = with_candidate_templates(profile)["vision"]["detection"]
    baseline_probe = TemplateProbe.for_live(base_detection)
    cand_probe = TemplateProbe.for_live(cand_detection)
    fb_poses = [p for p in cand_probe.poses if p[0] == "fire_boar"]
    cand_root = pose_directory(cand_detection["candidate_directory"])
    verified_root = pose_directory(base_detection["sample_studio"]["directory"])
    return {
        "profile": profile,
        "base_detection": base_detection,
        "cand_detection": cand_detection,
        "baseline_probe": baseline_probe,
        "cand_probe": cand_probe,
        "fb_poses": fb_poses,
        "key": base_detection["template_benchmark"]["background_bgr"],
        "min_fraction": base_detection["template_benchmark"]["min_fraction"],
        "cand_root": cand_root,
        "verified_root": verified_root,
    }


def test_config_validation_and_baseline_isolation(env):
    cfg = env["base_detection"]["template_benchmark"]["occluded_templates"]
    parsed = validate_occluded_config(cfg)
    assert parsed["enabled"] is True
    assert parsed["species"] == ("fire_boar",)

    # Baseline probe does not load candidate fire_boar behind the allowlist's back.
    assert env["baseline_probe"].occluded_matcher is None
    sprite = cv2.imread(str(env["cand_root"] / "fire_boar" / "fire_boar_11.png"), cv2.IMREAD_UNCHANGED)
    canvas = np.full((180, 240, 3), (120, 120, 120), dtype=np.uint8)
    _paste(canvas, sprite, env["key"], 60, 60)
    assert env["baseline_probe"].match_occluded(canvas) == []

    # Invalid configs fail loudly.
    with pytest.raises(ValueError, match="Unknown occluded_templates keys"):
        validate_occluded_config({"enabled": True, "species": ["fire_boar"], "bogus": 1})
    with pytest.raises(ValueError, match="must not be empty"):
        validate_occluded_config({"enabled": True, "species": []})
    with pytest.raises(ValueError, match="downsample"):
        validate_occluded_config({"enabled": True, "species": ["fire_boar"], "downsample": 8})
    with pytest.raises(ValueError, match="min_block_span"):
        validate_occluded_config({"enabled": True, "species": ["fire_boar"], "block_grid": [2, 2], "min_block_span": [3, 2]})
    with pytest.raises(ValueError, match="min_weak_score"):
        validate_occluded_config({"enabled": True, "species": ["fire_boar"], "min_weak_score": 0.6, "weak_max_score": 0.5})
    with pytest.raises(ValueError, match="Unknown occluded_templates override"):
        validate_occluded_config({"enabled": True, "species": ["fire_boar"], "overrides": {"fire_boar": {"nope": 1}}})


def test_flat_background_cannot_spend_the_verification_budget(env, monkeypatch):
    probe = env["cand_probe"]
    original = cv2.matchTemplate
    verifications = []

    def with_residue(image, template, method, *args, **kwargs):
        result = original(image, template, method, *args, **kwargs)
        if method == cv2.TM_CCORR:
            result[0, 0] = 1.
        return result

    monkeypatch.setattr(cv2, "matchTemplate", with_residue)
    monkeypatch.setattr(probe.occluded_matcher, "_verify_pose", lambda *a: verifications.append(a))
    blank = np.full((200, 260, 3), 130, np.uint8)
    assert probe.match_occluded(blank, poses=env["fb_poses"]) == []
    assert not verifications


def test_fast_path_preserved_and_occluded_stays_weak_only(env):
    probe = env["cand_probe"]
    fb_poses = env["fb_poses"]
    sprite = cv2.imread(str(env["cand_root"] / "fire_boar" / "fire_boar_11.png"), cv2.IMREAD_UNCHANGED)
    canvas = np.full((200, 260, 3), (140, 130, 120), dtype=np.uint8)
    box = _paste(canvas, sprite, env["key"], 80, 70, flip=True)
    # Remove chroma completely so fast-path color anchors drop to zero.
    gray = cv2.cvtColor(cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)

    # Default fast path keeps original contract (zero hits on pure grayscale).
    assert probe.match_poses(gray, fb_poses, env["min_fraction"]) == ([], [])

    # Explicit occluded routing emits weak evidence only, never strong.
    strong, weak = probe.match_poses(gray, fb_poses, env["min_fraction"], include_occluded=True)
    assert strong == []
    assert len(weak) == 1
    hit = weak[0]
    assert hit["species"] == "fire_boar"
    assert hit["evidence"] == "weak"
    assert hit["occluded"] is True
    assert hit["mirrored"] is True
    assert 0.40 <= hit["score"] < env["min_fraction"]
    assert hit["raw_score"] >= 0.85
    assert _iou(hit["box"], box) >= 0.90

    # Pose filter prevents matching unrequested species.
    non_fb = [p for p in probe.poses if p[0] == "stump"]
    assert probe.match_occluded(gray, poses=non_fb) == []


def test_multi_type_synthetic_occlusions(env):
    probe = env["cand_probe"]
    fb_poses = env["fb_poses"]
    sprite = cv2.imread(str(env["cand_root"] / "fire_boar" / "fire_boar_10.png"), cv2.IMREAD_UNCHANGED)

    base = np.full((200, 260, 3), (110, 105, 95), dtype=np.uint8)
    box = _paste(base, sprite, env["key"], 90, 75, flip=True)

    # 1) Dense white fog veil.
    white_fog = _veil(base, (235, 235, 235), 0.65)
    # 2) Dark smoke veil (not cloud-white!).
    dark_smoke = _veil(base, (20, 25, 30), 0.60)
    # 3) Strong blue/green tint shifting BGR completely out of fire_boar color gate.
    blue_tint = _veil(base, (220, 140, 20), 0.55)
    # 4) Opaque VFX spark over flame crest + body occluder breaking fast-path anchors.
    vfx_patch = base.copy()
    cv2.circle(vfx_patch, (box[0] + 46, box[1] + 14), 10, (255, 255, 255), -1)
    cv2.circle(vfx_patch, (box[0] + 46, box[1] + 14), 6, (120, 200, 255), -1)
    cv2.rectangle(vfx_patch, (box[0] + 30, box[1] + 20), (box[0] + 40, box[1] + 42), (240, 240, 240), -1)
    # 5) Combined veil + opaque vertical occluder bar (like a rope or tree branch).
    combo = _veil(base, (180, 200, 190), 0.48)
    cv2.rectangle(combo, (box[0] + 34, box[1] - 5), (box[0] + 41, box[3] + 5), (45, 70, 60), -1)
    # 6) JPEG compressed hazy image.
    jpeg_fog = _jpeg_roundtrip(white_fog, quality=80)

    for label, img in [
        ("white_fog", white_fog),
        ("dark_smoke", dark_smoke),
        ("blue_tint", blue_tint),
        ("vfx_patch", vfx_patch),
        ("combo", combo),
        ("jpeg_fog", jpeg_fog),
    ]:
        strong, _ = probe.match_poses(img, fb_poses, env["min_fraction"])
        assert strong == [], f"Expected fast-path miss under {label}"
        hits = probe.match_occluded(img, poses=fb_poses, existing=strong)
        assert hits, f"Expected occluded hit under {label}"
        assert hits[0]["species"] == "fire_boar"
        assert hits[0]["evidence"] == "weak"
        assert hits[0]["occluded"] is True
        assert _iou(hits[0]["box"], box) >= 0.80, (label, hits[0]["box"], box)


def test_generic_multi_species_occluded_support(env):
    det = dict(env["cand_detection"])
    tb = dict(det["template_benchmark"])
    tb["occluded_templates"] = dict(
        tb["occluded_templates"],
        species=["fire_boar", "orange_mushroom", "dark_axe_stump"],
    )
    det["template_benchmark"] = tb
    probe = TemplateProbe.for_live(det)
    assert probe.occluded_matcher.configured_species == ("fire_boar", "orange_mushroom", "dark_axe_stump")

    for sp, root, fname in [
        ("orange_mushroom", env["verified_root"], "orange_mushroom_1.png"),
        ("dark_axe_stump", env["cand_root"], "dark_axe_stump_1.png"),
    ]:
        sprite = cv2.imread(str(root / sp / fname), cv2.IMREAD_UNCHANGED)
        canvas = np.full((220, 260, 3), (120, 120, 120), dtype=np.uint8)
        box = _paste(canvas, sprite, env["key"], 90, 60)
        veiled = _veil(canvas, (30, 180, 210), 0.55)
        hits = probe.match_occluded(veiled, species={sp})
        assert hits and hits[0]["species"] == sp and _iou(hits[0]["box"], box) >= 0.80


def test_synthetic_negatives_and_other_species_rejected(env):
    probe = env["cand_probe"]
    fb_poses = env["fb_poses"]

    # Flat, solid color, noise, stripes, checkerboard.
    rng = np.random.default_rng(7)
    stripes = np.zeros((200, 300, 3), dtype=np.uint8)
    stripes[:, ::6, :] = 220
    checker = np.zeros((200, 300, 3), dtype=np.uint8)
    for y in range(0, 200, 8):
        for x in range(0, 300, 8):
            if ((x // 8) + (y // 8)) % 2 == 0:
                checker[y:y + 8, x:x + 8] = 200
    negatives = [
        ("flat_gray", np.full((200, 300, 3), 128, dtype=np.uint8)),
        ("solid_orange", np.full((200, 300, 3), (10, 110, 240), dtype=np.uint8)),
        ("noise", rng.integers(0, 256, (200, 300, 3), dtype=np.uint8)),
        ("stripes", stripes),
        ("checker", checker),
    ]
    for label, img in negatives:
        assert probe.match_occluded(img, poses=fb_poses) == [], f"False positive on {label}"

    # Inverted contrast sprite must be rejected (negative polarity/gain).
    sprite = cv2.imread(str(env["cand_root"] / "fire_boar" / "fire_boar_11.png"), cv2.IMREAD_UNCHANGED)
    canvas = np.full((200, 260, 3), (130, 130, 130), dtype=np.uint8)
    box = _paste(canvas, sprite, env["key"], 80, 70)
    inverted = 255 - canvas
    assert probe.match_occluded(inverted, poses=fb_poses) == []

    # Single cropped fragment (only top-left eye corner) must fail block-span consensus.
    partial_only = np.full((200, 260, 3), (130, 130, 130), dtype=np.uint8)
    fx1, fy1, _, _ = box
    partial_only[fy1 + 15:fy1 + 35, fx1 + 10:fx1 + 35] = canvas[fy1 + 15:fy1 + 35, fx1 + 10:fx1 + 35]
    assert probe.match_occluded(partial_only, poses=fb_poses) == []

    # Other species (clear and fog-veiled) must not trigger fire_boar.
    for other, root in [
        ("pig", env["cand_root"]),
        ("wild_boar", env["cand_root"]),
        ("lupin", env["cand_root"]),
        ("dark_stump", env["cand_root"]),
        ("dark_axe_stump", env["cand_root"]),
        ("stump", env["verified_root"]),
        ("orange_mushroom", env["verified_root"]),
        ("slime", env["verified_root"]),
    ]:
        for path in sorted((root / other).glob("*.png"))[:4]:
            sp_img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            bg = np.full((220, 260, 3), (140, 145, 150), dtype=np.uint8)
            _paste(bg, sp_img, env["key"], 70, 60)
            assert probe.match_occluded(bg, poses=fb_poses) == [], (other, path.name)
            assert probe.match_occluded(_veil(bg, (230, 230, 230), 0.5), poses=fb_poses) == [], (other, path.name)


def test_deduplication_and_bounds(env):
    existing = [{"box": [100, 100, 180, 160], "score": 0.95, "species": "fire_boar"}]
    candidates = [
        {"box": [102, 101, 182, 161], "score": 0.92, "raw_score": 0.92, "species": "fire_boar", "pose": "a"},
        {"box": [110, 105, 170, 155], "score": 0.90, "raw_score": 0.90, "species": "fire_boar", "pose": "b"},
        {"box": [300, 100, 380, 160], "score": 0.80, "raw_score": 0.80, "species": "fire_boar", "pose": "c"},
        {"box": [304, 102, 384, 162], "score": 0.88, "raw_score": 0.88, "species": "fire_boar", "pose": "d"},
        {"box": [300, 100, 380, 160], "score": 0.85, "raw_score": 0.85, "species": "other_mob", "pose": "e"},
    ]
    kept = deduplicate_occluded(candidates, existing, iou_threshold=0.45, contain_threshold=0.65)
    assert [h["pose"] for h in kept] == ["d"]

    # min_bottom, roi, and tiny budget_ms are handled cleanly.
    probe = env["cand_probe"]
    fb_poses = env["fb_poses"]
    sprite = cv2.imread(str(env["cand_root"] / "fire_boar" / "fire_boar_11.png"), cv2.IMREAD_UNCHANGED)
    canvas = np.full((320, 420, 3), (125, 125, 125), dtype=np.uint8)
    upper = _paste(canvas, sprite, env["key"], 30, 30)
    lower = _paste(canvas, sprite, env["key"], 250, 210, flip=True)
    veiled = _veil(canvas, (220, 220, 220), 0.55)
    lower_hits = probe.match_occluded(veiled, poses=fb_poses, min_bottom=lower[3])
    assert lower_hits and all(h["box"][3] >= lower[3] for h in lower_hits)
    assert all(_iou(h["box"], upper) == 0.0 for h in lower_hits)

    roi_hits = probe.match_occluded(veiled, poses=fb_poses, roi=(0, 0, 160, 150))
    assert roi_hits and _iou(roi_hits[0]["box"], upper) >= 0.80

    # Extremely tight budget returns quickly without crashing.
    t0 = perf_counter()
    _ = probe.match_occluded(veiled, poses=fb_poses, budget_ms=0.05)
    assert (perf_counter() - t0) < 0.1


def test_real_frames_cloud_vfx_clear_and_budget(env):
    if not REC_MAIN.exists():
        pytest.skip("Local recording record_20261222_232229 not present")
    probe = env["cand_probe"]
    fb_poses = env["fb_poses"]
    minimum = env["min_fraction"]

    # Every captured frame in #3506..#3534 should recover the left-cloud fire_boar.
    cloud_frames = sorted(int(p.stem) for p in REC_MAIN.glob("*.jpg")
                          if p.stem.isdigit() and 3506 <= int(p.stem) <= 3534)
    assert cloud_frames
    roi_times = []
    for fn in cloud_frames:
        img = cv2.imread(str(REC_MAIN / f"{fn}.jpg"))
        assert img is not None
        strong, weak = probe.match_poses(img, fb_poses, minimum)
        t0 = perf_counter()
        occ = probe.match_occluded(img, poses=fb_poses, existing=strong + weak, roi=(0, 420, 460, 620))
        roi_times.append((perf_counter() - t0) * 1000.0)
        assert occ, f"Missed occluded left-cloud fire_boar in #{fn}"
        assert occ[0]["species"] == "fire_boar"
        assert occ[0]["evidence"] == "weak"
        assert occ[0]["occluded"] is True
        assert occ[0]["box"][0] < 360 and 460 <= occ[0]["box"][1] <= 570
    assert float(np.median(roi_times)) < 25.0

    # #1304 VFX + spinning shuriken occlusion recovered as weak evidence.
    img_1304 = cv2.imread(str(REC_MAIN / "1304.jpg"))
    assert img_1304 is not None
    s1304, w1304 = probe.match_poses(img_1304, fb_poses, minimum, include_occluded=True)
    assert s1304 == []
    assert any(h["occluded"] and h["evidence"] == "weak" and h["score"] < minimum
               and 640 <= h["box"][0] <= 710 and 520 <= h["box"][1] <= 570 for h in w1304)

    # #3536 clear frame stays in strong with no duplicate in weak.
    img_3536 = cv2.imread(str(REC_MAIN / "3536.jpg"))
    assert img_3536 is not None
    s3536, w3536 = probe.match_poses(img_3536, fb_poses, minimum, include_occluded=True)
    assert len(s3536) == 1
    assert s3536[0]["species"] == "fire_boar"
    assert not any(_iou(h["box"], s3536[0]["box"]) >= 0.45 for h in w3536)

    # Sampled real frames across both recordings: no false positives in minimap/quickbar HUD.
    for rec in (REC_MAIN, REC_PREV):
        if not rec.exists():
            continue
        jpgs = sorted((x for x in rec.glob("*.jpg") if x.stem.isdigit()), key=lambda x: int(x.stem))
        for idx in np.linspace(0, len(jpgs) - 1, 10, dtype=int):
            img = cv2.imread(str(jpgs[idx]))
            strong, weak = probe.match_poses(img, fb_poses, minimum)
            t0 = perf_counter()
            occ = probe.match_occluded(img, poses=fb_poses, existing=strong + weak)
            assert (perf_counter() - t0) * 1000.0 < 120.0
            for hit in occ:
                x1, y1, x2, y2 = hit["box"]
                assert not (x1 < 197 and y1 < 220), (rec.name, jpgs[idx].name, hit["box"])
                assert not (x1 > 908 and y1 < 170), (rec.name, jpgs[idx].name, hit["box"])
                assert not (x2 > 283 and x1 < 1081 and y2 > 640), (rec.name, jpgs[idx].name, hit["box"])
                assert not (x2 > 930 and y2 > 650), (rec.name, jpgs[idx].name, hit["box"])
