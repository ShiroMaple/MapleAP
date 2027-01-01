"""Unit and regression tests for foreground ground translation fallback."""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from src.decision.v09 import ROOT
from src.decision.v112 import LostTranslation, MeasuredCamera, RecoveringScene, settings
from src.scene.dynamic import DynamicScene, Seed
from src.scene.ground_shift import estimate_ground_shift, validate_ground_config
from src.scene.motion import MotionSettings


def _ground_cfg(**overrides):
    cfg = dict(
        enabled=True,
        radius=16,
        columns=10,
        rows=7,
        y_min_ratio=0.35,
        y_max_ratio=1.0,
        lower_y_ratio=0.55,
        min_lower_votes=3,
        min_std=15.0,
        min_grad=25.0,
        score=0.90,
        peak_margin=0.08,
        votes=6,
        min_cols=4,
        min_span_x_ratio=0.50,
        parallax_tol_px=1.6,
    )
    cfg.update(overrides)
    return cfg


def _textured(h, w, seed):
    rng = np.random.default_rng(seed)
    base = rng.integers(20, 235, (h, w), dtype=np.uint8)
    return cv2.GaussianBlur(base, (3, 3), 0.7)


def _parallax_pair(h=420, w=800, fg_shift=(-18, 0), mid_shift=(-9, 0), seed=11):
    """Build (old, new) with textured foreground, midground, sky, and static HUD."""
    old = np.full((h, w), 210, dtype=np.uint8)
    new = old.copy()
    fg = _textured(h, w, seed)
    mid = _textured(h, w, seed + 1)
    hud = _textured(h, w, seed + 2)

    def place(dst, src, y0, y1, x0, x1, dx, dy):
        sy0, sy1 = y0 - dy, y1 - dy
        sx0, sx1 = x0 - dx, x1 - dx
        dst[y0:y1, x0:x1] = src[sy0:sy1, sx0:sx1]

    # Midground parallax band (upper-mid)
    y_mid0, y_mid1 = int(h * 0.30), int(h * 0.54)
    place(old, mid, y_mid0, y_mid1, 80, w - 80, 0, 0)
    place(new, mid, y_mid0, y_mid1, 80, w - 80, *mid_shift)
    # Foreground ground band (lower-mid to bottom)
    y_fg0, y_fg1 = int(h * 0.56), h - 24
    place(old, fg, y_fg0, y_fg1, 40, w - 40, 0, 0)
    place(new, fg, y_fg0, y_fg1, 40, w - 40, *fg_shift)
    # Static HUD rectangle spanning the center bottom edge
    old[h - 60:h - 10, 260:540] = hud[h - 60:h - 10, 260:540]
    new[h - 60:h - 10, 260:540] = hud[h - 60:h - 10, 260:540]
    mask = np.full((h, w), 255, dtype=np.uint8)
    return old, new, mask


def _profile():
    return yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())


def test_profile_ground_config_is_valid():
    v09 = yaml.safe_load((ROOT / "config/profiles/mscw_classic/v09.yaml").read_text())
    ground = v09["camera_patch"]["ground"]
    assert ground["enabled"] is True
    validate_ground_config(ground)


@pytest.mark.parametrize("key,value", [
    ("missing", None),
    ("radius", True),
    ("radius", 0),
    ("columns", 1),
    ("rows", 0),
    ("y_min_ratio", 0.8),
    ("lower_y_ratio", 0.2),
    ("min_lower_votes", 7),
    ("min_cols", 1),
    ("min_span_x_ratio", 1.0),
    ("min_std", 0.0),
    ("min_grad", -1.0),
    ("score", 0.0),
    ("peak_margin", 1.0),
    ("parallax_tol_px", -0.1),
    ("votes", 1),
])
def test_validate_ground_config_rejects_invalid_values(key, value):
    cfg = _ground_cfg()
    if key == "missing":
        cfg.pop("min_grad")
    else:
        cfg[key] = value
    with pytest.raises(ValueError):
        validate_ground_config(cfg)


def test_recovers_foreground_over_parallax_and_hud():
    old, new, mask = _parallax_pair(fg_shift=(-18, 0), mid_shift=(-9, 0))
    shift, info = estimate_ground_shift(old, mask, new, mask, 64, 1.6, _ground_cfg())
    assert shift == (-18, 0)
    assert info["ground"] is True
    assert info["ground_votes"] >= 6
    assert info["ground_cols"] >= 4
    assert info["ground_span_x"] >= 0.50


def test_recovers_independent_axis_parallax():
    old, new, mask = _parallax_pair(fg_shift=(-8, 12), mid_shift=(-4, 3))
    shift, info = estimate_ground_shift(old, mask, new, mask, 64, 1.6, _ground_cfg())
    assert shift == (-8, 12)
    assert info["ground"] is True


def test_drifting_upper_clouds_do_not_override_stationary_ground():
    old, new, mask = _parallax_pair(fg_shift=(0, 0), mid_shift=(-14, 0))
    shift, info = estimate_ground_shift(old, mask, new, mask, 64, 1.6, _ground_cfg())
    assert shift == (0, 0)
    assert info["ground"] is True


def test_rejects_blank_and_periodic_frames():
    cfg = _ground_cfg()
    blank = np.full((420, 800), 128, dtype=np.uint8)
    mask = np.full_like(blank, 255)
    shift, info = estimate_ground_shift(blank, mask, blank, mask, 64, 1.6, cfg)
    assert shift is None and info["ground_failure"] == "votes"

    x = np.arange(800, dtype=np.uint8)
    stripes = np.tile(((x % 20) < 10).astype(np.uint8) * 180 + 30, (420, 1))
    shift, info = estimate_ground_shift(stripes, mask, np.roll(stripes, -5, axis=1), mask, 64, 1.6, cfg)
    assert shift is None and info["ground_failure"] == "votes"


@pytest.mark.parametrize("left_shift,right_shift", [
    ((-14, 0), (14, 0)),
    ((14, 0), (0, 14)),
])
def test_rejects_ambiguous_conflicting_ground_layers(left_shift, right_shift):
    h, w = 420, 800
    tex = _textured(h, w, 23)
    old = np.full((h, w), 200, dtype=np.uint8)
    new = old.copy()
    # Place two horizontal bands centered on tile rows y=270 and y=330 (step_y=60)
    # so both conflicting shifts produce full rows of clean interior matches.
    for (y0, y1), (dx, dy) in (((235, 305), left_shift), ((306, 375), right_shift)):
        old[y0:y1, 40:w - 40] = tex[y0:y1, 40:w - 40]
        new[y0:y1, 40:w - 40] = tex[y0 - dy:y1 - dy, 40 - dx:w - 40 - dx]
    mask = np.full((h, w), 255, dtype=np.uint8)
    shift, info = estimate_ground_shift(old, mask, new, mask, 64, 1.6, _ground_cfg())
    assert shift is None and info["ground_failure"] == "ambiguous"


def test_rejects_localized_shift_without_horizontal_spread():
    h, w = 420, 800
    tex = _textured(h, w, 31)
    old = np.full((h, w), 190, dtype=np.uint8)
    new = old.copy()
    # Only a narrow patch (2 columns) in the ground region contains texture.
    old[220:390, 80:220] = tex[220:390, 80:220]
    new[220:390, 80:220] = tex[220:390, 90:230]
    mask = np.full((h, w), 255, dtype=np.uint8)
    shift, info = estimate_ground_shift(old, mask, new, mask, 64, 1.6, _ground_cfg())
    assert shift is None


def test_rejects_out_of_range_step():
    old, new, mask = _parallax_pair(fg_shift=(-30, 0), mid_shift=(-15, 0))
    shift, info = estimate_ground_shift(old, mask, new, mask, 24, 1.6, _ground_cfg())
    assert shift is None


def test_prefetched_flow_uses_only_the_same_pair_of_frames(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from src.core import frame_work

    detection = _profile()["vision"]["detection"]
    cfg = MotionSettings(**detection["motion"])
    old = np.random.default_rng(9).integers(0, 256, (310, 510), dtype=np.uint8)
    studio = dict(area=[0, 0, old.shape[1], old.shape[0]], ignore_rects=[])
    moved = np.roll(old, 3, axis=1)
    frame = cv2.cvtColor(moved, cv2.COLOR_GRAY2BGR)
    baseline = MeasuredCamera(cfg, studio)
    baseline.inspect(old)
    expected = baseline.inspect(moved)
    assert expected[0:2] == ("shift", (3, 0))
    calls = []
    original = cv2.calcOpticalFlowPyrLK

    def flow(a, b, *args):
        calls.append((id(a), id(b)))
        return original(a, b, *args)

    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", flow)
    camera = MeasuredCamera(cfg, studio)
    camera.inspect(old)
    timing = {}
    with ThreadPoolExecutor(1) as pool:
        with frame_work.FrameWork(frame, timing, pool):
            gray = frame_work.grayscale(frame)
            camera.prepare_pixels(frame)
            assert camera.previous[0] is old
            assert camera.inspect(gray) == expected
        assert calls == [(id(old), id(gray)), (id(gray), id(old))]
        assert timing["tracking_ms"] >= timing["features_ms"] >= 0
        assert timing["flow_ms"] >= 0
        # A different image in the same scope must not consume cached motion.
        with frame_work.FrameWork(frame, {}, pool):
            camera.prepare_pixels(frame)
            assert camera.inspect(old)[:2] == ("shift", (-3, 0))
            assert (id(gray), id(old)) in calls[2:]


def test_reference_requires_same_mask_and_survives_background_failure(monkeypatch):
    from concurrent.futures import Future, ThreadPoolExecutor
    from src.core import frame_work

    monkeypatch.delenv("MAPLEAP_CAMERA_PREFETCH", raising=False)
    cfg = MotionSettings(**_profile()["vision"]["detection"]["motion"])
    image = np.random.default_rng(5).integers(0, 256, (320, 480), dtype=np.uint8)
    camera = MeasuredCamera(cfg, dict(area=[0, 0, 480, 320], ignore_rects=[]))
    with ThreadPoolExecutor(1) as pool, frame_work.FrameWork(image, {}, pool):
        camera.inspect(image)
        old, valid = camera.previous
        prepared = camera._reference_work[1]
        assert prepared.result(timeout=3)[0] is not None
        assert camera._arguments(old, valid, image)[3] is prepared
        assert len(camera._arguments(old.copy(), valid, image)) == 3
        assert len(camera._arguments(old, valid.copy(), image)) == 3
        failed = Future()
        failed.set_exception(RuntimeError("background task failed"))
        camera._reference_work = camera.previous, failed
        assert camera.inspect(np.roll(image, 4, axis=1))[:2] == ("shift", (4, 0))
        assert camera._reference_work[1] is not failed


def test_disabled_ground_preserves_original_failure_behavior(monkeypatch):
    profile = _profile()
    det = profile["vision"]["detection"]
    studio = dict(det["sample_studio"], area=[0, 0, 800, 420], ignore_rects=[])
    mcfg = MotionSettings(**det["motion"])
    old, new, _ = _parallax_pair(fg_shift=(-18, 0), mid_shift=(-9, 0))

    def fail_flow(self, *args):
        raise LostTranslation("consensus")

    monkeypatch.setattr(MeasuredCamera, "translate", fail_flow)
    monkeypatch.setattr(MeasuredCamera, "patch_shift", lambda self, *args: None)

    for patch in (None, dict(radius=16, score=0.9, columns=6, rows=4, votes=4),
                  dict(radius=16, score=0.9, columns=6, rows=4, votes=4, ground=_ground_cfg(enabled=False))):
        cam = MeasuredCamera(mcfg, studio)
        cam.patch = patch
        cam.inspect(old)
        with pytest.raises(LostTranslation):
            cam.inspect(new)
        assert cam.previous[0] is old
        assert cam.metrics["view"] == "uncertain"
        assert "ground" not in cam.metrics

    cam = MeasuredCamera(mcfg, studio)
    cam.patch = dict(radius=16, score=0.9, columns=6, rows=4, votes=4, ground=_ground_cfg(enabled=True))
    cam.inspect(old)
    view, delta, conf = cam.inspect(new)
    assert (view, delta) == ("shift", (-18, 0))
    assert conf >= 0.90
    assert cam.previous[0] is new
    assert cam.metrics["ground"] is True


def test_recovery_still_gates_on_downstream_support_and_timeout(monkeypatch):
    profile = _profile()
    det = profile["vision"]["detection"]
    original = SimpleNamespace(
        cfg=MotionSettings(**det["motion"]),
        tracker=None,
        density=None,
        glyph_min=200,
        seed=Seed((1, 1), auto_floor=True),
    )
    scene = RecoveringScene(original, det["sample_studio"], settings(profile))
    scene.last = 1.0
    state = {"mode": "lost"}

    def step(self, image, frame):
        self.last = frame["captured"]
        if state["mode"] == "lost":
            self.camera.metrics = {}
            raise LostTranslation("consensus")
        self.camera.metrics = {"view": "shift", "ground": True}
        ref = {"x": 1} if state["mode"] == "reliable" else None
        return dict(registered=True, player=dict(state="still"), reference=ref)

    monkeypatch.setattr(DynamicScene, "step", step)

    def tick(at):
        return scene.step(True, dict(captured=at, streams={"external": {}}))

    assert tick(1.05)["reference"] is None
    # Ground shift recovered camera, but without downstream reference it stays pending.
    state["mode"] = "no_ref"
    assert tick(1.10)["reference"] is None
    assert tick(1.20)["reference"] is None
    # Original recovery_sec (0.48s) is NOT relaxed even when camera has ground shifts.
    assert not tick(1.55)["registered"]
    assert scene.camera.metrics["view"] == "timeout"

    # Fresh loss recovers only after confirm_frames reliable downstream observations.
    scene2 = RecoveringScene(original, det["sample_studio"], settings(profile))
    scene2.last = 2.0
    state["mode"] = "lost"
    assert scene2.step(True, dict(captured=2.05, streams={"external": {}}))["reference"] is None
    state["mode"] = "reliable"
    assert scene2.step(True, dict(captured=2.10, streams={"external": {}}))["reference"] is None
    assert scene2.step(True, dict(captured=2.15, streams={"external": {}}))["reference"] == {"x": 1}
    assert scene2.recoveries == 1


@pytest.mark.parametrize("f1,f2,expected", [
    (41, 42, (-4, 0)),
    (69, 85, (-8, 10)),
    (102, 107, (-23, -3)),
])
def test_burnt_land_v_failure_pairs(f1, f2, expected):
    folder = Path("tests/fixtures/recordings_assassin/record_20261222_201804")
    if not (folder / f"{f1}.jpg").is_file():
        pytest.skip("local 201804 recording not present")
    profile = _profile()
    v09 = yaml.safe_load((ROOT / "config/profiles/mscw_classic/v09.yaml").read_text())
    det = profile["vision"]["detection"]
    mcfg = MotionSettings(**det["motion"])
    studio = det["sample_studio"]
    cam = MeasuredCamera(mcfg, studio)
    cam.ignore.extend(settings(profile)["camera_exclusions"])
    cam.patch = v09["camera_patch"]
    g1 = cv2.imread(str(folder / f"{f1}.jpg"), 0)
    g2 = cv2.imread(str(folder / f"{f2}.jpg"), 0)
    cam.inspect(g1)
    view, shift, conf = cam.inspect(g2)
    assert (view, shift) == ("shift", expected)
    assert conf >= v09["camera_patch"]["ground"]["score"]
    assert cam.metrics["ground"] is True
