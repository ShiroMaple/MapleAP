from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.capture.scene_sequence import Recorder
from src.core.config import config
from src.scene.aggregate import DensitySettings, Platform
from src.scene.dynamic import DynamicScene, Seed, relative_density, replay
from src.scene.motion import MotionSettings, Nameplate
from src.scene.tracker import Settings


@pytest.fixture
def active(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_path", str(tmp_path/"unused.yaml"))
    monkeypatch.setattr(config, "_config", {})
    assert config.switch_profile("mscw_classic", persist=False)
    return config.get("active_profile")


@pytest.fixture
def scene(active):
    return DynamicScene(MotionSettings(**config.get("vision.detection.motion")),
                        Settings(**config.get("vision.detection.scene")), DensitySettings.from_config(config),
                        config.get("vision.detection.sample_studio"), config.get("vision.player_tracker.glyph_min_gray"),
                        Seed((500, 420), (200, 910, 400)))


def sample(i, camera=(0, 0), player=(0, 0), mob=0, *, hidden=False, missing=False):
    rng = np.random.default_rng(42)
    bg = rng.integers(0, 170, (700, 1100), dtype=np.uint8)
    dx, dy = camera
    gray = bg[80-dy:580-dy, 80-dx:1040-dx].copy()
    if not hidden:
        x, y = 500+dx+player[0], 420+dy+player[1]
        cv2.putText(gray, 'AB76', (x-20, y+4), cv2.FONT_HERSHEY_SIMPLEX, .45, 255, 1)
    # Large fixed HUD in the profile exclusion area.
    gray[30:210, :190] = bg[:180, :190]
    x = 670+dx+mob
    direct = [] if missing else [dict(box=[x-15, 360+dy, x+15, 400+dy], score=.92)]
    row = dict(seq=i+1, captured=10+i*.04, streams={"v0.3": dict(direct=direct)}, overlays=[])
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), row


def test_scroll_and_walk_are_separated_even_when_player_screen_position_is_constant(scene):
    for i in range(10):
        im, f = sample(i, (-5*i, i*2), (5*i, 0))
        frozen = deepcopy(f)
        r = scene.step(im, f)
        assert f == frozen
        assert r["offset"] == (-5*i, 2*i)
        s = r["streams"]["v0.3"]
        assert s["tracks"][0]["id"] == 1 and s["tracks"][0]["velocity"] == [0., 0.]
        assert s["density"]["platform"]["in_range"] == int(i >= 7)
    assert r["player"]["state"] == "moving" and r["player"]["velocity"] == [125., 0.]
    assert s["density"]["projections"][0]["relative_vx"] == -125
    assert r["reference"]["feet"] == 418


def test_scroll_during_occlusion_preserves_inference_without_creating_evidence(scene):
    for i in range(7):
        r = scene.step(*sample(i, (4*i, -2*i), missing=i in (4, 5)))
        s = r["streams"]["v0.3"]
        if i in (4, 5):
            assert s["tracks"][0]["box"][0] == 655+4*i
            assert s["density"]["platform"]["observed"] == 0
            assert not s["direct"]
    assert s["recovered"] == [1]
    assert r["player"]["state"] == "still"


def test_independent_monster_motion_survives_pan(scene):
    for i in range(12):
        r = scene.step(*sample(i, (-3*i, 0), mob=3*i))
    t = r["streams"]["v0.3"]["tracks"][0]
    assert 65 < t["velocity"][0] < 85 and r["player"]["velocity"] == [0, 0]


def test_sudden_displacement_withholds_platform_then_recovers(scene):
    for i in range(3):
        scene.step(*sample(i, player=(i*4, 0)))
    r = scene.step(*sample(3, player=(-13, -5)))
    assert r["player"]["state"] == "abrupt" and r["reference"] is None
    assert r["streams"]["v0.3"]["density"]["platform"] is None
    for i in range(4, 10):
        r = scene.step(*sample(i, player=(-13, 0)))
    assert r["player"]["state"] == "still" and r["reference"]
    r = scene.step(*sample(10, hidden=True))
    assert r["player"]["state"] == "lost" and not r["reference"]
    r = scene.step(*sample(11, player=(-13, 0)))
    assert r["player"]["state"] == "acquired"
    assert r["streams"]["v0.3"]["density"]["platform"]["forecast"] is None


def test_ambiguous_plate_and_cut_cannot_silently_reuse_anchor(scene):
    im, f = sample(0)
    scene.step(im, f)
    im, f = sample(1)
    im[414:427, 530:574] = im[414:427, 478:522]
    assert scene.step(im, f)["player"]["state"] == "lost"
    im, f = sample(2)
    r = scene.step(im*0, f)
    assert not r["registered"] and r["view"] == "uncertain"
    assert r["streams"]["v0.3"]["reset"]
    assert not scene.step(*sample(3))["reference"]


def test_gap_resets_world_and_old_trajectory(scene):
    scene.step(*sample(0))
    r = scene.step(*sample(12))
    assert not r["registered"] and r["streams"]["v0.3"]["tracks"][0]["id"] == 2


def test_dynamic_replay_preserves_control_and_cancels(active, tmp_path):
    rec = Recorder(tmp_path, active, (960, 500))
    for i in range(4):
        im, row = sample(i)
        rec.offer(im, i+1, rec.started+i*.04, 1)
    seq = rec.finish()
    seed = Seed((500, 420))
    report = replay(seq, seed)
    assert all(r["reference"] is None for r in report["frames"])
    before = (seq.path/"scene.json").read_bytes()
    assert json.loads(before)["version"] == "0.5"
    assert (seq.path/"scene-v06.json").exists()
    from threading import Event
    event = Event()
    event.set()
    assert replay(seq, seed, cancelled=event) is None
    assert before == (seq.path/"scene.json").read_bytes()
    (seq.path/"scene.json").write_bytes(before.replace(seq.digest.encode(), b"wrong"))
    with pytest.raises(ValueError, match="mismatch"):
        replay(seq, seed)


def test_motion_viewer_switches_the_same_frame_without_mixing_control(active, qapp, tmp_path, monkeypatch):
    from src.gui.dynamic_viewer import Calibration, MotionViewer
    rec = Recorder(tmp_path, active, (960, 500))
    for i in range(5):
        image, _ = sample(i, (-6*i, 0), (6*i, 0))
        rec.offer(image, i+1, rec.started+i*.04, 11)
    seq = rec.finish()
    dialog = MotionViewer(None, None)

    def calibrate(picker):
        picker.pick(500, 420)
        picker.pick(200, 400)
        picker.pick(910, 400)
        assert picker.apply_btn.isEnabled()
        return 1

    monkeypatch.setattr(Calibration, "exec", calibrate)
    try:
        dialog.start_analysis(seq)
        dialog.future.result(timeout=15)
        dialog.tick()
        dialog.slider.setValue(3)
        assert dialog.canvas.reference[0].left == 182
        assert dialog.current["player"]["state"] == "moving"
        dialog.mark.click()
        assert dialog.current["seq"] == 4 and "player" not in dialog.current
        assert not dialog.canvas.reference
        dialog.mark.click()
        assert dialog.current["seq"] == 4 and dialog.canvas.reference
        dialog.grab()
    finally:
        dialog.close()


def test_rise_against_walk_blocks_prediction_but_horizontal_turn_does_not(scene):
    for i, x in enumerate((0, -6, -12, -6, 0)):
        r = scene.step(*sample(i, camera=(0, -7*i), player=(x, 0)))
        assert r["reference"] is not None
    r = scene.step(*sample(5, camera=(0, -35), player=(-1, -8)))
    assert r["player"]["state"] == "abrupt"
    assert r["reference"] is None
    assert r["streams"]["v0.3"]["density"]["platform"] is None


def test_auto_floor_falls_relocks_and_ignores_camera(scene):
    from src.scene.support import Support
    support = Support(scene.cfg.support, [])
    cfg = support.cfg
    image = np.zeros((320, 520, 3), np.uint8)

    def observe(feet, shift=0, state="moving"):
        frame = image.copy()
        frame[90+shift:110+shift, 70:210] = 180
        frame[170+shift:185+shift, 40:490] = 180
        player = dict(screen=(145, feet+cfg.plate_offset+shift), state=state)
        return support.update(frame, player, (0, shift))

    for i in range(cfg.settle_frames-1):
        assert observe(90, i) is None
    first = observe(90, 4)
    assert first.feet == 94 and first.right < 220
    assert observe(115, 5) is None
    assert observe(150, 6) is None
    for i in range(cfg.settle_frames-1):
        assert observe(170, i) is None
    landed = observe(170, -8)
    assert landed.feet == 162 and landed.right > 480
    assert observe(170, state="abrupt") is None
    assert observe(170) is None
    assert support.update(image, dict(screen=None, state="lost"), (0, 0)) is None


def test_auto_floor_rejects_empty_ground_hud_and_split_platform(scene):
    from src.scene.support import Support
    support = Support(scene.cfg.support, [(0, 0, 250, 100)])
    frame = np.zeros((320, 520, 3), np.uint8)
    assert support.span(frame, 150, 200) is None
    frame[50:70] = 200
    assert support.span(frame, 150, 50) is None
    frame[200:220, 20:180] = 200
    frame[200:220, 300:480] = 200
    assert support.span(frame, 100, 200)[1] < 200
    assert support.span(frame, 240, 200) is None
    with pytest.raises(ValueError):
        Seed((100, 100), (0, 400, 200), auto_floor=True).validate((520, 320))


def test_automatic_picker_needs_only_nameplate(active, qapp, tmp_path):
    from src.gui.dynamic_viewer import Calibration, MotionViewer
    rec = Recorder(tmp_path, active, (960, 500))
    for i in range(4):
        rec.offer(sample(i)[0], i+1, rec.started+i*.04, 1)
    viewer = MotionViewer(None, None)
    picker = Calibration(viewer, rec.finish())
    try:
        assert not picker.auto_btn.isEnabled()
        picker.pick(500, 420)
        picker.auto_btn.click()
        assert picker.seed() == Seed((500, 420), auto_floor=True)
    finally:
        picker.close()
        viewer.close()
