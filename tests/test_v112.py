from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from src.decision.scene_policy import Policy
from src.decision.v09 import ROOT, settings as v09
from src.decision.v10 import SupplyGuard, v10_settings
from src.decision.v112 import LostTranslation, MeasuredCamera, RecoveringScene, settings
from src.scene.dynamic import Seed
from src.scene.motion import Camera, MotionSettings
from tools.trial_v112 import ContinuousExecutor, TailImages


@pytest.fixture
def profile():
    return yaml.safe_load((ROOT/"config/profiles/mscw_classic.yaml").read_text())


@pytest.fixture
def actor(profile):
    v10 = v10_settings(profile)
    now = [1.]
    e = ContinuousExecutor(Mock(), profile["keybindings"],
        dict(down_time_min=.001, down_time_mean=.002, down_time_max=.003),
        Policy(.45, 3, .24, .55, 135, 64, 42), lambda: None, 20., 45,
        clock=lambda: now[0], cfg=v09(profile), supply_keys=v10["keybindings"],
        supply_guard=SupplyGuard(v10["supply"]), supply_pulse=.001)
    e.now = now
    return e


def send(e, action, **extra):
    row = dict(action=action, reason=action, side=action, eligible=False,
               platform=dict(left=0, x=500, right=1000), time=e.clock())
    row.update(extra)
    e.publish(row, Mock())
    return row, e.apply(row, row["time"], 90)


def test_single_keydown_until_turn(actor):
    first, result = send(actor, "left")
    assert result == "left"
    for _ in range(10):
        actor.now[0] += .08
        assert send(actor, "left")[1] == "hold_left"
    actor.keys.key_down.assert_called_once()
    actor.keys.key_up.assert_not_called()
    send(actor, "right")
    assert first["release_time"] == actor.clock()
    assert [c[0] for c in actor.keys.method_calls] == ["key_down", "key_up", "key_down"]
    actor.halt("hotkey")
    assert actor.held is None
    actor.keys.release_all.assert_called_once()


@pytest.mark.parametrize("action", ["pause", "wait", "attack"])
def test_stop_on_nonmovement(actor, action):
    send(actor, "left")
    send(actor, action, side="left", eligible=action == "attack")
    assert actor.held is None
    assert actor.keys.method_calls[1][0] == "key_up"


def test_release_for_potion(actor):
    send(actor, "right")
    send(actor, "right", supply="potion_hp")
    assert actor.held is None
    assert [c[0] for c in actor.keys.method_calls] == ["key_down", "key_up", "key_down", "key_up"]


def test_watchdog_stale_and_focus(actor):
    row, _ = send(actor, "left")
    actor.now[0] += .25
    assert actor.check() and actor.held is None
    assert row["release_reason"] == "expired"
    send(actor, "right")
    actor.guard = lambda: "focus"
    assert not actor.check() and actor.reason == "focus" and actor.held is None


def test_tail_only_on_unexpected_stop(tmp_path):
    out = TailImages(tmp_path, True, dict(tail_frames=3, tail_sec=2))
    for i in (1, 2, 3, 4, 6):
        img = np.full((8, 8, 3), i, np.uint8)
        out.capture(i, img, i)
        out.record(i, img)
    assert not list(tmp_path.iterdir())
    assert out.finish() == 6
    for reason in ("deadline", "manual", "hotkey"):
        assert out.dump(reason) == []
    assert len(list(tmp_path.iterdir())) == 1
    saved = out.dump("camera_lost")
    assert [r["frame"] for r in saved] == [4, 6]
    assert (tmp_path/"tail_6.jpg").exists()


def test_camera_does_not_advance_anchor_on_failure(profile):
    cfg = profile["vision"]["detection"]
    args = MotionSettings(**cfg["motion"]), cfg["sample_studio"]
    cam = MeasuredCamera(*args)
    frozen = Camera(*args)
    w, h = cfg["mob_appearance"]["frame_size"]
    gray = np.random.default_rng(9).integers(0, 256, (h,w), np.uint8)
    cam.inspect(gray)
    frozen.inspect(gray)
    with pytest.raises(LostTranslation):
        cam.inspect(np.zeros_like(gray))
    assert cam.previous[0] is gray and cam.metrics["view"] == "uncertain"
    moved = np.roll(gray, -7, axis=1)
    assert cam.inspect(moved) == frozen.inspect(moved)
    assert cam.metrics["delta"] == [-7, 0]


def test_recovery_requires_two_supported_frames(profile, monkeypatch):
    from src.scene.dynamic import DynamicScene
    s = profile["vision"]["detection"]
    original = SimpleNamespace(cfg=MotionSettings(**s["motion"]), tracker=None,
                               density=None, glyph_min=200, seed=Seed((1,1),auto_floor=True))
    scene = RecoveringScene(original, s["sample_studio"], settings(profile))
    assert scene.camera.ignore != scene.support.ignore
    scene.last = 1
    def step(self, image, frame):
        self.last = frame["captured"]
        self.camera.metrics = {}
        if image is None:
            raise LostTranslation()
        return dict(registered=True, player=dict(state="still"), reference={"x": 1})
    monkeypatch.setattr(DynamicScene, "step", step)
    def tick(at, image=None):
        return scene.step(image, dict(captured=at, streams={"external": {}}))
    assert tick(1.05)["reference"] is None and scene.last == 1
    assert tick(1.1, True)["reference"] is None
    assert tick(1.15, True)["reference"] and scene.recoveries == 1
    assert tick(1.2)["reference"] is None
    assert not tick(1.7)["registered"]


def test_stop_on_same_side_edge(actor):
    row, _ = send(actor, "left")
    assert send(actor, "left", platform=dict(left=0, x=1, right=1000))[1] == "edge"
    assert actor.held is None and row["release_reason"] == "edge"


def test_aligned_still_needs_fresh_evidence(actor):
    actor.skip_aligned_turn = True
    send(actor, "left")
    _, result = send(actor, "attack", eligible=True, side="left", facing="left")
    assert result == "aligned" and actor.held is None
    actor.keys.key_down.assert_called_once()
    actor.now[0] += .05
    _, result = send(actor, "wait", eligible=True, side="left", facing="left")
    assert result == "attack"
    actor.keys.key_down.assert_called_with(actor.bindings["attack"])


@pytest.mark.parametrize("case", ["lost", "turned", "late"])
def test_cancel_aligned_strike(actor, case):
    actor.skip_aligned_turn = True
    assert send(actor, "attack", eligible=True, side="right", facing="right")[1] == "aligned"
    actor.now[0] += .4 if case == "late" else .05
    send(actor, "wait", eligible=case != "lost", side="right",
         facing="left" if case == "turned" else "right")
    actor.keys.key_down.assert_not_called()


@pytest.mark.parametrize("enabled, facing", [(False, "left"), (True, "right"), (True, None)])
def test_original_turn_when_needed(actor, enabled, facing):
    actor.skip_aligned_turn = enabled
    assert send(actor, "attack", eligible=True, side="left", facing=facing)[1] == "left"
    actor.keys.key_down.assert_called_once_with(actor.bindings["left"])


def test_strike_samples(tmp_path, actor):
    out = TailImages(tmp_path, True, dict(tail_frames=32, tail_sec=3))
    actor.strike_samples = out.strikes
    actor.skip_aligned_turn = True
    send(actor, "attack", eligible=True, side="left", facing="left")
    actor.now[0] += .05
    row, sent = send(actor, "wait", eligible=True, side="left", facing="left", frame=1)
    assert sent == "attack"
    for i in range(1, 16):
        img = np.full((8, 8, 3), i, np.uint8)
        out.capture(i, img, .94+i*.05)
        out.record(i, img)
    assert len(row["samples"]) == 6
    assert [s["frame"] for s in row["samples"][:2]] == [1, 2]
    assert all((tmp_path / s["file"]).is_file() for s in row["samples"])


@pytest.mark.parametrize("override, expected", [(None, 300), (240, 240), (135, 135)])
def test_trial_reach_is_local(profile, override, expected):
    from src.decision.v112 import trial_profile
    trial = trial_profile(profile, override)
    assert trial["combat"]["attack_reach_x"] == expected
    assert profile["combat"]["attack_reach_x"] == 135
    assert trial_profile(profile)["combat"]["attack_reach_x"] == 300


@pytest.mark.parametrize("invalid", [0, -1, float("nan"), float("inf")])
def test_invalid_trial_reach(profile, invalid):
    from src.decision.v112 import trial_profile
    with pytest.raises(ValueError, match="attack-reach"):
        trial_profile(profile, invalid)
