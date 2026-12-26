"""Offline regression for the Shallow Passage recording and hungry pet."""
from types import SimpleNamespace
from unittest.mock import call

import cv2
import numpy as np
import pytest

from src.decision.loadout import avatar_dir
from src.decision.v112 import MeasuredCamera
from src.vision.health import HealthBarReader
from src.vision.pet_feed import PetFeed
from tests.test_trial_buffs import make_actor, tick
from tests.test_v124 import scene, MOB
from tests.test_v126 import policy


def test_damage_flash_does_not_fill_empty_half(monkeypatch):
    monkeypatch.setattr("src.vision.health.config.get", lambda k, default: 24)
    pixels = np.full((16, 100, 3), 165, dtype=np.uint8)
    pixels[:, :47, 2] = 206
    pixels[:2, :, 2] = 255
    assert HealthBarReader._measure_bar_fill(None, pixels, (0,0,100,16), "red") == 47


def test_static_votes_reject_blank_and_recover_translation():
    camera = MeasuredCamera.__new__(MeasuredCamera)
    camera.cfg = SimpleNamespace(max_step_px=24, inlier_px=1.6, consensus=.62)
    camera.metrics = {}
    camera.patch = dict(columns=6, rows=4, radius=10, score=.9, votes=4)
    old = np.random.default_rng(3).integers(0, 255, size=(280, 540), dtype=np.uint8)
    mask = np.ones_like(old)
    assert camera.patch_shift(old, mask, np.roll(old, 14, axis=0), mask) == (0, 14)
    assert camera.patch_shift(old, mask, np.zeros_like(old), mask) is None
    assert camera.patch_shift(old, mask, np.roll(old, 30, axis=0), mask) is None


@pytest.mark.parametrize("bound", [True, False])
def test_corner_extends_attack_only_on_verified_ramp(policy, bound):
    policy.corner = dict(species=MOB, edge_px=500, slop=12)
    policy.support = SimpleNamespace(levels=(300,356) if bound else None)
    policy.geometry = SimpleNamespace(up=20, down=20, feet_offset=20)
    frame = scene(1, 1, 350)
    frame["reference"]["left"] = 410
    frame["streams"]["external"]["density"]["projections"][0].update(height_ok=False, center_y=280)
    choice = policy.step(frame, "external")
    assert choice["eligible"] is bound
    assert frame["reference"]["left"] == 410


def test_close_threat_preempts_distant_preference(policy):
    policy.facing = "right"
    assert policy.step(scene(1, 1, 540, 850), "external")["side"] == "left"


@pytest.mark.parametrize("still_visible", [True, False])
def test_jump_respects_current_evidence_on_target_change(still_visible):
    ex, keys = make_actor("jump+a")
    ex.clock.return_value = 5
    row = dict(time=5, side="left", facing="left", target_species="golden_stirge",
               action="wait", eligible=True, platform=dict(x=500,left=0,right=1000))
    ex.latest = ex.processing = row
    def change(_):
        ex.latest = dict(row, side="right", visible_side=["golden_stirge"] if still_visible else [])
    ex.cancel.wait.side_effect = change
    assert ex.tap("attack", ex.strike, 5) == ("attack" if still_visible else "superseded")
    assert (call.key_down("a") in keys.mock_calls) is still_visible
    assert keys.mock_calls[-1] == call.key_up("alt")


def test_pet_confirm_latch_and_rearm():
    image = cv2.imread(str(avatar_dir("mscw_classic", "assassin_main")/"hungry.png"), 0)
    pet = PetFeed(dict(interval_sec=.25, score=.86, confirmations=2, absent_sec=5, cooldown_sec=60), image)
    assert not pet.observe(image, 0)
    assert not pet.observe(image, .1)
    assert pet.observe(image[:, ::-1], .3)
    pet.sent(.3)
    assert not pet.observe(image, 62)
    assert not pet.observe(np.zeros_like(image), 63)
    assert not pet.observe(np.zeros_like(image), 69)
    assert not pet.observe(image, 70)
    assert pet.observe(image, 71)


def test_food_input_is_guarded_and_yields_to_hp():
    ex, keys = make_actor("jump+a")
    assert tick(ex, 0, hungry=True, supply="potion_hp") == "potion_hp"
    assert tick(ex, .5, hungry=True) == "pet_food"
    assert ex.feed_events.get_nowait() == .5
    assert keys.mock_calls[-2:] == [call.key_down("5"),call.key_up("5")]
    ex.guard = lambda: "focus"
    assert tick(ex, 1, hungry=True) == "focus"
    assert keys.mock_calls.count(call.key_down("5")) == 1


def test_confirmed_food_waits_for_idle_then_allows_both_buffs():
    image = cv2.imread(str(avatar_dir("mscw_classic", "assassin_main")/"hungry.png"), 0)
    pet = PetFeed(dict(interval_sec=.25, absent_sec=5, cooldown_sec=60, retry_sec=5), image)
    ex, keys = make_actor("jump+a")
    pet.observe(image, 0.)
    pet.observe(image, .3)
    assert pet.pending(.31)
    tick(ex, .31, combat_lock=True, hungry=True)
    assert tick(ex, .4, combat_lock=True, hungry=True) == "attack"
    idle = dict(action="wait", eligible=False)
    assert tick(ex, .6, hungry=pet.pending(.6), **idle) == "buff_wait_attack"
    assert tick(ex, 1.3, hungry=pet.pending(1.3), **idle) == "pet_food"
    pet.sent(ex.feed_events.get_nowait())
    assert not pet.pending(1.31)
    assert tick(ex, 1.36, **idle) != "buff_haste"
    assert tick(ex, 1.4, supply="potion_hp", **idle) == "potion_hp"
    assert tick(ex, 2.11, **idle) == "buff_haste"
    assert tick(ex, 2.92, **idle) == "buff_booster"
    assert keys.key_down.call_args_list[-4:] == [call("5"), call("shift"), call("1"), call("2")]


def test_pet_retries_once_only_with_renewed_evidence():
    image = cv2.imread(str(avatar_dir("mscw_classic", "assassin_main")/"hungry.png"), 0)
    pet = PetFeed(dict(interval_sec=.25, absent_sec=5, cooldown_sec=60, retry_sec=5), image)
    pet.observe(image, 0)
    pet.observe(image, .3)
    assert not pet.pending(5.4)
    pet.sent(6)
    assert not pet.observe(image, 10)
    assert not pet.observe(image, 11)
    assert not pet.observe(np.zeros_like(image), 11.3)
    assert not pet.observe(image, 11.6)
    assert pet.observe(image, 11.9)
    pet.sent(12)
    for at in (18, 19, 20, 75, 76):
        assert not pet.observe(image, at)
        assert not pet.pending(at)
