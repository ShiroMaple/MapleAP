from copy import deepcopy
from unittest.mock import Mock
import shutil

import cv2
import numpy as np
import pytest
import yaml

from src.decision import loadout
from src.decision.v09 import ROOT, settings, template
from src.decision.v112 import trial_profile
from tools.trial_v14 import variant


@pytest.fixture
def base():
    return yaml.safe_load((ROOT/"config/profiles/mscw.yaml").read_text())


def test_default_is_the_frozen_trial_without_global_mutation(base):
    original = deepcopy(base)
    profile = loadout.resolve(base, execute=True)
    assert profile == loadout.resolve(base, "magician", "shiftgolf")
    assert profile == loadout.resolve(base, character="shiftgolf")
    new = variant()[0](trial_profile(profile), (500, 610), Mock(waiting=False))
    old = variant()[0](trial_profile(base), (500, 610), Mock(waiting=False))
    assert old.policy.cfg == new.policy.cfg and new.policy.cfg.reach == 300
    assert old.cfg["follow"] == new.cfg["follow"]
    assert old.cfg["repeat"] == new.cfg["repeat"]
    assert old.v10_cfg == new.v10_cfg
    for name in ("left", "right", "back", "plate"):
        assert np.array_equal(template(settings(profile), name+".png"), template(settings(base), name+".png"))
    assert base == original


@pytest.mark.parametrize("job,character", [
    ("assassin", "shiftgolf"), ("magician", "assassin_main"),
    ("../magician", None), (None, "../shiftgolf"), ("missing", None),
])
def test_no_cross_character_fallback(base, job, character):
    with pytest.raises(ValueError):
        loadout.resolve(base, job, character)


def test_new_character_uses_own_assets_controls_and_skill(tmp_path, monkeypatch, base):
    root = tmp_path/"config/profiles/mscw_classic"
    shutil.copytree(ROOT/"config/profiles/mscw_classic", root)
    monkeypatch.setattr(loadout, "ROOT", tmp_path)
    job = yaml.safe_load((root/"jobs/magician.yaml").read_text())
    job.update(job="test", status="provisional", repeat_sec=1.2, followup_sec=.7, skill="test")
    job["combat"].update(attack_reach_x=230, attack_cooldown_sec=.6, attack_reach_up=70)
    (root/"jobs/test.yaml").write_text(yaml.safe_dump(job))
    avatar = yaml.safe_load((root/"characters/shiftgolf.yaml").read_text())
    avatar.update(job="test", character="test_char", casts={}, supply=dict(hp_heal_pct=63, mp_heal_pct=35))
    avatar["keybindings"].update(attack="z", potion_hp="q", potion_mp="w")
    (root/"characters/test_char.yaml").write_text(yaml.safe_dump(avatar))
    with pytest.raises(ValueError, match="read-only"):
        loadout.resolve(base, character="test_char", execute=True)
    with pytest.raises(ValueError, match="plate.png"):
        loadout.resolve(base, character="test_char")
    assets = loadout.avatar_dir("mscw_classic", "test_char")
    assets.mkdir(parents=True)
    pattern = np.arange(600, dtype=np.uint8).reshape(20, 30)
    for name in ("plate", "left", "right", "back"):
        assert cv2.imwrite(str(assets/(name+".png")), pattern)
    profile = loadout.resolve(base, character="test_char")
    pipe = variant()[0](trial_profile(profile), (500, 610), Mock(waiting=False), mp_pct=40)
    assert profile["keybindings"]["attack"] == "z"
    assert pipe.potion_keys == ("q", "w")
    assert (pipe.supply_guard.hp_heal_pct, pipe.supply_guard.mp_heal_pct) == (63, 40)
    assert pipe.policy.cfg.reach == 230 and pipe.policy.cfg.cooldown == .6
    assert pipe.scene.density.up == 70
    assert pipe.cfg["follow"]["casts"] == {}
    assert pipe.cfg["follow"]["followup_sec"] == .7
    assert pipe.cfg["repeat"]["repeat_sec"] == 1.2
    assert pipe.motion.plate_size == [30, 20]
    assert np.array_equal(pipe.pose.samples["right"], pattern)
    assert np.array_equal(pipe.cast_pose.samples["left"], pattern)
    assert trial_profile(profile, 350)["combat"]["attack_reach_x"] == 350
    assert profile["combat"]["attack_reach_x"] == 230


def test_execution_requires_an_approved_attack_mode(tmp_path, monkeypatch, base):
    root = tmp_path/"config/profiles/mscw_classic"
    shutil.copytree(ROOT/"config/profiles/mscw_classic", root)
    monkeypatch.setattr(loadout, "ROOT", tmp_path)
    path = root/"jobs/magician.yaml"
    job = yaml.safe_load(path.read_text())
    job["verified_modes"] = ["basic"]
    job["mode_skills"] = {"skill": "test_skill"}
    path.write_text(yaml.safe_dump(job))
    shutil.copytree(ROOT/"assets/templates/profiles/mscw_classic/characters/shiftgolf",
                    loadout.avatar_dir("mscw_classic", "shiftgolf"))
    assert loadout.resolve(base)["loadout"]["job"]["skill"] == "test_skill"
    with pytest.raises(ValueError, match="Unverified attack mode"):
        loadout.resolve(base, execute=True)


def test_assassin_explicit_jump_ctrl_trial(base):
    profile = loadout.resolve(base, "assassin", "assassin_main", execute=True, attack_key="jump+ctrl")
    assert profile["loadout"]["attack_mode"] == "jump_basic"
    assert profile["loadout"]["mode_status"] == "trial"
    keys = profile["keybindings"]
    assert (keys["jump"], keys["attack"]) == ("alt", "ctrl")
    assert keys["jump_combo"]["delay_ms"] == 25
    with pytest.raises(ValueError, match="Unverified attack mode"):
        loadout.resolve(base, "assassin", "assassin_main", execute=True, attack_key="a")
