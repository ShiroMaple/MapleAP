"""Offline tests for explicit job capabilities, exit-hide gating, and per-job input timing."""
from copy import deepcopy
import shutil
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from src.core.config import config
from src.decision import loadout
from src.decision.scene_execution import SceneExecution
from src.decision.scene_policy import Policy
from src.decision.v09 import ROOT


@pytest.fixture
def base():
    return yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())


@pytest.fixture
def isolated_root(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "config/profiles/mscw_classic", tmp_path / "config/profiles/mscw_classic")
    for char in ("shiftgolf", "assassin_main"):
        shutil.copytree(
            ROOT / "assets/templates/profiles/mscw_classic/characters" / char,
            tmp_path / "assets/templates/profiles/mscw_classic/characters" / char,
        )
    icon_dir = tmp_path / "assets/templates/profiles/mscw_classic/v09"
    icon_dir.mkdir(parents=True)
    icon = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    assert cv2.imwrite(str(icon_dir / "assassin_hide_top.png"), icon)
    monkeypatch.setattr(loadout, "ROOT", tmp_path)
    return tmp_path


def _write_yaml(path, data):
    path.write_text(yaml.safe_dump(data))


def _read_yaml(path):
    return yaml.safe_load(path.read_text())


def _policy(grace=0.24):
    return Policy(cooldown=0.45, deadzone=3.0, grace=grace, gap=0.25, reach=300.0, margin=64.0, step_px=42.0)


def test_sequential_resolve_and_no_legacy_key_leak_or_mutation(base):
    dirty = deepcopy(base)
    dirty["keybindings"].update(
        exit_hide={"key": "4", "after_attack_sec": 0.8, "settle_sec": 0.1,
                   "poll_sec": 0.05, "press_sec": 0.055, "max_frame_age_sec": 0.24},
        jump_combo={"delay_ms": 25, "delay_jitter_ms": 10, "hold_ms": 52},
        timed_buffs={"keys": {"haste": "1"}},
        pet_food="5",
    )
    dirty["loadout"] = {"stale": True}
    snapshot = deepcopy(dirty)

    assert loadout.exit_plan(dirty) is None
    mg = loadout.resolve(dirty, "magician", "shiftgolf", execute=True)
    assert dirty == snapshot
    assert mg["loadout"]["attack_strategy"] == "direct"
    assert mg["loadout"]["exit_strategy"] == "release"
    assert "throw_cone" not in mg["loadout"]["job"]
    assert "jump_combo" not in mg["loadout"]["job"]
    assert mg["vision"]["detection"]["motion"]["settle_sec"] == 0.16
    for leaked in ("exit_hide", "jump_combo", "timed_buffs", "pet_food"):
        assert leaked not in mg["keybindings"]
    assert loadout.exit_plan(mg) is None

    assn = loadout.resolve(mg, "assassin", "assassin_main", execute=True, attack_key="jump+a")
    assert assn["loadout"]["attack_strategy"] == "throw"
    assert assn["loadout"]["exit_strategy"] == "dark_sight"
    assert assn["vision"]["detection"]["motion"]["settle_sec"] == 0.10
    for present in ("exit_hide", "jump_combo", "timed_buffs", "pet_food"):
        assert present in assn["keybindings"]
    plan = loadout.exit_plan(assn)
    assert plan == assn["keybindings"]["exit_hide"]
    plan["key"] = "9"
    assert assn["keybindings"]["exit_hide"]["key"] == "4"

    assn_snapshot = deepcopy(assn)
    mg_after = loadout.resolve(assn, "magician", "shiftgolf", execute=True)
    assert assn == assn_snapshot
    assert mg_after["vision"]["detection"]["motion"]["settle_sec"] == 0.16
    for leaked in ("exit_hide", "jump_combo", "timed_buffs", "pet_food"):
        assert leaked not in mg_after["keybindings"]
    assert loadout.exit_plan(mg_after) is None


def test_unrecognized_strategies_and_legacy_throw_cone_compat(isolated_root, base):
    jobs = isolated_root / "config/profiles/mscw_classic/jobs"
    chars = isolated_root / "config/profiles/mscw_classic/characters"

    # Omitted strategies default to direct/release and reject exit_hide.
    mg_job = _read_yaml(jobs / "magician.yaml")
    mg_job.pop("attack_strategy")
    mg_job.pop("exit_strategy")
    _write_yaml(jobs / "magician.yaml", mg_job)
    resolved_mg = loadout.resolve(base, "magician", "shiftgolf", execute=True)
    assert resolved_mg["loadout"]["attack_strategy"] == "direct"
    assert resolved_mg["loadout"]["exit_strategy"] == "release"
    assert loadout.exit_plan(resolved_mg) is None

    for field, bad in (("attack_strategy", "melee"), ("attack_strategy", None),
                       ("exit_strategy", "blink"), ("exit_strategy", None)):
        bad_job = dict(mg_job, **{field: bad})
        _write_yaml(jobs / "magician.yaml", bad_job)
        with pytest.raises(ValueError, match=field):
            loadout.resolve(base, "magician", "shiftgolf")

    _write_yaml(jobs / "magician.yaml", mg_job)
    mg_char = _read_yaml(chars / "shiftgolf.yaml")
    mg_char["exit_hide"] = {"key": "4", "after_attack_sec": 0.8, "settle_sec": 0.1,
                            "poll_sec": 0.05, "press_sec": 0.055, "max_frame_age_sec": 0.24}
    _write_yaml(chars / "shiftgolf.yaml", mg_char)
    with pytest.raises(ValueError, match="release"):
        loadout.resolve(base, "magician", "shiftgolf")

    # Legacy job omitting attack_strategy with a complete throw_cone remains compatible.
    assn_job_orig = _read_yaml(jobs / "assassin.yaml")
    legacy_throw = deepcopy(assn_job_orig)
    legacy_throw.pop("attack_strategy")
    _write_yaml(jobs / "assassin.yaml", legacy_throw)
    resolved_assn = loadout.resolve(base, "assassin", "assassin_main", execute=True, attack_key="jump+a")
    assert resolved_assn["loadout"]["attack_strategy"] == "throw"
    assert loadout.exit_plan(resolved_assn)["key"] == "4"

    # Incomplete throw_cone without attack_strategy fails closed.
    incomplete = deepcopy(legacy_throw)
    incomplete["throw_cone"].pop("jump_lift_px")
    _write_yaml(jobs / "assassin.yaml", incomplete)
    with pytest.raises(ValueError, match="jump_lift_px"):
        loadout.resolve(base, "assassin", "assassin_main", execute=True, attack_key="jump+a")

    # Removing throw_cone without attack_strategy defaults to direct and rejects jump_combo.
    no_cone = deepcopy(legacy_throw)
    no_cone.pop("throw_cone")
    _write_yaml(jobs / "assassin.yaml", no_cone)
    with pytest.raises(ValueError, match="direct"):
        loadout.resolve(base, "assassin", "assassin_main", execute=True, attack_key="jump+a")

    # Explicit throw strategy requires throw_cone.
    explicit_no_cone = deepcopy(assn_job_orig)
    explicit_no_cone.pop("throw_cone")
    _write_yaml(jobs / "assassin.yaml", explicit_no_cone)
    with pytest.raises(ValueError):
        loadout.resolve(base, "assassin", "assassin_main", execute=True, attack_key="jump+a")


def test_direct_strategy_rejects_jump_throw_misuse(isolated_root, base):
    jobs = isolated_root / "config/profiles/mscw_classic/jobs"
    chars = isolated_root / "config/profiles/mscw_classic/characters"
    mg_job = _read_yaml(jobs / "magician.yaml")
    mg_char = _read_yaml(chars / "shiftgolf.yaml")

    for bad_update in (
        {"jump_combo": {"delay_ms": 25, "delay_jitter_ms": 10, "hold_ms": 52}},
        {"throw_cone": {"up_deg": 20, "down_deg": 20, "minimum_px": 20, "jump_lift_px": 12}},
    ):
        _write_yaml(jobs / "magician.yaml", dict(mg_job, **bad_update))
        with pytest.raises(ValueError, match="direct"):
            loadout.resolve(base, "magician", "shiftgolf")

    _write_yaml(jobs / "magician.yaml", mg_job)
    with pytest.raises(ValueError, match="jump"):
        loadout.resolve(base, "magician", "shiftgolf", attack_key="jump+a")

    for trigger in ("jump_throw_trigger", "jump_throw_high_trigger"):
        bad_char = deepcopy(mg_char)
        bad_char["keybindings"][trigger] = "c"
        _write_yaml(chars / "shiftgolf.yaml", bad_char)
        with pytest.raises(ValueError, match="direct"):
            loadout.resolve(base, "magician", "shiftgolf")


def test_exit_hide_validation_provisional_compat_and_tampering(isolated_root, base):
    jobs = isolated_root / "config/profiles/mscw_classic/jobs"
    chars = isolated_root / "config/profiles/mscw_classic/characters"
    assn_job = _read_yaml(jobs / "assassin.yaml")
    assn_char = _read_yaml(chars / "assassin_main.yaml")
    icon_file = isolated_root / "assets/templates/profiles/mscw_classic/v09/assassin_hide_top.png"

    # Verified dark_sight character must configure exit_hide.
    missing_hide = deepcopy(assn_char)
    missing_hide.pop("exit_hide")
    _write_yaml(chars / "assassin_main.yaml", missing_hide)
    with pytest.raises(ValueError, match="requires exit_hide"):
        loadout.resolve(base, "assassin", "assassin_main", execute=True, attack_key="jump+a")

    # Key collisions with buff/pet/attack keys fail closed.
    for key in ("1", "5", "a", "c"):
        colliding = deepcopy(assn_char)
        colliding["exit_hide"]["key"] = key
        _write_yaml(chars / "assassin_main.yaml", colliding)
        with pytest.raises(ValueError, match="exit_hide key"):
            loadout.resolve(base, "assassin", "assassin_main", execute=True, attack_key="jump+a")

    _write_yaml(chars / "assassin_main.yaml", assn_char)
    # Missing calibration, mismatched capture size, wrong-profile path, and missing template fail closed.
    no_icon = deepcopy(base)
    no_icon["vision"].pop("exit_hide_icon")
    with pytest.raises(ValueError, match="exit_hide_icon"):
        loadout.resolve(no_icon, "assassin", "assassin_main", execute=True, attack_key="jump+a")

    wrong_size = deepcopy(base)
    wrong_size["vision"]["exit_hide_icon"]["frame_size"] = [1280, 720]
    with pytest.raises(ValueError, match="frame_size"):
        loadout.resolve(wrong_size, "assassin", "assassin_main", execute=True, attack_key="jump+a")

    other_dir = isolated_root / "assets/templates/profiles/other/v09"
    other_dir.mkdir(parents=True)
    assert cv2.imwrite(str(other_dir / "hide.png"), np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3))
    wrong_profile = deepcopy(base)
    wrong_profile["vision"]["exit_hide_icon"]["template"] = "assets/templates/profiles/other/v09/hide.png"
    with pytest.raises(ValueError, match="profile"):
        loadout.resolve(wrong_profile, "assassin", "assassin_main", execute=True, attack_key="jump+a")

    saved_bytes = icon_file.read_bytes()
    icon_file.unlink()
    with pytest.raises(ValueError, match="Missing exit_hide_icon template"):
        loadout.resolve(base, "assassin", "assassin_main", execute=True, attack_key="jump+a")
    icon_file.write_bytes(saved_bytes)

    # Provisional read-only loadout never exposes exit_hide or exit_plan, while still validating errors.
    prov_job = dict(assn_job, status="provisional")
    prov_char = dict(assn_char, status="provisional")
    _write_yaml(jobs / "assassin.yaml", prov_job)
    _write_yaml(chars / "assassin_main.yaml", prov_char)
    prof = loadout.resolve(base, "assassin", "assassin_main", execute=False, attack_key="jump+a")
    assert "exit_hide" not in prof["keybindings"]
    assert loadout.exit_plan(prof) is None
    with pytest.raises(ValueError, match="read-only"):
        loadout.resolve(base, "assassin", "assassin_main", execute=True, attack_key="jump+a")

    prov_no_hide = deepcopy(prov_char)
    prov_no_hide.pop("exit_hide")
    _write_yaml(chars / "assassin_main.yaml", prov_no_hide)
    prof_no_hide = loadout.resolve(base, "assassin", "assassin_main", execute=False, attack_key="jump+a")
    assert "exit_hide" not in prof_no_hide["keybindings"]
    assert loadout.exit_plan(prof_no_hide) is None

    _write_yaml(chars / "assassin_main.yaml", prov_char)
    icon_file.unlink()
    with pytest.raises(ValueError, match="Missing exit_hide_icon template"):
        loadout.resolve(base, "assassin", "assassin_main", execute=False, attack_key="jump+a")
    icon_file.write_bytes(saved_bytes)

    # Tampered verified profile makes exit_plan fail closed.
    _write_yaml(jobs / "assassin.yaml", assn_job)
    _write_yaml(chars / "assassin_main.yaml", assn_char)
    valid = loadout.resolve(base, "assassin", "assassin_main", execute=True, attack_key="jump+a")
    assert loadout.exit_plan(valid)["key"] == "4"
    for mutate in (
        lambda p: p["keybindings"]["exit_hide"].__setitem__("key", "6"),
        lambda p: p["loadout"].__setitem__("exit_strategy", "release"),
        lambda p: p["loadout"]["character"].__setitem__("status", "provisional"),
        lambda p: p.__setitem__("profile_name", "other"),
        lambda p: p["loadout"]["job"].__setitem__("profile", "other"),
        lambda p: p["loadout"]["character"].__setitem__("profile", "other"),
        lambda p: p["loadout"].pop("exit_strategy"),
    ):
        tampered = deepcopy(valid)
        mutate(tampered)
        assert loadout.exit_plan(tampered) is None


def test_input_timing_baseline_override_and_validation(isolated_root, base):
    defaults = yaml.safe_load((ROOT / "config/config_default.yaml").read_text())["input"]["humanizer"]
    expected = dict(
        turn_sec=defaults["down_time_min"],
        attack_hold_sec=defaults["down_time_mean"],
        move_sec=defaults["down_time_max"],
    )
    mg = loadout.resolve(base, "magician", "shiftgolf", execute=True)
    assn = loadout.resolve(base, "assassin", "assassin_main", execute=True, attack_key="jump+a")
    assert mg["loadout"]["job"]["input_timing"] == expected
    assert assn["loadout"]["job"]["input_timing"] == expected

    # Legacy profile without input_timing returns an independent copy of base unchanged.
    singleton = config.get("input.humanizer")
    singleton_before = deepcopy(singleton)
    legacy = loadout.input_timing(base, singleton)
    assert legacy == singleton and legacy is not singleton
    legacy["down_time_min"] = 0.001
    assert config.get("input.humanizer") == singleton_before

    # Per-job override updates only down_time_min/mean/max without mutating base or singleton.
    jobs = isolated_root / "config/profiles/mscw_classic/jobs"
    mg_job = _read_yaml(jobs / "magician.yaml")
    mg_job["input_timing"] = {"turn_sec": 0.04, "attack_hold_sec": 0.06, "move_sec": 0.10}
    _write_yaml(jobs / "magician.yaml", mg_job)
    custom = loadout.resolve(base, "magician", "shiftgolf", execute=True)
    timing = loadout.input_timing(custom, singleton)
    assert singleton == singleton_before
    assert config.get("input.humanizer") == singleton_before
    assert (timing["down_time_min"], timing["down_time_mean"], timing["down_time_max"]) == (0.04, 0.06, 0.10)
    assert timing["down_time_std"] == singleton["down_time_std"]
    ex = SceneExecution(Mock(), custom["keybindings"], timing, _policy(), lambda: None, 10.0, 25.0)
    assert (ex.turn, ex.strike, ex.move) == (0.04, 0.06, 0.10)

    # Invalid input_timing values, ordering, and max_age_sec bounds fail closed.
    for bad in (
        None,
        {"turn_sec": 0.04, "attack_hold_sec": 0.06},
        {"turn_sec": 0.04, "attack_hold_sec": 0.06, "move_sec": 0.10, "extra": 0.01},
        {"turn_sec": True, "attack_hold_sec": 0.06, "move_sec": 0.10},
        {"turn_sec": 0.0, "attack_hold_sec": 0.06, "move_sec": 0.10},
        {"turn_sec": -0.01, "attack_hold_sec": 0.06, "move_sec": 0.10},
        {"turn_sec": float("nan"), "attack_hold_sec": 0.06, "move_sec": 0.10},
        {"turn_sec": 0.07, "attack_hold_sec": 0.06, "move_sec": 0.10},
        {"turn_sec": 0.04, "attack_hold_sec": 0.11, "move_sec": 0.10},
        {"turn_sec": 0.04, "attack_hold_sec": 0.06, "move_sec": 0.24},
        {"turn_sec": 0.04, "attack_hold_sec": 0.06, "move_sec": 0.30},
    ):
        _write_yaml(jobs / "magician.yaml", dict(mg_job, input_timing=bad))
        with pytest.raises(ValueError, match="input_timing"):
            loadout.resolve(base, "magician", "shiftgolf")

    _write_yaml(jobs / "magician.yaml", mg_job)
    no_age = deepcopy(base)
    no_age["navigation"]["local_target"].pop("max_age_sec")
    with pytest.raises(ValueError, match="max_age_sec"):
        loadout.resolve(no_age, "magician", "shiftgolf")


@pytest.mark.parametrize("value", [True, 0, 1.5, 9999])
def test_patrol_confirmation_respects_support_history(isolated_root, base, value):
    job = isolated_root / "config/profiles/mscw_classic/jobs/assassin.yaml"
    _write_yaml(job, dict(_read_yaml(job), patrol_settle_frames=value))
    with pytest.raises(ValueError, match="patrol_settle_frames"):
        loadout.resolve(base, "assassin", attack_key="jump+a")
