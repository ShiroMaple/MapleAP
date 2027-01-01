"""Offline tests for V0.15/16 runtime custom keybindings across GUI options, Round, CLI, and executors."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from queue import SimpleQueue
import shutil
import subprocess
import sys
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from src.core.config import config
from src.decision import loadout
from src.decision.patrol_options import apply_support_options, configure_run, executor_bindings
from src.decision.runtime_bindings import (
    BINDING_CLI_FLAGS,
    BINDING_FIELDS,
    apply_runtime_bindings,
    normalize_binding_key,
)
from src.decision.v09 import ROOT, command
from src.gui.patrol_options import PatrolSelection, build_arguments, load_profile_spec
from src.gui.patrol_state import Round
from tools import patrol_assist as pa, trial_v111 as runner, trial_v15
from tools.manual_jump import ManualJumpRunner

TIMING = dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003)


def _raw_profile(name: str = "mscw_classic") -> dict:
    return config.profile_data(name)


def _sel(**overrides) -> PatrolSelection:
    base = dict(
        profile="mscw_classic",
        job="assassin",
        character="assassin_main",
        attack_key="jump+a",
        mode="same",
        seconds=120,
        hp_pct=60.0,
        mp_pct=50.0,
        attack_reach=400.0,
    )
    base.update(overrides)
    return PatrolSelection(**base)


def _mag_sel(**overrides) -> PatrolSelection:
    base = dict(
        profile="mscw_classic",
        job="magician",
        character="shiftgolf",
        attack_key="a",
        mode="same",
        seconds=120,
        hp_pct=50.0,
        mp_pct=50.0,
        attack_reach=300.0,
    )
    base.update(overrides)
    return PatrolSelection(**base)


def _flag_value(args: list[str], flag: str) -> str:
    idx = args.index(flag)
    return args[idx + 1]


class _Keys:
    def __init__(self):
        self.down: list[str] = []
        self.up: list[str] = []
        self.released = 0

    def key_down(self, key: str) -> None:
        self.down.append(key)

    def key_up(self, key: str) -> None:
        self.up.append(key)

    def release_all(self) -> None:
        self.released += 1


def _write_temp_profile(monkeypatch, tmp_path: Path, mutate=None) -> Path:
    """Point profile YAML lookup to a temporary copy without touching repo files."""
    raw = _raw_profile()
    if mutate is not None:
        mutate(raw)
    profile_path = tmp_path / "mscw.yaml"
    profile_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    orig_find = config._find_profile_path
    monkeypatch.setattr(
        config,
        "_find_profile_path",
        lambda name: str(profile_path) if name == "mscw_classic" else orig_find(name),
    )
    return profile_path


# ---------------------------------------------------------------------------
# Contract & key normalization
# ---------------------------------------------------------------------------


def test_patrol_selection_tail_contract_and_defaults():
    names = tuple(f.name for f in fields(PatrolSelection))
    assert names[-6:] == BINDING_FIELDS == (
        "attack_binding",
        "pet_food_key",
        "low_trigger",
        "high_trigger",
        "hp_key",
        "mp_key",
    )
    sel = _sel()
    assert (sel.attack_binding, sel.pet_food_key, sel.low_trigger, sel.high_trigger) == ("", "", "", "")

    spec = load_profile_spec("mscw_classic")
    default_args = build_arguments(spec, sel)
    for flag, _ in BINDING_CLI_FLAGS:
        assert flag not in default_args


@pytest.mark.parametrize("raw,expected", [
    ("f", "f"),
    ("F", "f"),
    ("Page Up", "page up"),
    ("page_down", "page down"),
    ("ESC", "escape"),
    ("escape", "escape"),
    ("=", "="),
    ("Equal", "="),
    ("equals", "="),
    ("＝", "="),
    ("-", "-"),
    (",", ","),
    (";", ";"),
    ("f1", "f1"),
    ("f12", "f12"),
    ("6", "6"),
])
def test_normalize_binding_key_valid(raw, expected):
    assert normalize_binding_key(raw, "attack_binding") == expected


@pytest.mark.parametrize("bad", [
    "",
    "   ",
    "\t",
    " f",
    "f ",
    "ctrl+a",
    "jump+a",
    "a+b",
    "+",
    "a b",
    "page  up",
    "a\tb",
    "a,b",
    "f13",
    "unknown_key",
    "left_ctrl",
    "right_alt",
    "cmd",
    None,
    123,
    True,
])
def test_normalize_binding_key_rejects_invalid(bad):
    with pytest.raises(ValueError):
        normalize_binding_key(bad, "attack_binding")


# ---------------------------------------------------------------------------
# build_arguments: assassin, magician, permissions, modes, capability gating
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ("stationary", "same", "paired", "auto"))
def test_build_arguments_assassin_custom_bindings_all_modes(mode):
    spec = load_profile_spec("mscw_classic")
    sel = _sel(
        mode=mode,
        execute=True,
        jump_macros=True,
        attack_binding="F",
        pet_food_key="6",
        low_trigger="X",
        high_trigger="Y",
    )
    args = build_arguments(spec, sel)
    assert _flag_value(args, "--attack-key") == "jump+a"
    assert _flag_value(args, "--attack-binding") == "f"
    assert _flag_value(args, "--pet-food-key") == "6"
    assert _flag_value(args, "--low-trigger") == "x"
    assert _flag_value(args, "--high-trigger") == "y"
    assert "--jump-macros" in args


def test_build_arguments_magician_and_capability_guards():
    spec = load_profile_spec("mscw_classic")
    args = build_arguments(spec, _mag_sel(attack_binding="F", execute=True))
    assert _flag_value(args, "--attack-key") == "a"
    assert _flag_value(args, "--attack-binding") == "f"
    for flag in ("--pet-food-key", "--low-trigger", "--high-trigger"):
        assert flag not in args

    shared_args = build_arguments(spec, _mag_sel(pet_food_key="6"))
    assert _flag_value(shared_args, "--pet-food-key") == "6"
    for bad in (
        dict(pet_food_key="a"),
        dict(low_trigger="x"),
        dict(high_trigger="y"),
        dict(jump_macros=True, execute=True),
        dict(attack_binding="   "),
        dict(attack_binding="ctrl+a"),
        dict(attack_binding=123),
    ):
        with pytest.raises(ValueError):
            build_arguments(spec, _mag_sel(**bad))


def test_build_arguments_preserves_attack_permissions_and_jump_ctrl_trial():
    spec = load_profile_spec("mscw_classic")
    # Cannot smuggle bound basic_attack (ctrl) under jump+a.
    with pytest.raises(ValueError, match="basic_attack"):
        build_arguments(spec, _sel(attack_key="jump+a", attack_binding="ctrl", execute=True))
    # Blocked logical skill mode remains blocked in build_arguments even with a custom binding.
    with pytest.raises(ValueError, match="Unverified attack mode"):
        build_arguments(spec, _sel(attack_key="a", attack_binding="f", execute=True))
    with pytest.raises(ValueError, match="Unverified attack mode"):
        build_arguments(spec, _sel(attack_key="a", attack_binding="ctrl", execute=False))
    # Even on a read-only resolved skill loadout, ctrl cannot be bound under skill mode.
    ro_skill = loadout.resolve(_raw_profile(), "assassin", "assassin_main", execute=False, attack_key="a")
    with pytest.raises(ValueError, match="basic_attack"):
        apply_runtime_bindings(ro_skill, attack_binding="ctrl")

    # Cannot smuggle bound skill attack (a) under ctrl or jump+ctrl.
    for logical in ("ctrl", "jump+ctrl"):
        with pytest.raises(ValueError, match="attack"):
            build_arguments(spec, _sel(attack_key=logical, attack_binding="a", execute=True))

    # Explicit jump+ctrl keeps trial semantics and allows sharing ctrl with macros.
    jc_default = build_arguments(spec, _sel(attack_key="jump+ctrl", execute=True, jump_macros=True))
    assert _flag_value(jc_default, "--attack-key") == "jump+ctrl"
    assert "--attack-binding" not in jc_default
    jc_explicit = build_arguments(
        spec, _sel(attack_key="jump+ctrl", attack_binding="ctrl", execute=True, jump_macros=True)
    )
    assert _flag_value(jc_explicit, "--attack-key") == "jump+ctrl"
    assert _flag_value(jc_explicit, "--attack-binding") == "ctrl"
    jc_rebound = build_arguments(
        spec, _sel(attack_key="jump+ctrl", attack_binding="f", execute=True, jump_macros=True)
    )
    assert _flag_value(jc_rebound, "--attack-binding") == "f"


def test_pet_food_override_requires_hungry_template(tmp_path, monkeypatch):
    root = tmp_path / "config/profiles/mscw_classic"
    shutil.copytree(ROOT / "config/profiles/mscw_classic", root)
    monkeypatch.setattr(loadout, "ROOT", tmp_path)
    assets = loadout.avatar_dir("mscw_classic", "assassin_main")
    shutil.copytree(ROOT / "assets/templates/profiles/mscw_classic/characters/assassin_main", assets)
    hide_icon_src = ROOT / "assets/templates/profiles/mscw_classic/v09/assassin_hide_top.png"
    hide_icon_dst = tmp_path / "assets/templates/profiles/mscw_classic/v09/assassin_hide_top.png"
    hide_icon_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(hide_icon_src, hide_icon_dst)
    (assets / "hungry.png").unlink()

    resolved = loadout.resolve(_raw_profile(), "assassin", "assassin_main", execute=True, attack_key="jump+a")
    with pytest.raises(ValueError, match="hungry.png"):
        apply_runtime_bindings(resolved, pet_food_key="6")

    # Recreating hungry.png restores eligibility.
    img = np.arange(100, dtype=np.uint8).reshape(10, 10)
    assert cv2.imwrite(str(assets / "hungry.png"), img)
    updated = apply_runtime_bindings(resolved, pet_food_key="6")
    assert updated["keybindings"]["pet_food"] == "6"


# ---------------------------------------------------------------------------
# Conflict validation, swaps, profile-first desktop_hotkeys, no global mutation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field,bad_key", [
    ("attack_binding", "left"),
    ("attack_binding", "right"),
    ("attack_binding", "up"),
    ("attack_binding", "down"),
    ("attack_binding", "alt"),
    ("attack_binding", "shift"),
    ("attack_binding", "end"),
    ("attack_binding", "z"),        # loot
    ("attack_binding", "1"),        # timed buff haste
    ("attack_binding", "2"),        # timed buff booster
    ("attack_binding", "4"),        # exit_hide
    ("attack_binding", "5"),        # default pet_food
    ("attack_binding", "c"),        # default low_trigger
    ("attack_binding", "v"),        # default high_trigger
    ("attack_binding", "ctrl"),     # unselected basic_attack
    ("attack_binding", "f9"),       # default focus_guard pause_hotkey
    ("attack_binding", "f10"),      # default focus_guard terminate_hotkey
    ("pet_food_key", "a"),
    ("pet_food_key", "ctrl"),
    ("pet_food_key", "c"),
    ("pet_food_key", "v"),
    ("pet_food_key", "1"),
    ("pet_food_key", "4"),
    ("pet_food_key", "z"),
    ("pet_food_key", "f9"),
    ("low_trigger", "a"),
    ("low_trigger", "ctrl"),
    ("low_trigger", "v"),
    ("low_trigger", "5"),
    ("low_trigger", "4"),
    ("low_trigger", "2"),
    ("low_trigger", "z"),
    ("low_trigger", "f10"),
    ("high_trigger", "a"),
    ("high_trigger", "ctrl"),
    ("high_trigger", "c"),
    ("high_trigger", "5"),
    ("high_trigger", "4"),
    ("high_trigger", "1"),
    ("high_trigger", "z"),
    ("high_trigger", "f9"),
])
def test_conflicts_with_reserved_slots_rejected(field, bad_key):
    base = _raw_profile()
    snap = deepcopy(base)
    resolved = loadout.resolve(base, "assassin", "assassin_main", execute=True, attack_key="jump+a")
    res_snap = deepcopy(resolved)
    with pytest.raises(ValueError, match="Conflicting"):
        apply_runtime_bindings(resolved, **{field: bad_key})
    assert base == snap
    assert resolved == res_snap


def test_potion_bindings_detached_and_validated_for_both_workers():
    base = loadout.resolve(_raw_profile(), "assassin", "assassin_main", execute=True, attack_key="jump+a")
    original = deepcopy(base)
    updated = apply_runtime_bindings(base, hp_key="g", mp_key="h")
    assert base == original
    for keys in (updated["keybindings"], updated["loadout"]["character"]["keybindings"]):
        assert (keys["potion_hp"], keys["potion_mp"]) == ("g", "h")
    for key in ("f12", "f8", "left", "a", "v", "4", "1", "end"):
        with pytest.raises(ValueError):
            apply_runtime_bindings(base, hp_key=key)
    with pytest.raises(ValueError):
        apply_runtime_bindings(base, hp_key="g", mp_key="g")
    args = build_arguments(load_profile_spec("mscw_classic"), _sel(hp_key="g", mp_key="h"))
    plan = Round.prepare("mscw_classic", args)
    for argv in (plan.manual_arguments(), plan.segment(plan.duration)[0]):
        assert _flag_value(argv, "--hp-key") == "g" and _flag_value(argv, "--mp-key") == "h"


def test_pairwise_conflicts_disabled_buff_reservation_and_valid_swaps():
    resolved = loadout.resolve(_raw_profile(), "assassin", "assassin_main", execute=True, attack_key="jump+a")
    # Pairwise conflicts among overridden slots.
    with pytest.raises(ValueError, match="Conflicting"):
        apply_runtime_bindings(resolved, attack_binding="f", pet_food_key="f")
    with pytest.raises(ValueError, match="Conflicting"):
        apply_runtime_bindings(resolved, attack_binding="f", low_trigger="f")
    with pytest.raises(ValueError, match="Conflicting"):
        apply_runtime_bindings(resolved, low_trigger="f", high_trigger="f")

    # Disabled buffs remain reserved so bindings never collide with character buff keys.
    with_disabled = apply_support_options(resolved, disabled_buffs=("haste",))
    with pytest.raises(ValueError, match="Conflicting"):
        apply_runtime_bindings(with_disabled, attack_binding="1")

    # Valid swaps/reassignments work cleanly on a detached copy.
    swapped = apply_runtime_bindings(resolved, low_trigger="v", high_trigger="c")
    assert swapped["loadout"]["character"]["keybindings"]["jump_throw_trigger"] == "v"
    assert swapped["loadout"]["character"]["keybindings"]["jump_throw_high_trigger"] == "c"

    reassigned = apply_runtime_bindings(
        resolved, attack_binding="c", low_trigger="a", pet_food_key="6"
    )
    assert reassigned["keybindings"]["attack"] == "c"
    assert reassigned["loadout"]["character"]["keybindings"]["jump_throw_trigger"] == "a"
    assert reassigned["keybindings"]["pet_food"] == "6"
    # Original resolved profile stays untouched.
    assert resolved["keybindings"]["attack"] == "a"
    assert resolved["keybindings"]["pet_food"] == "5"


@pytest.mark.parametrize("field", BINDING_FIELDS)
def test_capture_is_reserved_for_all_runtime_slots(field):
    resolved = loadout.resolve(_raw_profile(), "assassin", "assassin_main", attack_key="jump+a")
    with pytest.raises(ValueError, match="desktop_capture_keys"):
        apply_runtime_bindings(resolved, **{field: "F7"})


def test_profile_first_desktop_and_focus_hotkeys_and_aliases(tmp_path, monkeypatch):
    orig_cfg = deepcopy(config._config)
    orig_user = config.user_path

    def _mutate(raw: dict) -> None:
        raw["desktop_hotkeys"] = {"toggle": "f8", "stop": "f12", "aux": "page_up"}
        raw.setdefault("safety", {})["focus_guard"] = {
            "pause_hotkey": "esc",
            "terminate_hotkey": "f7",
        }

    _write_temp_profile(monkeypatch, tmp_path, _mutate)
    spec = load_profile_spec("mscw_classic")

    for bad_key in ("f8", "f12", "escape", "esc", "f7", "page up", "page_up"):
        with pytest.raises(ValueError, match="Conflicting"):
            build_arguments(spec, _sel(attack_binding=bad_key))

    # f9/f10 are NOT hardcoded when the profile overrides safety.focus_guard to esc/f7.
    args = build_arguments(spec, _sel(attack_binding="f9", pet_food_key="f10", execute=True))
    assert _flag_value(args, "--attack-binding") == "f9"
    assert _flag_value(args, "--pet-food-key") == "f10"

    assert config._config == orig_cfg
    assert config.user_path == orig_user


def test_no_pet_food_keeps_conflict_check_and_disables_hungry_load(monkeypatch):
    resolved = loadout.resolve(_raw_profile(), "assassin", "assassin_main", execute=True, attack_key="jump+a")
    updated = apply_runtime_bindings(resolved, attack_binding="f", pet_food_key="6")
    configured = apply_support_options(updated, no_pet_food=True)
    with pytest.raises(ValueError, match="Conflicting"):
        apply_runtime_bindings(configured, attack_binding="6", pet_food_key="6")

    bindings = executor_bindings(configured)
    assert bindings["attack"] == "f"
    assert "pet_food" not in bindings

    orig_imread = cv2.imread

    def _forbid_hungry(path, *args, **kwargs):
        if str(path).endswith("hungry.png"):
            raise AssertionError("hungry.png must not load when no_pet_food=True")
        return orig_imread(path, *args, **kwargs)

    monkeypatch.setattr(cv2, "imread", _forbid_hungry)
    pipe = trial_v15.stationary_variant()[0](configured, (300, 610), Mock(waiting=False))
    assert pipe.food is None


# ---------------------------------------------------------------------------
# Round.from_arguments / Round.prepare / auto / resume / manual / with_atlas
# ---------------------------------------------------------------------------


def test_round_from_arguments_segment_resume_manual_and_atlas(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_path", str(tmp_path / "unused.yaml"))
    _write_temp_profile(
        monkeypatch,
        tmp_path,
        lambda raw: raw.__setitem__("desktop_hotkeys", {"toggle": "f8", "stop": "f12"}),
    )
    spec = load_profile_spec("mscw_classic")
    args = build_arguments(
        spec,
        _sel(
            execute=True,
            jump_macros=True,
            edit_bounds=True,
            attack_binding="f",
            pet_food_key="6",
            low_trigger="x",
            high_trigger="y",
        ),
    )
    plan = Round.from_arguments("mscw_classic", args)
    assert plan == Round.prepare("mscw_classic", args)
    assert plan.attack == "jump_throw"
    assert plan.trigger == "jump+a"
    assert (plan.attack_binding, plan.pet_food_key, plan.low_trigger, plan.high_trigger) == ("f", "6", "x", "y")

    fresh, _ = plan.segment(60, resume=False)
    resumed, _ = plan.segment(30, resume=True)
    for seg in (fresh, resumed):
        assert _flag_value(seg, "--attack-key") == "jump+a"
        assert _flag_value(seg, "--attack-binding") == "f"
        assert _flag_value(seg, "--pet-food-key") == "6"
        assert _flag_value(seg, "--low-trigger") == "x"
        assert _flag_value(seg, "--high-trigger") == "y"
        assert "--jump-macros" in seg

    manual_args = plan.manual_arguments()
    assert manual_args == [
        "--manual-assist", "--profile", "mscw_classic",
        "--job", "assassin", "--character", "assassin_main",
        "--execute",
        "--jump-macros",
        "--attack-binding", "f",
        "--pet-food-key", "6",
        "--low-trigger", "x",
        "--high-trigger", "y",
    ]
    assert "--attack-key" not in manual_args

    # Round rejects invalid, duplicate, blank, and desktop_hotkeys conflicts.
    for bad_tail in (
        ["--attack-binding", "f8"],
        ["--attack-binding", "ctrl"],
        ["--attack-binding", "   "],
        ["--attack-binding", "f", "--attack-binding", "g"],
    ):
        base_no_override = build_arguments(spec, _sel(execute=True))
        with pytest.raises(ValueError):
            Round.from_arguments("mscw_classic", [*base_no_override, *bad_tail])

    # without_edit_bounds preserves custom bindings.
    stripped = plan.without_edit_bounds()
    assert (stripped.attack_binding, stripped.pet_food_key, stripped.low_trigger, stripped.high_trigger) == (
        "f", "6", "x", "y"
    )

    # Clearing atlas preserves bindings and validates with round overrides.
    cleared = stripped.with_atlas("")
    assert (cleared.attack_binding, cleared.pet_food_key, cleared.low_trigger, cleared.high_trigger) == (
        "f", "6", "x", "y"
    )

    # Explicit jump+ctrl passes Round.from_arguments and keeps trial mode.
    jc_args = build_arguments(
        spec, _sel(attack_key="jump+ctrl", attack_binding="ctrl", execute=True, jump_macros=True)
    )
    jc_plan = Round.from_arguments("mscw_classic", jc_args)
    assert jc_plan.attack == "jump_basic"
    assert jc_plan.attack_binding == "ctrl"


# ---------------------------------------------------------------------------
# Manual assist, macro shared output key, executors & pet food key
# ---------------------------------------------------------------------------


def test_patrol_assist_parser_profile_macro_and_activity_keys(tmp_path, monkeypatch):
    _write_temp_profile(
        monkeypatch,
        tmp_path,
        lambda raw: raw.__setitem__("desktop_hotkeys", {"toggle": "f8", "stop": "f12"}),
    )
    raw = yaml.safe_load((tmp_path / "mscw.yaml").read_text(encoding="utf-8"))
    raw_snap = deepcopy(raw)

    args = pa._parse_args([
        "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
        "--execute", "--jump-macros",
        "--attack-binding", "F", "--pet-food-key", "6", "--low-trigger", "X", "--high-trigger", "Y",
    ])
    profile, macro_cfg = pa._resolve_manual_profile(raw, args)
    assert raw == raw_snap
    assert profile["keybindings"]["attack"] == "f"
    assert profile["keybindings"]["pet_food"] == "6"
    assert macro_cfg["attack_key"] == "f"
    assert macro_cfg["jump_key"] == "alt"
    assert macro_cfg["triggers"] == {"normal": "x", "high": "y"}
    assert pa._activity_key_names(profile, executor_bindings(profile)) == ["f", "ctrl", "alt"]

    # Macro trigger keys are never emitted as game output.
    keys = _Keys()
    mrunner = ManualJumpRunner(
        keys, macro_cfg, lambda: False, lambda _sec: False, clock=Mock(return_value=10.0)
    )
    _, atk_at = mrunner.fire("high")
    assert atk_at is not None
    assert keys.down == ["alt", "f"]
    assert keys.up == ["f", "alt"]
    assert "x" not in keys.down and "y" not in keys.down

    # Magician supports attack_binding override only.
    mg_args = pa._parse_args([
        "--profile", "mscw_classic", "--job", "magician", "--character", "shiftgolf",
        "--execute", "--attack-binding", "F",
    ])
    mg_prof, mg_macro = pa._resolve_manual_profile(raw, mg_args)
    assert mg_macro is None
    assert mg_prof["keybindings"]["attack"] == "f"
    assert pa._activity_key_names(mg_prof, executor_bindings(mg_prof)) == ["f", "alt"]

    # Manual parser rejects --attack-key, duplicates, blanks, ctrl smuggling, and hotkey conflicts.
    with pytest.raises(SystemExit):
        pa._parse_args([
            "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
            "--execute", "--attack-key", "jump+a",
        ])
    with pytest.raises(SystemExit):
        pa._parse_args([
            "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
            "--execute", "--attack-binding", "f", "--attack-binding", "g",
        ])
    for extra in (
        ["--attack-binding", "ctrl"],
        ["--attack-binding", ""],
        ["--low-trigger", "f8"],
        ["--pet-food-key", "f12"],
        ["--attack-binding", "f", "--low-trigger", "f"],
    ):
        bad_args = pa._parse_args([
            "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
            "--execute", "--jump-macros", *extra,
        ])
        with pytest.raises(ValueError):
            pa._resolve_manual_profile(raw, bad_args)


def test_executors_share_overridden_attack_macro_and_pet_food_keys():
    raw = _raw_profile()
    base = loadout.resolve(raw, "assassin", "assassin_main", execute=True, attack_key="jump+a")
    overridden = apply_runtime_bindings(
        base, attack_binding="f", pet_food_key="6", low_trigger="x", high_trigger="y"
    )
    prepared = apply_support_options(configure_run(overridden, stationary=True))
    macro_cfg = pa.load_macro_config(raw, "assassin", "assassin_main", resolved_profile=prepared)
    assert macro_cfg["attack_key"] == "f"
    assert macro_cfg["triggers"] == {"normal": "x", "high": "y"}

    feeds = SimpleQueue()
    loots = SimpleQueue()
    pipe_cls, ex_cls, _ = trial_v15.stationary_variant()
    pipe = pipe_cls(prepared, (300, 610), Mock(waiting=False), feed_events=feeds, loot_events=loots)
    keys = _Keys()
    ex = ex_cls(
        keys,
        executor_bindings(prepared),
        TIMING,
        pipe.policy.cfg,
        lambda: None,
        500.0,
        25.0,
        clock=Mock(return_value=10.0),
        cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"],
        supply_guard=Mock(),
        supply_pulse=0.001,
        feed_events=feeds,
        loot_events=loots,
    )
    ex.cancel.wait = Mock(return_value=False)
    ex.enable_macros(macro_cfg, lambda: "normal")

    # Automatic attack (with buffs satisfied and macro reader idle) emits alt + f (never a, x, y).
    if ex.buffs:
        ex.timers.sent("haste", 10.0, 0.0)
        ex.timers.sent("booster", 10.0, 0.0)
    atk_row = dict(
        **command("attack", "direct", "right"),
        phase="combat",
        travel=False,
        facing="right",
        stationary=False,
        throw_mode="normal",
        time=15.0,
        valid_until=500.0,
        platform=dict(x=300, feet=580, left=100, right=500),
        position=(300, 610),
        head_only=False,
    )
    atk_row["eligible"] = True
    ex.clock = Mock(return_value=15.0)
    ex.latest = atk_row
    ex.read_trigger = lambda: None
    assert ex.apply(atk_row, 15.0, 90.0) == "attack"
    assert keys.down == ["alt", "f"]
    assert "x" not in keys.down and "y" not in keys.down and "a" not in keys.down

    # Macro trigger emits the exact same overridden output key (alt + f), never trigger keys.
    keys.down.clear()
    ex.read_trigger = lambda: "normal"
    ex.ready = 0.0
    ex.macro.next_due = 0.0
    macro_row = dict(atk_row, time=20.0)
    ex.clock = Mock(return_value=20.0)
    ex.latest = macro_row
    assert ex.apply(macro_row, 20.0, 90.0) == "macro_normal"
    assert keys.down == ["alt", "f"]
    assert "x" not in keys.down and "y" not in keys.down and "a" not in keys.down

    # Hungry pet emits overridden key "6" (never default "5").
    keys.down.clear()
    ex.read_trigger = lambda: None
    ex.ready = 0.0
    ex.macro.next_due = 0.0
    hungry_row = dict(
        **command("wait", "empty"),
        phase="combat",
        travel=False,
        platform=dict(x=300, feet=580, left=100, right=500),
        position=(300, 610),
        facing="right",
        head_only=False,
        supply=None,
        hungry=True,
        valid_until=500.0,
        time=25.0,
    )
    ex.clock = Mock(return_value=25.0)
    ex.latest = hungry_row
    assert ex.apply(hungry_row, 25.0, 90.0) == "pet_food"
    assert keys.down == ["6"]

    # Explicit jump+ctrl macro shares ctrl (not default "a").
    jc_base = loadout.resolve(raw, "assassin", "assassin_main", execute=True, attack_key="jump+ctrl")
    jc_macro = pa.load_macro_config(raw, "assassin", "assassin_main", resolved_profile=jc_base)
    assert jc_macro["attack_key"] == "ctrl"
    assert jc_macro["triggers"] == {"normal": "c", "high": "v"}
    jc_keys = _Keys()
    jc_runner = ManualJumpRunner(
        jc_keys, jc_macro, lambda: False, lambda _sec: False, clock=Mock(return_value=10.0)
    )
    jc_runner.fire("normal")
    assert jc_keys.down == ["alt", "ctrl"]
    assert "c" not in jc_keys.down and "a" not in jc_keys.down


# ---------------------------------------------------------------------------
# Real integrated CLI paths (trial_v15 --check-loadout & non-integrated guard)
# ---------------------------------------------------------------------------


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "tools.trial_v15", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_trial_v15_cli_check_loadout_success_and_rejections():
    ok = _run_cli(
        "--profile", "mscw_classic",
        "--job", "assassin",
        "--character", "assassin_main",
        "--attack-key", "jump+a",
        "--attack-binding", "f",
        "--pet-food-key", "6",
        "--low-trigger", "x",
        "--high-trigger", "y",
        "--jump-macros",
        "--check-loadout",
    )
    assert ok.returncode == 0, ok.stderr + ok.stdout
    assert "X 矮跳 / Y 高跳" in ok.stdout

    ok_jc = _run_cli(
        "--profile", "mscw_classic",
        "--job", "assassin",
        "--character", "assassin_main",
        "--attack-key", "jump+ctrl",
        "--attack-binding", "ctrl",
        "--jump-macros",
        "--check-loadout",
    )
    assert ok_jc.returncode == 0, ok_jc.stderr + ok_jc.stdout

    ok_mg = _run_cli(
        "--profile", "mscw_classic",
        "--job", "magician",
        "--character", "shiftgolf",
        "--attack-key", "a",
        "--attack-binding", "f",
        "--check-loadout",
    )
    assert ok_mg.returncode == 0, ok_mg.stderr + ok_mg.stdout

    for bad_args in (
        ["--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a", "--attack-binding", "ctrl"],
        ["--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a", "--attack-binding", ""],
        ["--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a", "--attack-binding", "f", "--attack-binding", "g"],
        ["--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a", "--low-trigger", "f9"],
        ["--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a", "--attack-binding", "f", "--low-trigger", "f"],
        ["--job", "magician", "--character", "shiftgolf", "--attack-key", "a", "--pet-food-key", "a"],
        ["--job", "magician", "--character", "shiftgolf", "--attack-key", "a", "--low-trigger", "x"],
    ):
        res = _run_cli("--profile", "mscw_classic", *bad_args, "--check-loadout")
        assert res.returncode != 0


def test_trial_v111_rejects_custom_bindings_when_not_integrated():
    ns = Mock(
        profile="mscw_classic",
        stationary=False,
        stationary_return=False,
        stationary_return_priority_px=None,
        stationary_loot=False,
        unlimited=False,
        attack_binding="f",
        pet_food_key=None,
        low_trigger=None,
        high_trigger=None,
    )
    with pytest.raises(ValueError, match="V0.15"):
        runner.run(ns, integrated=False)


def test_trial_v111_integrated_passes_bindings_to_loadout_macro_and_observer(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_path", str(tmp_path / "unused.yaml"))
    orig_cfg = deepcopy(config._config)
    _write_temp_profile(
        monkeypatch,
        tmp_path,
        lambda raw: raw.__setitem__("desktop_hotkeys", {"toggle": "f8", "stop": "f12"}),
    )
    captured = {}
    orig_load_macro = pa.load_macro_config

    def _spy_macro(raw_profile, job, character, **kwargs):
        cfg = orig_load_macro(raw_profile, job, character, **kwargs)
        captured["macro"] = cfg
        captured["resolved"] = kwargs.get("resolved_profile")
        return cfg

    monkeypatch.setattr(pa, "load_macro_config", _spy_macro)
    try:
        args = type("Args", (), dict(
            profile="mscw_classic",
            job="assassin",
            character="assassin_main",
            attack_key="jump+a",
            attack_binding="f",
            pet_food_key="6",
            low_trigger="x",
            high_trigger="y",
            floor_strategy="same",
            attack_reach=400.0,
            hp_pct=60.0,
            mp_pct=50.0,
            seconds=60,
            unlimited=False,
            include_candidates=False,
            predict_attacks=False,
            one_shot=False,
            disable_buff=[],
            no_pet_food=False,
            edit_bounds=False,
            platform_atlas=None,
            stationary=False,
            stationary_return=False,
            stationary_loot=False,
            skip_aligned_turn=False,
            strike_samples=False,
            final_only=True,
            no_tail=True,
            jump_macros=True,
            check_loadout=True,
            check_startup=False,
            execute=False,
            read_only=False,
            baseline=False,
            scene="test",
            output=None,
        ))()
        runner.run(args, variant=trial_v15.variant(), stationary_variant=trial_v15.stationary_variant(), integrated=True)
        assert captured["macro"]["attack_key"] == "f"
        assert captured["macro"]["triggers"] == {"normal": "x", "high": "y"}
        assert captured["resolved"]["keybindings"]["pet_food"] == "6"

        # Desktop hotkey conflict fails in integrated run before any capture/input.
        args.attack_binding = "f8"
        with pytest.raises(ValueError, match="Conflicting"):
            runner.run(args, variant=trial_v15.variant(), stationary_variant=trial_v15.stationary_variant(), integrated=True)
    finally:
        config._config = orig_cfg
