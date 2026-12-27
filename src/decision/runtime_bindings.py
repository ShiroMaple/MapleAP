"""Run-local custom keybinding validation and application (profile-first, no side effects)."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from src.core.config import config
from src.core.keys import VALID_KEYS, _conflict_key, normalize_binding_key
from src.decision.loadout import avatar_dir, profile_templates

BINDING_FIELDS: tuple[str, ...] = (
    "attack_binding",
    "pet_food_key",
    "low_trigger",
    "high_trigger",
)
BINDING_CLI_FLAGS: tuple[tuple[str, str], ...] = (
    ("--attack-binding", "attack_binding"),
    ("--pet-food-key", "pet_food_key"),
    ("--low-trigger", "low_trigger"),
    ("--high-trigger", "high_trigger"),
)

_BASIC_MODES = frozenset(("basic", "jump_basic"))
_FIXED_BINDING_FIELDS = ("left", "right", "up", "down", "jump", "potion_hp", "potion_mp", "loot")


class UniqueStringAction(argparse.Action):
    """Argparse action rejecting repeated occurrences of a single-value flag."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            raise argparse.ArgumentError(self, f"{option_string} specified more than once")
        setattr(namespace, self.dest, values)


def add_binding_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the four optional runtime custom-keybinding flags on a CLI parser."""
    for flag, field in BINDING_CLI_FLAGS:
        parser.add_argument(
            flag,
            dest=field,
            default=None,
            action=UniqueStringAction,
            metavar="KEY",
            help=f"Override {field} for this run only (omit for character default)",
        )


def _non_empty_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def profile_hotkeys(profile: Mapping[str, Any]) -> dict[str, str]:
    """Read emergency stop and desktop hotkeys profile-first with config_default fallback."""
    hotkeys: dict[str, str] = {}
    safety = profile.get("safety") if isinstance(profile.get("safety"), Mapping) else {}
    fg = safety.get("focus_guard") if isinstance(safety.get("focus_guard"), Mapping) else {}
    default_fg: Mapping[str, Any] = {}
    if not ("pause_hotkey" in fg and "terminate_hotkey" in fg):
        default_path = Path(config._resolved_default_path())
        if default_path.is_file():
            raw_default = yaml.safe_load(default_path.read_text(encoding="utf-8"))
            if isinstance(raw_default, Mapping):
                ds = raw_default.get("safety") if isinstance(raw_default.get("safety"), Mapping) else {}
                dfg = ds.get("focus_guard") if isinstance(ds.get("focus_guard"), Mapping) else {}
                default_fg = dfg
    for field in ("pause_hotkey", "terminate_hotkey"):
        raw = fg[field] if field in fg else default_fg.get(field)
        if text := _non_empty_str(raw):
            hotkeys[f"safety.focus_guard.{field}"] = _conflict_key(text)
    desktop = profile.get("desktop_hotkeys")
    if isinstance(desktop, Mapping):
        for name, raw in desktop.items():
            if isinstance(name, str) and (text := _non_empty_str(raw)):
                hotkeys[f"desktop_hotkeys.{name}"] = _conflict_key(text)
    return hotkeys


def _collect_fixed_reserved(
    profile: Mapping[str, Any],
    bindings: Mapping[str, Any],
    avatar: Mapping[str, Any],
    mode: str,
) -> dict[str, str]:
    """Map canonical conflict keys to the non-overridden slot that owns them."""
    reserved: dict[str, str] = {}

    def _add(owner: str, raw: Any) -> None:
        if text := _non_empty_str(raw):
            reserved.setdefault(_conflict_key(text), owner)

    for field in _FIXED_BINDING_FIELDS:
        _add(f"keybindings.{field}", bindings.get(field))

    raw_keys = avatar.get("keybindings") if isinstance(avatar.get("keybindings"), Mapping) else {}
    unselected_field = "attack" if mode in _BASIC_MODES else "basic_attack"
    _add(f"character.keybindings.{unselected_field}", raw_keys.get(unselected_field))

    buffs = bindings.get("timed_buffs")
    if isinstance(buffs, Mapping) and isinstance(buffs.get("keys"), Mapping):
        for name, val in buffs["keys"].items():
            _add(f"timed_buffs.{name}", val)
    if isinstance(avatar.get("buff_keys"), Mapping):
        for name, val in avatar["buff_keys"].items():
            _add(f"timed_buffs.{name}", val)

    for source_name, source in (("keybindings.exit_hide", bindings.get("exit_hide")), ("character.exit_hide", avatar.get("exit_hide"))):
        if isinstance(source, Mapping):
            _add(source_name, source.get("key"))

    for owner, ckey in profile_hotkeys(profile).items():
        reserved.setdefault(ckey, owner)

    return reserved


def pet_template(profile_name: str, character: str, settings: Mapping[str, Any]) -> Path:
    if "template" not in settings:
        return avatar_dir(profile_name, character) / "hungry.png"
    name = settings["template"]
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".png"):
        raise ValueError("Invalid pet template")
    return profile_templates(profile_name) / "pets" / name


def desktop_pet(profile: Mapping[str, Any]) -> dict:
    """Prefer the calibrated character. Shared pet support is explicitly opt-in per run."""
    avatar = profile["loadout"]["character"]
    settings = avatar.get("pet_food") or profile.get("vision", {}).get("pet_food")
    if not isinstance(settings, dict) or not _non_empty_str(settings.get("key")):
        return {}
    path = pet_template(profile["profile_name"], avatar["character"], settings)
    return settings if path.is_file() else {}


def apply_runtime_bindings(
    profile: Mapping[str, Any],
    *,
    attack_binding: str | None = None,
    pet_food_key: str | None = None,
    low_trigger: str | None = None,
    high_trigger: str | None = None,
) -> dict[str, Any]:
    """Validate and apply per-run key overrides to a detached copy of a resolved profile.

    All four parameters default to ``None`` (keep character defaults unchanged).
    Any non-``None`` value is strictly validated as a single known key and checked
    against movement, jump, supply, unselected attack keys, timed buffs, exit hide,
    macro triggers, loot, emergency stop hotkeys, and profile desktop hotkeys.
    """
    if not isinstance(profile, Mapping) or not isinstance(profile.get("loadout"), Mapping):
        raise ValueError("Runtime bindings require a resolved loadout")
    if not isinstance(profile.get("keybindings"), Mapping):
        raise ValueError("Invalid profile keybindings")

    raw_overrides = {
        "attack_binding": attack_binding,
        "pet_food_key": pet_food_key,
        "low_trigger": low_trigger,
        "high_trigger": high_trigger,
    }
    if all(val is None for val in raw_overrides.values()):
        return deepcopy(dict(profile))

    overrides: dict[str, str | None] = {
        field: (None if val is None else normalize_binding_key(val, field))
        for field, val in raw_overrides.items()
    }

    result = deepcopy(dict(profile))
    bindings = result["keybindings"]
    ld = result["loadout"]
    job = ld.get("job")
    avatar = ld.get("character")
    if not isinstance(job, Mapping) or not isinstance(avatar, dict):
        raise ValueError("Invalid resolved loadout metadata")
    raw_keys = avatar.get("keybindings")
    if not isinstance(raw_keys, dict):
        raise ValueError("Invalid character keybindings")

    mode = str(ld.get("attack_mode") or "")
    strategy = str(ld.get("attack_strategy") or "")

    # Gate overrides strictly on existing character capabilities and templates.
    if overrides["pet_food_key"] is not None:
        pet_cfg = desktop_pet(result)
        if not pet_cfg:
            raise ValueError("--pet-food-key 当前配置未启用自动喂宠或缺少 hungry.png 模板")
        avatar["pet_food"] = deepcopy(pet_cfg)

    if overrides["low_trigger"] is not None or overrides["high_trigger"] is not None:
        if strategy != "throw":
            raise ValueError("当前职业不支持跳镖宏触发键")
        if overrides["low_trigger"] is not None and not _non_empty_str(raw_keys.get("jump_throw_trigger")):
            raise ValueError("--low-trigger 当前角色未配置矮跳镖触发键")
        if overrides["high_trigger"] is not None:
            trajectory = (job.get("throw_cone") or {}).get("trajectory") if isinstance(job.get("throw_cone"), Mapping) else None
            if (
                not _non_empty_str(raw_keys.get("jump_throw_high_trigger"))
                or not isinstance(trajectory, Mapping)
                or not isinstance(trajectory.get("high_jump"), Mapping)
            ):
                raise ValueError("--high-trigger 当前角色未配置高跳镖触发键")

    effective: dict[str, str] = {}
    eff_attack = overrides["attack_binding"] if overrides["attack_binding"] is not None else _non_empty_str(bindings.get("attack"))
    if not eff_attack:
        raise ValueError("Missing effective attack binding")
    effective["attack_binding"] = _conflict_key(eff_attack)

    eff_pet = overrides["pet_food_key"] if overrides["pet_food_key"] is not None else _non_empty_str(bindings.get("pet_food"))
    if eff_pet:
        effective["pet_food_key"] = _conflict_key(eff_pet)

    if strategy == "throw":
        eff_low = overrides["low_trigger"] if overrides["low_trigger"] is not None else _non_empty_str(raw_keys.get("jump_throw_trigger"))
        if eff_low:
            effective["low_trigger"] = _conflict_key(eff_low)
        eff_high = overrides["high_trigger"] if overrides["high_trigger"] is not None else _non_empty_str(raw_keys.get("jump_throw_high_trigger"))
        if eff_high:
            effective["high_trigger"] = _conflict_key(eff_high)

    reserved = _collect_fixed_reserved(result, bindings, avatar, mode)
    owners: dict[str, str] = {}
    for field, ckey in effective.items():
        if ckey in reserved:
            raise ValueError(f"Conflicting {field} key {ckey!r}: already bound to {reserved[ckey]}")
        if ckey in owners:
            raise ValueError(f"Conflicting {field} key {ckey!r}: duplicates {owners[ckey]}")
        owners[ckey] = field

    # Apply strictly to the detached run-local copy.
    if overrides["attack_binding"] is not None:
        key = overrides["attack_binding"]
        bindings["attack"] = key
        raw_keys["basic_attack" if mode in _BASIC_MODES else "attack"] = key
    if overrides["pet_food_key"] is not None:
        key = overrides["pet_food_key"]
        bindings["pet_food"] = key
        avatar["pet_food"]["key"] = key
    if overrides["low_trigger"] is not None:
        raw_keys["jump_throw_trigger"] = overrides["low_trigger"]
    if overrides["high_trigger"] is not None:
        raw_keys["jump_throw_high_trigger"] = overrides["high_trigger"]

    ld["runtime_bindings"] = {field: val for field, val in overrides.items() if val is not None}
    return result
