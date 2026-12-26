"""Resolve a game version and a keyboard layout to the same immutable calibration.

The old machine key is also in the atlas, route and bounds file paths. Retain it
as the calibration identity so upgrading cannot orphan or duplicate annotations.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml


def game_version(profile: str) -> str:
    return "mscw" if profile in ("mscw", "mscw_classic", "mscw_modern") else profile


def calibration_id(profile: str) -> str:
    return "mscw_classic" if game_version(profile) == "mscw" else profile


def selection_id(profile: str) -> str:
    return "mscw_classic" if profile == "mscw" else profile


def layout_for(profile: str) -> str | None:
    if game_version(profile) != "mscw":
        return None
    return "modern" if profile == "mscw_modern" else "classic"


def apply_layout(profile: dict, selection: str, path: str | Path) -> dict:
    """Overlay only key names, never detection, combat or safety configuration."""
    if game_version(selection) != "mscw":
        return profile
    if profile.get("game_version") != "mscw":
        raise ValueError("MSCW version mismatch")
    if profile.get("profile_name") != calibration_id(selection):
        raise ValueError("MSCW calibration ID mismatch")
    if layout_for(selection) == "classic":
        return profile
    layer_path = Path(path).parent.parent / "layouts" / "mscw" / "modern.yaml"
    layer = yaml.safe_load(layer_path.read_text(encoding="utf8"))
    if (not isinstance(layer, dict) or layer.get("game_version") != "mscw"
            or layer.get("keyboard_layout") != "modern"
            or not isinstance(layer.get("keybindings"), dict)
            or not {"left", "right", "up", "down", "attack", "jump"} <= layer["keybindings"].keys()
            or not isinstance(layer.get("character_fields"), list)
            or not all(isinstance(v, str) and v.strip() for v in layer["keybindings"].values())
            or set(layer.get("character_fields", ())) != {"attack", "jump"}):
        raise ValueError(f"Invalid key layout in {layer_path}")
    from src.core.keys import _conflict_key, normalize_binding_key
    required = ("left", "right", "up", "down", "jump", "attack")
    values = [_conflict_key(normalize_binding_key(layer["keybindings"][k], k)) for k in required]
    if len(set(values)) != len(required) or set(values).intersection(profile.get("desktop_hotkeys", {}).values()):
        raise ValueError(f"Conflicting layout keys in {layer_path}")
    result = deepcopy(profile)
    result["keyboard_layout"] = layer["keyboard_layout"]
    result["keybindings"].update(layer["keybindings"])
    result["character_bindings"] = {field: layer["keybindings"][field] for field in layer["character_fields"]}
    return result


def layout_avatar(profile: dict, avatar: dict) -> dict:
    """Character YAMLs predate layouts. Keep all potions, macros and support keys."""
    if not profile.get("character_bindings"):
        return avatar
    data = deepcopy(avatar)
    old = data["keybindings"]["attack"]
    data["keybindings"].update(profile["character_bindings"])
    if data.get("attack_key") == old:
        data["attack_key"] = data["keybindings"]["attack"]
    return data
