"""Local, untrusted onboarding drafts. Never a source of verified loadouts."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import os
import tempfile

from src.core.game_profiles import game_version, layout_for
from src.core.paths import get_runtime_root


def character_draft(selection, identity, profile, *, bindings=None, root=None):
    """Keep each account name/job pair separate, even after an advancement."""
    if not identity or identity.matched or not re.fullmatch(r"\w{1,40}", identity.name or ""):
        return None
    if not identity.job or identity.job not in profile["vision"]["player_identity"]["job_labels"]:
        return None
    version = game_version(selection)
    if version != profile.get("game_version"):
        return None
    who = {"version": version, "job": identity.job, "name": identity.name}
    uid = sha256(json.dumps(who, sort_keys=True).encode()).hexdigest()
    path = Path(root or get_runtime_root()) / "config/characters" / (uid + ".json")
    data = {"identity": who, "calibration": "pending", "layouts": {}}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf8"))
        if (not isinstance(data, dict) or data.get("identity") != who or data.get("calibration") != "pending"
                or not isinstance(data.get("layouts"), dict)):
            raise ValueError(f"Invalid character draft {path}")
    layout = layout_for(selection) or profile.get("keyboard_layout", "default")
    if layout not in ("classic", "modern", "default"):
        return None
    if bindings is None and layout in data["layouts"]:
        return data["layouts"][layout]
    if (bindings is None and version == "classic_cn" and layout == "classic"
            and "default" in data["layouts"]):
        # Before CN supported multiple key presets, its sole draft was named default.
        return data["layouts"]["default"]
    defaults = profile.get("keybindings", {})
    fields = ("attack", "jump", "potion_hp", "potion_mp")
    if bindings is not None:
        from src.core.keys import _conflict_key, normalize_binding_key, profile_capture_keys
        keys = {_conflict_key(v) for v in profile.get("desktop_hotkeys", {}).values()}
        keys.update(profile_capture_keys(profile))
        keys.update(_conflict_key(defaults[k]) for k in ("left", "right", "up", "down") if k in defaults)
        for key, value in bindings.items():
            canonical = _conflict_key(normalize_binding_key(value, key))
            if key not in fields or not value or canonical in keys:
                raise ValueError(f"Invalid or conflicting key · {key} / {value}")
            keys.add(canonical)
    data["layouts"][layout] = bindings if bindings is not None else {
        key: defaults[key] for key in fields if defaults.get(key)}
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as handle:
        temp = Path(handle.name)
        json.dump(data, handle, ensure_ascii=False, indent=2)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return data["layouts"][layout]
