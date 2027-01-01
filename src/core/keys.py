"""Canonical single keys and conflict detection shared by all layouts."""
from collections.abc import Mapping
from typing import Any
import string

_PUNCTUATION_KEYS = ("-", "=", ",", ".", "/", ";", "'", "`", "[", "]", "\\")
_SPECIAL_KEYS = (
    "escape",
    "backspace",
    "tab",
    "enter",
    "space",
    "caps_lock",
    "insert",
    "delete",
    "home",
    "end",
    "page up",
    "page down",
    "up",
    "down",
    "left",
    "right",
    "ctrl",
    "alt",
    "shift",
)
VALID_KEYS: frozenset[str] = frozenset(
    (
        *string.ascii_lowercase,
        *string.digits,
        *_PUNCTUATION_KEYS,
        *_SPECIAL_KEYS,
        *(f"f{n}" for n in range(1, 13)),
    )
)

_KEY_ALIASES: dict[str, str] = {
    "esc": "escape",
    "equal": "=",
    "equals": "=",
    "＝": "=",
    "page_up": "page up",
    "page_down": "page down",
}

_MODIFIER_CONFLICT_MAP: dict[str, str] = {
    "left_ctrl": "ctrl",
    "right_ctrl": "ctrl",
    "left_alt": "alt",
    "right_alt": "alt",
    "left_shift": "shift",
    "right_shift": "shift",
    "left ctrl": "ctrl",
    "right ctrl": "ctrl",
    "left alt": "alt",
    "right alt": "alt",
    "left shift": "shift",
    "right shift": "shift",
}

_SPACED_KEYS = frozenset(("page up", "page down"))


def canonical_key_name(raw: str) -> str:
    """Resolve aliases for display and input. Validate user bindings separately."""
    norm = raw.strip().lower()
    return _KEY_ALIASES.get(norm, norm)


def _conflict_key(raw: str) -> str:
    norm = canonical_key_name(raw)
    return _MODIFIER_CONFLICT_MAP.get(norm, norm)


def profile_capture_keys(profile: Mapping[str, Any], platform: str | None = None) -> tuple[str, ...]:
    """Preserve profile order for the menu. Portable game bindings reserve both platforms."""
    options = profile.get("desktop_capture_keys")
    if not isinstance(options, Mapping):
        return ()
    return tuple(dict.fromkeys(
        _conflict_key(key)
        for system, keys in options.items()
        if (platform is None or platform == system) and isinstance(keys, (list, tuple))
        for key in keys if isinstance(key, str) and key.strip()
    ))


def normalize_binding_key(raw: Any, field: str) -> str:
    """Validate one explicit single-key override and return its canonical key name."""
    if not isinstance(raw, str):
        raise ValueError(f"Invalid {field}: expected a key name string")
    if not raw or not raw.strip():
        raise ValueError(f"Invalid {field}: blank key binding")
    if raw != raw.strip():
        raise ValueError(f"Invalid {field}: leading or trailing whitespace in {raw!r}")
    norm = raw.lower()
    if "+" in norm:
        raise ValueError(f"Invalid {field}: multi-key binding is not allowed: {raw!r}")
    if any(ch.isspace() for ch in norm) and norm not in _SPACED_KEYS:
        raise ValueError(f"Invalid {field}: multi-key or whitespace binding is not allowed: {raw!r}")
    canon = canonical_key_name(norm)
    if canon not in VALID_KEYS:
        raise ValueError(f"Invalid {field}: unknown or unsupported key {raw!r}")
    return canon
