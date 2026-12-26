"""Pure-Python session helpers for V0.15 patrol mode handoffs and manual packets."""
from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
import json
import math
from typing import Any


def _is_positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def validate_support(
    snapshot: Any,
    *,
    profile: str,
    job: str,
    character: str,
    expected: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and detach a ``final.support`` handoff snapshot for one round."""
    if not isinstance(snapshot, dict):
        raise ValueError("Invalid support snapshot")
    if not (profile and job and character):
        raise ValueError("Missing round identity")
    if (
        snapshot.get("profile") != profile
        or snapshot.get("job") != job
        or snapshot.get("character") != character
    ):
        raise ValueError("Support snapshot identity mismatch")
    window = snapshot.get("window")
    pid = snapshot.get("pid")
    if not (_is_positive_int(window) and _is_positive_int(pid)):
        raise ValueError("Invalid support window or pid")
    if expected is not None and (
        expected.get("profile") != profile
        or expected.get("job") != job
        or expected.get("character") != character
        or expected.get("window") != window
        or expected.get("pid") != pid
    ):
        raise ValueError("Support window or process changed")
    try:
        encoded = json.dumps(snapshot, allow_nan=False, separators=(",", ":"))
        clean = json.loads(encoded)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Support snapshot is not strict JSON") from exc
    if not isinstance(clean, dict):
        raise ValueError("Invalid support snapshot")
    return clean


def append_resume_support(args: Sequence[str], snapshot: dict[str, Any] | None) -> list[str]:
    """Return ``args`` with optional trailing ``--resume-support <json>``."""
    out = list(args)
    if snapshot is None:
        return out
    payload = json.dumps(snapshot, allow_nan=False, separators=(",", ":"))
    out.extend(["--resume-support", payload])
    return out


def format_args_for_log(args: Sequence[str]) -> str:
    """Format CLI arguments for GUI logs without leaking raw support snapshots."""
    parts: list[str] = []
    redact_next = False
    for token in args:
        if redact_next:
            parts.append("<resume-support>")
            redact_next = False
            continue
        parts.append(token)
        if token == "--resume-support":
            redact_next = True
    return " ".join(parts)


def extract_vitals(row: Any) -> tuple[float | None, float | None]:
    """Extract validated ``(hp, mp)`` readings without synthesizing decisions."""
    if not isinstance(row, Mapping):
        raise ValueError("Invalid vitals payload")
    values: list[float | None] = []
    for key in ("hp", "mp"):
        val = row.get(key)
        if val is None:
            values.append(None)
        elif _is_finite_number(val):
            values.append(float(val))
        else:
            raise ValueError(f"Invalid {key} reading")
    return values[0], values[1]


def decode_preview_bytes(encoded: Any) -> bytes:
    """Strictly decode a base64 JPEG preview payload."""
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("Invalid preview payload")
    return base64.b64decode(encoded, validate=True)
