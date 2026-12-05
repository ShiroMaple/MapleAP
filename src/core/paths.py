"""
Unified frozen-safe and portable resource / writable runtime path resolution.

Design rules:
- Inside a PyInstaller frozen executable (`sys.frozen`):
  * Readable bundled defaults (`config/config_default.yaml`, `config/profiles/`,
    `resources/i18n/`, `resources/command_books/`, icons) prefer an adjacent override
    beside the executable (`get_runtime_root()`) first and fall back transparently to
    `sys._MEIPASS` (`get_bundle_root()`).
  * Writable files (`config/config_user.yaml`, `logs/buff_timer.log`) always resolve to
    the portable directory beside the executable so user edits persist across launches.
- In source/pytest execution (`not sys.frozen`), relative paths preserve exact CWD
  semantics while also falling back to repository root if launched from another directory.
"""

from __future__ import annotations

import os
import sys
from typing import List


def is_frozen() -> bool:
    """Return True when executing inside a frozen bundle (e.g. PyInstaller)."""
    return bool(getattr(sys, "frozen", False))


def get_runtime_root() -> str:
    """Return the portable application root directory (executable dir when frozen)."""
    if is_frozen():
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def get_bundle_root() -> str:
    """Return the read-only resource bundle root (`sys._MEIPASS` when frozen)."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return os.path.abspath(str(sys._MEIPASS))
    return get_runtime_root()


def resolve_resource_path(path: str) -> str:
    """Resolve a relative read-only config/resource file path safely in source or frozen builds."""
    if not path or os.path.isabs(path):
        return path

    runtime_candidate = os.path.normpath(os.path.join(get_runtime_root(), path))
    bundle_candidate = os.path.normpath(os.path.join(get_bundle_root(), path))

    if is_frozen():
        if os.path.exists(runtime_candidate):
            return runtime_candidate
        return bundle_candidate

    if os.path.exists(path):
        return path
    if os.path.exists(bundle_candidate):
        return bundle_candidate
    return path


def resolve_resource_dirs(rel_dir: str) -> List[str]:
    """
    Return existing resource directories ordered from highest override priority to bundled fallback.
    Deduplicates resolved absolute paths while preserving order.
    """
    candidates: List[str] = []
    if os.path.isabs(rel_dir):
        candidates.append(os.path.normpath(rel_dir))
    elif is_frozen():
        candidates.append(os.path.normpath(os.path.join(get_runtime_root(), rel_dir)))
        candidates.append(os.path.normpath(os.path.join(get_bundle_root(), rel_dir)))
    else:
        candidates.append(rel_dir)
        candidates.append(os.path.normpath(os.path.join(get_bundle_root(), rel_dir)))

    seen = set()
    resolved: List[str] = []
    for cand in candidates:
        norm = os.path.normcase(os.path.abspath(cand))
        if norm in seen or not os.path.isdir(cand):
            continue
        seen.add(norm)
        resolved.append(cand)
    return resolved


def resolve_writable_path(path: str) -> str:
    """
    Resolve a writable file path.
    In frozen portable mode, relative paths always bind beside the executable rather than CWD or `_MEIPASS`.
    """
    if not path or os.path.isabs(path):
        return path
    if is_frozen():
        return os.path.normpath(os.path.join(get_runtime_root(), path))
    return path


def resolve_writable_from_path(path: str) -> str:
    """
    Map an existing file/dir path (possibly located inside read-only `_MEIPASS`)
    to a persistent writable location beside the frozen executable.
    """
    if not path:
        return path
    if is_frozen() and os.path.isabs(path):
        norm_path = os.path.abspath(path)
        bundle_root = os.path.abspath(get_bundle_root())
        try:
            if os.path.commonpath([norm_path, bundle_root]) == bundle_root:
                rel = os.path.relpath(norm_path, bundle_root)
                return os.path.normpath(os.path.join(get_runtime_root(), rel))
        except ValueError:
            pass
    return resolve_writable_path(path)
