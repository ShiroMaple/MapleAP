"""
Unified frozen-safe and portable resource / writable runtime path resolution.

Design rules:
- Inside a PyInstaller frozen executable (`sys.frozen`):
  * Readable defaults prefer overrides in `get_runtime_root()` and fall back to
    the bundled copies in `get_bundle_root()`.
  * Writable files use the portable directory beside the executable or, for a
    macOS app bundle, the user's Application Support directory.
- In source/pytest execution (`not sys.frozen`), relative paths preserve exact CWD
  semantics while also falling back to repository root if launched from another directory.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import List


def is_frozen() -> bool:
    """Return True when executing inside a frozen bundle (e.g. PyInstaller)."""
    return bool(getattr(sys, "frozen", False))


def get_runtime_root() -> str:
    """Return the application directory for persistent files and overrides."""
    if is_frozen():
        executable_dir = os.path.dirname(os.path.abspath(sys.executable))
        if sys.platform == "darwin":
            contents_dir = os.path.dirname(executable_dir)
            app_dir = os.path.dirname(contents_dir)
            if os.path.basename(contents_dir) == "Contents" and app_dir.endswith(".app"):
                support_dir = os.environ.get("MSAP_MAC_APP_SUPPORT_DIR", "~/Library/Application Support/MSAP")
                return os.path.abspath(os.path.expanduser(support_dir))
        return executable_dir
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def get_bundle_root() -> str:
    """Return the read-only resource bundle root (`sys._MEIPASS` when frozen)."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return os.path.abspath(str(sys._MEIPASS))
    return get_runtime_root()


def get_assets_root(project_root=None) -> str:
    """Resolve a single complete asset pack for this process.

    A pinned directory never falls through to another installation.
    """
    override = os.environ.get("MSAP_ASSETS_DIR")
    if override:
        location = Path(override).expanduser()
        if not location.is_absolute():
            raise ValueError("MSAP_ASSETS_DIR must be an absolute assets directory")
        return str(location.resolve())
    if not is_frozen():
        return str(Path(project_root or get_runtime_root()) / "assets")
    runtime = Path(get_runtime_root()) / "assets"
    if sys.platform == "darwin":
        app = Path(sys.executable).absolute().parents[2]
        if app.suffix == ".app":
            # Finder may launch only the .app under AppTranslocation. Prefer
            # its signed, version-matched pack over leftovers from older builds.
            embedded = app / "Contents" / "Resources" / "assets"
            if embedded.is_dir():
                return str(embedded)
            portable = app.parent / "assets"
            if portable.is_dir() or not runtime.is_dir():
                return str(portable)
    return str(runtime)


def asset_path(path, *, project_root=None) -> Path:
    """Map an assets/... reference to a standalone pack. Preserve explicit test paths."""
    ref = Path(path).expanduser()
    if ref.is_absolute():
        return ref
    if ref.parts and ref.parts[0] == "assets":
        if ".." in ref.parts:
            raise ValueError("Invalid asset path")
        return Path(get_assets_root(project_root)).joinpath(*ref.parts[1:])
    return Path(project_root or get_bundle_root()) / ref


def resolve_resource_path(path: str) -> str:
    """Resolve a relative read-only config/resource file path safely in source or frozen builds."""
    if not path or os.path.isabs(path):
        return path

    if Path(path).parts[:1] == ("assets",):
        return str(asset_path(path))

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
    if Path(rel_dir).parts[:1] == ("assets",):
        root = asset_path(rel_dir)
        return [str(root)] if root.is_dir() else []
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
    In frozen mode, relative paths resolve under the persistent runtime root.
    """
    if not path or os.path.isabs(path):
        return path
    if is_frozen():
        return os.path.normpath(os.path.join(get_runtime_root(), path))
    return path


def resolve_writable_from_path(path: str) -> str:
    """
    Map an existing file/dir path (possibly located inside read-only `_MEIPASS`)
    to its equivalent under the persistent runtime root.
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
