"""Shared desktop package config allowlist and bundled-data verifier."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
import posixpath
import re
from typing import Iterable

DEFAULT_CONFIG = "config/config_default.yaml"

PROFILE_CONFIGS = ("config/profiles/classic_cn.yaml", "config/profiles/classic_cn/loadouts.yaml", "config/profiles/mscw.yaml")
LAYOUT_CONFIGS = ("config/layouts/mscw/modern.yaml", "config/layouts/classic_cn/modern.yaml")
MSCW_CLASSIC_CONFIGS = tuple(
    f"config/profiles/mscw_classic/{name}"
    for name in (
        "atlas.yaml", "cast_timing.yaml", "cloud_review.yaml", "loadouts.yaml", "recovery_v132.yaml",
        "characters/assassin_main.yaml", "characters/shiftgolf.yaml",
        "jobs/assassin.yaml", "jobs/magician.yaml",
        "v09.yaml", "v10.yaml", "v111.yaml", "v112.yaml",
        "v121.yaml", "v122.yaml", "v123.yaml", "v124.yaml", "v125.yaml",
        "v13.yaml", "v131.yaml", "v132.yaml",
    )
)
DESKTOP_RESOURCES = (
    "resources/icons/MSAP.ico",
    *(f"resources/ui/{name}.png" for name in (
        "logo", "autumn", "moon", "meadow", "sakura", "check-light", "check-dark",
        "up-ink", "up-pale", "down-ink", "down-pale",
        "pixel-leaf", "pixel-box", "pixel-map", "pixel-diary", "pixel-potion", "pixel-spark", "pixel-pet",
    )),
    "resources/i18n/en_US.yaml",
    "resources/i18n/zh_CN.yaml",
    "resources/i18n/zh_TW.yaml",
    "resources/routines/sample.csv",
    "resources/routines/snail_hunting_ground.csv",
)
REQUIRED_STATIC_FILES = (
    DEFAULT_CONFIG, *DESKTOP_RESOURCES, "resources/command_books/default.py",
    "rapidocr_onnxruntime/config.yaml",
)
OCR_MODEL_PATTERNS = tuple((k, re.compile(rf"(?:^|[-_.]){k}(?:[-_.]|$)")) for k in ("det", "rec", "cls"))
_YOLO_MODEL_RE = re.compile(r"(?:mob_yolo|yolov\d).*\.(?:onnx|pt|engine)$")


def _norm(path: str) -> str:
    return posixpath.normpath(path.replace("\\", "/")).lower()


def _linked(path: Path) -> bool:
    # Windows junctions can point back into private subdirectories of the
    # export. A root-containment check alone would accept such a redirect.
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def _require_file(root: Path, root_resolved: Path, rel: str) -> None:
    current = root
    for part in PurePosixPath(rel).parts:
        current = current / part
        if _linked(current):
            raise RuntimeError(f"Symlink or junction not allowed in config path: {rel}")
    if not current.is_file():
        raise RuntimeError(f"Missing required config file: {rel}")
    if not current.resolve().is_relative_to(root_resolved):
        raise RuntimeError(f"Config path resolves outside root: {rel}")


def config_files(root: Path) -> tuple[str, ...]:
    """Return sorted POSIX paths of allowed desktop config files (excluding config_default.yaml)."""
    base = Path(root)
    base_resolved = base.resolve()
    selected = [*PROFILE_CONFIGS, *MSCW_CLASSIC_CONFIGS]
    for rel in selected:
        _require_file(base, base_resolved, rel)
    layouts_dir = base / "config" / "layouts"
    if _linked(layouts_dir):
        raise RuntimeError("Symlink or junction not allowed in config path: config/layouts")
    # Old source exports have the retired top-level profile instead. Never
    # include it, and require the current layout for every migrated export.
    if layouts_dir.exists() or not (base / "config/profiles/mscw_modern.yaml").is_file():
        if not layouts_dir.is_dir():
            raise RuntimeError("Expected directory: config/layouts")
        for rel in LAYOUT_CONFIGS:
            _require_file(base, base_resolved, rel)
        selected.extend(LAYOUT_CONFIGS)
    return tuple(sorted(selected))


def desktop_datas(root: Path, defaults: Path) -> list[tuple[str, str]]:
    """Select application files without traversing player data, maps or game assets."""
    selected = (
        *config_files(root),
        *DESKTOP_RESOURCES,
        *(p.relative_to(root).as_posix() for p in sorted((root / "resources/command_books").glob("*.py"))),
    )
    _require_file(root, root.resolve(), DEFAULT_CONFIG)
    if not defaults.is_file() or defaults.is_symlink():
        raise RuntimeError(f"Missing or linked desktop defaults: {defaults}")
    result = [(defaults.as_posix(), "config")]
    for rel in selected:
        path = root / rel
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"Missing or linked desktop resource: {rel}")
        result.append((path.as_posix(), str(PurePosixPath(rel).parent)))
    return result


def verify_desktop_data(paths: Iterable[str], root: Path) -> None:
    """Validate bundled Windows archive or macOS Contents/Resources relative file paths."""
    allowed_configs = {p.lower() for p in (DEFAULT_CONFIG, *config_files(root))}
    required = {p.lower() for p in REQUIRED_STATIC_FILES} | allowed_configs
    entries = {_norm(raw) for raw in paths}

    missing = sorted(required - entries)
    ocr_models = [
        PurePosixPath(entry).stem
        for entry in entries
        if entry.startswith("rapidocr_onnxruntime/models/") and entry.endswith(".onnx")
    ]
    missing.extend(
        f"rapidocr_onnxruntime/models/*{kind}*.onnx"
        for kind, pattern in OCR_MODEL_PATTERNS
        if not any(pattern.search(stem) for stem in ocr_models)
    )

    forbidden = [
        entry
        for entry in sorted(entries)
        if entry == ".."
        or entry.startswith(("../", "/", "screenshots/", "captures/", "logs/", "build/"))
        or entry == "assets"
        or entry.startswith("assets/")
        or _YOLO_MODEL_RE.search(entry.rsplit("/", 1)[-1])
        or ((entry == "config" or entry.startswith("config/")) and entry not in allowed_configs)
        or (entry.startswith("resources/routines/") and entry not in required)
    ]

    problems: list[str] = []
    if missing:
        problems.append(f"Missing desktop package files: {', '.join(missing)}")
    if forbidden:
        problems.append(f"Forbidden desktop package files: {', '.join(forbidden)}")
    if problems:
        raise RuntimeError("; ".join(problems))
