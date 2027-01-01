"""Unified, version-decoupled monster, item and pet template library core API.

Storage layout under both release ``root`` and writable ``user_root``:
- ``index.json``: schema version 1 manifest (entries grouped by profile).
- ``objects/<sha256>.png``: content-addressed PNG assets (non-executable).

Design invariants:
- No filesystem I/O or default-path resolution occurs at import or ``__init__``.
- Release ``root`` is strictly read-only; mutations write only diffs to ``user_root``.
- Cross-client previews default to disabled. Local approvals apply to one
  exact set of pose digests and never authorize new content after an upgrade.
- Pet hunger poses are local to the selected client and cannot be borrowed.
- Adding an unconfirmed pose never preserves or upgrades ``verified`` status.
- ``verified`` status always requires non-empty evidence.
- Monster sprites must be 8-bit RGBA PNGs whose transparent pixels (``alpha == 0``)
  are filled with the configured ``background_bgr`` (from ``index.json`` or profile
  YAML ``vision.detection.template_benchmark.background_bgr``; never hardcoded).
"""

from __future__ import annotations

from src.core.game_profiles import game_version

import errno
import hashlib
import json
import os
import re
import stat
import tempfile
import threading
import zlib
from pathlib import Path, PureWindowsPath
from typing import Any

LIBRARY_SCHEMA_VERSION = 1
PET_HUNGRY = "pet_hungry"
VALID_KINDS = frozenset({"monster", "item", PET_HUNGRY})
VALID_STATUSES = frozenset({"verified", "candidate", "disabled", "excluded"})

MAX_INDEX_BYTES = 8 * 1024 * 1024
MAX_PNG_BYTES = 4 * 1024 * 1024
MAX_TOTAL_OBJECT_READ_BYTES = 64 * 1024 * 1024
MAX_PROFILE_YAML_BYTES = 512 * 1024
MAX_IMAGE_DIM = 2048
MAX_IMAGE_PIXELS = MAX_IMAGE_DIM * MAX_IMAGE_DIM
MAX_PNG_CHUNKS = 2048
MAX_ENTRIES = 5000
MAX_PROFILES_PER_ENTRY = 64
MAX_POSES_PER_PROFILE = 512
MAX_DISPLAY_NAME_LEN = 200
MAX_POSE_NAME_BYTES = 200
MAX_SOURCE_LEN = 512
MAX_EVIDENCE_LEN = 1024
MAX_NAME_COLLISIONS = 1000

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

_TOP_LEVEL_KEYS = frozenset({"version", "entries", "background_bgr"})
_ENTRY_KEYS = frozenset({"kind", "id", "name", "profiles"})
_PROFILE_KEYS = frozenset({"status", "evidence", "poses"})
_POSE_KEYS = frozenset({"sha256", "name", "source"})

_OPEN_READ_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
_FILE_MODE_NON_EXEC = 0o644


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Invalid JSON constant: {token}")


def _coerce_root(value: Path | str | None, label: str) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, (str, os.PathLike)):
        raise ValueError(f"{label} must be a path or None")
    raw = os.fspath(value)
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise ValueError(f"{label} must be a non-empty path string")
    return Path(raw)


def _validate_slug(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SLUG_RE.fullmatch(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def _validate_kind(value: Any) -> str:
    if not isinstance(value, str) or value not in VALID_KINDS:
        raise ValueError(f"Invalid kind: {value!r}")
    return value


def _validate_status(value: Any) -> str:
    if not isinstance(value, str) or value not in VALID_STATUSES:
        raise ValueError(f"Invalid status: {value!r}")
    return value


def _validate_sha256(value: Any) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"Invalid sha256 digest: {value!r}")
    return value


def _validate_text(value: Any, label: str, *, max_len: int, allow_empty: bool) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    if "\x00" in value:
        raise ValueError(f"{label} must not contain null bytes")
    if len(value) > max_len:
        raise ValueError(f"{label} exceeds maximum length {max_len}")
    if not allow_empty and not value.strip():
        raise ValueError(f"{label} must not be empty")
    return value


def _validate_pose_name(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("Pose name must be a non-empty string")
    if value != value.strip():
        raise ValueError(f"Pose name must not have leading or trailing whitespace: {value!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"Pose name contains control characters: {value!r}")
    if "/" in value or "\\" in value or ":" in value:
        raise ValueError(f"Pose name must be a bare filename: {value!r}")
    if value in {".", ".."} or value.startswith("."):
        raise ValueError(f"Invalid pose filename: {value!r}")
    if os.path.isabs(value) or Path(value).name != value or PureWindowsPath(value).name != value:
        raise ValueError(f"Pose name must not contain directory segments: {value!r}")
    if not value.lower().endswith(".png"):
        raise ValueError(f"Pose name must end with .png: {value!r}")
    if len(value.encode("utf-8")) > MAX_POSE_NAME_BYTES:
        raise ValueError(f"Pose name exceeds {MAX_POSE_NAME_BYTES} UTF-8 bytes")
    return value


def _validate_background_bgr(value: Any, label: str = "background_bgr") -> list[int]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must be a 3-element sequence of integers in [0, 255]")
    result: list[int] = []
    for channel in value:
        if type(channel) is not int or not (0 <= channel <= 255):
            raise ValueError(f"{label} channels must be integers in [0, 255], got {channel!r}")
        result.append(channel)
    return result


def _truncate_utf8(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _disambiguate_pose_name(name: str, existing_lower: set[str], digest: str) -> str:
    if name.lower() not in existing_lower:
        return name
    dot = name.rfind(".")
    stem, suffix = name[:dot], name[dot:]
    suffix_bytes = len(suffix.encode("utf-8"))
    for idx in range(2, MAX_NAME_COLLISIONS + 2):
        tag = f"_{idx}"
        budget = MAX_POSE_NAME_BYTES - suffix_bytes - len(tag.encode("utf-8"))
        base = _truncate_utf8(stem, budget) or "pose"
        candidate = f"{base}{tag}{suffix}"
        if candidate.lower() not in existing_lower:
            return candidate
    fallback_tag = f"_{digest[:8]}"
    budget = MAX_POSE_NAME_BYTES - suffix_bytes - len(fallback_tag.encode("utf-8"))
    base = _truncate_utf8(stem, budget) or "pose"
    candidate = f"{base}{fallback_tag}{suffix}"
    if candidate.lower() not in existing_lower:
        return candidate
    raise ValueError(f"Unable to allocate unique filename for {name!r}")


def _resolve_child_no_symlink(base: Path, *parts: str) -> Path:
    resolved_base = base.resolve(strict=False)
    current = resolved_base
    for part in parts:
        if not part or part in {".", ".."} or "/" in part or "\\" in part or "\x00" in part:
            raise ValueError(f"Unsafe path component: {part!r}")
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Symlink path is not allowed inside library: {current}")
    if not current.resolve(strict=False).is_relative_to(resolved_base):
        raise ValueError(f"Path escapes library root: {current}")
    return current


def _read_regular_file(
    path: Path,
    *,
    max_bytes: int,
    forbid_executable: bool,
    budget_remaining: int | None = None,
) -> bytes:
    if path.is_symlink():
        raise ValueError(f"Symlink file is not allowed: {path}")
    try:
        fd = os.open(os.fspath(path), _OPEN_READ_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Symlink file is not allowed: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected a regular file: {path}")
        if forbid_executable and os.name == "posix" and (st.st_mode & 0o111):
            raise ValueError(f"User resource must not be executable: {path}")
        if st.st_size > max_bytes:
            raise ValueError(f"File exceeds size limit ({st.st_size} > {max_bytes}): {path}")
        if budget_remaining is not None and st.st_size > budget_remaining:
            raise ValueError("Template library read exceeded bounded IO limit")
        read_cap = min(max_bytes, budget_remaining) if budget_remaining is not None else max_bytes
        chunks: list[bytes] = []
        remaining = read_cap + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        if len(data) > max_bytes:
            raise ValueError(f"File exceeds size limit ({len(data)} > {max_bytes}): {path}")
        if budget_remaining is not None and len(data) > budget_remaining:
            raise ValueError("Template library read exceeded bounded IO limit")
        return data
    finally:
        os.close(fd)


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    if dest.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {dest}")
    parent = dest.parent
    parent.mkdir(parents=True, exist_ok=True)
    if parent.is_symlink():
        raise ValueError(f"Refusing to write into symlink directory: {parent}")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=os.fspath(parent),
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            if hasattr(os, "fchmod"):
                os.fchmod(handle.fileno(), _FILE_MODE_NON_EXEC)
        if not hasattr(os, "fchmod") and os.name == "posix":
            os.chmod(tmp_path, _FILE_MODE_NON_EXEC)
        if dest.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink: {dest}")
        os.replace(tmp_path, dest)
        tmp_path = None
        if os.name == "posix":
            try:
                dir_fd = os.open(os.fspath(parent), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _inspect_png_chunks(png: bytes) -> tuple[int, int]:
    if not png.startswith(_PNG_SIGNATURE):
        raise ValueError("Invalid PNG signature")
    total = len(png)
    pos = len(_PNG_SIGNATURE)
    chunks = 0
    saw_ihdr = False
    saw_iend = False
    width = 0
    height = 0

    while pos < total:
        chunks += 1
        if chunks > MAX_PNG_CHUNKS:
            raise ValueError(f"PNG contains too many chunks (> {MAX_PNG_CHUNKS})")
        if pos + 12 > total:
            raise ValueError("Truncated PNG chunk")
        length = int.from_bytes(png[pos:pos + 4], "big")
        chunk_type = png[pos + 4:pos + 8]
        data_start = pos + 8
        data_end = data_start + length
        crc_end = data_end + 4
        if crc_end > total:
            raise ValueError("Truncated PNG chunk payload")
        expected_crc = int.from_bytes(png[data_end:crc_end], "big")
        actual_crc = zlib.crc32(png[pos + 4:data_end]) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(f"PNG CRC mismatch in chunk {chunk_type!r}")
        if not saw_ihdr:
            if chunk_type != b"IHDR" or length != 13:
                raise ValueError("PNG must start with a valid 13-byte IHDR chunk")
            width = int.from_bytes(png[data_start:data_start + 4], "big")
            height = int.from_bytes(png[data_start + 4:data_start + 8], "big")
            if not (1 <= width <= MAX_IMAGE_DIM and 1 <= height <= MAX_IMAGE_DIM):
                raise ValueError(f"PNG dimensions out of bounds: {width}x{height}")
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError(f"PNG pixel count exceeds limit: {width * height}")
            saw_ihdr = True
        elif chunk_type == b"IHDR":
            raise ValueError("Duplicate PNG IHDR chunk")
        if chunk_type == b"IEND":
            if length != 0:
                raise ValueError("PNG IEND chunk must be empty")
            saw_iend = True
            pos = crc_end
            break
        pos = crc_end

    if not saw_ihdr or not saw_iend:
        raise ValueError("Incomplete PNG stream")
    if pos != total:
        raise ValueError("Unexpected trailing data after PNG IEND chunk")
    return width, height


def _pose_digest(poses: list[dict[str, str]]) -> str:
    """Hash the sorted set of fixed-width image hashes, independent of filenames."""
    hashes = sorted({pose["sha256"] for pose in poses})
    return hashlib.sha256("".join(hashes).encode("ascii")).hexdigest()


def _validate_pose_dict(raw: Any, *, is_user: bool) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ValueError("Pose entry must be a JSON object")
    extra = set(raw.keys()) - _POSE_KEYS
    if is_user:
        extra.discard("origin")
    if extra:
        raise ValueError(f"Unexpected pose keys: {sorted(extra)}")
    if "sha256" not in raw or "name" not in raw:
        raise ValueError("Pose entry requires 'sha256' and 'name'")
    pose: dict[str, str] = {
        "sha256": _validate_sha256(raw["sha256"]),
        "name": _validate_pose_name(raw["name"]),
    }
    if "origin" in raw:
        if raw["origin"] not in ("local", "shared"):
            raise ValueError("Invalid pose origin")
        pose["origin"] = raw["origin"]
    if "source" in raw:
        source = _validate_text(raw["source"], "pose.source", max_len=MAX_SOURCE_LEN, allow_empty=True)
        if source:
            pose["source"] = source
    return pose


def _validate_profile_dict(raw: Any, profile_id: str, *, is_user: bool, pet: bool = False) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"Profile '{profile_id}' entry must be a JSON object")
    extra = set(raw.keys()) - _PROFILE_KEYS
    if is_user:
        extra.discard("verified_sha256")
        if pet:
            extra.discard("active_sha256")
    if extra:
        raise ValueError(f"Unexpected keys in profile '{profile_id}': {sorted(extra)}")
    if "status" not in raw or "poses" not in raw:
        raise ValueError(f"Profile '{profile_id}' requires 'status' and 'poses'")
    status = _validate_status(raw["status"])
    evidence = (
        _validate_text(raw["evidence"], f"profiles.{profile_id}.evidence", max_len=MAX_EVIDENCE_LEN, allow_empty=True)
        if "evidence" in raw
        else ""
    )
    if status == "verified" and not evidence.strip():
        raise ValueError(f"Profile '{profile_id}' marked verified without evidence")
    poses_raw = raw["poses"]
    if not isinstance(poses_raw, list):
        raise ValueError(f"Profile '{profile_id}' poses must be a list")
    if len(poses_raw) > MAX_POSES_PER_PROFILE:
        raise ValueError(f"Profile '{profile_id}' exceeds max poses ({MAX_POSES_PER_PROFILE})")

    poses: list[dict[str, str]] = []
    seen_hashes: set[str] = set()
    seen_names: set[str] = set()
    for item in poses_raw:
        pose = _validate_pose_dict(item, is_user=is_user)
        sha = pose["sha256"]
        lower_name = pose["name"].lower()
        if sha in seen_hashes:
            raise ValueError(f"Duplicate pose sha256 {sha} in profile '{profile_id}'")
        if lower_name in seen_names:
            raise ValueError(f"Duplicate pose name {pose['name']!r} in profile '{profile_id}'")
        seen_hashes.add(sha)
        seen_names.add(lower_name)
        poses.append(pose)

    result = {
        "status": status,
        "evidence": evidence,
        "poses": poses,
    }
    if "verified_sha256" in raw:
        if status != "verified":
            raise ValueError("Only verified profiles can bind verification to images")
        result["verified_sha256"] = _validate_sha256(raw["verified_sha256"])
    if pet:
        if not is_user or not poses or any(p.get("origin") != "local" for p in poses):
            raise ValueError("Pet hunger poses must be local to this client")
        if "active_sha256" in raw:
            sha = _validate_sha256(raw["active_sha256"])
            if sha not in seen_hashes or result.get("verified_sha256") != _pose_digest(poses):
                raise ValueError("Active pet pose is not covered by current verification")
            result["active_sha256"] = sha
    return result


def _validate_index(raw: Any, source_label: str, *, is_user: bool = False) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{source_label} must be a JSON object")
    extra = set(raw.keys()) - _TOP_LEVEL_KEYS
    if extra:
        raise ValueError(f"Unexpected top-level keys in {source_label}: {sorted(extra)}")
    version = raw.get("version")
    if type(version) is not int or version != LIBRARY_SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema version in {source_label}: {version!r}")
    entries_raw = raw.get("entries")
    if not isinstance(entries_raw, list):
        raise ValueError(f"'entries' in {source_label} must be a list")
    if len(entries_raw) > MAX_ENTRIES:
        raise ValueError(f"{source_label} exceeds maximum entry count ({MAX_ENTRIES})")

    entries: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    selected_pets: set[str] = set()
    for item in entries_raw:
        if not isinstance(item, dict):
            raise ValueError(f"Entry in {source_label} must be a JSON object")
        entry_extra = set(item.keys()) - _ENTRY_KEYS
        if entry_extra:
            raise ValueError(f"Unexpected entry keys in {source_label}: {sorted(entry_extra)}")
        if not _ENTRY_KEYS.issubset(item.keys()):
            missing = sorted(_ENTRY_KEYS - set(item.keys()))
            raise ValueError(f"Missing entry keys in {source_label}: {missing}")
        kind = _validate_kind(item["kind"])
        asset_id = _validate_slug(item["id"], "id")
        key = (kind, asset_id)
        if key in seen_keys:
            raise ValueError(f"Duplicate entry {kind}/{asset_id} in {source_label}")
        seen_keys.add(key)
        display_name = _validate_text(item["name"], "name", max_len=MAX_DISPLAY_NAME_LEN, allow_empty=False)
        profiles_raw = item["profiles"]
        if not isinstance(profiles_raw, dict):
            raise ValueError(f"Entry {kind}/{asset_id} profiles must be a JSON object")
        if len(profiles_raw) > MAX_PROFILES_PER_ENTRY:
            raise ValueError(f"Entry {kind}/{asset_id} exceeds max profiles ({MAX_PROFILES_PER_ENTRY})")
        profiles: dict[str, dict[str, Any]] = {}
        for prof_key, prof_val in profiles_raw.items():
            valid_prof = _validate_slug(prof_key, "profile")
            data = _validate_profile_dict(prof_val, valid_prof, is_user=is_user, pet=kind == PET_HUNGRY)
            if "active_sha256" in data:
                if valid_prof in selected_pets:
                    raise ValueError("Multiple active pet poses for one client")
                selected_pets.add(valid_prof)
            profiles[valid_prof] = data
        entries.append({
            "kind": kind,
            "id": asset_id,
            "name": display_name,
            "profiles": profiles,
        })

    result: dict[str, Any] = {"version": LIBRARY_SCHEMA_VERSION, "entries": entries}
    if "background_bgr" in raw:
        result["background_bgr"] = _validate_background_bgr(raw["background_bgr"], f"{source_label}.background_bgr")
    return result


def _empty_index() -> dict[str, Any]:
    return {"version": LIBRARY_SCHEMA_VERSION, "entries": []}


def _index_map(index_doc: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(entry["kind"], entry["id"]): entry for entry in index_doc["entries"]}


def _load_profile_background_bgr(profile: str) -> list[int] | None:
    import yaml
    from src.core.paths import resolve_resource_dirs

    for pdir in resolve_resource_dirs("config/profiles"):
        base = Path(pdir).resolve(strict=False)
        candidate = base / f"{game_version(profile)}.yaml"
        if not candidate.exists() and not candidate.is_symlink():
            continue
        raw = _read_regular_file(candidate, max_bytes=MAX_PROFILE_YAML_BYTES, forbid_executable=False)
        try:
            data = yaml.safe_load(raw.decode("utf-8"))
        except (UnicodeDecodeError, yaml.YAMLError) as exc:
            raise ValueError(f"Failed to parse profile YAML '{profile}': {exc}") from exc
        if not isinstance(data, dict):
            continue
        curr: Any = data
        for part in ("vision", "detection", "template_benchmark", "background_bgr"):
            if not isinstance(curr, dict) or part not in curr:
                curr = None
                break
            curr = curr[part]
        if curr is not None:
            return _validate_background_bgr(curr, f"profile[{profile}].vision.detection.template_benchmark.background_bgr")
    return None


def _validate_and_normalize_png(png: bytes, *, kind: str, background_bgr: list[int] | None) -> bytes:
    if not isinstance(png, bytes) or not png:
        raise ValueError("png must be non-empty bytes")
    if len(png) > MAX_PNG_BYTES:
        raise ValueError(f"PNG exceeds maximum size ({len(png)} > {MAX_PNG_BYTES})")
    _inspect_png_chunks(png)

    import cv2
    import numpy as np

    buf = np.frombuffer(png, dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if image is None or image.size == 0 or image.dtype != np.uint8:
        raise ValueError("Invalid or unsupported PNG image data (expected 8-bit PNG)")

    if kind == PET_HUNGRY:
        # PetFeed uses a native-size grayscale rectangle, never an alpha mask.
        if image.ndim == 3 and image.shape[2] == 4 and np.any(image[..., 3] != 255):
            raise ValueError("Pet hunger templates cannot have a transparent mask")
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if min(gray.shape) < 3 or not gray.std():
            raise ValueError("Pet hunger templates need a non-uniform image at least 3 × 3")
        return png

    if kind == "monster":
        if background_bgr is None:
            raise ValueError("Missing background_bgr configuration for monster template")
        if image.ndim != 3 or image.shape[2] != 4:
            raise ValueError("Monster template must be an 8-bit RGBA PNG")
        alpha = image[:, :, 3]
        if not np.any(alpha > 0):
            raise ValueError("Monster template has no foreground pixels")
        transparent = alpha == 0
        if np.any(transparent):
            bg_arr = np.asarray(background_bgr, dtype=np.uint8)
            if not np.all(image[transparent, :3] == bg_arr):
                normalized = image.copy()
                normalized[transparent, :3] = bg_arr
                ok, encoded = cv2.imencode(".png", normalized)
                if not ok:
                    raise ValueError("Failed to encode normalized monster PNG")
                out_bytes = encoded.tobytes()
                if len(out_bytes) > MAX_PNG_BYTES:
                    raise ValueError(f"Normalized PNG exceeds maximum size ({len(out_bytes)} > {MAX_PNG_BYTES})")
                return out_bytes
        return png

    if not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] in (3, 4))):
        raise ValueError("Unsupported item PNG channel layout")
    return png


class TemplateLibrary:
    """Thread-safe reader and local-override writer for the unified template library."""

    def __init__(self, root: Path | None = None, *, user_root: Path | None = None) -> None:
        self._root_arg = _coerce_root(root, "root")
        self._user_root_arg = _coerce_root(user_root, "user_root")
        self._root: Path | None = None
        self._user_root: Path | None = None
        self._lock = threading.RLock()
        self._originals: dict[str, Path] = {}

    @property
    def root(self) -> Path:
        if self._root is None:
            if self._root_arg is not None:
                self._root = self._root_arg
            else:
                from src.core.paths import get_assets_root

                self._root = Path(get_assets_root()) / "library"
        return self._root

    @property
    def user_root(self) -> Path:
        if self._user_root is None:
            if self._user_root_arg is not None:
                self._user_root = self._user_root_arg
            else:
                from src.core.paths import get_runtime_root

                self._user_root = Path(get_runtime_root()) / "config" / "local_templates"
        return self._user_root

    def _ensure_distinct_roots(self) -> None:
        if self.root.resolve(strict=False) == self.user_root.resolve(strict=False):
            raise ValueError("user_root must be distinct from release root")

    def _load_index(self, base_dir: Path, *, is_user: bool) -> tuple[dict[str, Any], bool]:
        index_path = _resolve_child_no_symlink(base_dir, "index.json")
        if not index_path.exists():
            if not is_user and self._root_arg is None:
                from src.core.asset_pack import original_source, source_index
                if original_source(base_dir):
                    index, self._originals = source_index(base_dir.parents[1])
                    return _validate_index(index, "source archive"), True
            return _empty_index(), False
        raw_bytes = _read_regular_file(
            index_path,
            max_bytes=MAX_INDEX_BYTES,
            forbid_executable=is_user,
        )
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON in {index_path}: {exc}") from exc
        label = "user index.json" if is_user else "release index.json"
        return _validate_index(parsed, label, is_user=is_user), True

    def _save_user_index(self, user_index: dict[str, Any]) -> None:
        _validate_index(user_index, "user index.json", is_user=True)
        index_path = _resolve_child_no_symlink(self.user_root, "index.json")
        encoded = (json.dumps(user_index, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        if len(encoded) > MAX_INDEX_BYTES:
            raise ValueError(f"Serialized user index.json exceeds limit ({MAX_INDEX_BYTES} bytes)")
        _atomic_write_bytes(index_path, encoded)

    def _verify_object_file(
        self,
        base_dir: Path,
        sha256_hex: str,
        *,
        is_user: bool,
        remaining_bytes: list[int],
    ) -> str:
        obj_path = _resolve_child_no_symlink(base_dir, "objects", f"{sha256_hex}.png")
        if not is_user and sha256_hex in self._originals:
            return str(self._originals[sha256_hex])
        if remaining_bytes[0] <= 0:
            raise ValueError("Template library read exceeded bounded IO limit")
        data = _read_regular_file(
            obj_path,
            max_bytes=MAX_PNG_BYTES,
            forbid_executable=is_user,
            budget_remaining=remaining_bytes[0],
        )
        remaining_bytes[0] -= len(data)
        if not data.startswith(_PNG_SIGNATURE):
            raise ValueError(f"Object file is not a valid PNG: {obj_path}")
        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha != sha256_hex:
            raise ValueError(f"Digest mismatch for {obj_path}: expected {sha256_hex}, got {actual_sha}")
        return str(obj_path)

    def _resolve_pose_path(
        self,
        sha256_hex: str,
        *,
        origin: str,
        verified_cache: dict[tuple[str, str], str],
        remaining_bytes: list[int],
    ) -> str:
        cache_key = (origin, sha256_hex)
        if cache_key in verified_cache:
            return verified_cache[cache_key]

        if origin == "user":
            user_obj = _resolve_child_no_symlink(self.user_root, "objects", f"{sha256_hex}.png")
            if user_obj.exists():
                resolved = self._verify_object_file(
                    self.user_root,
                    sha256_hex,
                    is_user=True,
                    remaining_bytes=remaining_bytes,
                )
                verified_cache[cache_key] = resolved
                return resolved
            root_cache_key = ("root", sha256_hex)
            if root_cache_key in verified_cache:
                verified_cache[cache_key] = verified_cache[root_cache_key]
                return verified_cache[root_cache_key]
            resolved = self._verify_object_file(
                self.root,
                sha256_hex,
                is_user=False,
                remaining_bytes=remaining_bytes,
            )
            verified_cache[root_cache_key] = resolved
            verified_cache[cache_key] = resolved
            return resolved

        resolved = self._verify_object_file(
            self.root,
            sha256_hex,
            is_user=False,
            remaining_bytes=remaining_bytes,
        )
        verified_cache[cache_key] = resolved
        return resolved

    def _resolve_background_bgr(
        self,
        profile: str,
        rel_index: dict[str, Any],
        usr_index: dict[str, Any],
    ) -> list[int] | None:
        if "background_bgr" in usr_index:
            return list(usr_index["background_bgr"])
        if "background_bgr" in rel_index:
            return list(rel_index["background_bgr"])
        return _load_profile_background_bgr(profile)

    def _current_poses(
        self,
        usr_prof: dict[str, Any],
        rel_entry: dict[str, Any] | None,
        *,
        unshare: bool = False,
    ) -> list[dict[str, str]]:
        """Discard retired cross-client pins, never user-owned files or current pack errors."""
        release_hashes = {
            pose["sha256"]
            for prof in (rel_entry or {}).get("profiles", {}).values()
            for pose in prof["poses"]
        }
        current: list[dict[str, str]] = []
        for pose in usr_prof["poses"]:
            origin = pose.get("origin")
            if origin == "local":
                current.append(pose)
                continue
            sha = pose["sha256"]
            local = _resolve_child_no_symlink(self.user_root, "objects", f"{sha}.png").exists()
            if origin is None and (local or sha not in release_hashes):
                # Older indexes mixed borrowed images with imports. Preserve
                # existing files and fail closed on missing active objects.
                if local or unshare or usr_prof["status"] not in ("disabled", "excluded"):
                    current.append(pose)
            elif not unshare and (sha in release_hashes or local):
                current.append(pose)
        return current

    def _build_merged_row(
        self,
        profile: str,
        rel_entry: dict[str, Any] | None,
        usr_entry: dict[str, Any] | None,
        *,
        verified_cache: dict[tuple[str, str], str],
        remaining_bytes: list[int],
    ) -> dict[str, Any]:
        primary = rel_entry if rel_entry is not None else usr_entry
        assert primary is not None
        rel_prof = rel_entry["profiles"].get(profile) if rel_entry is not None else None
        usr_prof = usr_entry["profiles"].get(profile) if usr_entry is not None else None

        if rel_prof is None and usr_prof is None:
            status = "disabled"
            evidence = ""
            combined_specs: list[tuple[str, dict[str, str]]] = []
        else:
            if usr_prof is not None:
                status = usr_prof["status"]
                evidence = usr_prof["evidence"]
            else:
                assert rel_prof is not None
                status = rel_prof["status"]
                evidence = rel_prof["evidence"]

            combined_specs = []
            seen_hashes: set[str] = set()
            if rel_prof is not None:
                for pose in rel_prof["poses"]:
                    sha = pose["sha256"]
                    if sha not in seen_hashes:
                        seen_hashes.add(sha)
                        combined_specs.append(("root", pose))
            if usr_prof is not None:
                for pose in self._current_poses(usr_prof, rel_entry):
                    sha = pose["sha256"]
                    if sha not in seen_hashes:
                        seen_hashes.add(sha)
                        combined_specs.append(("user", pose))

        # Preview a shared sprite even before enabling it for this client. Once
        # explicitly enabled, pin this version to the approved hashes, not future variants.
        if not combined_specs and rel_prof is None and primary["kind"] != PET_HUNGRY:
            if status in ("candidate", "verified"):
                status, evidence = "disabled", ""
            for origin, entry in (("root", rel_entry), ("user", usr_entry)):
                if entry:
                    for source in entry["profiles"].values():
                        poses = source["poses"] if origin == "root" else self._current_poses(source, rel_entry)
                        if poses:
                            combined_specs = [(origin, p) for p in poses]
                            break
                    if combined_specs:
                        break
        poses_out: list[dict[str, str]] = []
        used_names: set[str] = set()
        for origin, pose in combined_specs:
            sha = pose["sha256"]
            if primary["kind"] == PET_HUNGRY:
                # A local pet must never fall back to a matching release image.
                path_str = self._verify_object_file(
                    self.user_root, sha, is_user=True, remaining_bytes=remaining_bytes)
            else:
                path_str = self._resolve_pose_path(
                    sha,
                    origin=origin,
                    verified_cache=verified_cache,
                    remaining_bytes=remaining_bytes,
                )
            display_pose_name = _disambiguate_pose_name(pose["name"], used_names, sha)
            used_names.add(display_pose_name.lower())
            pose_row: dict[str, str] = {
                "sha256": sha,
                "path": path_str,
                "name": display_pose_name,
            }
            if pose.get("source"):
                pose_row["source"] = pose["source"]
            poses_out.append(pose_row)

        if status == "verified" and usr_prof is not None:
            # Older overrides lacked an approval digest. They can attest only
            # to the exact images explicitly present in that local record.
            approved = usr_prof.get("verified_sha256") or _pose_digest(usr_prof["poses"])
            if not poses_out or approved != _pose_digest(poses_out):
                status, evidence = "candidate", ""

        return {
            **({"active_sha256": usr_prof.get("active_sha256")}
               if primary["kind"] == PET_HUNGRY and usr_prof else {}),
            "kind": primary["kind"],
            "id": primary["id"],
            "name": primary["name"],
            "status": status,
            "evidence": evidence,
            "poses": poses_out,
        }

    def entries(self, profile: str) -> list[dict[str, Any]]:
        """Return merged entries for ``profile`` with verified local PNG paths."""
        valid_profile = _validate_slug(profile, "profile")
        with self._lock:
            rel_index, _ = self._load_index(self.root, is_user=False)
            usr_index, _ = self._load_index(self.user_root, is_user=True)
            rel_map = _index_map(rel_index)
            usr_map = _index_map(usr_index)

            ordered_keys: list[tuple[str, str]] = list(rel_map.keys())
            for key in usr_map:
                if key not in rel_map:
                    ordered_keys.append(key)

            verified_cache: dict[tuple[str, str], str] = {}
            remaining_bytes = [MAX_TOTAL_OBJECT_READ_BYTES]
            rows = []
            # Optional pet thumbnails must not exhaust the shared monster/item
            # read budget or block patrol when automatic feeding is turned off.
            for key in sorted(ordered_keys, key=lambda pair: pair[0] == PET_HUNGRY):
                pet = key[0] == PET_HUNGRY
                if pet and valid_profile not in usr_map.get(key, {}).get("profiles", {}):
                    continue
                try:
                    rows.append(self._build_merged_row(
                        valid_profile, rel_map.get(key), usr_map.get(key),
                        verified_cache=verified_cache, remaining_bytes=remaining_bytes))
                except (ValueError, OSError) as exc:
                    if not pet:
                        raise
                    entry = usr_map[key]
                    data = entry["profiles"][valid_profile]
                    rows.append(dict(kind=PET_HUNGRY, id=entry["id"], name=entry["name"],
                                     status="disabled", evidence="", poses=[], error=str(exc),
                                     active_sha256=data.get("active_sha256")))
            background = rel_index.get("background_bgr") or usr_index.get("background_bgr")
            if not background and any(row["kind"] == "monster" for row in rows):
                background = self._resolve_background_bgr(valid_profile, rel_index, usr_index)
            if background:
                for row in rows:
                    if row["kind"] == "monster":
                        for pose in row["poses"]:
                            pose["background_bgr"] = background
            return rows

    def _pet_png(self, digest: str) -> bytes:
        path = _resolve_child_no_symlink(self.user_root, "objects", f"{digest}.png")
        png = _read_regular_file(path, max_bytes=MAX_PNG_BYTES, forbid_executable=True)
        if hashlib.sha256(png).hexdigest() != digest:
            raise ValueError("Active pet template digest mismatch")
        return _validate_and_normalize_png(png, kind=PET_HUNGRY, background_bgr=None)

    @staticmethod
    def _pets(index: dict, profile: str):
        return {row["id"]: row["profiles"][profile] for row in index["entries"]
                if row["kind"] == PET_HUNGRY and profile in row["profiles"]}

    def import_pet_candidates(self, profile: str) -> None:
        """Seed missing local candidates without changing existing review or activation."""
        from src.core.config import config
        from src.core.paths import asset_path

        vision = config.profile_data(profile).get("vision", {})
        candidates = vision.get("pet_candidates", {})
        if not candidates:
            return
        folder = asset_path(vision["templates_dir"]) / "pets"
        with self._lock:
            index, _ = self._load_index(self.user_root, is_user=True)
            existing = self._pets(index, profile)
            for key, name in candidates.items():
                if _validate_slug(key, "pet") in existing:
                    continue
                path = _resolve_child_no_symlink(folder, f"{key}_hungry.png")
                self.add_pose(profile, PET_HUNGRY, key, name, path.read_bytes(), source=path.name)

    def active_pet_hunger(self, profile: str) -> bytes | None:
        """Read only the selected verified local pose. None is an intentional absence."""
        profile = _validate_slug(profile, "profile")
        with self._lock:
            index, _ = self._load_index(self.user_root, is_user=True)
            for data in self._pets(index, profile).values():
                if "active_sha256" in data:
                    return self._pet_png(data["active_sha256"])
            return None

    def set_active_pet_hunger(self, profile: str, asset_id: str, sha256: str | None) -> None:
        """Pin one verified pose in one atomic index write, or clear this entry's pin."""
        profile = _validate_slug(profile, "profile")
        asset_id = _validate_slug(asset_id, "asset_id")
        with self._lock:
            self._ensure_distinct_roots()
            index, _ = self._load_index(self.user_root, is_user=True)
            pets = self._pets(index, profile)
            selected = pets.get(asset_id)
            if not selected:
                raise ValueError("Unknown pet hunger entry for this client")
            if sha256 is None:
                if selected.pop("active_sha256", None) is None:
                    return
            else:
                digest = _validate_sha256(sha256)
                if (selected["status"] != "verified"
                        or selected.get("verified_sha256") != _pose_digest(selected["poses"])
                        or not any(p["sha256"] == digest for p in selected["poses"])):
                    raise ValueError("Select a verified local pet hunger pose")
                self._pet_png(digest)
                if selected.get("active_sha256") == digest:
                    return
                for data in pets.values():
                    data.pop("active_sha256", None)
                selected["active_sha256"] = digest
            self._save_user_index(index)

    def add_pose(
        self,
        profile: str,
        kind: str,
        asset_id: str,
        name: str,
        png: bytes,
        *,
        source: str = "",
        status: str = "candidate",
    ) -> dict[str, Any]:
        """Validate and store a pose PNG in ``user_root`` and return the updated entry row."""
        valid_profile = _validate_slug(profile, "profile")
        valid_kind = _validate_kind(kind)
        valid_id = _validate_slug(asset_id, "asset_id")
        _validate_text(name, "name", max_len=MAX_DISPLAY_NAME_LEN, allow_empty=False)
        # A label never becomes a path. Explicit PNG filenames are supported by importers.
        label = valid_id
        if name.lower().endswith(".png"):
            valid_name = _validate_pose_name(name)
        else:
            if any(c in name for c in ("/", chr(92), ".")):
                raise ValueError("Invalid template label")
            label = name.strip()
            valid_name = f"{valid_id}.png"
        valid_source = _validate_text(source, "source", max_len=MAX_SOURCE_LEN, allow_empty=True)
        valid_status = _validate_status(status)
        if valid_status == "verified":
            raise ValueError("Adding a pose with status='verified' requires evidence via set_status()")

        with self._lock:
            self._ensure_distinct_roots()
            rel_index, _ = self._load_index(self.root, is_user=False)
            usr_index, _ = self._load_index(self.user_root, is_user=True)
            rel_map = _index_map(rel_index)
            usr_map = _index_map(usr_index)
            key = (valid_kind, valid_id)
            rel_entry = rel_map.get(key)
            usr_entry = usr_map.get(key)

            background_bgr = (
                self._resolve_background_bgr(valid_profile, rel_index, usr_index)
                if valid_kind == "monster"
                else None
            )
            stored_bytes = _validate_and_normalize_png(png, kind=valid_kind, background_bgr=background_bgr)
            digest = hashlib.sha256(stored_bytes).hexdigest()

            rel_prof = rel_entry["profiles"].get(valid_profile) if rel_entry is not None else None
            usr_prof = usr_entry["profiles"].get(valid_profile) if usr_entry is not None else None

            if usr_prof is not None:
                # A retired reference must not suppress an explicit re-import
                # of the same image or consume a slot in the local profile.
                usr_prof["poses"] = self._current_poses(usr_prof, rel_entry)
            existing_hashes: set[str] = set()
            existing_names: set[str] = set()
            for prof in (rel_prof, usr_prof):
                if prof is None:
                    continue
                for pose in prof["poses"]:
                    existing_hashes.add(pose["sha256"])
                    existing_names.add(pose["name"].lower())

            verified_cache: dict[tuple[str, str], str] = {}
            remaining_bytes = [MAX_TOTAL_OBJECT_READ_BYTES]
            if digest in existing_hashes:
                return self._build_merged_row(
                    valid_profile,
                    rel_entry,
                    usr_entry,
                    verified_cache=verified_cache,
                    remaining_bytes=remaining_bytes,
                )

            existing_pose_count = len(usr_prof["poses"]) if usr_prof is not None else 0
            if existing_pose_count >= MAX_POSES_PER_PROFILE:
                raise ValueError(f"Profile '{valid_profile}' exceeds max poses ({MAX_POSES_PER_PROFILE})")

            unique_name = _disambiguate_pose_name(valid_name, existing_names, digest)

            obj_path = _resolve_child_no_symlink(self.user_root, "objects", f"{digest}.png")
            if obj_path.exists():
                self._verify_object_file(
                    self.user_root,
                    digest,
                    is_user=True,
                    remaining_bytes=[MAX_PNG_BYTES],
                )
            else:
                _atomic_write_bytes(obj_path, stored_bytes)

            if usr_entry is None:
                if len(usr_index["entries"]) >= MAX_ENTRIES:
                    raise ValueError(f"user index.json exceeds maximum entry count ({MAX_ENTRIES})")
                display_name = rel_entry["name"] if rel_entry is not None else label
                usr_entry = {
                    "kind": valid_kind,
                    "id": valid_id,
                    "name": display_name,
                    "profiles": {},
                }
                usr_index["entries"].append(usr_entry)

            if usr_prof is None:
                if valid_profile not in usr_entry["profiles"] and len(usr_entry["profiles"]) >= MAX_PROFILES_PER_ENTRY:
                    raise ValueError(f"Entry {valid_kind}/{valid_id} exceeds max profiles ({MAX_PROFILES_PER_ENTRY})")
                usr_prof = {"status": valid_status, "evidence": "", "poses": []}
                usr_entry["profiles"][valid_profile] = usr_prof
            else:
                usr_prof["status"] = valid_status
                usr_prof["evidence"] = ""
                usr_prof.pop("verified_sha256", None)
                usr_prof.pop("active_sha256", None)

            new_pose: dict[str, str] = {"sha256": digest, "name": unique_name, "origin": "local"}
            if valid_source:
                new_pose["source"] = valid_source
            usr_prof["poses"].append(new_pose)

            merged_row = self._build_merged_row(
                valid_profile,
                rel_entry,
                usr_entry,
                verified_cache=verified_cache,
                remaining_bytes=remaining_bytes,
            )
            self._save_user_index(usr_index)
            return merged_row

    def set_status(
        self,
        profile: str,
        kind: str,
        asset_id: str,
        status: str,
        *,
        evidence: str = "",
    ) -> None:
        """Persist a local status override diff for ``(profile, kind, asset_id)``."""
        valid_profile = _validate_slug(profile, "profile")
        valid_kind = _validate_kind(kind)
        valid_id = _validate_slug(asset_id, "asset_id")
        valid_status = _validate_status(status)
        valid_evidence = _validate_text(evidence, "evidence", max_len=MAX_EVIDENCE_LEN, allow_empty=True).strip()
        if valid_status == "verified" and not valid_evidence:
            raise ValueError("status='verified' requires non-empty evidence")

        with self._lock:
            self._ensure_distinct_roots()
            rel_index, _ = self._load_index(self.root, is_user=False)
            usr_index, user_exists = self._load_index(self.user_root, is_user=True)
            rel_map = _index_map(rel_index)
            usr_map = _index_map(usr_index)
            key = (valid_kind, valid_id)
            rel_entry = rel_map.get(key)
            usr_entry = usr_map.get(key)
            if rel_entry is None and usr_entry is None:
                raise ValueError(f"Unknown template entry: {valid_kind}/{valid_id}")

            rel_prof = rel_entry["profiles"].get(valid_profile) if rel_entry is not None else None
            usr_prof = usr_entry["profiles"].get(valid_profile) if usr_entry is not None else None
            active = valid_status in ("candidate", "verified")
            existing_usr_poses = (
                self._current_poses(usr_prof, rel_entry, unshare=not active)
                if usr_prof is not None else []
            )
            if active:
                current = self._build_merged_row(
                    valid_profile, rel_entry, usr_entry,
                    verified_cache={}, remaining_bytes=[MAX_TOTAL_OBJECT_READ_BYTES],
                )
                if not current["poses"]:
                    raise ValueError("No template available for activation")
                if not existing_usr_poses and rel_prof is None:
                    existing_usr_poses = [
                        {**{k: p[k] for k in _POSE_KEYS if k in p}, "origin": "shared"}
                        for p in current["poses"]
                    ]
            matches_release = (
                rel_prof is not None
                and rel_prof["status"] == valid_status
                and rel_prof["evidence"] == valid_evidence
            )
            matches_absent_release = (
                rel_prof is None
                and valid_status == "disabled"
                and not valid_evidence
            )

            if not existing_usr_poses and (matches_release or matches_absent_release):
                changed = False
                if usr_entry is not None and valid_profile in usr_entry["profiles"]:
                    del usr_entry["profiles"][valid_profile]
                    changed = True
                    if not usr_entry["profiles"]:
                        usr_index["entries"] = [
                            item for item in usr_index["entries"]
                            if (item["kind"], item["id"]) != key
                        ]
                if changed and user_exists:
                    self._save_user_index(usr_index)
                return

            if usr_entry is None:
                if len(usr_index["entries"]) >= MAX_ENTRIES:
                    raise ValueError(f"user index.json exceeds maximum entry count ({MAX_ENTRIES})")
                assert rel_entry is not None
                usr_entry = {
                    "kind": valid_kind,
                    "id": valid_id,
                    "name": rel_entry["name"],
                    "profiles": {},
                }
                usr_index["entries"].append(usr_entry)

            if valid_profile not in usr_entry["profiles"] and len(usr_entry["profiles"]) >= MAX_PROFILES_PER_ENTRY:
                raise ValueError(f"Entry {valid_kind}/{valid_id} exceeds max profiles ({MAX_PROFILES_PER_ENTRY})")

            usr_entry["profiles"][valid_profile] = {
                "status": valid_status,
                "evidence": valid_evidence,
                "poses": existing_usr_poses,
            }
            if valid_status == "verified":
                updated = usr_entry["profiles"][valid_profile]
                updated["verified_sha256"] = _pose_digest(current["poses"])
                if usr_prof and "active_sha256" in usr_prof:
                    updated["active_sha256"] = usr_prof["active_sha256"]
            self._save_user_index(usr_index)
