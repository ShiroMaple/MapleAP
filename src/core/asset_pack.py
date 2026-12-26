"""A shared object store for identical images, with explicit per-client approvals."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import yaml

from src.core.paths import get_assets_root, get_bundle_root, is_frozen


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _approve_shared_poses(entries: list[dict], review_file: Path, client: str) -> None:
    """Share bytes, never a species-wide or open-ended approval from a different client."""
    review = json.loads(review_file.read_text(encoding="utf8"))
    if review.get("version") != 1 or review.get("profile") != client:
        raise ValueError(f"Mismatched review for {client}")
    monsters = {entry["id"]: entry for entry in entries if entry["kind"] == "monster"}
    for slug, decision in review["verified"].items():
        if slug not in monsters or not decision["evidence"].strip():
            raise ValueError(f"Unsubstantiated {client} approval for {slug}")
        profiles = monsters[slug]["profiles"]
        available = {pose["sha256"]: pose for row in profiles.values() for pose in row["poses"]}
        keys = decision["poses"]
        if not keys or len(set(keys)) != len(keys) or set(keys) - available.keys():
            raise ValueError(f"Missing or changed {client} pose for {slug}")
        profiles[client] = {"status": "verified", "evidence": decision["evidence"],
                            "poses": [available[key].copy() for key in keys]}


def source_index(project: Path) -> tuple[dict, dict[str, Path]]:
    """Import the original V0.16 archive. Preserve species, pose order and aliases."""
    client = "mscw"
    profile = yaml.safe_load((project / "config/profiles/mscw.yaml").read_text(encoding="utf8"))
    base = project / profile["vision"]["templates_dir"]
    monsters = base / "monsters"
    catalog = json.loads((monsters / "catalog.json").read_text(encoding="utf8"))
    approved_path = project / "config/profiles" / profile["profile_name"] / "monster_evidence.json"
    evidence = {}
    if approved_path.exists():
        review = json.loads(approved_path.read_text(encoding="utf8"))
        if review["version"] != 1 or review["profile"] != client:
            raise ValueError("Mismatched review")
        evidence = review["verified"]
        if set(evidence) - {c["id"] for c in catalog}:
            raise ValueError("Unknown reviewed species")
    entries, objects = [], {}

    def add(kind, slug, name, paths, reason):
        poses = {}
        for path in paths:
            key = digest(path.read_bytes())
            objects.setdefault(key, path)
            poses.setdefault(key, {"name": path.name, "sha256": key, "source": path.relative_to(base).as_posix()})
        if not poses:
            raise ValueError(f"No images for {slug}")
        entries.append({"kind": kind, "id": slug, "name": name,
                        "profiles": {client: {"status": "verified" if reason else "candidate",
                                              "evidence": reason, "poses": list(poses.values())}}})

    for entry in catalog:
        group, slug = entry["group"], entry["id"]
        if group not in ("verified", "candidates") or not re.fullmatch("[a-z0-9_-]+", slug):
            raise ValueError("Unexpected original catalogue entry")
        files = sorted((monsters / group / slug).glob("*.png"))
        if len(files) != entry["files"]:
            raise ValueError(f"Incomplete archive for {slug}")
        reason = evidence.get(slug) or ("MSCW V0.12.7 verified / monsters/README.md" if group == "verified" else "")
        add("monster", slug, entry["name"], files, reason)
    for path in sorted((base / "v09/drops").glob("*.png")):
        add("item", path.stem, path.stem, [path], "MSCW V0.16.1 floor_drops")
    _approve_shared_poses(entries, project / "config/profiles/classic_cn/monster_evidence.json", "classic_cn")
    return {"version": 1, "background_bgr": profile["vision"]["detection"]["template_benchmark"]["background_bgr"],
            "entries": entries}, objects


def original_source(root: Path) -> bool:
    return (not is_frozen() and not os.environ.get("MSAP_ASSETS_DIR")
            and root == Path(get_bundle_root()) / "assets/library")


def verify_pack(root: Path) -> dict:
    """Check before accepting an external data tree. Local user edits live elsewhere."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict) or manifest.get("version") != 1 or "library/index.json" not in files:
        raise ValueError("Unsupported game asset pack")
    for key, expected in files.items():
        path = root / key
        if (not path.resolve().is_relative_to(root.resolve()) or path.is_symlink() or
                path.suffix.lower() not in (".png", ".onnx", ".json") or not path.is_file()
                or digest(path.read_bytes()) != expected):
            raise ValueError(f"Missing or changed game asset: {key}")
    return manifest


def library_active() -> bool:
    return is_frozen() or bool(os.environ.get("MSAP_ASSETS_DIR")) or (
        Path(get_assets_root()) / "library/index.json").exists()


def check_installation() -> str:
    """Check the selected external pack once at each entry to a session or diagnostic."""
    root = Path(get_assets_root())
    if not library_active():
        if not root.is_dir():
            raise FileNotFoundError(root)
        return "source"
    manifest = verify_pack(root)
    expected = digest(json.dumps(manifest["files"], sort_keys=True).encode())[:16]
    if manifest.get("id") != expected:
        raise ValueError(f"Asset manifest checksum mismatch at {root}")
    return expected
