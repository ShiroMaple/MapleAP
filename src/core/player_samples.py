"""Private, profile-scoped player samples. Never load commands or keys from a capture."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile

import cv2
import numpy as np

from src.core.paths import get_runtime_root

POSES = ("left", "right", "back")
ROLES = ("plate", *POSES)
VIEWS = tuple("view_" + side for side in POSES)
FULL = frozenset((*ROLES, *VIEWS))


def local_id(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"local_[0-9a-f]{32}", value))


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _location(profile_name: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", profile_name):
        raise ValueError("Invalid profile for character samples")
    root = Path(get_runtime_root()) / "config"
    return _child(_child(root, "local_characters"), profile_name)


def _child(parent: Path, name: str) -> Path:
    path = parent / name
    if (Path(name).name != name or path.is_symlink() or path.resolve().parent != parent.resolve()):
        raise ValueError("Invalid character sample path")
    return path


def _write(path: Path, contents: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(contents)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@dataclass(frozen=True)
class Album:
    profile: str
    job: str
    name: str

    @property
    def character(self):
        return "local_" + _digest([self.profile, self.job, self.name])[:32]

    @property
    def directory(self):
        return _child(_location(self.profile), self.character)


@dataclass(frozen=True)
class Portrait:
    album: Album
    hashes: dict[str, str]

    @property
    def directory(self):
        return _child(self.album.directory, _digest(self.hashes)[:24])

    @property
    def complete(self):
        return set(self.hashes) == FULL

    def path(self, role):
        if role not in self.hashes:
            raise ValueError("Missing local sample")
        path = _child(self.directory, role + ".png")
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != self.hashes[role]:
            raise ValueError(f"Missing or modified character sample: {role}")
        return path


def read_portrait(profile_name: str, character: str, revision: str | None = None) -> Portrait:
    if not local_id(character):
        raise ValueError("Invalid local character ID")
    root = _child(_location(profile_name), character)
    if revision is None:
        revision = _child(root, "current").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{24}", revision):
        raise ValueError("Invalid sample revision")
    folder = _child(root, revision)
    record = json.loads(_child(folder, "manifest.json").read_text(encoding="utf8"))
    if not isinstance(record, dict) or record.get("profile") != profile_name or record.get("version") != 1:
        raise ValueError("Character profile mismatch")
    name, job, hashes = (record.get(k) for k in ("name", "job", "files"))
    if (not isinstance(name, str) or not re.fullmatch(r"\w{1,40}", name)
            or not isinstance(job, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", job)
            or not isinstance(hashes, dict) or set(hashes) not in ({"plate"}, FULL)
            or not all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in hashes.values())):
        raise ValueError("Invalid character manifest")
    album = Album(profile_name, job, name)
    result = Portrait(album, hashes)
    if album.character != character or result.directory != folder:
        raise ValueError("Character template revision mismatch")
    return result


def available_portraits(profile, jobs, *, skip_invalid=False):
    """Enumerate registered identities, never construct a sample path from OCR text."""
    vision = profile.get("vision", {})
    identity = vision.get("player_identity", {})
    if identity.get("reader") == "classic_hud":
        if not vision.get("classic_player", {}).get("local_calibration"):
            return
        supported = identity.get("job_labels", {})
    else:
        supported = identity.get("local_calibration", {}).get("jobs", ())
    allowed = set(supported).intersection(jobs)
    if not allowed:
        return
    base = profile["profile_name"]
    for folder in sorted(_location(base).glob("local_*")):
        if local_id(folder.name) and (folder / "current").is_file():
            try:
                portrait = read_portrait(base, folder.name)
            except (ValueError, OSError):
                # Browsing can skip damaged records. Identity matching must
                # still reject the entire list if ambiguity cannot be ruled out.
                if not skip_invalid:
                    raise
                continue
            if portrait.album.job in allowed:
                yield portrait


def history(album: Album):
    """Newest first. Only complete and readable snapshots can be restored."""
    for child in sorted(album.directory.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            saved = read_portrait(album.profile, album.character, child.parent.name)
            if saved.complete:
                yield saved
        except (ValueError, OSError):
            continue


def activate(portrait: Portrait):
    """Switch one small pointer only after verifying every file in the new revision."""
    for role in portrait.hashes:
        portrait.path(role)
    _write(_child(portrait.album.directory, "current"), portrait.directory.name.encode("ascii"))


def save_portrait(album: Album, images: dict[str, np.ndarray]) -> Portrait:
    if set(images) not in ({"plate"}, FULL):
        raise ValueError("Incomplete pose set")
    payload = {}
    for role, image in images.items():
        expected_dims = 3 if role in VIEWS else 2
        if (image.dtype != np.uint8 or image.ndim != expected_dims or not image.size
                or (role in VIEWS and image.shape[2] != 3) or not image.std()):
            raise ValueError("Empty character sample")
        ok, data = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("Cannot encode character sample")
        payload[role] = data.tobytes()
    portrait = Portrait(album, {k: sha256(v).hexdigest() for k, v in payload.items()})
    directory = portrait.directory
    record = dict(version=1, profile=album.profile, job=album.job, name=album.name, files=portrait.hashes)
    for role, data in payload.items():
        _write(_child(directory, role + ".png"), data)
    _write(_child(directory, "manifest.json"), json.dumps(record, indent=2).encode())
    saved = read_portrait(album.profile, album.character, directory.name)
    activate(saved)
    return saved
