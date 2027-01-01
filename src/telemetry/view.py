"""One expiring, user-approved game view, separate from patrol history.

The reader takes a region enum, never a caller-supplied path. No request,
capture or control signal travels back to the desktop from the observer.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import struct
import tempfile
from time import time
from uuid import uuid4
from zlib import crc32

from .schema import PROFILES, RUN_ID

REGIONS = ("minimap", "game")
GRANT_SECONDS = 600
MAX_AGE = 8.0
MAX_PNG = 4 * 1024 * 1024
_GUARD = "screen.allow"
_REASON = ("window_only", "minimap_not_visible", "frame_unavailable")
_HEADER = struct.Struct(">d")
_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _plain(path, kind):
    attrs = path.lstat()
    return kind(attrs.st_mode) and not getattr(attrs, "st_reparse_tag", 0)


def _read(folder, name, limit):
    path = folder / name
    if not _plain(folder, stat.S_ISDIR) or not _plain(path, stat.S_ISREG):
        raise ValueError("Invalid view storage")
    with path.open("rb") as file:
        data = file.read(limit + 1)
    if len(data) > limit:
        raise ValueError("View size limit")
    return data


def _atomic(folder, name, data):
    if not _plain(folder, stat.S_ISDIR):
        raise ValueError("Invalid view folder")
    stream = tempfile.NamedTemporaryFile(dir=folder, prefix=".screen-", delete=False)
    try:
        with stream:
            stream.write(data)
        os.replace(stream.name, folder / name)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def _grant(folder, *, expired=False):
    try:
        data = json.loads(_read(folder, _GUARD, 512))
        if (not isinstance(data, dict) or set(data) != {"id", "profile", "region", "issued"}
                or not RUN_ID.fullmatch(data["id"]) or data["profile"] not in PROFILES
                or data["region"] not in REGIONS or type(data["issued"]) not in (float, int)
                or (not expired and not 0 <= time() - data["issued"] < GRANT_SECONDS)):
            return None
        return data
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        return None


def _slot(grant, region):
    return grant["id"] + "." + region + ".view"


def approve(folder: Path, profile: str, region: str):
    """Called only by an explicit, local desktop action. Never remember consent."""
    if profile not in PROFILES or region not in REGIONS or os.getenv("MAPLEAP_TELEMETRY") == "0":
        raise ValueError("View sharing not available")
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    if not _plain(folder, stat.S_ISDIR):
        raise ValueError("Invalid view folder")
    old = _grant(folder, expired=True)
    if old:
        if _grant(folder):
            raise ValueError("A different window is sharing")
        revoke(folder, old["id"])
    grant = dict(id=uuid4().hex, profile=profile, region=region, issued=time())
    # Exclusive creation prevents two consoles from merging their screenshots.
    with (folder / _GUARD).open("xb") as file:
        file.write(json.dumps(grant, separators=(",", ":")).encode("ascii"))
    return grant["id"]


def revoke(folder, token):
    grant = _grant(folder, expired=True)
    if grant is None or grant["id"] != token:
        return
    try:
        (folder / _GUARD).unlink()
    except PermissionError:
        # Windows may hold the guard open for a concurrent read. Invalidate
        # the permission even if deletion must wait until the handle closes.
        _atomic(folder, _GUARD, b"{}")
        (folder / _GUARD).unlink(missing_ok=True)
    for region in REGIONS:
        try:
            (folder / _slot(grant, region)).unlink(missing_ok=True)
        except OSError:
            pass  # Never readable again using the new session's token.


def authorized(folder, token, profile):
    grant = _grant(folder)
    if grant and grant["id"] == token and grant["profile"] == profile:
        return grant
    return None


def publish(folder, grant, region, at, frame):
    """A single temporary slot per permitted region, never a recording."""
    if (region not in REGIONS or region not in ("minimap", grant["region"])
            or not 0 <= time() - at <= MAX_AGE or at < grant["issued"]
            or not frame or len(frame) > MAX_PNG or _grant(folder) != grant):
        return
    name = _slot(grant, region)
    _atomic(folder, name, _HEADER.pack(at) + frame)
    if _grant(folder) != grant:
        (folder / name).unlink(missing_ok=True)


def png_size(data):
    """Allow only bounded RGB PNGs emitted by the desktop, without metadata."""
    if not data.startswith(_SIGNATURE) or len(data) > MAX_PNG:
        return None
    pos, size, seen = len(_SIGNATURE), None, False
    while pos + 12 <= len(data):
        length, tag = struct.unpack_from(">I4s", data, pos)
        end = pos + 8 + length
        if end + 4 > len(data) or crc32(data[pos+4:end]) != struct.unpack_from(">I", data, end)[0]:
            return None
        if size is None:
            if tag != b"IHDR" or length != 13 or data[pos+16:end] != b"\x08\x02\0\0\0":
                return None
            w, h = struct.unpack_from(">II", data, pos+8)
            if min(w, h) == 0 or w * h > MAX_PNG:
                return None
            size = (w, h)
        elif tag == b"IDAT":
            seen = True
        elif tag == b"IEND" and length == 0 and seen and end + 4 == len(data):
            return size
        else:
            return None
        pos = end + 4
    return None


def read_view(directory, region="minimap"):
    """Return metadata and optional PNG bytes. A failed crop never reveals the full frame."""
    folder = Path(directory)
    grant = _grant(folder)
    if (not grant or region not in REGIONS or region not in ("minimap", grant["region"])
            or os.getenv("MAPLEAP_TELEMETRY") == "0"):
        return {"status": "not_shared"}, None
    try:
        blob = _read(folder, _slot(grant, region), MAX_PNG + _HEADER.size)
        at, = _HEADER.unpack_from(blob)
        data = blob[_HEADER.size:]
        age = time() - at
        if not (0 <= age <= MAX_AGE and at >= grant["issued"]):
            return {"status": "stale"}, None
        for reason in _REASON:
            if data == reason.encode("ascii"):
                return {"status": reason}, None
        size = png_size(data)
        if not size or (region == "minimap" and size[0] * size[1] > 256 * 1024):
            return {"status": "invalid_frame"}, None
        if _grant(folder) != grant:
            return {"status": "not_shared"}, None
        return dict(status="ok", region=region, profile=grant["profile"], captured_at=at,
                    age_ms=round(age * 1000), width=size[0], height=size[1]), data
    except (OSError, ValueError, struct.error):
        return {"status": "no_frame"}, None
