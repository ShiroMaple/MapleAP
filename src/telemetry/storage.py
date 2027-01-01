"""Bounded, atomic snapshots for each run. No command path back to the game."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import re
from time import time

from .schema import RUN_ID, SCHEMA, number

MAX_BYTES = 512 * 1024
RETENTION_SEC = 24 * 60 * 60


def observation_dir() -> Path:
    custom = os.environ.get("MAPLEAP_TELEMETRY_DIR")
    if custom:
        path = Path(custom)
        if not path.is_absolute():
            raise ValueError("Observation directory must be absolute")
        return path
    if sys.platform == "win32":
        parent = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        parent = Path.home() / "Library" / "Application Support"
    else:
        parent = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return parent / "MapleAP" / "observations" / "v1"


# A reader holding an open file can make replacement fail on Windows. Publish
# to the older of two slots and reserve a new name for the terminal report.
# Old readers never see a partially written file. No lock or IPC handshake.
_FILE = re.compile(r"([0-9a-f]{32})(?:\.b|\.final)?\.json")


def _files(directory):
    if directory.is_symlink():
        return
    with os.scandir(directory) as files:
        for item in files:
            match = _FILE.fullmatch(item.name)
            if match:
                try:
                    info = item.stat(follow_symlinks=False)
                    if stat.S_ISREG(info.st_mode) and 0 < info.st_size <= MAX_BYTES:
                        yield info.st_mtime, match[1], Path(item.path)
                except OSError:
                    continue


def recent(directory, now):
    newest = {}
    try:
        for stamp, uid, _ in _files(directory):
            if now - stamp <= RETENTION_SEC:
                newest[uid] = max(stamp, newest.get(uid, 0))
    except OSError:
        return []
    return sorted(((stamp, uid) for uid, stamp in newest.items()), reverse=True)


def _read_slot(path, uid):
    try:
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_size > MAX_BYTES
                or getattr(info, "st_reparse_tag", 0)):
            return None
        with path.open("rb") as handle:
            data = handle.read(MAX_BYTES + 1)
        if len(data) <= MAX_BYTES:
            blob = json.loads(data)
            if (isinstance(blob, dict) and blob.get("schema") == SCHEMA
                    and blob.get("run_id") == uid and type(blob.get("written_at")) in (int, float)):
                return blob
    except (OSError, ValueError, RecursionError):
        pass
    return None


def _timestamp(path):
    try:
        return path.lstat().st_mtime_ns
    except OSError:
        return -1


def _slots(directory, uid):
    a = directory / (uid + ".json")
    b = directory / (uid + ".b.json")
    ta, tb = _timestamp(a), _timestamp(b)
    if ta == tb and ta >= 0:
        # Coarse file clocks can assign identical times to consecutive slots.
        # Monotonic elapsed time advances even when there was no new event.
        def order(path):
            snapshot = _read_slot(path, uid) or {}
            return tuple(v if (v := number(snapshot.get(k))) is not None else -1
                         for k in ("elapsed_sec", "seq", "written_at"))
        return (a, b) if order(a) > order(b) else (b, a)
    return (a, b) if ta > tb else (b, a)


def read(directory, uid):
    if not isinstance(uid, str) or not RUN_ID.fullmatch(uid) or directory.is_symlink():
        return None
    final = _read_slot(directory / (uid + ".final.json"), uid)
    if final is not None:
        return final
    new, old = _slots(directory, uid)
    return _read_slot(new, uid) or _read_slot(old, uid)


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if directory.is_symlink():
        raise OSError("Unexpected observation directory")
    now = time()
    for modified, uid, path in _files(directory):
        if now - modified > RETENTION_SEC and _read_slot(path, uid) is not None:
            try:
                path.unlink()
            except OSError:
                pass


def write(directory, snapshot):
    uid = snapshot["run_id"]
    if not RUN_ID.fullmatch(uid):
        raise ValueError("Invalid run id")
    data = json.dumps(snapshot, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(data) > MAX_BYTES:
        raise ValueError("Oversized snapshot")
    handle = tempfile.NamedTemporaryFile(dir=directory, prefix=".writing-", delete=False)
    try:
        with handle:
            handle.write(data)
        if snapshot.get("state") == "stopped":
            os.replace(handle.name, directory / (uid + ".final.json"))
        else:
            new, old = _slots(directory, uid)
            try:
                os.replace(handle.name, old)
            except PermissionError:
                # A Windows reader can keep the older file open indefinitely.
                # Replace the other slot atomically, never wait on the reader.
                os.replace(handle.name, new)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise
