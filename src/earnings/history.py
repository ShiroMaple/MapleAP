"""Local records and optional, separate manual adjustments. Never modify the recording."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from src.telemetry.schema import PROFILES, RUN_ID
from .report import clean_report

_MAX_FILE = 256 * 1024


def directory():
    from src.core.paths import get_runtime_root
    return Path(get_runtime_root()) / "build" / "efficiency"


def _plain(path):
    return not path.is_symlink() and not getattr(os.path, "isjunction", lambda _: False)(path)


def _file(root, profile, key, *, edit=False):
    if (profile not in PROFILES or type(key) is not str or not RUN_ID.fullmatch(key)
            or not _plain(root) or not _plain(root / profile)):
        raise ValueError("Invalid history destination")
    return root / profile / (key + (".items.json" if edit else ".json"))


def _read(file):
    if not _plain(file) or not file.is_file() or file.stat().st_size > _MAX_FILE:
        return None
    with file.open("rb") as stream:
        blob = stream.read(_MAX_FILE+1)
    if len(blob) > _MAX_FILE:
        return None
    return json.loads(blob)


def _write(file, data):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf8")
    if not _plain(file) or len(raw) > _MAX_FILE:
        raise ValueError("Invalid local report")
    file.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False, suffix=".partial") as stream:
        target = Path(stream.name)
        try:
            stream.write(raw)
            stream.flush()
        except Exception:
            stream.close()
            target.unlink(missing_ok=True)
            raise
    try:
        os.replace(target, file)
    finally:
        target.unlink(missing_ok=True)


def save_report(root, report):
    data = clean_report(report)
    if not data or not data["final"]:
        raise ValueError("Incomplete report")
    file = _file(Path(root), data["profile"], data["id"])
    if file.exists():
        raise ValueError("Duplicate segment")
    _write(file, data)
    return file


def save_items(root, report, items):
    from .settlement import normalize_settlement
    root = Path(root)
    profile, key = report["profile"], report["id"]
    saved = clean_report(_read(_file(root, profile, key)))
    if not saved or not saved["final"] or saved != clean_report(report):
        raise ValueError("Session changed")
    _write(_file(root, profile, key, edit=True), normalize_settlement(items))


def recent(root, profile, limit=80):
    from .settlement import normalize_settlement
    root = Path(root)
    if type(limit) is not int or not 1 <= limit <= 250:
        raise ValueError("Invalid limit")
    folder = _file(root, profile, "0"*32).parent
    if not folder.is_dir():
        return []
    candidates = []
    with os.scandir(folder) as files:
        for item in files:
            if len(item.name) != 37 or not item.name.endswith(".json") or not RUN_ID.fullmatch(item.name[:32]):
                continue
            try:
                candidates.append((item.stat(follow_symlinks=False).st_mtime_ns, item.name[:32]))
            except OSError:
                continue
    rows = []
    for _, key in sorted(candidates, reverse=True)[:limit*2]:
        try:
            report = clean_report(_read(_file(root, profile, key)))
            if not report or not report["final"] or report["profile"] != profile or report["id"] != key:
                continue
            details = _file(root, profile, key, edit=True)
            try:
                if os.path.lexists(details):
                    value = _read(details)
                    items = normalize_settlement(value) if isinstance(value, dict) else None
                else:
                    items = {}
            except (OSError, TypeError, ValueError, RecursionError, OverflowError):
                items = None
            rows.append((report, items))
        except (OSError, TypeError, ValueError, RecursionError, OverflowError):
            continue
    rows.sort(key=lambda pair: pair[0]["started_at"], reverse=True)
    return rows[:limit]
