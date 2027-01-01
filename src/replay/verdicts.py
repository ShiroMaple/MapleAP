"""Manual review notes for completed local recordings, isolated from telemetry.

Only explicit human labels and original frame IDs are persisted. No automatic
assessment, name, key, image, path, or arbitrary text goes into the sidecar.
"""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
from threading import Lock

from src.telemetry.combat_review import clean_combat_review
from .incidents_archive import valid_id
from .review_source import _bounded, _folder, _regular

_FILENAME = "attack_verdicts.json"
_VERSION = 1
_MAX_LABELS = 4096
_MAX_BYTES = 192 * 1024
_MAX_PARTS = 4096
_VALUES = ("hit", "miss", "unknown")
_LOCK = Lock()


class VerdictError(ValueError):
    """The source or notes changed, or writing safely is not possible."""


def _exists(path):
    try:
        path.lstat()
        return True
    except FileNotFoundError:
        return False


def _stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _identity(root):
    """Bind notes to this local run. Never follow a filename from a journal.

    Check journal identities without rereading the recording on every click.
    Directory timestamps change when notes are saved, so use the directory
    identity, and file timestamps only for the journal and its shards.
    """
    if root is None or _folder(root) != root:
        raise VerdictError("Missing local recording")
    info = root.lstat()
    state = [(os.path.normcase(str(root)), info.st_dev, info.st_ino)]
    manifest = root / "trial.json"
    if _exists(manifest):
        files = [manifest]
        parts = root / "rows"
        if _exists(parts):
            if not _regular(parts, directory=True):
                raise VerdictError("Invalid recording directory")
            with os.scandir(parts) as entries:
                for n, entry in enumerate(entries):
                    if n >= _MAX_PARTS:
                        raise VerdictError("Recording directory exceeds budget")
                    if re.fullmatch(r"part-[0-9]{6}\.jsonl", entry.name):
                        files.append(parts / entry.name)
    else:
        files = [root / "trial.jsonl"]
        if _exists(root / "summary.json"):
            files.append(root / "summary.json")
    for path in sorted(files):
        if not _regular(path):
            raise VerdictError("Missing local recording")
        state.append((path.name, *_stamp(path.lstat())))
    return sha256(json.dumps(state, ensure_ascii=True).encode("ascii")).hexdigest()


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise VerdictError("Ambiguous notes")
    return data


def _read(root, identity):
    file = root / _FILENAME
    if not _exists(file):
        return {}
    if not _regular(file) or file.lstat().st_nlink != 1:
        raise VerdictError("Invalid notes file")
    data = json.loads(_bounded(file, _MAX_BYTES), object_pairs_hook=_unique)
    if (not isinstance(data, dict) or set(data) != {"schema", "run", "labels"}
            or type(data["schema"]) is not int or data["schema"] != _VERSION
            or data["run"] != identity or not isinstance(data["labels"], list)
            or len(data["labels"]) > _MAX_LABELS):
        raise VerdictError("Incompatible notes")
    values = {}
    for item in data["labels"]:
        if (not isinstance(item, list) or len(item) != 2 or not valid_id(item[0])
                or item[0] in values or item[1] not in _VALUES):
            raise VerdictError("Invalid label")
        values[item[0]] = item[1]
    return values


def load_verdicts(output: Path) -> dict[int, str]:
    """Load only this run's manual labels. An absent label differs from 'unknown'."""
    try:
        root = _folder(output)
        return _read(root, _identity(root))
    except (OSError, ValueError, TypeError, RecursionError):
        return {}


class VerdictBook:
    """A short-lived editor for the exact attacks in a validated combat review."""

    def __init__(self, output: Path, combat: dict):
        review = clean_combat_review(combat)
        if not review:
            raise VerdictError("Invalid combat review")
        self._eligible = frozenset(a["frame"] for a in review["attacks"])
        try:
            self._root = _folder(output)
            self._run = _identity(self._root)
            self._values = _read(self._root, self._run)
        except (OSError, TypeError, ValueError, RecursionError) as exc:
            raise VerdictError("Unavailable recording or notes") from exc

    @property
    def values(self):
        return self._values.copy()

    def set(self, frame: int, value: str | None):
        """Set one label, or pass None to clear. Never write a partial document."""
        if (not valid_id(frame) or frame not in self._eligible
                or value is not None and (type(value) is not str or value not in _VALUES)):
            raise VerdictError("Invalid attack label")
        try:
            with _LOCK:
                self._update(frame, value)
        except (OSError, TypeError, ValueError, RecursionError) as exc:
            raise VerdictError("Could not update notes") from exc

    def _update(self, frame, value):
        root = self._root
        if _identity(root) != self._run:
            raise VerdictError("Recording changed")
        prior = _read(root, self._run)
        if prior.get(frame) == value:
            self._values = prior
            return
        if prior.get(frame) != self._values.get(frame):
            raise VerdictError("Another review changed this attack")
        updated = prior.copy()
        if value is None:
            updated.pop(frame)
        else:
            updated[frame] = value
        data = dict(schema=_VERSION, run=self._run, labels=sorted(updated.items()))
        raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode("ascii")
        if len(updated) > _MAX_LABELS or len(raw) > _MAX_BYTES:
            raise VerdictError("Notes exceed storage budget")
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=root, prefix=".verdict-", suffix=".tmp", delete=False) as stream:
                temp = Path(stream.name)
                if stream.write(raw) != len(raw):
                    raise OSError("Incomplete notes write")
                stream.flush()
                os.fsync(stream.fileno())
            if _identity(root) != self._run or _read(root, self._run) != prior:
                raise VerdictError("Recording or notes changed")
            os.replace(temp, root / _FILENAME)
            self._values = updated
            temp = None
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
