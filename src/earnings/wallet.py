"""Explicit, profile-isolated local calibration of inventory digits.

Only reviewed glyph columns go to disk. The live reader merges these exact
matches once at construction. It never opens screenshots or learns on its own.
"""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
from threading import Lock
from zlib import crc32

import cv2
import numpy as np

from . import HUD_SELECTIONS, earnings_config
from .local_wallet import LocalWallet
from .reader import EarningsReader, _font


_PROFILE = "mscw_classic"
_MAX_FILE = 4096
_MAX_PNG = 8 * 1024**2
_MAX_PNG_PIXELS = 8 * 1024**2
_LOCK = Lock()


class WalletError(ValueError):
    """Public errors are codes. No path, screenshot text or numbers are logged."""


def _config(profile):
    if not isinstance(profile, dict):
        raise WalletError("unsupported")
    selection = profile.get("profile_name")
    if selection == _PROFILE and profile.get("keyboard_layout") == "modern":
        selection = "mscw_modern"
    cfg = earnings_config(selection, profile)
    if cfg is None or not (cfg.get("local_wallet") or
                            all(cfg.get(k) for k in ("meso", "inventory_title", "currency_label"))):
        raise WalletError("unsupported")
    return cfg


def _fingerprint(cfg, *, legacy=False):
    layout = {k: cfg[k] for k in ("calibration", "keyboard_layout", "frame_size",
                                   "inventory_title", "currency_label", "meso")}
    if legacy:
        # Older local reviews used a fingerprint of the original, smaller font.
        # Keep every geometry, colour and original glyph check intact.
        field = dict(cfg["meso"])
        field.pop("comma_widths", None)
        field["digits"] = {d: field["digits"][d] for d in field.pop("legacy_digits")}
        layout["meso"] = field
    return sha256(json.dumps(layout, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _valid_cell(cell, width, height):
    if len(cell) != width or len(set(cell) - {0}) < 2:
        return False
    # Require one complete glyph, filling the same vertical extent as the
    # calibrated digits. Leading or trailing whitespace is valid on narrow ones.
    bits = np.unpackbits(np.frombuffer(cell, np.uint8)[None], axis=0, bitorder="little")
    return (bits[:height].any(axis=1).all() and not bits[height:].any()
            and cv2.connectedComponents(bits, connectivity=8)[0] == 2)


def _ambiguous(cell, other):
    # Padding cannot make a distinct numeral. A single corrupted pixel in an
    # existing numeral must not become a new label either.
    if cell.strip(b"\0") == other.strip(b"\0"):
        return True
    diff = int.from_bytes(cell, "little") ^ int.from_bytes(other, "little")
    return diff & (diff - 1) == 0


def _payload(cfg, digits):
    return dict(version=1, profile=_PROFILE, calibration=_fingerprint(cfg),
                digits={name: list(columns) for name, columns in sorted(digits.items())})


def _validated(cfg, data):
    if (not isinstance(data, dict) or set(data) != {"version", "profile", "calibration", "digits"}
            or type(data["version"]) is not int or data["version"] != 1 or data["profile"] != _PROFILE
            or not isinstance(data["digits"], dict)):
        raise WalletError("storage")
    field = cfg["meso"]
    legacy = data["calibration"] != _fingerprint(cfg)
    if legacy and (not field.get("legacy_digits") or data["calibration"] != _fingerprint(cfg, legacy=True)):
        raise WalletError("storage")
    builtins = _font(field)
    width = len(next(iter(builtins)))
    additions = {}
    for name, columns in data["digits"].items():
        if (name not in tuple("0123456789")
                or not isinstance(columns, list) or len(columns) != width
                or any(type(v) is not int or not 0 <= v <= 255 for v in columns)):
            raise WalletError("storage")
        cell = bytes(columns)
        if legacy and name not in field["legacy_digits"] and builtins.get(cell) == name:
            # Preserve the original approved file for archive round trips. The
            # reader can only merge the exact same glyph under the same name.
            additions[cell] = name
            continue
        if (name in builtins.values() or not _valid_cell(cell, width, field["digit_height"])
                or any(_ambiguous(cell, other) for other in (*builtins, *additions))):
            raise WalletError("storage")
        additions[cell] = name
    return additions


def reviewed_digits(config, wallet):
    """Invalid additions never change the built-in dictionary or disable EXP."""
    try:
        return _validated(config, wallet)
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError, cv2.error):
        return {}


def _plain(path, directory=False):
    if not os.path.lexists(path):
        return
    info = path.lstat()
    check = stat.S_ISDIR if directory else stat.S_ISREG
    if not check(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise WalletError("storage")


def _local(path):
    raw = os.fspath(path)
    if (type(raw) is not str or not raw or raw.replace("\\", "/").startswith("//")
            or "://" in raw or "\0" in raw or ":" in raw[2:]):
        raise WalletError("storage")
    dest = Path(raw)
    if not dest.is_absolute() or ".." in dest.parts:
        raise WalletError("storage")
    for parent in reversed(dest.parents):
        _plain(parent, directory=True)
    _plain(dest)
    return dest


def _file(root, calibration=_PROFILE):
    if root is None:
        from src.core.paths import get_runtime_root
        root = Path(get_runtime_root()) / "config" / "wallet"
    return _local(Path(root) / (calibration + ".json"))


def _read(path, limit):
    path = _local(path)
    if path.stat().st_size > limit:
        raise WalletError("storage")
    with path.open("rb") as stream:
        raw = stream.read(limit+1)
    if len(raw) > limit:
        raise WalletError("storage")
    return raw


def _stored(path):
    try:
        return _read(path, _MAX_FILE)
    except FileNotFoundError:
        return None


def _unique(items):
    data = dict(items)
    if len(data) != len(items):
        raise WalletError("storage")
    return data


def load_wallet(profile: dict, *, root: Path | None = None) -> dict:
    """Return reviewed additions or an empty mapping. Never create a file."""
    try:
        cfg = _config(profile)
        raw = _stored(_file(root, cfg["calibration"]))
        if raw is None:
            return {}
        data = json.loads(raw, object_pairs_hook=_unique)
        if cfg.get("local_wallet"):
            return data if LocalWallet.from_review(cfg, data) else {}
        return data if reviewed_digits(cfg, data) else {}
    except (OSError, TypeError, ValueError, RecursionError, OverflowError):
        return {}


def wallet_png_supported(selection: str | None) -> bool:
    """Settlement accepts only a reviewed layout on a verified host."""
    return sys.platform in ("win32", "darwin") and selection in HUD_SELECTIONS


def _png(path, reader):
    """Only native, non-interlaced RGB PNGs as saved by the console."""
    try:
        if os.name == "nt":
            # A mapped network share can look like an ordinary drive. Check the
            # volume before _local() probes any files or parent directories.
            from ctypes import windll
            src = Path(path)
            if (not src.is_absolute() or len(src.drive) != 2 or not src.drive.endswith(":")
                    or any(Path(part).is_reserved() for part in src.parts[1:])
                    or windll.kernel32.GetDriveTypeW(src.anchor) not in (2, 3, 5, 6)):
                raise WalletError("invalid_png")
        path = _local(path)
        if path.suffix.lower() != ".png":
            raise WalletError("invalid_png")
        raw = _read(path, _MAX_PNG)
        size = struct.unpack_from(">II", raw, 16)
        if (not raw.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
                or size not in reader.sizes
                or struct.unpack_from(">IIBBBBB", raw, 16) != (*size, 8, 2, 0, 0, 0)):
            raise WalletError("invalid_png")
        # Check all chunk boundaries and checksums before decoding any pixels.
        offset, data_seen = 8, False
        while offset < len(raw):
            length, kind = struct.unpack_from(">I4s", raw, offset)
            end = offset + 8 + length
            check = struct.unpack_from(">I", raw, end)[0]
            if crc32(raw[offset+4:end]) != check:
                raise WalletError("invalid_png")
            if kind == b"IEND":
                if length or end+4 != len(raw) or not data_seen:
                    raise WalletError("invalid_png")
                break
            if kind == b"IDAT":
                data_seen = True
            elif offset != 8 and (kind != b"pHYs" or length != 9 or data_seen):
                raise WalletError("invalid_png")
            offset = end + 4
        else:
            raise WalletError("invalid_png")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.shape != (size[1], size[0], 3):
            raise WalletError("invalid_png")
        return reader.client(image)
    except (OSError, ValueError, TypeError, OverflowError, struct.error, cv2.error):
        raise WalletError("invalid_png") from None


def _cells(reader, inventory):
    """Recover the count and grouping from pixels, before seeing any input."""
    token, comma = reader._wallet_columns(*inventory)
    width, gap = reader._balance_width, reader._balance_gap
    groups = token.split(comma)
    cells = []
    for index, group in enumerate(groups):
        parts = [group[i:i+width] for i in range(0, len(group), width+len(gap))]
        if (not 1 <= len(parts) <= 3 or index and len(parts) != 3 or gap.join(parts) != group
                or not all(_valid_cell(g, width, reader._meso["digit_height"]) for g in parts)):
            raise WalletError("digit_shape")
        cells.extend(parts)
    return tuple(cells)


def read_wallet_png(profile: dict, path: Path, *, root: Path | None = None) -> int:
    """Read one balance for a draft. Do not capture, learn, save or retain any pixels."""
    from .ledger import _integer

    cfg = _config(profile)
    if not wallet_png_supported(profile["profile_name"]):
        raise WalletError("unsupported")
    reader = EarningsReader(cfg, wallet=load_wallet(profile, root=root))
    size = cfg.get("frame_size")
    if not reader.enabled or not isinstance(size, (list, tuple)) or size[0] * size[1] > _MAX_PNG_PIXELS:
        raise WalletError("unsupported")
    packet = reader.prepare(_png(path, reader))
    try:
        values = reader.read(packet)
        if "exp" not in values:
            raise WalletError("inventory")
        if "meso" not in values:
            if cfg.get("local_wallet"):
                raise WalletError("unknown_digit" if reader.wallet_status in ("digit", "calibrate") else "inventory")
            # Distinguish a fully visible, unreviewed glyph from an occluded
            # field. Never infer the amount from a partial sequence of digits.
            cells = _cells(reader, packet[3:])
            if any(cell not in reader._balance_digits for cell in cells):
                raise WalletError("unknown_digit")
            raise WalletError("digit_shape")
        if not _integer(values["meso"]):
            raise WalletError("overflow")
        return values["meso"]
    except WalletError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError, cv2.error):
        raise WalletError("inventory") from None


def _write(path, data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("ascii")
    if len(raw) > _MAX_FILE:
        raise WalletError("storage")
    _local(path).parent.mkdir(parents=True, exist_ok=True)
    target = _local(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, _local(target))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class WalletCalibration:
    """One explicitly chosen screenshot at a time. No capture or directory scan."""

    def __init__(self, profile: dict, *, root: Path | None = None):
        self.cfg = _config(profile)
        self.needs_regions = bool(self.cfg.get("local_wallet"))
        self._layout = None
        self.reader = EarningsReader(self.cfg)
        if not self.reader.enabled:
            raise WalletError("unsupported")
        self.clear()
        try:
            self.path = _file(root, self.cfg["calibration"])
            self._raw = _stored(self.path)
        except (OSError, ValueError, TypeError):
            raise WalletError("storage") from None
        self.damaged = False
        self._local = {}
        if self._raw is not None:
            try:
                data = json.loads(self._raw, object_pairs_hook=_unique)
                if self.needs_regions:
                    self._layout = LocalWallet.from_review(self.cfg, data)
                    if self._layout is None:
                        raise WalletError("storage")
                    self._local = self._layout.digits
                    self.needs_regions = False
                else:
                    self._local = {cell: name for cell, name in _validated(self.cfg, data).items()
                                   if cell not in self.reader._balance_digits}
            except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
                self.damaged = True

    @property
    def learned(self):
        return tuple(sorted(self._local.values()))

    @property
    def builtins(self):
        return tuple(sorted(getattr(self.reader, "_balance_digits", {}).values()))

    def clear(self):
        self.detected = None
        self._sample = None
        self._cells = ()
        self._draft = None

    def select(self, path: Path, *, choose_regions=None) -> np.ndarray:
        """Verify the native anchors and return a detached, wallet-only preview."""
        self.clear()
        if self.damaged:
            raise WalletError("storage")
        frame = _png(path, self.reader)
        packet = self.reader.prepare(frame)
        values = self.reader.read(packet)
        if "exp" not in values:
            raise WalletError("inventory")
        if self.cfg.get("local_wallet"):
            try:
                if self.needs_regions:
                    regions = choose_regions(frame) if choose_regions else None
                    if not regions:
                        raise WalletError("regions")
                    self._draft = LocalWallet.select(self.cfg, frame, regions)
                else:
                    self._draft = self._layout
                crop = self._draft.prepare(frame)
                self._cells = self._draft.cells(crop)
                self._sample = (crop,)
                if all(c in self._local for c in self._cells):
                    self.detected = self._draft.read(crop)
                return crop
            except WalletError:
                raise
            except (KeyError, TypeError, ValueError, IndexError, cv2.error):
                self.clear()
                raise WalletError("regions") from None
        try:
            cells = _cells(self.reader, packet[3:])
        except WalletError:
            raise
        except (KeyError, TypeError, ValueError, cv2.error):
            raise WalletError("inventory") from None
        x, y, width, height = self.cfg["meso"]["box"]
        label_x, _, label_width, _ = self.cfg["currency_label"]["box"]
        dx, dy = self.reader._inventory_offset(frame)
        self.detected = values.get("meso")
        self._cells = cells
        self._sample = packet[3:]
        return frame[y+dy:y+dy+height, x+dx:dx+max(x+width, label_x+label_width)].copy()

    def _candidate(self, text):
        if self._sample is None or self.damaged:
            raise WalletError("inventory")
        if type(text) is not str or not text.isascii():
            raise WalletError("number")
        plain = text.replace(",", "")
        if len(plain) != len(self._cells) or not plain.isdecimal():
            raise WalletError("number")
        value = int(plain)
        if str(value) != plain or text not in (plain, f"{value:,}"):
            raise WalletError("number")
        known = {**getattr(self.reader, "_balance_digits", {}), **self._local}
        matched = False
        additions = {}
        for name, glyph in zip(plain, self._cells):
            if glyph in known:
                if known[glyph] != name:
                    raise WalletError("conflict")
                matched = True
            elif (name in known.values() or name in additions.values() and additions.get(glyph) != name
                  or glyph in additions and additions[glyph] != name):
                raise WalletError("conflict")
            else:
                additions[glyph] = name
        if not matched and not self.needs_regions:
            raise WalletError("anchor")
        if not additions:
            raise WalletError("unchanged")
        combined = {**self._local, **additions}
        if self._draft:
            data = dict(self._draft.data, digits={v: list(k) for k, v in combined.items()})
            reviewed = LocalWallet.from_review(self.cfg, data)
            if reviewed is None or reviewed.read(*self._sample) != value:
                raise WalletError("conflict")
            return tuple(sorted(additions.values())), data
        data = _payload(self.cfg, {v: k for k, v in combined.items()})
        reader = EarningsReader(self.cfg, wallet=data)
        try:
            if reader._read_meso(*self._sample) != value:
                raise WalletError("conflict")
        except (KeyError, ValueError, TypeError):
            raise WalletError("conflict") from None
        return tuple(sorted(additions.values())), data

    def check(self, text: str) -> tuple[str, ...]:
        return self._candidate(text)[0]

    def save(self, text: str, *, confirmed: bool = False) -> tuple[str, ...]:
        if confirmed is not True:
            raise WalletError("confirmed")
        additions, data = self._candidate(text)
        with _LOCK:
            try:
                if _stored(self.path) != self._raw:
                    raise WalletError("stale")
                _write(self.path, data)
                self._raw = _stored(self.path)
                if self._draft:
                    self._layout = LocalWallet(self.cfg, data)
                    self.needs_regions = False
                    self._local = self._layout.digits
                else:
                    self._local = _validated(self.cfg, data)
            except OSError:
                raise WalletError("storage") from None
        self.clear()
        return additions

    def reset(self, *, confirmed: bool = False):
        if confirmed is not True:
            raise WalletError("confirmed")
        with _LOCK:
            try:
                if _stored(self.path) != self._raw:
                    raise WalletError("stale")
                if self._raw is not None:
                    _local(self.path).unlink()
            except OSError:
                raise WalletError("storage") from None
        self._raw, self._local, self.damaged = None, {}, False
        self._layout = None
        self.needs_regions = bool(self.cfg.get("local_wallet"))
        self.clear()
