"""Portable, allowlisted user data. Never extract a ZIP or run an old installation.

Each operation receives an explicit runtime directory. File digests detect
changes between preview and apply and corruption in transit. They do not
authenticate the author of a backup. No game assets, logs or full frames are
searched for or copied.
"""
from __future__ import annotations

import base64
from copy import deepcopy
from datetime import datetime, timezone
from functools import wraps
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import tempfile
from threading import RLock
from uuid import uuid4
import zipfile
import zlib

from src.core.template_library import _inspect_png_chunks, _validate_index
from src.telemetry.schema import PROFILES, RUN_ID


class ArchiveError(ValueError):
    """Safe to display, without raw paths or file contents from an archive."""

    def __init__(self, message, *, reason="error", changed=False):
        super().__init__(message)
        self.reason = reason
        self.changed = changed


_LOCK = RLock()
_MANIFEST = "MapleAP-profile.json"
_FORMAT = "MapleAP-profile"
_BACKUPS = "profile_backups"
_BACKUP_NAME = re.compile(r"profile-[0-9]{8}-[0-9]{12}-[0-9a-f]{12}\.zip")
_FILES = 4096
_TOTAL = 64 * 1024**2
_JSON = 512 * 1024
_PNG = 4 * 1024**2
_INDEX = "config/local_templates/index.json"
_PREFS = "config/patrol_preferences.json"
_CLASSIC = "config/classic_preferences.json"
_APPEARANCE = "config/appearance.json"
_WALLET = "config/wallet/mscw_classic.json"
_WALLETS = {_WALLET: "mscw_classic", "config/wallet/classic_cn.json": "classic_cn"}
_HIDE = re.compile(r"config/classic_cn/hide_(classic|modern)_([a-z_]{1,32})\.json")
_HISTORY_ROOT = "build/efficiency"
_REPORT = re.compile(r"build/efficiency/(" + "|".join(sorted(map(re.escape, PROFILES)))
                     + ")/(" + RUN_ID.pattern + r")(\.items)?\.json")
_RUN_LIMIT = 500
_HISTORY_BYTES = 16 * 1024**2
_HISTORY_TOO_LARGE = "收益历史超过 500 轮或 16 MiB。请取消勾选收益历史后重试。"
_SINGLE = {_PREFS, _CLASSIC, _APPEARANCE}
_FOLDERS = ("config/characters", "config/local_characters",
            "config/maps/patrol_bounds", "config/local_templates")
_CLIENTS = {"mscw": {"classic", "modern"}, "classic_cn": {"default", "classic", "modern"}}
_CALIBRATIONS = {"mscw_classic", "classic_cn"}
_DRAFT = re.compile(r"config/characters/([0-9a-f]{64})\.json")
_OBJECT = re.compile(r"config/local_templates/objects/([0-9a-f]{64})\.png")
_PORTRAIT = re.compile(
    r"config/local_characters/(mscw_classic|classic_cn)/(local_[0-9a-f]{32})/"
    r"(?:current|([0-9a-f]{24})/(manifest\.json|(?:plate|(?:view_)?(?:left|right|back))\.png))")
_MAP = re.compile(
    r"config/maps/patrol_bounds/([a-z_]+_[0-9a-f]{12})/([A-Za-z0-9_-]{1,32}_[0-9a-f]{12})/"
    r"(paired/)?map_([1-9]\d{0,3})x([1-9]\d{0,3})_([0-9a-f]{12})_y(n?\d{1,7})"
    r"(?:_x-?\d{1,6}(?:\.\d{1,8})?(?:_\d{1,6})?)?\.json", re.ASCII)
_DIGEST = re.compile(r"[0-9a-f]{64}")
_BAD = "档案文件内容或版本不符合要求。"
_CHANGED = "预览后文件已有变化，请重新预览。"


def _entry(method):
    @wraps(method)
    def guarded(*args, **kwargs):
        with _LOCK:
            try:
                return method(*args, **kwargs)
            except ArchiveError:
                raise
            except (OSError, ValueError, TypeError, RuntimeError, OverflowError, KeyError, AttributeError, struct.error,
                    zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, EOFError) as exc:
                raise ArchiveError("文件不可用、损坏或权限不足，请检查后重试。") from exc
    return guarded


def _require(condition, message=_BAD, *, reason="error"):
    if not condition:
        raise ArchiveError(message, reason="changed" if message == _CHANGED else reason)


def _sha(data):
    return sha256(data).hexdigest()


def _hashes(files):
    return {name: _sha(data) for name, data in files.items()}


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _json(payload):
    def unique(pairs):
        result = dict(pairs)
        _require(len(result) == len(pairs))
        return result

    def finite(text):
        n = float(text)
        _require(math.isfinite(n))
        return n

    doc = json.loads(payload.decode("utf-8"), object_pairs_hook=unique,
                     parse_float=finite, parse_constant=finite)
    _require(isinstance(doc, dict))
    return doc


def _path(raw):
    _require(isinstance(raw, (str, Path)) and str(raw).strip(), "请先选择文件或目录。")
    path = Path(raw)
    _require(".." not in path.parts and (not path.drive or path.is_absolute()), "请选择本地目录或 ZIP 文件。")
    path = path.absolute()
    _require(not path.anchor.startswith(("\\\\", "//")) and all(
        part.isprintable() and ":" not in part and "\\" not in part
        and not part.endswith((".", " ")) and not re.fullmatch(
            r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[0-9¹²³]|LPT[0-9¹²³])",
            part.split(".")[0].rstrip(), re.I)
        for part in path.parts[1:]), "请选择本地目录或 ZIP 文件。")
    return path


def _checked(path):
    """Check every ancestor, including dangling links and Windows junctions."""
    for current in (*reversed(path.parents), path):
        try:
            st = current.lstat()
        except FileNotFoundError:
            return None
        _require(not stat.S_ISLNK(st.st_mode)
                 and not getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
                 "档案路径包含符号链接或目录联接，已取消操作。")
        if current != path:
            _require(stat.S_ISDIR(st.st_mode))
    _require(stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode) and st.st_nlink == 1,
             "档案中含有非常规文件或多重硬链接。")
    return st


def _limit(name):
    if _HIDE.fullmatch(name):
        return 65536
    if name in _WALLETS:
        from src.earnings.wallet import _MAX_FILE
        return _MAX_FILE
    if _REPORT.fullmatch(name):
        from src.earnings.history import _MAX_FILE
        return _MAX_FILE
    if name == _INDEX:
        return 8 * 1024**2
    if name == _MANIFEST:
        return 4 * 1024**2
    return _PNG if name.endswith(".png") else _JSON


def _allowed(name):
    return (isinstance(name, str) and len(name) <= 240 and
            (name in _SINGLE or name == _INDEX or name in _WALLETS or any(p.fullmatch(name) for p in
                                                                  (_DRAFT, _PORTRAIT, _MAP, _OBJECT, _REPORT, _HIDE))))


def _reports(names):
    return {name.replace(".items.json", ".json") for name in names if _REPORT.fullmatch(name)}


def _items(primary):
    return primary.removesuffix(".json") + ".items.json"


def _check_scopes(wallet, history, appearance):
    _require(all(type(option) is bool for option in (wallet, history, appearance)), "请选择有效的迁移范围。")


def _read(path, limit):
    st = _checked(path)
    if st is None:
        return None
    _require(stat.S_ISREG(st.st_mode) and 0 < st.st_size <= limit, "档案文件为空或超过大小限制。")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(descriptor, "rb") as stream:
        before = os.fstat(stream.fileno())
        _require(os.path.samestat(st, before) and before.st_nlink == 1, _CHANGED)
        data = stream.read(st.st_size + 1)
        after = os.fstat(stream.fileno())
        _require(len(data) == st.st_size == after.st_size and st.st_mtime_ns == after.st_mtime_ns, _CHANGED)
    return data


def _directory(root, *, include_wallet=False, include_history=False, include_appearance=True, reports=None):
    """Optional scopes are never enumerated by a normal profile migration.

    For a destination, only inspect the matching run IDs and their companions.
    This avoids adding unrelated earnings records to the automatic backup.
    """
    _check_scopes(include_wallet, include_history, include_appearance)
    result = {}
    total = visited = history_bytes = 0
    history_ids = set()

    def visit(path, depth):
        nonlocal total, visited, history_bytes
        visited += 1
        _require(visited <= _FILES * 4 and depth <= 5, "目录中的档案条目过多。")
        st = _checked(path)
        if st is None:
            return
        name = path.relative_to(root).as_posix()
        if stat.S_ISDIR(st.st_mode):
            _require(not _allowed(name))
            for child in path.iterdir():
                visit(child, depth+1)
        elif _allowed(name):
            if _REPORT.fullmatch(name):
                history_ids.add(name.replace(".items.json", ".json"))
                history_bytes += st.st_size
                _require(len(history_ids) <= _RUN_LIMIT and history_bytes <= _HISTORY_BYTES,
                         _HISTORY_TOO_LARGE, reason="history_limit")
            total += st.st_size
            _require(len(result) < _FILES and total <= _TOTAL, "档案容量超出限制。")
            payload = _read(path, _limit(name))
            _require(payload is not None and len(payload) == st.st_size, _CHANGED)
            result[name] = payload
        else:
            # Never import arbitrary files, even when they live in a data tree.
            _require(path.suffix.lower() not in (".json", ".png") and path.name != "current",
                     "发现无法确认版本或归属的档案文件。")

    for name in (*_SINGLE, *_FOLDERS):
        if include_appearance or name != _APPEARANCE:
            visit(root / name, 0)
    # This directory also contains nonportable settings. Only consider known icon files.
    if _checked(root / "config/classic_cn"):
        from src.core.config import config
        for job in config.profile_data("classic_cn")["hide_calibration"]["jobs"]:
            for layout in ("classic", "modern"):
                name = f"config/classic_cn/hide_{layout}_{job}.json"
                _require(_HIDE.fullmatch(name))
                visit(root / name, 0)
    if include_wallet:
        for name in _WALLETS:
            visit(root / name, 0)
    if include_history and reports is not None:
        for name in sorted(reports):
            visit(root / name, 0)
            visit(root / _items(name), 0)
    elif include_history:
        for profile in sorted(PROFILES):
            folder = root / _HISTORY_ROOT / profile
            st = _checked(folder)
            if st is None:
                continue
            _require(stat.S_ISDIR(st.st_mode))
            with os.scandir(folder) as children:
                for entry in children:
                    visited += 1
                    _require(visited <= _FILES * 4, "收益历史目录条目过多。", reason="history_limit")
                    if _REPORT.fullmatch(f"{_HISTORY_ROOT}/{profile}/{entry.name}"):
                        visit(folder / entry.name, 0)
    return result


def _slug(text):
    # Matches the immutable profile/character IDs used by patrol_bounds.
    prefix = re.sub("[^a-zA-Z0-9_-]+", "_", text).strip("_-")[:32] or "id"
    return prefix + "_" + _sha(text.encode())[:12]


def _object(value, allowed):
    _require(isinstance(value, dict) and value.keys() <= set(allowed))
    return value


def _version(doc):
    _require(type(doc.get("version")) is int and doc["version"] == 1, "不支持此档案版本。")


def _bindings(layouts, client, fields):
    for row in _object(layouts, _CLIENTS[client]).values():
        for key, value in _object(row, fields).items():
            if key == "attack_reach":
                _require(type(value) in (int, float) and value >= 0)
            else:
                _require(value is None or isinstance(value, str) and len(value) <= 80
                         and (not value or value.isprintable()))


def _settings(doc, allowed, texts=(), numbers=()):
    for key, value in _object(doc, allowed).items():
        if key in texts:
            _require(isinstance(value, str) and len(value) <= 80 and (not value or value.isprintable()))
        elif key in numbers:
            _require(type(value) in (int, float) and 0 <= value <= (100 if key.endswith("_pct") else 10**9))
        else:
            _require(type(value) is bool)


def _validate_health_pause(doc):
    if any(k in doc for k in ("hp_stop_pct", "hp_stop_enabled", "hp_stop_action", "town_key")):
        from src.safety.health_pause import HealthPause
        _require(HealthPause.read(doc) is not None)


def _preferences(name, doc, profiles):
    if name == _APPEARANCE:
        _object(doc, ("mode", "skin", "compact"))
        _require(doc.get("mode", "system") in ("system", "light", "dark")
                 and doc.get("skin", "standard") in ("standard", "pixel")
                 and type(doc.get("compact", False)) is bool)
        return
    if "version" in doc:
        _version(doc)
    if name == _CLASSIC:
        _validate_health_pause(doc)
        _settings(doc, ("version", "combat_mode", "attack_key", "range_px", "include_candidates",
                        "hp_stop_enabled", "hp_stop_pct", "hp_stop_action", "town_key", "hp_enabled", "hp_key", "hp_pct", "mp_enabled", "mp_key", "mp_pct", "seconds", "record", "record_mode"),
                  ("attack_key", "hp_key", "mp_key", "combat_mode", "record_mode", "hp_stop_action", "town_key"), ("version", "range_px", "hp_stop_pct", "hp_pct", "mp_pct", "seconds"))
        _require(doc.get("combat_mode", "target") in ("target", "walk", "timed"))
        _require(doc.get("record_mode", "none") in ("none", "full", "final_only", "final_tail", "strikes"))
        profiles.add("classic_cn")
        return
    _object(doc, ("version", "common", "clients", "characters"))
    _settings(doc.get("common", {}), ("record_mode", "timer_enabled", "seconds", "include_candidates",
                                      "skip_aligned_turn"), ("record_mode",), ("seconds",))
    for client, prefs in _object(doc.get("clients", {}), _CLIENTS).items():
        profiles.add(client)
        _settings(prefs, ("mode", "predict_attacks", "one_shot"), ("mode",))
    chars = doc.get("characters", {})
    _require(isinstance(chars, dict))
    for uid, prefs in chars.items():
        parts = uid.split(":")
        _require(len(parts) == 3 and parts[0] in _CLIENTS
                 and all(re.fullmatch(r"[\w.-]{1,100}", field) for field in parts[1:]))
        profiles.add(parts[0])
        _object(prefs, ("hp_pct", "mp_pct", "hp_stop_pct", "hp_stop_enabled", "hp_stop_action", "town_key", "pet_food_enabled", "buffs", "stationary", "same", "layouts"))
        _validate_health_pause(prefs)
        _settings(prefs.get("stationary", {}), ("loot", "return", "return_priority_px"), numbers=("return_priority_px",))
        fields = {k: v for k, v in prefs.items() if k in ("hp_pct", "mp_pct", "pet_food_enabled")}
        _settings(fields, fields, numbers=("hp_pct", "mp_pct"))
        atlas = _object(prefs.get("same", {}), ("platform_atlas",)).get("platform_atlas", "")
        _require(isinstance(atlas, str) and len(atlas) <= 32767 and (not atlas or atlas.isprintable()))
        buffs = prefs.get("buffs", {})
        _require(isinstance(buffs, dict) and all(re.fullmatch(r"[\w.-]{1,80}", k)
                                                and type(v) is bool for k, v in buffs.items()))
        _bindings(prefs.get("layouts", {}), parts[0], ("logical_key", "attack_binding", "low_trigger",
                  "high_trigger", "pet_food_key", "hp_key", "mp_key", "attack_reach"))


def _draft(digest, doc, profiles):
    _object(doc, ("identity", "layouts", "calibration"))
    who = _object(doc.get("identity"), ("version", "name", "job"))
    _require(doc.get("calibration") == "pending" and who.get("version") in _CLIENTS
             and re.fullmatch(r"\w{1,40}", who.get("name", ""))
             and re.fullmatch(r"[\w -]{1,80}", who.get("job", ""))
             and digest == _sha(json.dumps(who, sort_keys=True).encode()))
    profiles.add(who["version"])
    _bindings(doc.get("layouts"), who["version"], ("attack", "jump", "potion_hp", "potion_mp"))


def _portrait(name, doc, match, files, expected):
    profile, character, revision, _ = match.groups()
    _version(doc)
    _object(doc, ("version", "profile", "job", "name", "files"))
    job, player, images = doc.get("job"), doc.get("name"), doc.get("files")
    _require(doc.get("profile") == profile and re.fullmatch(r"\w{1,40}", player)
             and re.fullmatch("[A-Za-z0-9_-]+", job)
             and character == "local_" + _sha(_encode([profile, job, player]))[:32])
    _require(isinstance(images, dict) and set(images) in (
        {"plate"}, {"plate", "left", "right", "back", "view_left", "view_right", "view_back"})
        and _sha(_encode(images))[:24] == revision)
    for role, digest in images.items():
        image = name.removesuffix("manifest.json") + role + ".png"
        _require(image in files and _sha(files[image]) == digest, "角色形象不完整或校验失败。")
        # save_portrait encodes three-channel views and single-channel masks.
        _require(len(files[image]) >= 26 and files[image][25] == (2 if role.startswith("view_") else 0),
                 "角色形象的图像类型不匹配。")
        expected.add(image)


def _bounds(row, *, paired=False):
    required = {"left", "right", "y", "tolerance"}
    all_fields = required | {"patrol_left", "patrol_right", "height_tolerance"}
    _object(row, all_fields)
    _require((all_fields if paired else required) <= row.keys()
             and all(type(n) in (int, float) and math.isfinite(n) for n in row.values()))
    _require(row["left"] < row["right"] and row["tolerance"] >= 0
             and row.get("height_tolerance", 0) >= 0)
    if "patrol_left" in row or "patrol_right" in row:
        _require("patrol_left" in row and "patrol_right" in row
                 and row["left"] < row["patrol_left"] < row["patrol_right"] < row["right"])


def _map(match, doc, profiles):
    folder, character, paired, width, height, signature, y = match.groups()
    profile = next((p for p in _CALIBRATIONS if _slug(p) == folder), None)
    _require(profile and int(width) <= 4096 and int(height) <= 4096, "地图版本与目录不匹配。")
    profiles.add(profile)
    shape = doc.get("shape" if paired else "signature_shape")
    _require(isinstance(shape, list) and len(shape) == 2 and all(type(d) is int and d > 0 for d in shape)
             and shape[0]*shape[1] <= 200_000)
    size = shape[0]*shape[1]*4
    stream = zlib.decompressobj()
    raw = stream.decompress(base64.b64decode(doc.get("signature", ""), validate=True), size+1)
    _require(len(raw) == size and stream.eof and not stream.unused_data and not stream.unconsumed_tail
             and any(raw)
             and all(math.isfinite(f) for f, in struct.iter_unpack("<f", raw)), "地图标注校验失败。")
    if paired:
        _object(doc, ("pair", "signature", "shape"))
        _require(profile == "mscw_classic" and y == "0" and _sha(raw)[:12] == signature)
        pair = _object(doc.get("pair"), ("upper", "lower", "rope_x"))
        rope = pair.get("rope_x")
        _require(type(rope) in (float, int) and math.isfinite(rope))
        for key in ("upper", "lower"):
            _bounds(pair.get(key), paired=True)
            _require(pair[key]["left"] <= rope <= pair[key]["right"])
        upper, lower = pair["upper"], pair["lower"]
        _require(upper["y"]+upper["height_tolerance"] < lower["y"]-lower["height_tolerance"])
        return
    _version(doc)
    _object(doc, ("version", "profile", "character", "signature", "signature_shape", "signature_dtype",
                  "signature_sha256", "crop_size", "bounds", "updated_at", "terrain"))
    _require(doc.get("profile") == profile and _slug(doc.get("character", "")) == character
             and doc.get("crop_size") == [int(height), int(width)]
             and doc.get("signature_sha256") == _sha(raw) and doc.get("signature_dtype") == "float32")
    if "terrain" in doc:
        from src.core.config import config
        from src.core.minimap_reference import decode_reference, scroll_calibration

        cfg = config.profile_data(profile).get("vision", {}).get("minimap", {}).get("horizontal_scroll")
        cfg = scroll_calibration(cfg, doc["signature_sha256"])
        _require(cfg and cfg["widget_size"] == [int(width), int(height)]
                 and decode_reference(cfg, doc["terrain"]) is not None,
                 "小地图地形参考与当前客户端不符或已损坏。")
    _bounds(doc.get("bounds"))
    # Single-platform redraws intentionally reuse the original path. Its short hash
    # and height tag can both predate the current sample. Trust only the verified
    # full digest, actual profile/character, crop size and bounds in the record.
    row = doc["bounds"]
    _require(0 <= row["left"] < row["right"] <= int(width)
             and 0 <= row["y"] <= int(height))
    if "updated_at" in doc:
        timestamp = doc["updated_at"]
        _require(type(timestamp) in (int, float) and math.isfinite(timestamp) and timestamp >= 0)


def _png(data):
    """Inspect checksums and cap decompression before a native decoder sees the image."""
    width, height = _inspect_png_chunks(data)
    depth, color, compress, filtering, interlace = data[24:29]
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color)
    _require(depth == 8 and channels and not (compress or filtering or interlace))
    encoded, pos = bytearray(), 8
    while pos < len(data):
        size = int.from_bytes(data[pos:pos+4], "big")
        if data[pos+4:pos+8] == b"IDAT":
            encoded.extend(data[pos+8:pos+8+size])
        pos += size + 12
    stride = width*channels+1
    stream = zlib.decompressobj()
    raw = stream.decompress(encoded, stride*height+1)
    _require(len(raw) == stride*height and stream.eof and not stream.unconsumed_tail
             and not stream.unused_data and max(raw[::stride]) <= 4, "档案图像校验失败。")


def _wallet(payload, profile):
    """Only accept glyphs understood by this installation's active reader.

    In particular, never load a profile YAML from the selected old directory.
    """
    from src.core.config import config
    from src.earnings.wallet import _config, reviewed_digits

    try:
        cfg = _config(config.profile_data(profile))
        if cfg.get("local_wallet"):
            from src.earnings.local_wallet import LocalWallet
            digits = LocalWallet.from_review(cfg, _json(payload))
        else:
            digits = reviewed_digits(cfg, _json(payload))
    except (ValueError, TypeError, OSError, KeyError):
        digits = {}
    _require(digits, "钱包校准已损坏或与对应游戏版本不匹配。请取消勾选后重试。",
             reason="wallet_invalid")


def _hide(payload, layout, job):
    from src.core.config import config
    from src.core.game_profiles import apply_classic_layout
    from src.vision.classic_hide import ClassicHide
    try:
        profile = apply_classic_layout(config.profile_data("classic_cn"), layout)
        ClassicHide.from_data(profile, job, _json(payload))
    except (ValueError, TypeError, OSError, KeyError):
        _require(False, "隐身校准已损坏或与对应职业、键位不匹配。")


def _matches_schema(raw, clean):
    """Allow newly added defaults, never carry unknown or coerced fields."""
    if type(raw) is not type(clean):
        return False
    if isinstance(raw, dict):
        return raw.keys() <= clean.keys() and all(_matches_schema(value, clean[k]) for k, value in raw.items())
    if isinstance(raw, list):
        return len(raw) == len(clean) and all(_matches_schema(a, b) for a, b in zip(raw, clean))
    return raw == clean


def _validate_reports(files, profiles):
    from src.earnings.report import clean_report
    from src.earnings.settlement import apply_settlement, normalize_settlement

    reports = _reports(files)
    size = sum(len(data) for name, data in files.items() if _REPORT.fullmatch(name))
    _require(len(reports) <= _RUN_LIMIT and size <= _HISTORY_BYTES, _HISTORY_TOO_LARGE, reason="history_limit")
    for name in reports:
        match = _REPORT.fullmatch(name)
        try:
            raw = _json(files[name])
            clean = clean_report(raw)
            if (not clean or not clean["final"] or clean["profile"] != match[1] or clean["id"] != match[2]
                    or not _matches_schema(raw, clean)):
                raise ValueError
            profiles.add(clean["profile"])
            companion = _items(name)
            if companion in files:
                raw_items = _json(files[companion])
                items = normalize_settlement(raw_items)
                if not _matches_schema(raw_items, items):
                    raise ValueError
                apply_settlement(clean["earnings"], items)
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            raise ArchiveError("收益记录或结算明细不一致、未完成或不受支持。请取消勾选后重试。",
                               reason="history_invalid") from None


def _validate(files):
    _require(len(files) <= _FILES and sum(map(len, files.values())) <= _TOTAL, "档案容量超出限制。")
    profiles, characters, expected, images = set(), set(), set(), set()
    for name, payload in files.items():
        _require(_allowed(name) and 0 < len(payload) <= _limit(name))
        if name.endswith(".png"):
            _png(payload)
        if name in _WALLETS:
            _wallet(payload, _WALLETS[name])
            profiles.add(_WALLETS[name])
        elif match := _HIDE.fullmatch(name):
            _hide(payload, *match.groups())
            profiles.add("classic_cn")
        elif name in _SINGLE:
            _preferences(name, _json(payload), profiles)
        elif name == _INDEX:
            index = _validate_index(_json(payload), "local", is_user=True)
            for entry in index["entries"]:
                for profile, data in entry["profiles"].items():
                    _require(profile in _CLIENTS or profile in _CALIBRATIONS)
                    profiles.add(profile)
                    for pose in data["poses"]:
                        if pose.get("origin") == "local":
                            _require("config/local_templates/objects/"+pose["sha256"]+".png" in files,
                                     "私有模板缺少对应图像。")
        elif match := _OBJECT.fullmatch(name):
            _require(_INDEX in files and _sha(payload) == match[1], "私有模板校验失败。")
        elif match := _DRAFT.fullmatch(name):
            _draft(match[1], _json(payload), profiles)
            characters.add(name)
        elif match := _MAP.fullmatch(name):
            _map(match, _json(payload), profiles)
        elif match := _PORTRAIT.fullmatch(name):
            profiles.add(match[1])
            base = "/".join(name.split("/")[:4]) + "/"
            _require(base+"current" in files, "缺少当前启用的形象版本。")
            if not match[3]:
                revision = payload.decode("ascii").strip()
                _require(re.fullmatch("[0-9a-f]{24}", revision)
                         and base+revision+"/manifest.json" in files, "角色形象版本不完整。")
                characters.add(base)
            elif match[4] == "manifest.json":
                _portrait(name, _json(payload), match, files, expected)
            else:
                images.add(name)
    _require(expected == images, "角色形象与清单不匹配。")
    if any(_REPORT.fullmatch(name) for name in files):
        _validate_reports(files, profiles)
    return sorted(profiles), len(characters)


def _portable(files):
    """A path on a different machine must never become a live atlas reference."""
    result = files.copy()
    for name in (_PREFS, _INDEX):
        if name not in files:
            continue
        doc, changed = _json(files[name]), False
        for row in doc.get("characters", {}).values():
            if row.get("same", {}).get("platform_atlas"):
                del row["same"]
                changed = True
        for entry in doc.get("entries", ()):
            for profile in entry["profiles"].values():
                # An archived verification is useful, but cannot silently change
                # which pet can trigger input on a different installation.
                if profile.pop("active_sha256", None) is not None:
                    changed = True
                for pose in profile["poses"]:
                    if re.search(r"[/\\:]", pose.get("source", "")):
                        del pose["source"]
                        changed = True
        if changed:
            result[name] = _encode(doc)
    return result


def _merge(name, old, new):
    """Overwrite selected values without losing other clients and layouts."""
    def overlay(dst, src):
        for key, value in src.items():
            if isinstance(dst.get(key), dict) and isinstance(value, dict):
                overlay(dst[key], value)
            else:
                dst[key] = value

    if name not in _SINGLE and name != _INDEX and name not in _WALLETS and not _DRAFT.fullmatch(name):
        return new
    before, incoming = _json(old), _json(new)
    merged = deepcopy(before)
    if name == _INDEX:
        entries = {(e["kind"], e["id"]): e for e in merged["entries"]}
        for e in incoming["entries"]:
            key = (e["kind"], e["id"])
            if key in entries:
                e = deepcopy(e)
                previous = entries[key]["profiles"]
                for client, profile in e["profiles"].items():
                    old_profile = previous.get(client, {})
                    if ("active_sha256" in old_profile
                            and profile.get("verified_sha256") == old_profile["verified_sha256"]):
                        profile["active_sha256"] = old_profile["active_sha256"]
                e = dict(e, profiles={**previous, **e["profiles"]})
            entries[key] = e
        merged.update(incoming, entries=list(entries.values()))
    else:
        overlay(merged, incoming)
    if merged == before:
        return old
    return new if merged == incoming else _encode(merged)


def _conflicting_wallet(old, new):
    """Never relabel a locally confirmed digit during import, even with overwrite."""
    previous, incoming = _json(old), _json(new)
    if any(previous.get(key) != incoming.get(key) for key in ("anchor", "balance", "height")):
        return True
    saved, added = previous["digits"], incoming["digits"]
    return any((digit == other) != (columns == shape) for digit, columns in added.items()
               for other, shape in saved.items())


def _archive(path):
    data = _read(path, _TOTAL+8*1024**2)
    _require(data and data.startswith(b"PK\x03\x04"), "请选择 MapleAP 用户备份 ZIP。")
    # Our own archives are single-disk, comment-free and never ZIP64. Limit
    # the directory before ZipFile allocates one Python object per record.
    _require(len(data) >= 42)
    magic, disk, first, count, total_count, size, offset, comment = struct.unpack_from("<4s4H2IH", data, -22)
    _require(magic == b"PK\x05\x06" and data[-42:-38] != b"PK\x06\x07" and disk == first == comment == 0
             and 0 < count == total_count <= _FILES+1 and offset+size == len(data)-22
             and count*46 <= size <= count*(46+240), "压缩包目录无效或条目过多。")
    files = {}
    total = history_bytes = 0
    history_ids = set()
    with zipfile.ZipFile(BytesIO(data)) as source:
        entries = source.infolist()
        _require(len(entries) == count)
        names = set()
        for info in entries:
            name = info.filename
            _require((name == _MANIFEST or _allowed(name)) and name == info.orig_filename
                     and name.casefold() not in names
                     and stat.S_IFMT(info.external_attr >> 16) in (0, stat.S_IFREG)
                     and not info.external_attr & (stat.FILE_ATTRIBUTE_REPARSE_POINT | 0x10)
                     and not info.flag_bits & 1
                     and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                     "压缩包包含重复、链接或不允许的路径。")
            names.add(name.casefold())
            if name != _MANIFEST:
                total += info.file_size
            if _REPORT.fullmatch(name):
                history_ids.add(name.replace(".items.json", ".json"))
                history_bytes += info.file_size
                _require(len(history_ids) <= _RUN_LIMIT and history_bytes <= _HISTORY_BYTES,
                         _HISTORY_TOO_LARGE, reason="history_limit")
            _require(0 < info.file_size <= _limit(name) and total <= _TOTAL,
                     "压缩包内容超出容量限制。")
            with source.open(info) as stream:
                payload = stream.read(info.file_size+1)
            _require(len(payload) == info.file_size)
            files[name] = payload
    _require(_MANIFEST in files, "此 ZIP 不含 MapleAP 备份清单。")
    manifest = _json(files.pop(_MANIFEST))
    _version(manifest)
    _object(manifest, ("version", "format", "kind", "hashes", "after"))
    kind, after = manifest.get("kind"), manifest.get("after")
    _require(manifest.get("format") == _FORMAT and kind in ("archive", "rollback")
             and manifest.get("hashes") == _hashes(files), "档案摘要不一致。")
    _require(isinstance(after, dict) and bool(after) == (kind == "rollback") and len(after) <= _FILES)
    for name, digest in after.items():
        _require(_allowed(name) and (name in files if digest is None else _DIGEST.fullmatch(digest)))
        if _REPORT.fullmatch(name) and not name.endswith(".items.json"):
            # Primary records may be added or undone, never replaced.
            _require(name not in files or digest is None)
    # All entries have been path-, size- and hash-checked. The caller validates
    # the selected data against the installed schemas before making any change.
    return kind, files, after


def _mkdir(directory):
    if _checked(directory) is None:
        _mkdir(directory.parent)
        directory.mkdir(exist_ok=True)
    _require(stat.S_ISDIR(_checked(directory).st_mode))


def _replace(path, old, new):
    """Atomic, same-directory publication with a final drift check."""
    _mkdir(path.parent)
    limit = len(old) if old else 0
    tmp = None
    try:
        if new is not None:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                tmp = Path(out.name)
                out.write(new)
                out.flush()
                os.fsync(out.fileno())
        _require(_read(path, limit) == old, _CHANGED)
        if new is None:
            path.unlink()
        else:
            if old is None and os.name == "nt":
                # Windows rename fails if another writer created the path.
                os.rename(tmp, path)
            else:
                os.replace(tmp, path)
            tmp = None
    finally:
        if tmp is not None and _checked(tmp):
            tmp.unlink()


def _save(path, files, after=None):
    _require(path.suffix.lower() == ".zip" and ":" not in path.name and _checked(path) is None,
             "请使用尚不存在的 ZIP 文件名。", reason="exists")
    manifest = dict(format=_FORMAT, version=1, kind="rollback" if after else "archive",
                    hashes=_hashes(files), after=after or {})
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as output:
        output.writestr(_MANIFEST, _encode(manifest))
        for name, data in sorted(files.items()):
            output.writestr(name, data)
    _replace(path, None, buf.getvalue())
    # The backup must be independently readable before any live file changes.
    _require(_archive(path) == (manifest["kind"], files, manifest["after"]), "备份写入后校验失败。")


class ProfileArchive:
    """Read either an old portable installation or our own ZIP format."""

    @_entry
    def __init__(self, runtime_root):
        self.root = _path(runtime_root)
        st = _checked(self.root)
        _require(st is None or stat.S_ISDIR(st.st_mode))
        self.backups = self.root / _BACKUPS

    @_entry
    def latest_backup(self):
        if _checked(self.backups) is None:
            return None
        path = max((p for p in self.backups.iterdir() if _BACKUP_NAME.fullmatch(p.name)),
                   default=None, key=lambda p: p.name)
        if path is not None:
            _require(stat.S_ISREG(_checked(path).st_mode))
        return path

    @_entry
    def export(self, destination, *, include_wallet=False, include_history=False, include_appearance=True):
        """Publish a private ZIP to a new name; never overwrite a prior backup."""
        path = _path(destination)
        _require(not path.is_relative_to(self.root / "config")
                 and not path.is_relative_to(self.root / _HISTORY_ROOT)
                 and not path.is_relative_to(self.backups), "请选择配置目录以外的备份位置。")
        files = _directory(self.root, include_wallet=include_wallet, include_history=include_history,
                           include_appearance=include_appearance)
        _require(files, "所选范围内没有可备份的档案。", reason="no_files")
        profiles, characters = _validate(files)
        files = _portable(files)
        _save(path, files)
        return dict(files=len(files), path=str(path), profiles=profiles, characters=characters,
                    wallet=bool(_WALLETS.keys() & files.keys()), reports=len(_reports(files)))

    def _plan(self, source, *, include_wallet=False, include_history=False, include_appearance=True):
        _check_scopes(include_wallet, include_history, include_appearance)
        path = _path(source)
        st = _checked(path)
        _require(st is not None, "找不到指定档案。")
        if stat.S_ISDIR(st.st_mode):
            if path.name == "config":
                path = path.parent
            _require(path != self.root, "请选择其他版本的程序目录。")
            incoming = _directory(path, include_wallet=include_wallet, include_history=include_history,
                                  include_appearance=include_appearance)
            kind, after = "directory", {}
        else:
            _require(path.suffix.lower() == ".zip", "请选择旧版程序目录或备份 ZIP。")
            kind, incoming, after = _archive(path)
            if kind != "rollback":
                incoming = {name: data for name, data in incoming.items()
                            if (include_wallet or name not in _WALLETS) and (include_appearance or name != _APPEARANCE)
                            and (include_history or not _REPORT.fullmatch(name))}
        _require(incoming or after, "所选范围内没有可迁移的档案。", reason="no_files")
        if kind == "rollback":
            _require(path.parent == self.backups and _BACKUP_NAME.fullmatch(path.name),
                     "只能从本机自动备份目录恢复。")
        selected = incoming.keys() | after.keys()
        wallet = bool(_WALLETS.keys() & selected)
        reports = _reports(selected)
        _require(len(reports) <= _RUN_LIMIT, _HISTORY_TOO_LARGE, reason="history_limit")
        profiles, characters = _validate(incoming)
        before = _directory(self.root, include_wallet=wallet, include_history=bool(reports), reports=reports,
                            include_appearance=_APPEARANCE in selected)
        _validate(before)
        current = _hashes(before)
        protected = set()
        if kind == "rollback":
            # Only explicit restoration of a local transaction may remove
            # files, and then only when its post-image still matches exactly.
            old = _hashes(incoming)
            for primary in _reports(after):
                if primary not in after:
                    _require(primary in old and current.get(primary) == old[primary],
                             "原始收益记录已改变，无法安全恢复结算。", reason="changed")
                elif primary not in old:
                    _require(_items(primary) not in current or _items(primary) in after,
                             "已有新的结算明细，无法单独移除收益记录。", reason="changed")
            for name, digest in after.items():
                _require(current.get(name) in (digest, old.get(name)),
                         "上次迁移后已有文件改变，无法安全恢复。", reason="changed")
            wanted = {name: incoming.get(name) for name in after}
        else:
            wanted = _portable(incoming)
            # A run ID is immutable. Never attach an imported settlement to
            # another recording that happens to share the same ID.
            for primary in reports:
                if primary not in before:
                    continue
                if _encode(_json(before[primary])) != _encode(_json(wanted[primary])):
                    protected.update((primary, _items(primary)))
                else:
                    wanted[primary] = before[primary]
            for name in _WALLETS.keys() & before.keys() & wanted.keys():
                if _conflicting_wallet(before[name], wanted[name]):
                    protected.add(name)
            # The preview and apply paths must agree after preserving unrelated
            # local settings, including subsequent imports of the same source.
            for name, data in wanted.items():
                if name not in protected and name in before and data != before[name]:
                    wanted[name] = _merge(name, before[name], data)
        scope = None if kind == "rollback" else [include_wallet, include_history, include_appearance]
        token = _sha(_encode([kind, current, _hashes(incoming), after, scope]))
        summary = dict(kind=kind, files=len(wanted), new=[], conflicts=[], unchanged=[],
                       remove=[], protected=[], profiles=profiles, characters=characters, token=token,
                       reports=len(_reports(wanted)), wallet=bool(_WALLETS.keys() & wanted.keys()))
        for name, value in sorted(wanted.items()):
            if name in protected:
                summary["protected"].append(name)
            elif before.get(name) == value:
                summary["unchanged"].append(name)
            elif value is None:
                summary["remove"].append(name)
            elif name in before:
                summary["conflicts"].append(name)
            else:
                summary["new"].append(name)
        return summary, before, wanted

    @_entry
    def preview(self, source, *, include_wallet=False, include_history=False, include_appearance=True):
        """Validate and compare both sides without creating any directory."""
        return self._plan(source, include_wallet=include_wallet, include_history=include_history,
                          include_appearance=include_appearance)[0]

    def _apply(self, source, token, overwrite, restore, *, include_wallet=False, include_history=False, include_appearance=True):
        summary, before, wanted = self._plan(source, include_wallet=include_wallet, include_history=include_history,
                                             include_appearance=include_appearance)
        _require(token is None or token == summary["token"], _CHANGED)
        _require(type(overwrite) is bool and (summary["kind"] == "rollback") == restore,
                 "请使用与此档案类型匹配的导入或恢复操作。")
        changes = {}
        protected = set(summary["protected"])
        for name, data in wanted.items():
            old = before.get(name)
            if name in protected or old == data or old is not None and not overwrite:
                continue
            changes[name] = data
        final = {k: v for k, v in {**before, **changes}.items() if v is not None}
        _validate(final)
        removed = sum(data is None for data in changes.values())
        result = dict(written=len(changes)-removed, removed=removed, skipped=len(wanted)-len(changes), backup=None)
        if not changes:
            return result
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S%f")
        backup = self.backups / f"profile-{stamp}-{uuid4().hex[:12]}.zip"
        after = {name: _sha(data) if data is not None else None for name, data in changes.items()}
        changed_reports = _reports(changes)
        previous = {name: data for name, data in before.items()
                    if (name not in _WALLETS or name in changes)
                    and (not _REPORT.fullmatch(name) or name.replace(".items.json", ".json") in changed_reports)}
        _save(backup, previous, after)
        result["backup"] = str(backup)
        # Publish immutable PNGs first, then manifests, then activation
        # pointers. Remove superseded files only after switching pointers.
        def order(name):
            removing = changes[name] is None
            # Reports precede details on insert and follow them on removal.
            last = bool(_REPORT.fullmatch(name)) and name.endswith(".items.json") != removing
            return (removing, name.endswith(("/current", "/index.json")),
                    name.endswith(".json"), last, name)

        completed = []
        # A concurrently replaced primary must never receive details meant
        # for the old one. Also detect a new companion during an undo.
        guards = {name for primary in changed_reports for name in (primary, _items(primary))
                  if name not in changes}

        def check_companions():
            for name in guards:
                _require(_read(self.root / name, _limit(name)) == before.get(name), _CHANGED)

        try:
            check_companions()
            for name in sorted(changes, key=order):
                _replace(self.root / name, before.get(name), changes[name])
                completed.append(name)
            for name, data in changes.items():
                _require(_read(self.root / name, _limit(name)) == data, _CHANGED)
            check_companions()
        except Exception as exc:
            failed = False
            for name in reversed(completed):
                try:
                    _replace(self.root / name, changes[name], before.get(name))
                except Exception:
                    failed = True
            if failed:
                raise ArchiveError("写入失败，自动回滚未完成，请保留本机备份并检查文件权限。",
                                   reason="failed", changed=True) from exc
            raise ArchiveError("写入失败，已撤回本次更改。") from exc
        return result

    @_entry
    def apply(self, source, *, overwrite=False, token=None, include_wallet=False, include_history=False, include_appearance=True):
        """Keep differing local files by default. Pass a preview token to reject drift."""
        return self._apply(source, token, overwrite, False, include_wallet=include_wallet, include_history=include_history,
                           include_appearance=include_appearance)

    @_entry
    def restore(self, path=None, *, token=None):
        """Undo one local import or restore. Unrelated files are never removed."""
        source = self.latest_backup() if path is None else path
        _require(source is not None, "尚无可恢复的本机自动备份。")
        return self._apply(source, token, True, True)
