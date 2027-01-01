"""Bounded numeric wire contract shared by desktop, offline reports and MCP."""
from __future__ import annotations

from hashlib import sha256

from src.telemetry.schema import MODES, PROFILES, RUN_ID, VERSION, number
from . import HUD_SELECTIONS

_FIELDS = """
elapsed_sec active_sec exp level exp_percent exp_max exp_gain exp_percent_gain exp_per_hour
exp_percent_per_hour exp_per_hour_5m exp_percent_per_hour_5m exp_remaining exp_percent_remaining
eta_sec meso meso_change meso_per_hour meso_per_hour_5m
""".split()
_SIGNED = frozenset(("meso_change", "meso_per_hour", "meso_per_hour_5m"))
_QUALITY = """
samples confirmed missing rejected corrections pending gaps meso_gaps pauses exp_samples percent_samples meso_samples
exp_age_sec percent_age_sec meso_age_sec exp_coverage_sec percent_coverage_sec meso_coverage_sec
recent_coverage_sec recent_percent_coverage_sec recent_meso_coverage_sec
""".split()
_FLAGS = ("manual", "stale", "meso_stale", "meso_partial", "small_sample", "partial", "recent_truncated")
_READER = """
prepared reads reused skipped_busy skipped_load skipped_shape errors bytes_copied prepare_max_ms
prepare_mean_ms read_mean_ms read_max_ms report_count
""".split()
_COMBAT = ("planned", "sent", "hp_drop", "action_only", "occluded", "ambiguous", "pending", "omitted")
MAX_VALUE = 2**53-1


def role_key(selection, character):
    """A local grouping key. Never derive it from an unverified HUD read."""
    if type(character) is not str or not character.strip() or len(character) > 256:
        return None
    layout = "mscw_classic" if selection == "mscw" else selection
    return sha256(f"MapleAP/role/1\0{layout}\0{character}".encode("utf8")).hexdigest()[:32]


def _dictionary(value):
    return value if isinstance(value, dict) else {}


def _numeric(key, value):
    upper = 100 if key in ("exp_percent", "exp_percent_remaining") else MAX_VALUE
    return number(value, low=-MAX_VALUE if key in _SIGNED else 0, high=upper)


def _points(source):
    result = []
    for point in source[:180] if isinstance(source, list) else []:
        item = _dictionary(point)
        stamp = number(item.get("t"))
        if stamp is None or result and stamp <= result[-1]["t"]:
            continue
        entry = dict(t=stamp, gap=item.get("gap") is True)
        for key in ("exp_gain", "exp_percent_gain", "meso_change"):
            entry[key] = _numeric(key, item.get(key))
        # Absence means another channel sampled at this timestamp. A present
        # null breaks the curve. Keep legacy archived rows byte-shape stable.
        for channel in ("exp", "percent", "meso"):
            rate, gap = channel + "_rate", channel + "_gap"
            if rate in item:
                entry[rate] = number(item[rate], low=-MAX_VALUE if channel == "meso" else 0, high=MAX_VALUE)
                if item.get(gap) is True:
                    entry[gap] = True
        result.append(entry)
    return result


def clean_report(report, *, public=False):
    """MCP has no player names, paths, item lines, or absolute wallet balance."""
    r = _dictionary(report)
    if (type(r.get("schema")) is not int or r["schema"] != 1
            or type(r.get("id")) is not str or not RUN_ID.fullmatch(r["id"])
            or type(r.get("profile")) is not str or r["profile"] not in PROFILES
            or type(r.get("mode")) is not str
            or r["mode"] not in MODES and not (r["mode"] == "preview" and not public
                  and r["profile"] in HUD_SELECTIONS and r.get("execute") is False and not r.get("offline"))
            or type(r.get("version")) is not str or not VERSION.fullmatch(r["version"])
            or type(r.get("execute")) is not bool or type(r.get("final")) is not bool
            or number(r.get("started_at"), high=32503680000) is None):
        return None
    out = {k: r[k] for k in ("schema", "id", "version", "mode", "profile", "execute", "final", "started_at")}
    raw = _dictionary(r.get("earnings"))
    econ = {k: _numeric(k, raw.get(k)) for k in _FIELDS}
    if econ["active_sec"] is None or econ["elapsed_sec"] is None or econ["active_sec"] > econ["elapsed_sec"]:
        return None
    econ["paused"] = raw.get("paused") is True
    econ["eta_basis"] = raw.get("eta_basis") if raw.get("eta_basis") in ("exp", "percent") else None
    q = _dictionary(raw.get("quality"))
    econ["quality"] = {k: number(q.get(k)) for k in _QUALITY}
    econ["quality"].update({k: q.get(k) is True for k in _FLAGS})
    if public:
        econ.pop("meso")
    else:
        econ["trend"] = _points(raw.get("trend"))
        if type(r.get("role_key")) is str and RUN_ID.fullmatch(r["role_key"]):
            out["role_key"] = r["role_key"]
    out["earnings"] = econ
    c = _dictionary(r.get("combat"))
    out["combat"] = {k: c.get(k) if type(c.get(k)) is int and 0 <= c[k] <= MAX_VALUE else None for k in _COMBAT}
    reader = _dictionary(r.get("reader"))
    out["reader"] = {k: number(reader.get(k)) for k in _READER}
    out["reader"]["enabled"] = reader.get("enabled") is True
    wallet_status = reader.get("wallet_status")
    if type(wallet_status) is str and wallet_status in ("inventory", "field", "digit", "hud", "read", "calibrate"):
        out["reader"]["wallet_status"] = wallet_status
    if "activity" in r:
        from .activity import clean_activity
        activity = clean_activity(r["activity"])
        if activity is not None:
            out["activity"] = activity
    out["offline"] = r.get("offline") is True
    return out
