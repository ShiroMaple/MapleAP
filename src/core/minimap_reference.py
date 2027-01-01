"""Bounded, profile-specific feature records for scrolling minimap annotations."""
from __future__ import annotations

import base64
import hashlib
import json


def scroll_calibration(cfg, title_sha256):
    """Select a complete calibration by exact native title, never by client OS alone."""
    if not cfg:
        return None
    if cfg["title_sha256"] == title_sha256:
        # Unrelated titles must not invalidate previously signed annotations.
        return {k: v for k, v in cfg.items() if k != "variants"}
    return next((v for v in cfg.get("variants", ()) if v["title_sha256"] == title_sha256), None)


def _digest(cfg, data):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode() + data).hexdigest()


def encode_reference(cfg, data):
    return dict(features=base64.b64encode(data).decode("ascii"), sha256=_digest(cfg, data))


def decode_reference(cfg, record):
    """Reject incompatible calibration, bad digests and non-native sizes before alignment."""
    if not isinstance(record, dict) or record.keys() != {"features", "sha256"}:
        return None
    encoded = record["features"]
    _, _, width, height = cfg["terrain_box"]
    size = width * height
    if not isinstance(encoded, str) or len(encoded) != 4 * ((size + 2) // 3):
        return None
    try:
        data = base64.b64decode(encoded, validate=True)
    except ValueError:
        return None
    if len(data) != size:
        return None
    if _digest(cfg, data) != record["sha256"]:
        # V0.28.10 stored the same masked, clipped grayscale bytes. Only the
        # new optional exclusion and second-pass matcher were absent.
        if "cursor" not in cfg.get("marker_mask", {}):
            return None
        prior = dict(cfg, marker_mask=dict(cfg["marker_mask"]))
        prior["marker_mask"].pop("cursor")
        prior.pop("strip_detail", None)
        if _digest(prior, data) != record["sha256"]:
            return None
    return data
