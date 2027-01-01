"""Lossless, bounded maps for the existing preview channel and local atlas.

No raw frames, filenames, names, input settings or arbitrary serialized objects.
All decoding is done on the background mapper, never on the decision path.
"""
from __future__ import annotations

import base64
import re
import struct
import time
import zlib

import numpy as np


def check_id(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid map identifier")
    return value


def _unpack(data, size):
    decoder = zlib.decompressobj()
    try:
        plain = decoder.decompress(data, size + 1)
    except zlib.error as exc:
        raise ValueError("Invalid map data") from exc
    if len(plain) != size or not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
        raise ValueError("Map record size mismatch")
    return plain


def _header(blob, fmt):
    size = struct.calcsize(fmt)
    if not isinstance(blob, bytes) or len(blob) <= size:
        raise ValueError("Empty map record")
    return struct.unpack_from(fmt, blob), blob[size:]


def _validate_view(cfg, w, h):
    if min(w, h) <= 0 or max(w, h) > cfg["max_side"] or w*h > cfg["max_view_pixels"]:
        raise ValueError("Invalid map viewport")


def encode_title(title):
    h, w = title.shape[:2]
    if not (0 < h*w <= 65536 and title.shape == (h, w, 3) and title.dtype == np.uint8):
        raise ValueError("Invalid map title")
    return struct.pack("<HH", w, h) + zlib.compress(title.tobytes(), 1)


def decode_title(blob):
    (w, h), data = _header(blob, "<HH")
    if not 0 < w*h <= 65536:
        raise ValueError("Invalid title dimensions")
    return np.frombuffer(_unpack(data, w*h*3), np.uint8).reshape(h, w, 3)


def encode_plane(image, valid):
    """Last channel is real pixel support. Never retain a marker behind zero alpha."""
    plane = np.empty((*valid.shape, 4), np.uint8)
    plane[:, :, :3] = image
    plane[~valid] = 0
    plane[:, :, 3] = valid
    return zlib.compress(plane.tobytes(), 1)


def decode_plane(blob, w, h):
    plane = np.frombuffer(_unpack(blob, w*h*4), np.uint8).reshape(h, w, 4)
    valid = plane[:, :, 3] != 0
    image = plane[:, :, :3].copy()
    image[~valid] = 0
    return image, valid


def encode_mosaic(mosaic):
    data = mosaic.export_arrays()
    h, w = data["known"].shape
    return struct.pack("<4sHHiiHH", b"MAM1", w, h, *data["origin"], *data["viewport"]) + encode_plane(
        data["image"], data["known"])


def decode_mosaic(blob, cfg):
    from src.vision.map_mosaic import MapMosaic

    (magic, w, h, x, y, vw, vh), payload = _header(blob, "<4sHHiiHH")
    _validate_view(cfg, vw, vh)
    if (magic != b"MAM1" or max(w, h) > cfg["max_side"] or w*h > cfg["max_pixels"]
            or x > 0 or y > 0 or x + w < vw or y + h < vh):
        raise ValueError("Invalid local atlas")
    image, known = decode_plane(payload, w, h)
    return MapMosaic.from_arrays(cfg, dict(image=image, known=known,
                                          origin=np.array([x, y], np.int32),
                                          viewport=np.array([vw, vh], np.int32)))


def encode_observation(client, sample):
    h, w = sample.mask.shape
    return dict(client=client, map_id=sample.map_id, size=[w, h], player=list(map(float, sample.player)),
                plane=base64.b64encode(encode_plane(sample.image, ~sample.mask)).decode("ascii"),
                title=base64.b64encode(encode_title(sample.title)).decode("ascii"))


def decode_observation(client, packet, cfg):
    from src.vision.map_observation import MapObservation

    if not isinstance(packet, dict) or packet.get("client") != client:
        raise ValueError("Wrong map client")
    uid = check_id(packet.get("map_id"))
    w, h = packet["size"]
    if type(w) is not int or type(h) is not int:
        raise ValueError("Invalid map dimensions")
    _validate_view(cfg, w, h)
    x, y = packet["player"]
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("Invalid marker")
    if len(packet["plane"]) > 6*w*h + 1024 or len(packet["title"]) > 300000:
        raise ValueError("Oversized map packet")
    image, known = decode_plane(base64.b64decode(packet["plane"], validate=True), w, h)
    title = decode_title(base64.b64decode(packet["title"], validate=True))
    return MapObservation(map_id=uid, image=image, mask=~known, player=(x, y), title=title)


class PreviewMapper:
    """Optional native-pixel extraction on the existing, disposable JPEG thread."""

    def __init__(self, name, enabled, *, clock=time.monotonic):
        self.name = name
        self.enabled = enabled
        self.clock = clock
        self.next_at = 0.
        self.reader = None

    def sample(self, frame):
        if not self.enabled or not self.name or self.clock() < self.next_at:
            return None
        try:
            if self.reader is None:
                from src.core.config import config
                from src.core.game_profiles import game_version
                from src.vision.map_observation import MapObserver

                self.client = game_version(self.name)
                profile = config.profile_data(self.name)
                self.interval = profile["vision"]["minimap"]["mosaic"]["interval_sec"]
                self.reader = MapObserver(profile)
            self.next_at = self.clock() + self.interval
            sample = self.reader.read(frame)
            if sample is not None and self.enabled:
                return encode_observation(self.client, sample)
        except Exception:
            # A missing optional calibration cannot break preview or the safety heartbeat.
            self.next_at = self.clock() + 5.
            return {"error": True}
        return None
