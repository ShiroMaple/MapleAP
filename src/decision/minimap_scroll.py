"""Absolute, non-accumulating minimap registration for explicitly calibrated maps."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

import cv2
import numpy as np

from src.core.minimap_reference import decode_reference, encode_reference, scroll_calibration
from src.vision.map_observation import marker_mask


def _title(sample):
    return hashlib.sha256(np.ascontiguousarray(sample.signature, dtype="<f4").tobytes()).hexdigest()


def _features(sample, cfg):
    x, y, width, height = cfg["terrain_box"]
    area = sample.crop[y:y+height, x:x+width]
    if min(x, y) < 0 or area.shape != (height, width, 3) or area.dtype != np.uint8:
        raise ValueError("Invalid minimap terrain area")
    local = (sample.xy[0] - x, sample.xy[1] - y)
    mask = marker_mask(area, local, cfg["marker_mask"])
    # Preserve unknowns separately from black terrain in the single-byte record.
    gray = np.minimum(cv2.cvtColor(area, cv2.COLOR_BGR2GRAY), cfg["terrain_clip"])
    gray[mask] = 255
    return gray


def _planes(image):
    valid = (image != 255).astype(np.float32)
    pixels = image * valid
    return valid, pixels, pixels * pixels


def _local_detail(image, size):
    # Normalized blur excludes marker holes rather than tracing their contours.
    valid, values, _ = _planes(image)
    kernel = (size, size)
    weights = cv2.GaussianBlur(valid, kernel, 0)
    result = values - cv2.GaussianBlur(values, kernel, 0) / np.maximum(weights, 1e-6)
    result[valid == 0] = 255
    return result


def _peaks(reference, current, cfg):
    view = _planes(current)
    for x in cfg["strip_x"]:
        scores = _strip_scores(reference[:, x:x+cfg["strip_width"]], view, cfg)
        if np.isfinite(scores).sum() < 2:
            continue
        peak = int(np.argmax(scores))
        score = min(1., float(scores[peak]))
        scores[peak] = -np.inf
        yield x, (peak - x, score, score - float(scores.max()))


def _strip_scores(strip, view, cfg):
    """Normalized correlation over only the jointly visible terrain at each shift."""
    ma, a, aa = _planes(strip)
    mb, b, bb = view

    def correlate(source, template):
        return cv2.matchTemplate(source, template, cv2.TM_CCORR)[0]

    n = np.rint(correlate(mb, ma))
    inv = 1. / np.maximum(n, 1.)
    sa, sb = correlate(mb, a), correlate(b, ma)
    va = correlate(mb, aa) - sa * sa * inv
    vb = correlate(bb, ma) - sb * sb * inv
    valid = ((n >= ma.size * cfg["min_visible_fraction"])
             & (np.minimum(va, vb) >= n * cfg["min_texture"]**2))
    scores = (correlate(b, a) - sa * sb * inv) / np.sqrt(np.maximum(va * vb, 1.))
    scores[~valid] = -np.inf
    return scores


def rejected(reason, sample=None):
    return dict(raw_xy=list(sample.xy) if sample is not None else None, shift_x=None,
                confidence=None, corrected_x=None, reason=reason)


@dataclass(frozen=True)
class TerrainReference:
    cfg: dict
    image: np.ndarray

    @classmethod
    def capture(cls, sample, cfg):
        if cfg is None or not isinstance(getattr(sample, "crop", None), np.ndarray):
            return None
        cfg = scroll_calibration(cfg, _title(sample))
        if cfg is None:
            return None
        if cfg.get("strategy") != "paired_terrain_strips":
            raise ValueError("Unknown minimap scroll strategy")
        if list(sample.crop.shape[1::-1]) != cfg["widget_size"]:
            return None
        width = cfg["strip_width"]
        starts = cfg["strip_x"]
        if not (type(width) is int and width > 0 and len(starts) >= 2
                and all(type(x) is int and 0 < x < x + width < cfg["terrain_box"][2] for x in starts)
                and all(left + width <= right for left, right in zip(starts, starts[1:]))
                and 0 < cfg["min_score"] <= 1 and 0 < cfg["min_separation"] < 1
                and 0 < cfg["min_visible_fraction"] <= 1 and 0 < cfg["terrain_clip"] < 255
                and cfg["min_texture"] > 0):
            raise ValueError("Invalid minimap scroll calibration")
        detail = cfg.get("strip_detail")
        if detail is not None:
            size = detail["kernel_size"]
            if not (type(size) is int and 3 <= size <= width and size % 2
                    and 0 < detail["raw_floor"] <= cfg["min_score"] <= detail["min_score"] <= 1
                    and 0 < detail["raw_separation"] <= cfg["min_separation"] <= detail["min_separation"] < 1
                    and 0 < detail["min_texture"] <= cfg["min_texture"]):
                raise ValueError("Invalid minimap strip detail calibration")
        return cls(cfg, _features(sample, cfg))

    def _match(self, reference, current, sample):
        """Require at least two independent matches. Any strong disagreement vetoes the fix."""
        result = rejected("terrain_ambiguous", sample)
        cfg = self.cfg
        raw = dict(_peaks(reference, current, cfg))
        if len(raw) < len(cfg["strip_x"]):
            result["reason"] = "terrain_texture"
        matches = [v for v in raw.values() if v[1] >= cfg["min_score"] and v[2] >= cfg["min_separation"]]
        detail = cfg.get("strip_detail")
        if len(matches) < 2 and detail and len(raw) >= 2:
            size = detail["kernel_size"]
            peaks = _peaks(_local_detail(reference, size), _local_detail(current, size), dict(cfg, **detail))
            strong = {x: v for x, v in peaks if v[1] >= detail["min_score"] and v[2] >= detail["min_separation"]}
            if len({v[0] for v in (*matches, *strong.values())}) > 1:
                return rejected("terrain_disagreement", sample)
            # Each detail vote needs its own raw peak at exactly the same displacement.
            matches = [v for x, v in strong.items() if x in raw and raw[x][0] == v[0]
                       and raw[x][1] >= detail["raw_floor"] and raw[x][2] >= detail["raw_separation"]]
            result["detail_strips"] = len(matches)
        if len(matches) < 2:
            return result
        confidence = min(m[1] for m in matches)
        margin = min(m[2] for m in matches)
        result.update(confidence=round(confidence, 4), separation=round(margin, 4))
        shift = matches[0][0]
        if any(m[0] != shift for m in matches[1:]):
            result["reason"] = "terrain_disagreement"
            return result
        # Terrain moving right means the viewport moved left. Never use the
        # previous frame as a reference or carry its last successful offset.
        result.update(shift_x=shift, corrected_x=sample.xy[0] - shift, reason="ok")
        return result

    def align(self, sample):
        if sample is None:
            return rejected("minimap_lost")
        if list(sample.crop.shape[1::-1]) != self.cfg["widget_size"] or _title(sample) != self.cfg["title_sha256"]:
            return rejected("terrain_title", sample)
        return self._match(self.image, _features(sample, self.cfg), sample)

    def pack(self, sample):
        if self._match(self.image, self.image, sample)["shift_x"] != 0:
            raise ValueError("小地图地形不够清晰，无法保存巡航范围，请待画面稳定后重试。")
        return encode_reference(self.cfg, self.image.tobytes())

    def project(self, record, sample, bounds):
        """Reproject all four annotation edges into the current editor viewport."""
        data = decode_reference(self.cfg, record)
        if data is None:
            return None
        stored = np.frombuffer(data, dtype=np.uint8).reshape(self.image.shape)
        shift = self._match(stored, self.image, sample)["shift_x"]
        if shift is None:
            return None
        return replace(bounds, left=bounds.left + shift, right=bounds.right + shift,
                       patrol_left=None if bounds.patrol_left is None else bounds.patrol_left + shift,
                       patrol_right=None if bounds.patrol_right is None else bounds.patrol_right + shift)
