"""Build a native-pixel map in the first viewport's coordinate system.

The caller supplies a single map identity, with widget chrome removed and all
dynamic overlays masked. This module never predicts terrain or sends inputs.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real

import cv2
import numpy as np


def _reject(reason, **details):
    return dict(reason=reason, offset=None, world_xy=None, changed=False, added_pixels=0, **details)


def _spectra(mask, gray, shape, top=0, left=0):
    """Packed real spectra for coverage, intensity and squared intensity."""
    h, w = shape
    bottom, right = h - top - mask.shape[0], w - left - mask.shape[1]

    def transform(data):
        return cv2.dft(cv2.copyMakeBorder(data, top, bottom, left, right, cv2.BORDER_CONSTANT))

    valid = mask.astype(np.float32)
    visible = gray.astype(np.float32) * valid
    return transform(valid), transform(visible), transform(visible * visible)


def _distributed_support(a, b, valid, min_texture, min_score, *, compensate_light=False):
    """Confirm the best translation on separate regions in the original BGR data.

    Require two non-neighbouring cells so a single dot straddling a grid
    boundary cannot certify the entire view. Both may be on the same floor.
    """
    h, w = valid.shape
    support = []
    for row in range(4):
        ys = slice(row * h // 4, (row + 1) * h // 4)
        for col in range(4):
            xs = slice(col * w // 4, (col + 1) * w // 4)
            mask = valid[ys, xs].astype(np.uint8)
            n = cv2.countNonZero(mask) if mask.size else 0
            if not n or n * 2 < mask.size:
                continue
            left, right = a[ys, xs], b[ys, xs]
            ma, sa = cv2.meanStdDev(left, mask=mask)
            mb, sb = cv2.meanStdDev(right, mask=mask)
            va, vb = float(np.sum(sa * sa)), float(np.sum(sb * sb))
            if min(va, vb) < a.shape[2] * min_texture**2:
                continue
            # Unlike centered grayscale correlation, this also penalizes a
            # shift in brightness or a different terrain with the same luma.
            error = cv2.norm(left, right, cv2.NORM_L2SQR, mask)
            if compensate_light:
                # Only a common brightness shift in this cell may be removed.
                # A colour change, texture error or different geometry still counts.
                error -= n * a.shape[2] * float((ma-mb).mean()) ** 2
            if error <= (1.0 - min_score) * n * (va + vb):
                if any(max(abs(row - r), abs(col - c)) >= 2 for r, c in support):
                    return True
                support.append((row, col))
    return False


def _detail_planes(gray, valid, size):
    """Remove smooth background lighting, excluding *all* pixels touched by a hole."""
    values = gray.astype(np.float32)
    detail = values - cv2.GaussianBlur(values, (size, size), 0)
    support = cv2.erode(valid.astype(np.uint8), np.ones((size, size), np.uint8))
    return detail, support.astype(bool)


def _regions_agree(a, b, valid, cfg):
    """An isolated high-contrast patch must not override contradictory terrain."""
    h, w = valid.shape
    votes = 0
    for row in range(2):
        for col in range(2):
            region = np.s_[row*h//2:(row+1)*h//2, col*w//2:(col+1)*w//2]
            mask = valid[region]
            n = np.count_nonzero(mask)
            if not n or 2*n < mask.size:
                continue
            x, y = a[region][mask], b[region][mask]
            x -= x.mean()
            y -= y.mean()
            xx, yy = float(x @ x), float(y @ y)
            threshold = n * cfg["min_region_texture"]**2
            if max(xx, yy) < threshold:
                continue
            # An unmasked blank patch replacing textured terrain is negative
            # evidence, even when the other three quadrants match exactly.
            if min(xx, yy) < threshold or float(x @ y) < cfg["min_region_score"] * math.sqrt(xx * yy):
                return False
            votes += 1
    return votes >= 3


class MapMosaic:
    """One atlas per map, owned by one worker. Treat image/known as read-only."""

    def __init__(self, cfg: dict):
        # Generic algorithm defaults for offline use. A calibrated observer
        # supplies its own limits via the active profile.
        self.min_overlap = cfg.get("min_overlap", 0.45)
        self.min_score = cfg.get("min_score", 0.78)
        self.min_separation = cfg.get("min_separation", 0.06)
        self.min_texture = cfg.get("min_texture", 5.0)
        self.max_pixels = cfg.get("max_pixels", 524288)
        self.max_side = cfg.get("max_side", 2048)
        self.max_view_pixels = cfg.get("max_view_pixels", 100000)
        for key in ("min_overlap", "min_score", "min_separation", "min_texture"):
            value = getattr(self, key)
            if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                    or (key != "min_texture" and value > 1)):
                raise ValueError(f"Invalid mosaic.{key}")
        for key in ("max_pixels", "max_side", "max_view_pixels"):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"Invalid mosaic.{key}")
        self.detail = cfg.get("detail_match")
        if self.detail is not None:
            if not isinstance(self.detail, Mapping):
                raise ValueError("Invalid mosaic.detail_match")
            self.detail = dict(self.detail)
            size = self.detail.get("kernel_size")
            if type(size) is not int or not 3 <= size <= 15 or size % 2 == 0:
                raise ValueError("Invalid mosaic.detail_match.kernel_size")
            for key in ("min_raw_score", "min_score", "min_region_score", "min_region_texture"):
                value = self.detail.get(key)
                if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                        or (key != "min_region_texture" and value > 1)):
                    raise ValueError(f"Invalid mosaic.detail_match.{key}")
            if not self.detail["min_raw_score"] <= self.min_score <= self.detail["min_score"]:
                raise ValueError("Invalid mosaic.detail_match score order")
            retry_keys = ("retry_raw_score", "retry_overlap", "retry_gap_sec")
            if any(key in self.detail for key in retry_keys):
                if (not all(type(self.detail.get(key)) in (int, float) and math.isfinite(self.detail[key])
                            for key in retry_keys)
                        or not 0 < self.detail["retry_raw_score"] < self.detail["min_raw_score"]
                        or not self.min_overlap <= self.detail["retry_overlap"] <= 1
                        or self.detail["retry_gap_sec"] <= 0):
                    raise ValueError("Invalid mosaic.detail_match retry settings")
        self.origin = (0, 0)
        self.viewport = (0, 0)
        self.image = np.zeros((0, 0, 3), np.uint8)
        self.known = np.zeros((0, 0), bool)
        self._stable = None
        self._spectra = None
        self._detail = self._detail_spectra = None

    def export_arrays(self) -> dict[str, np.ndarray]:
        """Independent snapshots, suitable for an archive without pickle."""
        return dict(image=self.image.copy(), known=self.known.copy(),
                    origin=np.array(self.origin, np.int32), viewport=np.array(self.viewport, np.int32))

    @classmethod
    def from_arrays(cls, cfg: dict, arrays: Mapping[str, np.ndarray]) -> MapMosaic:
        result = cls(cfg)
        if not isinstance(arrays, Mapping):
            raise ValueError("Invalid mosaic storage")
        for key, dtype in (("image", np.uint8), ("known", np.bool_),
                           ("origin", np.int32), ("viewport", np.int32)):
            array = arrays.get(key)
            if not isinstance(array, np.ndarray) or array.dtype != dtype:
                raise ValueError(f"Invalid mosaic array: {key}")
        image, known = arrays["image"], arrays["known"]
        if (image.ndim != 3 or image.shape[2] != 3 or known.shape != image.shape[:2]
                or arrays["origin"].shape != (2,) or arrays["viewport"].shape != (2,)):
            raise ValueError("Invalid mosaic dimensions")
        x, y = map(int, arrays["origin"])
        w, h = map(int, arrays["viewport"])
        rows, cols = known.shape
        if not (rows or cols or w or h or x or y):
            return result
        if (not result._fits(cols, rows) or not (0 < w <= cols and 0 < h <= rows)
                or w * h > result.max_view_pixels or not (w - cols <= x <= 0 and h - rows <= y <= 0)):
            raise ValueError("Invalid mosaic extent")
        first = known[-y:h-y, -x:w-x]
        if np.count_nonzero(first) < result.min_overlap * w * h or np.any(image[~known]):
            raise ValueError("Invalid mosaic observations")
        result.image, result.known = image.copy(), known.copy()
        result.origin, result.viewport = (x, y), (w, h)
        return result

    def _fits(self, w, h):
        return 0 < w <= self.max_side and 0 < h <= self.max_side and w * h <= self.max_pixels

    def _peak(self, gray, valid, *, detail=False, review=False):
        """Search every translation with enough overlap, including negative origins.

        For each candidate displacement the intersection of valid pixels changes.
        Six correlations give its count, sums, sums of squares and cross-product,
        so unknown pixels never contribute to either mean, variance or score.
        """
        h, w = valid.shape
        required = math.ceil(h * w * self.min_overlap)
        pad_x, pad_y = w - math.ceil(required / h), h - math.ceil(required / w)

        height, width = self.known.shape
        # The last candidate touches index width + 2*pad_x - 1. Because the
        # DFT length is at least width + pad_x, any wrap lands at or before
        # pad_x - 1, entirely in the prefixed zeros. The same holds in Y,
        # including when padding exceeds half of the viewport.
        shape = (cv2.getOptimalDFTSize(height + pad_y), cv2.getOptimalDFTSize(width + pad_x))
        rows, cols = height - h + 2 * pad_y + 1, width - w + 2 * pad_x + 1

        def correlate(a, b):
            product = cv2.mulSpectrums(a, b, 0, conjB=True)
            values = cv2.idft(product, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
            return values[:rows, :cols].copy()

        if detail:
            if self._detail_spectra is None:
                atlas_gray, known = self._detail
                self._detail_spectra = _spectra(known, atlas_gray, shape, pad_y, pad_x)
            ma, a, a2 = self._detail_spectra
        else:
            if self._spectra is None:
                atlas_gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
                self._spectra = _spectra(self.known, atlas_gray, shape, pad_y, pad_x)
            ma, a, a2 = self._spectra
        mb, b, b2 = _spectra(valid, gray, shape)
        count = np.rint(correlate(ma, mb))
        enough = count >= required
        if not enough.any():
            return _reject("insufficient_overlap")
        inv = 1.0 / np.maximum(count, 1.0)
        sa, sb = correlate(a, mb), correlate(ma, b)
        va = correlate(a2, mb) - sa * sa * inv
        vb = correlate(ma, b2) - sb * sb * inv
        enough &= np.minimum(va, vb) >= count * self.min_texture**2
        if not enough.any():
            return _reject("insufficient_texture")
        scores = correlate(a, b) - sa * sb * inv
        scores /= np.sqrt(np.maximum(va * vb, 1.0))
        scores[~enough] = -np.inf
        _, peak, _, (col, row) = cv2.minMaxLoc(scores)
        confidence = min(1.0, peak)
        details = dict(confidence=round(max(0.0, confidence), 5),
                       overlap=round(float(count[row, col]) / (h * w), 5))
        limit = self.min_score
        if self.detail:
            limit = self.detail["min_score" if detail else "min_raw_score"]
        if confidence < limit:
            if (not review or not self.detail or "retry_raw_score" not in self.detail
                    or confidence < self.detail["retry_raw_score"]
                    or count[row, col] < h * w * self.detail["retry_overlap"]):
                return _reject("low_confidence", **details)
            details["review"] = True
        # Check the runner-up everywhere, including the adjacent integer offset.
        # No preference for the old position, the player marker or the map centre.
        scores[row, col] = -np.inf
        gap = confidence - max(-1.0, float(scores.max()))
        details["separation"] = round(gap, 5)
        if gap < self.min_separation:
            return _reject("ambiguous_translation", **details)

        return dict(reason="ok", shift=(col - pad_x, row - pad_y),
                    weak=confidence < self.min_score, **details)

    def _locate(self, image, gray, valid, *, review=False):
        raw = self._peak(gray, valid, review=review)
        if raw["reason"] != "ok":
            return raw
        dx, dy = raw["shift"]
        details = {k: raw[k] for k in ("confidence", "overlap", "separation")}
        h, w = valid.shape
        height, width = self.known.shape
        x, y = max(0, dx), max(0, dy)
        x2, y2 = min(width, dx + w), min(height, dy + h)
        old = np.s_[y:y2, x:x2]
        new = np.s_[y-dy:y2-dy, x-dx:x2-dx]
        score = self.detail["min_raw_score"] if raw["weak"] else self.min_score
        retry = raw.get("review", False)
        if not _distributed_support(self.image[old], image[new], self.known[old] & valid[new],
                                    self.min_texture, score, compensate_light=retry):
            if retry:
                return _reject("low_confidence", review_reject="local_support", **details)
            return _reject("inconsistent_terrain", **details)
        if raw["weak"]:
            # Search the full atlas again. A local fit at the raw peak alone
            # cannot rule out a duplicate or better translation elsewhere.
            size = self.detail["kernel_size"]
            if self._detail is None:
                self._detail = _detail_planes(cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY),
                                              self.known, size)
            plane, visible = _detail_planes(gray, valid, size)
            second = self._peak(plane, visible, detail=True)
            details.update(detail_confidence=second.get("confidence"),
                           detail_separation=second.get("separation"))
            if second["reason"] != "ok":
                return _reject(second["reason"], **details)
            ref, known = self._detail
            if second["shift"] != (dx, dy) or not _regions_agree(
                    ref[old], plane[new], known[old] & visible[new], self.detail):
                return _reject("inconsistent_terrain", **details)
        offset = [self.origin[0] + dx, self.origin[1] + dy]
        if retry:
            # An isolated match never exposes a usable coordinate or enters
            # the atlas cache. RouteMap owns independent, per-reader checks.
            return _reject("low_confidence", candidate_offset=offset, **details)
        return dict(reason="ok", offset=offset, **details)

    def _merge(self, image, valid, x, y):
        """Add new observations only. Preserve the original world coordinates."""
        h, w = valid.shape
        rows, cols = self.known.shape
        x0, y0 = self.origin
        left, top = min(x, x0), min(y, y0)
        width = max(x + w, x0 + cols) - left
        height = max(y + h, y0 + rows) - top
        if not self._fits(width, height):
            return None
        grown = (height, width) != self.known.shape
        atlas, known = self.image, self.known
        if grown:
            atlas = np.zeros((height, width, 3), np.uint8)
            known = np.zeros((height, width), bool)
            old = np.s_[y0-top:y0-top+rows, x0-left:x0-left+cols]
            atlas[old], known[old] = self.image, self.known
        window = np.s_[y-top:y-top+h, x-left:x-left+w]
        fresh = valid & ~known[window]
        added = int(np.count_nonzero(fresh))
        if added or grown:
            # A fully masked new edge remains transparent but its coordinates
            # still belong to the viewport (e.g. a player at the very edge).
            self._spectra = None
            self._detail = self._detail_spectra = None
            atlas[window][fresh] = image[fresh]
            known[window] |= fresh
            self.origin, self.viewport = (left, top), (w, h)
            self.image, self.known = atlas, known
        return added, bool(added or grown)

    def add(self, image: np.ndarray, mask: np.ndarray, player: tuple[float, float]) -> dict:
        """Return an absolute viewport offset and player position, or abstain unchanged."""
        return self._register(image, mask, player, update=True)

    def locate(self, image: np.ndarray, mask: np.ndarray, player: tuple[float, float], *, review=False) -> dict:
        """Global match against the frozen atlas. Only private search caches may change."""
        return self._register(image, mask, player, update=False, review=review)

    def _register(self, image, mask, player, *, update, review=False):
        previous, self._stable = self._stable, None
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3):
            return _reject("invalid_image")
        h, w = image.shape[:2]
        if not self._fits(w, h) or w * h > self.max_view_pixels:
            return _reject("viewport_limit")
        if self.viewport != (0, 0) and self.viewport != (w, h):
            return _reject("viewport_changed")
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != (h, w):
            return _reject("invalid_mask")
        if (not isinstance(player, (tuple, list)) or len(player) != 2
                or not all(isinstance(v, Real) and not isinstance(v, bool)
                           and 0 <= v < limit for v, limit in zip(player, (w, h)))):
            return _reject("invalid_player")
        # Only reuse a complete uniqueness check on this exact, unchanged map.
        # Even filling a single hole can reveal an alternative match. The first
        # frame establishes an origin, and is never itself such a check.
        if previous is not None and previous[3] == update:
            prev_image, prev_mask, location, _ = previous
            if np.array_equal(prev_mask, mask) and np.array_equal(prev_image, image):
                self._stable = previous
                x, y = location["offset"]
                return dict(location, offset=[x, y], changed=False, added_pixels=0, cached=True,
                            world_xy=[x + float(player[0]), y + float(player[1])])
        valid = ~mask
        if np.count_nonzero(valid) < self.min_overlap * h * w:
            return _reject("insufficient_overlap")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if cv2.meanStdDev(gray, mask=valid.astype(np.uint8))[1].item() < self.min_texture:
            return _reject("insufficient_texture")
        if self.known.size:
            result = self._locate(image, gray, valid, review=review)
            if result["reason"] != "ok":
                return result
        elif update:
            result = dict(reason="ok", offset=[0, 0])
        else:
            return _reject("empty_mosaic")
        x, y = result["offset"]
        merged = self._merge(image, valid, x, y) if update else (0, False)
        if merged is None:
            return _reject("mosaic_limit")
        added, changed = merged
        if not changed:
            self._stable = image.copy(), mask.copy(), dict(result, offset=(x, y)), update
        result.update(added_pixels=added, changed=changed,
                      world_xy=[x + float(player[0]), y + float(player[1])])
        return result
