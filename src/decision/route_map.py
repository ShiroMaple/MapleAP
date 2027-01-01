"""Bind native patrol observations to a read-only, run-local terrain canvas."""
from __future__ import annotations

from copy import deepcopy
from threading import local
from time import perf_counter

import cv2
import numpy as np

from src.core.config import config
from src.core.game_profiles import game_version
from src.core.map_store import MapStore
from src.core.minimap_reference import scroll_calibration
from src.core.paths import get_runtime_root
from src.decision.minimap_scroll import TerrainReference
from src.decision.patrol_bounds import MiniSample, _validate_sample
from src.vision.map_mosaic import MapMosaic
from src.vision.map_observation import MapObserver


def bind_map(profile_name: str, reader, sample: MiniSample, *, root=None) -> RouteMap | None:
    """Only an uncalibrated profile or a missing canvas permits the native path."""
    profile = config.profile_data(profile_name)
    client = game_version(profile_name)
    mm = profile.get("vision", {}).get("minimap", {})
    cfg = mm.get("mosaic")
    if not cfg or not mm.get("atlas") or profile.get("game_version") != client:
        return None
    if sample is None:
        return None
    _, _, _, _, signature = _validate_sample(sample)
    key = MapObserver.map_id(signature)
    store = MapStore(root or get_runtime_root(), client, cfg)
    try:
        snapshot = store.route_snapshot(key)
        if snapshot is None:
            return None
        atlas, canvas_id, alias = snapshot
        if not isinstance(atlas, MapMosaic) or type(canvas_id) is not int or canvas_id <= 0:
            raise ValueError("地图库中的地图记录无效，请检查或重建该图。")
        return RouteMap(store, key, canvas_id, alias, profile, reader, sample, atlas)
    except (OSError, cv2.error, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("无法读取或核对地图库，已阻止使用旧巡航坐标。") from exc


class RouteMap:
    """A reader whose output coordinates are pixels in a fixed, top-left canvas."""

    is_route_map = True

    def __init__(self, store, key, canvas_id, alias, profile, reader, sample, atlas):
        self.store, self.map_id, self.canvas_id, self.alias = store, key, canvas_id, alias
        self._profile, self._reader = profile, reader
        mm = profile["vision"]["minimap"]
        # Detach from the collection worker, including any future map expansion.
        self._atlas = MapMosaic.from_arrays(mm["mosaic"], atlas.export_arrays())
        self._atlas.image.setflags(write=False)
        self._atlas.known.setflags(write=False)
        self.origin = self._atlas.origin
        self.image = cv2.cvtColor(self._atlas.image, cv2.COLOR_BGR2BGRA)
        self.image[~self._atlas.known, 3] = 0
        self.image.setflags(write=False)
        self.native_sample = MiniSample(sample.crop.copy(), tuple(sample.xy), sample.signature.copy())
        self.native_sample.crop.setflags(write=False)
        self.native_sample.signature.setflags(write=False)
        self._diag = local()  # A concurrent key-lease check has its own evidence.
        self._initial_offset = None
        self._retry_gap = (self._atlas.detail or {}).get("retry_gap_sec")
        scroll = scroll_calibration(mm.get("horizontal_scroll"), key)
        self._terrain = TerrainReference.capture(self.native_sample, scroll)
        if scroll and self._terrain is None:
            raise ValueError("小地图尺寸与横向滚动校准不符，请核对游戏画面。")
        self.sample = self.project(self.native_sample)
        if self.sample is None:
            raise ValueError(f"无法将当前小地图与地图库对齐，请检查或重建该图（{self.trace['reason']}）。")
        ox, oy = self._initial_offset = tuple(self.trace["offset"])
        self.viewport = (ox - self.origin[0], oy - self.origin[1], *self._atlas.viewport)
        self.native_offset = tuple(round(a - b) for a, b in zip(self.sample.xy, sample.xy))

    @property
    def trace(self):
        return getattr(self._diag, "trace", {"reason": "not_read"})

    def project(self, native_sample: MiniSample | None) -> MiniSample | None:
        """Check a new native sample; never infer a position from the previous frame."""
        previous = getattr(self._diag, "checked", None)
        prior = getattr(self._diag, "pending", None)
        self._diag.pending = None
        self._diag.checked = None
        trace = self._diag.trace = dict(reason="minimap_lost", raw_xy=None, corrected_xy=None,
                                        offset=None, confidence=None)
        if native_sample is None:
            return None
        try:
            _, _, x, y, signature = _validate_sample(native_sample)
            trace["raw_xy"] = [x, y]
            if not np.array_equal(signature, self.native_sample.signature):
                trace["reason"] = "map_mismatch"
                if signature.shape == self.native_sample.signature.shape:
                    trace["title_changed_pixels"] = int(np.count_nonzero(signature != self.native_sample.signature))
                return None
            if native_sample.crop.dtype != np.uint8 or native_sample.crop.shape != self.native_sample.crop.shape:
                trace["reason"] = "viewport_changed"
                return None
            # A paired-floor check can ask for the same native frame more than
            # once. Reuse only an exact copy verified against this frozen atlas.
            if previous is not None:
                crop, checked = previous
                if checked["raw_xy"] == [x, y] and np.array_equal(crop, native_sample.crop):
                    self._diag.checked = previous
                    trace.update(deepcopy(checked), cached=True)
                    return MiniSample(self._atlas.image, tuple(trace["corrected_xy"]), self.native_sample.signature)
            terrain = MapObserver.terrain_from_sample(self._profile, native_sample)
            if terrain is None:
                trace["reason"] = "invalid_viewport"
                return None
            review = bool(self._initial_offset is not None and self._terrain is not None and self._retry_gap)
            result = self._atlas.locate(*terrain, review=True) if review else self._atlas.locate(*terrain)
            trace.update(result)
            candidate = result.get("candidate_offset") if review else None
            if result["reason"] != "ok" and candidate is None:
                return None
            if self._terrain is not None:
                check = self._terrain.align(native_sample)
                trace.update(shift_x=check["shift_x"], terrain_confidence=check["confidence"],
                             terrain_reason=check["reason"])
                if "detail_strips" in check:
                    trace["detail_strips"] = check["detail_strips"]
                if check["shift_x"] is None:
                    trace["reason"] = check["reason"]
                    return None
                # The strips measure motion of the terrain with respect to the
                # original camera. The atlas measures motion of the camera.
                ox, oy = self._initial_offset or result["offset"]
                offset = candidate if candidate is not None else result["offset"]
                if offset != [ox - check["shift_x"], oy]:
                    trace["reason"] = "terrain_disagreement"
                    return None
            if candidate is not None:
                now = perf_counter()
                trace["detail_retry"] = "pending"
                # Separate lease probes from the decision thread. Re-reading
                # identical pixels cannot confirm or extend a pending match.
                if (prior is not None and prior[1] == tuple(candidate)
                        and not np.any(np.any(prior[2] != terrain[0], axis=2) & ~prior[3] & ~terrain[1])):
                    self._diag.pending = prior
                    return None
                self._diag.pending = now, tuple(candidate), terrain[0].copy(), terrain[1].copy()
                if (prior is None or not 0 < now - prior[0] <= self._retry_gap
                        or prior[1] != tuple(candidate)):
                    return None
                wx, wy = (a + b for a, b in zip(candidate, terrain[2]))
                trace.update(reason="ok", detail_retry="confirmed", offset=candidate, world_xy=[wx, wy])
            else:
                wx, wy = result["world_xy"]
            px, py = wx - self.origin[0], wy - self.origin[1]
            h, w = self._atlas.known.shape
            if not (0 <= px < w and 0 <= py < h):
                trace["reason"] = "outside_canvas"
                return None
            trace["corrected_xy"] = [px, py]
            if candidate is None:
                self._diag.checked = native_sample.crop.copy(), deepcopy(trace)
            return MiniSample(self._atlas.image, (px, py), self.native_sample.signature)
        except (ValueError, TypeError, KeyError, OverflowError, cv2.error):
            trace["reason"] = "invalid_sample"
            return None

    def read(self, frame):
        return self.project(self._reader.read(frame))

    def same_map(self, a, b):
        """The stored title is exact; an approximate match cannot switch canvases."""
        for sample in (a, b):
            if (getattr(getattr(sample, "crop", None), "shape", None) != self._atlas.image.shape
                    or not np.array_equal(getattr(sample, "signature", None), self.native_sample.signature)):
                return False
        return True

    def visible_title(self, frame):
        """Check only the title. This does not validate a terrain registration."""
        check = getattr(self._reader, "header_matches", None)
        return check(frame, self.native_sample) if check else None

    def header_matches(self, frame, ref):
        if not self.same_map(self.sample, ref) or self.trace["reason"] == "map_mismatch":
            return False
        # A matching title alone must never allow a fallback after a failed fix.
        check = getattr(self._reader, "header_matches", None)
        if check is None or self.trace["reason"] != "ok":
            return None
        return check(frame, self.native_sample)
