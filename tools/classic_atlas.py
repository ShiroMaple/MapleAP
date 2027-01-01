"""Optional, restrictive CN platform annotations in the PlatformAtlas v1 format."""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np

from src.decision.patrol_bounds import default_patrol_interval, resolve_bounds, validate_bounds
from src.scene.platform_atlas import PlatformAtlas
from src.vision.classic_hud import _normalize_client_frame
from src.vision.classic_player import ClassicPlayerLocator, _build_valid_mask, _load_config
from src.vision.map_observation import MapObserver


def _settings(profile):
    if (profile.get("profile_name") != "classic_cn" or profile.get("game_version") != "classic_cn"
            or profile["vision"]["player_identity"].get("reader") != "classic_hud"):
        raise ValueError("平台地图需使用国服角色和地图校准。")
    cfg = profile["classic_patrol"].get("platform_atlas")
    if (not isinstance(cfg, dict) or not isinstance(cfg.get("locate"), dict)
            or "max_offset_x" not in cfg["locate"]):
        raise ValueError("缺少国服平台地图校准。")
    for key in ("feet_tolerance_px", "alignment_tolerance_px"):
        value = cfg.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"国服平台地图参数无效 ({key})。")
    return cfg


def reference(profile, frame):
    """Read the same exact native map ID for annotation and CLI frame checks."""
    from src.decision.classic_patrol import ClassicRoute
    client = _normalize_client_frame(frame, profile)
    sample = ClassicRoute(profile).read(client)
    if sample is None:
        raise ValueError("请使用保留小地图标题和唯一黄点的国服原始截图。")
    return client, MapObserver.map_id(sample.signature)


def load(path, profile):
    """Validate once before capture. The optional file can supply pixels, never thresholds."""
    cfg = _settings(profile)
    size = profile["vision"]["player_identity"]["frame_size"]
    try:
        path = Path(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        atlas = PlatformAtlas.from_dict(raw, profile["profile_name"], size, cfg["locate"], base_dir=path.parent)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, cv2.error) as exc:
        raise ValueError(f"无法加载国服平台地图，请核对版本、尺寸和地标。{exc}") from exc
    if not re.fullmatch("[0-9a-f]{64}", atlas.map_id):
        raise ValueError("请选择用国服原图自动识别地图编号后导出的 JSON。")
    if not atlas.platforms or atlas.links:
        raise ValueError("国服单平台地图须标出水平平台，不支持台阶连接。")
    if (len(atlas.landmark_ids) < atlas.locate_cfg["min_matches"]
            or atlas.locate_cfg["min_unique_matches"] < 2 or atlas.locate_cfg["min_span_x_px"] <= 0):
        raise ValueError("国服平台地图需要多个相互分离的固定地标。")
    return atlas


def bind(atlas, profile, route, sample, bounds, frame):
    """Intersect a confirmed screen platform with the existing minimap patrol policy."""
    active = _AtlasRoute(atlas, profile, route, sample, bounds, frame)
    return active, active.current_bounds


class _AtlasRoute:
    def __init__(self, atlas, profile, route, sample, bounds, frame):
        self.cfg = _settings(profile)
        self.atlas, self.profile, self.route = atlas, profile, route
        cfg = _load_config(profile)
        if (cfg is None or atlas.profile != profile["profile_name"] or atlas.size != cfg.client_size
                or atlas.locate_cfg != self.cfg["locate"] or atlas.links):
            raise ValueError("平台地图与国服校准不一致。")
        current = route.read(frame)
        if (not route.same_map(sample, current) or sample.xy != current.xy
                or any(MapObserver.map_id(pt.signature) != atlas.map_id for pt in (sample, current))):
            raise ValueError("所选平台地图与当前国服地图不一致。")
        self.locator = ClassicPlayerLocator(frame, profile)
        self.mask = np.zeros(cfg.client_size[::-1], np.uint8)
        self.mask[cfg.playable_top_y:cfg.playable_max_y] = _build_valid_mask(profile, cfg)
        self.scale = route.options["pixels_per_minimap_px"]
        match = self._measure(frame, current)
        if not match:
            raise ValueError("未能核对国服地图地标、人物名牌和唯一脚下平台，请检查原图和标注。")
        self.floor, self.origin = match
        self.current_bounds = self._intersect(sample, bounds)
        self._checked = None
        self.atlas_status = "ok"

    def __getattr__(self, name):
        return getattr(self.route, name)

    def _measure(self, frame, sample):
        client = _normalize_client_frame(frame, self.profile)
        if client is None or (player := self.locator.locate(client)) is None:
            return None
        # Static HUD pixels must not register a moving scene.
        location = self.atlas.locate(cv2.bitwise_and(client, client, mask=self.mask))
        if location["status"] != "ok":
            return None
        dx, dy = location["offset"]
        wx, wy = player.x + dx, player.y + dy
        candidates = [p for p in self.atlas.platforms if p["left"] < wx < p["right"]
                      and abs(p["feet"] - wy) <= self.cfg["feet_tolerance_px"]]
        if len(candidates) != 1:
            raise ValueError("国服角色所在平台与标注不一致或存在重叠。")
        # Keep a single registration between native world pixels and the
        # route's minimap coordinates, including signed atlas viewport shifts.
        x, y = sample.xy
        return candidates[0], (wx - x * self.scale, wy - y * self.scale)

    def _intersect(self, sample, bounds):
        settings = self.route.options
        b = resolve_bounds(bounds, settings)
        validate_bounds(sample, b, settings)
        ox, oy = self.origin
        margin = self.cfg["alignment_tolerance_px"]
        left = max(b.left, (self.floor["left"] + margin - ox) / self.scale)
        right = min(b.right, (self.floor["right"] - margin - ox) / self.scale)
        y = (self.floor["feet"] - oy) / self.scale
        if abs(y - b.y) > b.height_tolerance:
            raise ValueError("国服平台标注与巡航高度不一致。")
        pl, pr = default_patrol_interval(left, right, settings)
        result = replace(b, left=left, right=right,
                         patrol_left=max(pl, b.patrol_left) if left > b.left else b.patrol_left,
                         patrol_right=min(pr, b.patrol_right) if right < b.right else b.patrol_right)
        validate_bounds(sample, result, settings)
        return result

    def read(self, frame):
        self._checked = point = self.route.read(frame)
        self.atlas_status = "atlas_unconfirmed"
        if point is None:
            return None
        if MapObserver.map_id(point.signature) != self.atlas.map_id:
            self.atlas_status = "map_changed"
            return point
        try:
            match = self._measure(frame, point)
        except ValueError:
            self.atlas_status = "atlas_conflict"
            return point
        if match:
            floor, origin = match
            drift = max(abs(a-b) for a, b in zip(origin, self.origin))
            self.atlas_status = ("ok" if floor == self.floor and drift <= self.cfg["alignment_tolerance_px"]
                                 else "atlas_conflict")
        return point

    def intent(self, point, bounds, at, *, monitor_motion=False):
        if point is None or point is not self._checked or bounds != self.current_bounds:
            return "stop", "atlas_conflict"
        self._checked = None
        if self.atlas_status in ("map_changed", "atlas_conflict"):
            return "stop", self.atlas_status
        # Missing optional evidence cannot expand the bound or veto a fresh
        # independent minimap decision inside the previously narrowed range.
        return self.route.intent(point, bounds, at, monitor_motion=monitor_motion)
