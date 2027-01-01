"""Current-frame verification of a stationary home, independent of movement timers."""
from math import ceil, hypot
from contextlib import contextmanager

import cv2

from src.core import frame_work
from src.decision.patrol_bounds import MinimapReader
from src.decision.minimap_scroll import TerrainReference, rejected
from src.decision.stationary import StationaryForeground
from src.decision.v09 import settings as v09_settings
from src.decision.v112 import settings as stability_settings
from src.scene.ground_shift import estimate_ground_shift, validate_ground_config
from src.scene.support import Support


class StationaryAnchor:
    def __init__(self, profile):
        job = profile["loadout"]["job"]
        self.cfg = job.get("stationary_anchor", {})
        self.reader = MinimapReader(profile["profile_name"])
        if self.cfg.get("player_left_edge"):
            self.reader.configure_left_edge(self.cfg["player_left_edge"])
        self.scale = profile["vision"]["camera"]["pixels_per_minimap_px"]
        self.scroll_cfg = profile["vision"].get("minimap", {}).get("horizontal_scroll")
        self.terrain = self.terrain_trace = None
        self.y_tol = job["patrol_bounds"]["start_y_tolerance_px"]
        self.layer = job.get("walk_smoothing", {}).get("max_dy_px")
        if self.layer is None:
            self.layer = v09_settings(profile)["search"]["floor_slop"]
        self.arrival = job["knockback"]["contact_px"]
        self.fg = StationaryForeground(profile)
        det = profile["vision"]["detection"]
        motion = det["motion"]
        self.band = self.cfg.get("ground_band")
        self.ground = v09_settings(profile).get("camera_patch", {}).get("ground", {})
        if self.band and self.ground.get("enabled"):
            above, below = self.band["above_px"], self.band["below_px"]
            if any(type(v) is not int or v <= 0 for v in (above, below)):
                raise ValueError("Invalid stationary ground band")
            self.ground = dict(self.ground, columns=self.band["columns"], rows=self.band["rows"],
                               y_min_ratio=0., y_max_ratio=1., lower_y_ratio=above / (above + below))
            validate_ground_config(self.ground)
        self.inlier_px = motion["inlier_px"]
        self.max_step_px = motion["max_step_px"]
        self.max_return_px = job.get("stationary_loot", {}).get("max_dx_px", 0)
        self.ground_trace = None
        self.support = Support(motion["support"], det["sample_studio"]["ignore_rects"]
                               + motion["ignore_rects"] + stability_settings(profile)["camera_exclusions"])
        self.sample = None
        self.rock_floor = None

    def _rock(self, frame, floor):
        cfg = self.fg.cfg
        if not cfg or not self.cfg:
            return None
        pad = self.cfg["rock_vertical_search_px"]
        x, y = cfg["left"], floor + cfg["below_floor"]
        h, w = self.fg.tile.shape
        if y < pad or y+h+pad > len(frame) or x+w > frame.shape[1]:
            return None
        band = cv2.cvtColor(frame[y-pad:y+h+pad, x:x+w], cv2.COLOR_BGR2GRAY)
        scores = cv2.matchTemplate(band, self.fg.tile, cv2.TM_CCOEFF_NORMED)
        _, score, _, (_, dy) = cv2.minMaxLoc(scores)
        return floor + dy - pad if score >= cfg["score"] else None

    @contextmanager
    def observed(self, frame, sample, terrain):
        """Share just one decision's registered minimap with the return verifier."""
        self._observation = (frame, sample, terrain)
        try:
            yield
        finally:
            self._observation = None

    def _read(self, frame):
        observed = getattr(self, "_observation", None)
        if observed is not None and observed[0] is frame:
            return observed[1], observed[2]
        return self.reader.read(frame), None

    def lock(self, frame, pos):
        self.sample, _ = self._read(frame)
        self.terrain = TerrainReference.capture(self.sample, self.scroll_cfg)
        self.terrain_trace = None
        floor = pos[1] - self.support.cfg.plate_offset
        self.rock_floor = self._rock(frame, floor)
        if self.rock_floor is not None and abs(self.rock_floor-floor) > self.cfg["floor_slop_px"]:
            self.rock_floor = None

    def _path(self, frame, x, home, floor, rock):
        span = self.support.span(frame, x, floor)
        if span and span[0] <= home <= span[1]:
            return span
        if rock is None:
            return None
        # The matched prop is the only permitted break between two visible
        # stretches of floor. Never bridge a missing section beyond the prop.
        left = self.fg.cfg["left"]
        right = left + self.fg.tile.shape[1]
        lo, hi = sorted((x, home))
        if lo > right or hi >= frame.shape[1]:
            return None
        slop = self.cfg["floor_slop_px"]
        for y in range(rock - slop, rock + slop + 1):
            near = self.fg.support.span(frame, lo, y)
            if not near or near[1] < left:
                continue
            if hi <= right and near[1] >= hi:
                return near
            far = self.support.span(frame, hi, y)
            if (far and far[0] <= right and far[1] >= hi
                    and far[0] - near[1] <= self.support.cfg.window):
                return near[0], far[1]
        return None

    def map_offset(self, frame):
        """Check a locked minimap before trusting screen-space targets."""
        current, terrain = self._read(frame)
        if current is None or self.sample is None:
            self.terrain_trace = rejected("minimap_lost") if self.terrain else None
            return "minimap_lost", None
        if not self.reader.same_map(self.sample, current):
            self.terrain_trace = rejected("map_changed", current) if self.terrain else None
            return "map_changed", None
        x = current.xy[0]
        if self.terrain is not None:
            self.terrain_trace = terrain if terrain is not None else self.terrain.align(current)
            x = self.terrain_trace["corrected_x"]
        if abs(current.xy[1] - self.sample.xy[1]) > self.y_tol:
            return "layer_changed", None
        if x is None:
            return "terrain_uncertain", None
        return "ok", round((x - self.sample.xy[0]) * self.scale)

    def _ground_shift(self, camera_frames, floor, predicted_x, predicted_y):
        """Match masked terrain to the original camera, even beyond a single optical-flow step."""
        if (not self.band or not self.ground.get("enabled") or abs(predicted_x) > self.max_return_px
                or abs(predicted_y) > self.max_step_px):
            return None
        (old, valid), (gray, mask) = camera_frames
        h, w = old.shape
        # The map and feet only narrow the search. Matching multiple independent
        # foreground patches is required, and both masks stay in their own frame.
        dx, dy = round(predicted_x), round(predicted_y)
        top, bottom = floor - self.band["above_px"], floor + self.band["below_px"]
        if abs(dx) >= w or min(top, top + dy) < 0 or max(bottom, bottom + dy) > h:
            return None
        left, right = max(0, -dx), min(w, w - dx)
        a = slice(top, bottom), slice(left, right)
        b = slice(top + dy, bottom + dy), slice(left + dx, right + dx)
        residual, self.ground_trace = frame_work.timed(
            "return_ground_ms", estimate_ground_shift,
            old[a], valid[a], gray[b], mask[b],
            min(self.max_step_px, ceil(hypot(self.scale, self.layer))), self.inlier_px, self.ground,
        )
        if residual is None:
            return None
        shift = dx + residual[0], dy + residual[1]
        self.ground_trace["delta"] = list(shift)
        return shift

    def _ramp(self, frame, x, home, feet, floor):
        """Join short, overlapping support sections only on a measured incline."""
        if not self.ground_trace or not self.ground_trace.get("ground"):
            return None
        ramp = self.terrain.cfg.get("stationary_ramp")
        if not ramp:
            return None
        low, high = ramp["minimap_y"]
        current = self.terrain_trace.get("raw_xy")
        if not current or not (low <= self.sample.xy[1] <= high and low <= current[1] <= high):
            return None
        limit = ramp["rise_px"]
        middle = (feet + floor) // 2
        if (type(limit) is not int or abs(feet - floor) > min(limit, self.scale)
                or max(abs(feet - middle), abs(floor - middle)) > self.layer):
            return None
        near = self.support.span(frame, x, feet)
        far = self.support.span(frame, home, floor)
        if not near or not far:
            return None
        # Prove the overlap lies on the route, not on a distant patch of floor.
        left = max(min(x, home), near[0], far[0])
        right = min(max(x, home), near[1], far[1])
        if right - left < self.support.cfg.window:
            return None
        bridge = self.support.span(frame, (left + right) // 2, middle)
        if not bridge or min(right, bridge[1]) - max(left, bridge[0]) < self.support.cfg.window:
            return None
        self.ground_trace["ramp_dy"] = feet - floor
        return min(near[0], far[0]), max(near[1], far[1])

    def check(self, frame, pos, origin, view, delta, *, camera_frames=None):
        self.ground_trace = None
        x, y = pos
        home = origin[0]
        dx = x - home
        feet = y - self.support.cfg.plate_offset
        stable = view == "stable" and tuple(delta) == (0, 0)
        rock = None
        if self.sample is not None:
            status, map_dx = self.map_offset(frame)
            if status != "ok":
                return status, dx, None
            if self.rock_floor is not None:
                rock = self._rock(frame, self.rock_floor)
            # A static inventory or keyboard overlay may dominate optical flow.
            # Recheck the platform when that vote conflicts with the calibrated map.
            disagree = (abs(dx - delta[0] - map_dx) > self.scale
                        or abs(y - origin[1] - delta[1]) > self.layer)
            if ((view == "uncertain" or disagree) and rock is None and camera_frames and self.terrain is not None
                    and abs(map_dx) <= self.max_return_px + self.scale):
                shift = self._ground_shift(camera_frames, origin[1] - self.support.cfg.plate_offset,
                                           dx - map_dx, y - origin[1])
                if shift is not None:
                    delta = shift
                    stable = delta == (0, 0)
                    view = "stable" if stable else "shift"
            if not stable and rock is None:
                # A moving camera needs a second, independent translation
                # measurement. A coarse marker alone cannot prove a path.
                if view != "shift" or abs(dx - delta[0] - map_dx) > self.scale:
                    return "camera_uncertain", dx, None
                home += round(delta[0])
                dx = x - home
            if abs(dx - map_dx) > self.scale or not 0 <= home < frame.shape[1]:
                return "anchor_mismatch", dx, None
        elif not stable:
            return "camera_uncertain", dx, None
        floor = rock if rock is not None else origin[1] - self.support.cfg.plate_offset + round(delta[1])
        if abs(feet - floor) > self.layer:
            ramp = self._ramp(frame, x, home, feet, floor)
            if ramp is not None:
                return "ok", dx, ramp
            return "layer_changed", dx, None
        if abs(dx) <= self.arrival:
            return "ok", dx, None
        span = self._path(frame, x, home, floor, rock)
        return ("ok" if span else "origin_disconnected"), dx, span
