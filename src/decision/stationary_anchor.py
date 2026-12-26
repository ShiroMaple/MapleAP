"""Current-frame verification of a stationary home, independent of movement timers."""
import cv2

from src.decision.patrol_bounds import MinimapReader
from src.decision.stationary import StationaryForeground
from src.decision.v09 import settings as v09_settings
from src.decision.v112 import settings as stability_settings
from src.scene.support import Support


class StationaryAnchor:
    def __init__(self, profile):
        job = profile["loadout"]["job"]
        self.cfg = job.get("stationary_anchor", {})
        self.reader = MinimapReader(profile["profile_name"])
        if self.cfg.get("player_left_edge"):
            self.reader.configure_left_edge(self.cfg["player_left_edge"])
        self.scale = profile["vision"]["camera"]["pixels_per_minimap_px"]
        self.y_tol = job["patrol_bounds"]["start_y_tolerance_px"]
        self.layer = job.get("walk_smoothing", {}).get("max_dy_px")
        if self.layer is None:
            self.layer = v09_settings(profile)["search"]["floor_slop"]
        self.arrival = job["knockback"]["contact_px"]
        self.fg = StationaryForeground(profile)
        det = profile["vision"]["detection"]
        motion = det["motion"]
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

    def lock(self, frame, pos):
        self.sample = self.reader.read(frame)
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
        current = self.reader.read(frame)
        if current is None or self.sample is None:
            return "minimap_lost", None
        if not self.reader.same_map(self.sample, current):
            return "map_changed", None
        if abs(current.xy[1] - self.sample.xy[1]) > self.y_tol:
            return "layer_changed", None
        return "ok", round((current.xy[0] - self.sample.xy[0]) * self.scale)

    def check(self, frame, pos, origin, view, delta):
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
            return "layer_changed", dx, None
        if abs(dx) <= self.arrival:
            return "ok", dx, None
        span = self._path(frame, x, home, floor, rock)
        return ("ok" if span else "origin_disconnected"), dx, span
