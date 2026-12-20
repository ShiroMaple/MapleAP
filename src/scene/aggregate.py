"""Read-only group estimates for a fixed camera. No map, route, ID or input dependency."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class DensitySettings:
    horizon_sec: float
    near_multiple: float
    min_speed_px_sec: float
    duplicate_iou: float
    reach: float
    up: float
    down: float
    feet_offset: float
    floor_tolerance: float
    motion_window: int | None = None

    def __post_init__(self):
        if (not all(isfinite(x) and x > 0 for k, x in vars(self).items() if k != "motion_window")
                or (self.motion_window is not None and
                    (type(self.motion_window) is not int or not 3 <= self.motion_window <= 12))
                or self.near_multiple <= 1 or self.duplicate_iou > 1):
            raise ValueError("Invalid density settings")

    @classmethod
    def from_config(cls, config):
        return cls(**config.get("vision.detection.density"),
                   reach=config.get("combat.attack_reach_x"),
                   up=config.get("combat.attack_reach_up"),
                   down=config.get("combat.attack_reach_down"),
                   feet_offset=config.get("navigation.local_target.feet_offset_px"),
                   floor_tolerance=config.get("navigation.local_target.floor_tolerance_px"))


@dataclass(frozen=True)
class Platform:
    """Manually indicated continuous flat span and fixed reference feet, in source pixels."""
    left: float
    right: float
    x: float
    feet: float

    def __post_init__(self):
        if not all(isfinite(x) and x >= 0 for x in vars(self).values()) or not self.left < self.x < self.right:
            raise ValueError("Invalid platform reference")


def fixed_segment(rows, index):
    """Half-open interval, safe for scrubbing in either direction."""
    def valid(i):
        return rows[i]["view"] in ("reference", "stable")

    def continues(i):
        return rows[i]["view"] == "stable" and not any(s["reset"] for s in rows[i]["streams"].values())

    if not valid(index):
        return None
    start, end = index, index+1
    while start and continues(start) and valid(start-1):
        start -= 1
    while end < len(rows) and continues(end):
        end += 1
    return start, end


def _iou(a, b):
    l, t, r, bottom = a
    x, y, x2, y2 = b
    area = max(0, min(r, x2)-max(l, x))*max(0, min(bottom, y2)-max(t, y))
    return area/((r-l)*(bottom-t)+(x2-x)*(y2-y)-area)


def _unique(tracks, threshold):
    # Never suppress an occluded companion using a visible box. They form an interval.
    for observed in (True, False):
        kept = []
        group = (t for t in tracks if t["observed"] == observed)
        for t in sorted(group, key=lambda t: (t["state"] == "tentative", -t["strength"], t["box"], t["velocity"])):
            if any(_iou(t["box"], box) >= threshold for box in kept):
                continue
            kept.append(t["box"])
            yield t


def _counts(points):
    direct = [p for p in points if p["observed"]]
    return dict(observed=len(direct), inferred=len(points)-len(direct),
                strength=max((p["strength"] for p in points), default=0),
                moving_left=sum(p["vx"] < 0 for p in direct),
                moving_right=sum(p["vx"] > 0 for p in direct))


ZONES = ("far_left", "near_left", "range", "near_right", "far_right")


def _stability(track, window, vx):
    """Attenuate reversals and irregular motion using only past direct samples."""
    if window is None:
        return 1.
    times = track.get("times", [])[-window:]
    trail = track.get("trail", [])[-window:]
    if len(times) != len(trail) or len(times) < 3 or not vx:
        return 0.
    steps = [b[0]-a[0] for a, b in zip(trail, trail[1:])]
    elapsed = times[-1]-times[0]
    if elapsed <= 0 or sum(steps)*vx <= 0:
        return 0.
    # Cap travel by demonstrated speed, and discount deviations from steady motion.
    travel = abs(sum(steps))
    error = sum(abs(dx-vx*(end-start)) for dx, start, end in zip(steps, times, times[1:]))
    return min(1., travel/(abs(vx)*elapsed)) * travel/(travel+error)


def aggregate(tracks, cfg: DensitySettings, platform: Platform | None = None):
    """Project horizontal motion on a flat floor. Inference never creates direct evidence."""
    points = []
    for t in _unique(tracks, cfg.duplicate_iou):
        l, top, r, feet = t["box"]
        x = (l+r)/2
        vx = t["velocity"][0]
        if t["state"] == "tentative" or abs(vx) < cfg.min_speed_px_sec:
            vx = 0
        stability = _stability(t, cfg.motion_window, vx)
        edge = False
        if platform and cfg.motion_window and not t["observed"] and t.get("trail"):
            # Only an established track last seen ON this span can be retained at its edge.
            last_x, last_y = t["trail"][-1]
            bound = min(platform.right, max(platform.left, x))
            if (0 < abs(x-bound) <= (r-l)/2 and platform.left <= last_x <= platform.right
                    and abs(last_y-platform.feet) <= cfg.floor_tolerance
                    and abs(feet-platform.feet) <= cfg.floor_tolerance and (x-bound)*vx > 0):
                x, stability, edge = bound, 0., True
        points.append(dict(x=x, feet=feet, center_y=(top+feet)/2, vx=vx, edge=edge,
                           stability=round(stability, 3),
                           future_x=round(x+vx*cfg.horizon_sec*stability, 2), observed=t["observed"],
                           confirmed=t["state"] == "visible" and t["observed"], strength=t["strength"]))
    result = dict(screen=_counts(points), projections=points, platform=None)
    if platform is None:
        return result

    def inside(x):
        return platform.left <= x <= platform.right

    def zone(x):
        dx = x-platform.x
        if abs(dx) <= cfg.reach:
            return "range"
        near = abs(dx) <= cfg.near_multiple*cfg.reach
        return ZONES[(1 if near else 0) if dx < 0 else (3 if near else 4)]

    floor = [p for p in points if inside(p["x"]) and abs(p["feet"]-platform.feet) <= cfg.floor_tolerance]
    center = platform.feet-cfg.feet_offset
    for p in floor:
        dx = p["x"]-platform.x
        p["height_ok"] = -cfg.up <= p["center_y"]-center <= cfg.down
        p["closing"] = dx*p["vx"] < 0
        p["zone"] = zone(p["x"])
        if cfg.motion_window and not inside(p["future_x"]):
            # A turn and a stop are both plausible. Do not invent a reflected velocity.
            p["future_x"] = p["x"]
            p["edge"] = True
        p["future_zone"] = zone(p["future_x"]) if inside(p["future_x"]) else None

    def summary(group):
        seen = [p for p in group if p["observed"]]
        targets = [p for p in seen if p["height_ok"] and p["zone"] == "range" and p["x"] != platform.x]
        return dict(**_counts(group), nearest_px=min((abs(p["x"]-platform.x) for p in seen), default=None),
                    in_range=len(targets), confirmed_in_range=sum(p["confirmed"] for p in targets),
                    closing=sum(p["closing"] for p in seen),
                    entering=sum(p["height_ok"] and p["closing"] and p["zone"] != "range"
                                 and p["future_zone"] == "range" for p in seen))

    result["platform"] = dict(**summary(floor),
        left=summary([p for p in floor if p["x"] < platform.x]),
        right=summary([p for p in floor if p["x"] > platform.x]),
        zones={z: _counts([p for p in floor if p["zone"] == z]) for z in ZONES},
        forecast={z: _counts([p for p in floor if p["future_zone"] == z]) for z in ZONES})
    return result
