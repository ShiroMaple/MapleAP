"""Fuse observations in two coordinate systems without promoting predictions to measurements."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import dist, isfinite
from numbers import Real
from typing import Literal

Point = tuple[float, float]
State = Literal["confirmed", "map", "screen", "estimated", "lost", "conflict"]
STATES = frozenset(("confirmed", "map", "screen", "estimated", "lost", "conflict"))
SOURCES = frozenset(("plate_marker", "marker", "marker_camera", "marker_avatar", "plate",
                     "plate_hud", "plate_pose", "plate_camera", "motion", "none", "conflict"))
LOCATED = frozenset(("confirmed", "map", "screen"))

# One policy for all clients. Durations govern observation, never key leases.
PROJECTION_SEC = .5
PATROL_WAIT_SEC = 3.
STATIONARY_WAIT_SEC = 6.


def _point(value):
    if (value is None or not hasattr(value, "__len__") or len(value) != 2
            or not all(isinstance(x, Real) and not isinstance(x, bool) and isfinite(x) for x in value)):
        return None
    return float(value[0]), float(value[1])


@dataclass(frozen=True, slots=True)
class PositionFix:
    state: State
    screen: Point | None
    minimap: Point | None
    source: str
    age: float | None
    missing: float
    expired: bool
    visual: bool = False
    map_only_sec: float = 0.

    @property
    def located(self):
        return self.state in LOCATED

    @property
    def measured_screen(self):
        return self.state in ("confirmed", "screen") or self.visual

    @property
    def measured_map(self):
        return self.state in ("confirmed", "map")

    @property
    def can_correct(self):
        """Only two current measurements may be submitted to the home validator."""
        return self.measured_screen and self.measured_map

    @property
    def can_transfer(self):
        """A floor change needs a live nameplate and a registered map point."""
        return self.state == "confirmed"

    @property
    def can_patrol(self):
        """The map can sustain a bounded recovery, never an unlimited blind walk."""
        return self.measured_map and self.map_only_sec < PATROL_WAIT_SEC

    @property
    def aligned_only(self):
        return self.state == "screen" or self.visual

    def summary(self):
        result = dict(state=self.state, source=self.source, measured_screen=self.measured_screen,
                      measured_map=self.measured_map)
        if self.age is not None:
            result["anchor_ms"] = round(self.age * 1000, 2)
        for name, point in (("screen", self.screen), ("minimap", self.minimap)):
            if point is not None:
                result[name] = [round(x, 2) for x in point]
        return result


@dataclass(slots=True)
class _Anchor:
    at: float
    screen: Point
    xy: Point
    offset: Point | None
    frame: object


class PositionFusion:
    """A decision-thread tracker. Only a joint, current fix may seed a projection.

    Camera delta is the displacement of the *background* in the viewport.
    The input marker must already be in the route's fixed map coordinates.
    """
    def __init__(self, scale, *, stationary=False, vision=None):
        if not isfinite(scale) or scale <= 0:
            raise ValueError("Invalid minimap scale")
        self.scale = scale
        self.timeout = STATIONARY_WAIT_SEC if stationary else PATROL_WAIT_SEC
        self.vision = vision
        self.reset()

    def reset(self):
        self.anchor = self.previous = self.last = self.since = self.fix = None
        self.no_screen_since = None
        self.space = None

    def terrain_retry(self, at, since, timeout):
        """Use the route's bounded retry for this conflict only. Never renew its start."""
        if self.last != at or self.fix is None or self.fix.state != "conflict":
            raise ValueError("Terrain retry requires a current conflicting fix")
        self.since = min(self.since, since)
        elapsed = at - self.since
        self.fix = replace(self.fix, missing=elapsed, expired=elapsed >= timeout)
        return self.since

    def observe(self, at, *, screen, marker, same_map, frame=None, offset=None,
                space=None, blocked=False, project=True, visual=False, identity=False, pose=False):
        """same_map is True for a verified title, False for a contradiction, None if unknown."""
        if not isfinite(at):
            raise ValueError("Invalid capture clock")
        if self.last is not None and at <= self.last:
            blocked = True
        if self.space != space or (self.last is not None and at-self.last > PROJECTION_SEC):
            self.anchor = self.previous = None
        self.space, self.last = space, at
        plate, dot, offset = _point(screen), _point(marker), _point(offset)
        anchor = self.anchor
        if not project or (anchor and at-anchor.at > PROJECTION_SEC):
            self.anchor = self.previous = anchor = None
        age = at-anchor.at if anchor else None
        xy, pos = dot, plate
        # Ignore a lone jump when camera and both live measurements disagree.
        # Do not replace the last good pair with the contradictory one.
        if anchor and plate and dot and same_map is True and not blocked:
            projected = tuple(p + (x-y)*self.scale for p, x, y in zip(anchor.screen, dot, anchor.xy))
            residual = tuple(a-b for a, b in zip(plate, projected))
            limit = 3*self.scale
            shift = None
            if offset is not None and anchor.offset is not None:
                shift = tuple(a-b for a, b in zip(offset, anchor.offset))
            elif (dist(plate, projected) > limit and self.vision is not None
                  and frame is not None and anchor.frame is not None):
                # A large disagreement needs a measured camera shift. The usual
                # jointly located frame costs no additional optical flow.
                shift = self.vision.displacement(anchor.frame, frame)
            if shift is not None and dist(residual, shift) > limit:
                blocked = True
            elif shift is None and dist(plate, projected) > limit:
                # A scrolling camera can keep the player at screen centre.
                # Unknown flow breaks velocity continuity without asserting a static camera.
                anchor = None
        if blocked or same_map is False:
            state, source = "conflict", "conflict"
            self.anchor = self.previous = None
            xy = pos = age = None
        elif dot is not None and same_map is True and plate is not None:
            state, source = "confirmed", "plate_marker"
            if project:
                self.previous, self.anchor = anchor, _Anchor(at, plate, dot, offset, frame)
            age = 0.
        else:
            # Never integrate an inferred point back into the history.
            if dot is not None and same_map is True:
                state, source = "map", "marker"
            elif plate is not None and (same_map is True or identity or pose):
                state = "screen"
                source = "plate" if same_map is True else ("plate_hud" if identity else "plate_pose")
            else:
                state, source = "lost", "none"
                xy = pos = None
            shift = None
            if anchor and same_map is True:
                if offset is not None and anchor.offset is not None:
                    shift = tuple(a-b for a, b in zip(offset, anchor.offset))
                elif self.vision is not None and frame is not None and anchor.frame is not None:
                    shift = self.vision.displacement(anchor.frame, frame)
            if shift is not None:
                if state == "map":
                    pos = tuple(p + (x-y)*self.scale + s for p,x,y,s in
                                zip(anchor.screen, dot, anchor.xy, shift))
                    source = "marker_camera"
                    if visual and identity and self.vision is not None and anchor.frame is not None:
                        hit = self.vision.match(anchor.frame, frame, anchor.screen, pos)
                        if hit is not None:
                            pos, source = hit, "marker_avatar"
                elif state == "screen":
                    xy = tuple(x + (p-q-s)/self.scale for x,p,q,s in
                               zip(anchor.xy, plate, anchor.screen, shift))
                    source = "plate_camera"
                elif self.previous and at-self.previous.at <= PROJECTION_SEC:
                    # Use the last measured world motion only as a search hint.
                    prior = self.previous
                    dt = anchor.at-prior.at
                    ratio = min(1., age/dt)
                    dx = tuple((x-y)*ratio for x,y in zip(anchor.xy, prior.xy))
                    xy = tuple(x+d for x,d in zip(anchor.xy, dx))
                    pos = tuple(p+s+d*self.scale for p,s,d in zip(anchor.screen, shift, dx))
                    state, source = "estimated", "motion"
        if state in LOCATED:
            self.since = None
        elif self.since is None or at < self.since:
            self.since = at
        missing = 0. if self.since is None else at-self.since
        if state in ("confirmed", "screen") or source == "marker_avatar":
            self.no_screen_since = None
        elif self.no_screen_since is None:
            self.no_screen_since = at
        gap = 0. if self.no_screen_since is None else max(0., at-self.no_screen_since)
        self.fix = PositionFix(state, pos, xy, source, age, missing, missing >= self.timeout,
                               source == "marker_avatar", gap)
        return self.fix
