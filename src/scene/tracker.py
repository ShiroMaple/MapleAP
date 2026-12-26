"""Timestamped screen-space tracks for a stationary camera. No engine state or I/O."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
import numpy as np


@dataclass(frozen=True)
class Settings:
    max_gap_sec: float
    memory_sec: float
    overlay_memory_sec: float
    speed_px_sec: float
    jitter_px: float
    level_px: float
    camera_shift_px: float
    partial_fraction: float
    partial_memory_sec: float

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in vars(self).values()):
            raise ValueError("Invalid scene settings")
        if self.partial_fraction >= 1 or self.partial_memory_sec <= self.memory_sec:
            raise ValueError("Invalid partial evidence settings")


@dataclass(frozen=True)
class Observation:
    box: tuple[int, int, int, int]
    score: float
    species: str = "mob"

    def __post_init__(self):
        l, t, r, b = self.box
        if not (0 <= l < r and 0 <= t < b and 0 <= self.score <= 1
                and all(isfinite(v) for v in self.box)):
            raise ValueError("Invalid observation")

    @property
    def feet(self):
        l, _, r, b = self.box
        return np.array([(l+r)/2, b], dtype=float)


def assign(cost):
    """Rectangular Hungarian assignment. Each row has a private unmatched option."""
    n, m = cost.shape
    if not n or not m:
        return {}
    cost = np.column_stack((cost, np.ones((n, n))))
    width = cost.shape[1]
    u, v = np.zeros(n+1), np.zeros(width+1)
    owner = np.zeros(width+1, dtype=int)
    parent = np.zeros_like(owner)
    for row in range(1, n+1):
        owner[0] = row
        best = np.full(width+1, np.inf)
        seen = np.zeros(width+1, dtype=bool)
        col = 0
        while owner[col]:
            seen[col] = True
            i = owner[col]
            free = np.flatnonzero(~seen)
            distances = cost[i-1, free-1] - u[i] - v[free]
            better = distances < best[free]
            parent[free[better]] = col
            best[free[better]] = distances[better]
            col = free[np.argmin(best[free])]
            delta = best[col]
            u[owner[seen]] += delta
            v[seen] -= delta
            best[free] -= delta
        while col:
            prev = parent[col]
            owner[col] = owner[prev]
            col = prev
    return {int(owner[j]-1): j-1 for j in range(1, m+1)
            if owner[j] and cost[owner[j]-1, j-1] < 1}


@dataclass
class _Track:
    id: int
    last: Observation
    seen_at: float
    state: np.ndarray
    cov: np.ndarray
    hits: int = 1
    trail: list = field(default_factory=list)
    cover: tuple | None = None
    partial_run: int = 0
    times: list = field(default_factory=list)

    def entering(self, overlays, cfg):
        # Extend only when a known species is already moving INTO a verified
        # overlay. Losing a stationary detection near a HUD edge is insufficient.
        x, y = self.last.feet
        y = (y + self.last.box[1])/2
        vx, vy = self.state[2:]
        if self.hits < 3 or self.last.species == "mob" or abs(vx) <= abs(vy):
            return None
        for rect in overlays:
            l, t, r, b = rect
            edge = l if vx > 0 else r
            if (t <= y <= b and abs(x-edge) <= cfg.jitter_px
                    and abs(vx)*cfg.overlay_memory_sec >= r-l):
                return rect
        return None

    def under_cover(self, overlays, cfg):
        if self.cover is None or self.cover not in overlays:
            return False
        l, t, r, b = self.cover
        x, feet = self.state[:2]
        y = feet - (self.last.box[3]-self.last.box[1])/2
        return l-cfg.jitter_px <= x <= r+cfg.jitter_px and t <= y <= b

    def predict(self, dt, cfg):
        transition = np.eye(4)
        transition[:2, 2:] = np.eye(2)*dt
        noise = np.vstack((np.eye(2)*dt/2, np.eye(2)))
        self.state = transition @ self.state
        self.cov = (transition @ self.cov @ transition.T
                    + noise @ noise.T * cfg.speed_px_sec**2 * dt)

    def cost(self, obs, now, cfg):
        if self.last.species != obs.species:
            return np.inf
        age = now-self.seen_at
        # Horizontal displacement and vertical platform separation have distinct gates.
        dx, dy = abs(obs.feet - self.state[:2])
        x_gate = cfg.jitter_px + cfg.speed_px_sec*age
        y_gate = cfg.level_px + cfg.speed_px_sec*age
        if age > cfg.memory_sec and not self.cover:
            # Partial matches do not expand the normal association gate.
            x_gate, y_gate = cfg.jitter_px, cfg.level_px
        elif age > cfg.memory_sec:
            # A long-hidden object must emerge near the opposite edge and
            # its time-predicted position. Do not widen the gate with time.
            l, _, r, _ = self.cover
            exit_x = r if self.state[2] > 0 else l
            x_gate, y_gate = 2*cfg.jitter_px, cfg.level_px
            if abs(obs.feet[0]-exit_x) > x_gate:
                return np.inf
        if dx > x_gate or dy > y_gate:
            return np.inf
        return float(0.55*dx/x_gate + 0.35*dy/y_gate + 0.05*(1-obs.score)
                     + (0.04 if self.hits == 1 else 0))

    def update(self, obs, now, cfg):
        # Constant-velocity Kalman filter. Anchor at the feet to tolerate pose changes.
        innovation = self.cov[:2, :2] + np.eye(2)*(cfg.jitter_px/3)**2
        gain = np.linalg.solve(innovation, self.cov[:2, :]).T
        self.state += gain @ (obs.feet-self.state[:2])
        self.state[2:] = np.clip(self.state[2:], -cfg.speed_px_sec, cfg.speed_px_sec)
        self.cov -= gain @ self.cov[:2, :]
        self.hits += 1
        self.last, self.seen_at = obs, now


def _overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _support(tracks, weak, direct, cfg):
    """Reject ambiguous support and evidence that may belong to a visible neighbor."""
    supported = {}
    for obs in weak:
        if not cfg.partial_fraction <= obs.score < 1 or any(_overlaps(obs.box, d.box) for d in direct):
            continue
        candidates = [t for t in tracks if t.last.species == obs.species
                      and abs(t.state[0]-obs.feet[0]) <= cfg.jitter_px
                      and abs(t.state[1]-obs.feet[1]) <= cfg.level_px]
        if len(candidates) == 1 and candidates[0].hits >= 2:
            key = candidates[0].id
            supported[key] = obs if key not in supported else None
    return {key: item for key, item in supported.items() if item is not None}


class SceneTracker:
    """Track IDs are scoped to this stream. Predicted boxes never become observations."""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.tracks = []
        self.next_id = 1
        self.previous = None

    def step(self, seq, at, observations, *, reset=False, overlays=(), weak=()):
        if not isfinite(at) or seq < 0:
            raise ValueError("Invalid observation clock")
        dt = 0.
        if self.previous:
            prev_seq, prev_at = self.previous
            dt = at-prev_at
            if seq <= prev_seq or dt <= 0:
                raise ValueError("Out of order observation")
            reset = reset or dt > self.cfg.max_gap_sec
        self.previous = seq, at
        if reset:
            self.tracks.clear()
        cfg = self.cfg
        active = []
        for track in self.tracks:
            track.predict(dt, cfg)
            if not track.under_cover(overlays, cfg):
                track.cover = None
            lifetime = cfg.overlay_memory_sec if track.cover else cfg.memory_sec
            if track.partial_run >= 2 and not track.cover:
                lifetime = cfg.partial_memory_sec
            if at-track.seen_at <= lifetime:
                active.append(track)
        supported = _support(active, weak, observations, cfg)
        costs = np.empty((len(active), len(observations)))
        for i, track in enumerate(active):
            for j, obs in enumerate(observations):
                costs[i, j] = track.cost(obs, at, cfg)
        # Ambiguous exits start new tracks rather than stealing an existing ID.
        allowed = np.isfinite(costs)
        for i, track in enumerate(active):
            if at-track.seen_at > cfg.memory_sec:
                if allowed[i].sum() != 1 or allowed[:, allowed[i]].sum() > 1:
                    costs[i, :] = np.inf
        matches = assign(costs)
        recovered = []
        self.tracks = []
        for i, track in enumerate(active):
            if i in matches:
                if track.seen_at < at-dt-1e-6:
                    recovered.append(track.id)
                track.update(observations[matches[i]], at, cfg)
                track.cover = track.entering(overlays, cfg)
                track.partial_run = 0
            elif track.hits < 2:
                continue
            elif not track.cover:
                track.partial_run = track.partial_run+1 if track.id in supported else 0
                if at-track.seen_at > cfg.memory_sec and track.partial_run < 2:
                    continue
            self.tracks.append(track)
        used = set(matches.values())
        for j, obs in enumerate(observations):
            if j not in used:
                self.tracks.append(_Track(self.next_id, obs, at, np.r_[obs.feet, 0., 0.],
                                          np.diag([cfg.jitter_px**2]*2 + [cfg.speed_px_sec**2]*2)))
                self.next_id += 1

        views = []
        for track in self.tracks:
            age = at-track.seen_at
            box = list(track.last.box)
            state = "visible" if track.hits >= 2 else "tentative"
            if age:
                dx, dy = np.rint(track.state[:2] - track.last.feet).astype(int).tolist()
                box = [v+d for v, d in zip(box, [dx, dy, dx, dy])]
                state = "occluded" if any(_overlaps(box, o.box) for o in observations) else "predicted"
                if track.cover:
                    state = "masked"
                elif track.partial_run >= 2:
                    # Localize the tentative extent only. Do not update velocity, trail or clock.
                    state = "partial"
                    box = list(supported[track.id].box)
            else:
                track.trail.append(track.last.feet.round().astype(int).tolist())
                track.trail = track.trail[-12:]
                track.times = (track.times + [at])[-len(track.trail):]
            # Heuristic evidence strength, not a calibrated probability.
            lifetime = cfg.overlay_memory_sec if track.cover else cfg.memory_sec
            if state == "partial":
                lifetime = cfg.partial_memory_sec
            strength = track.last.score * min(1, track.hits/2) * max(0, 1-age/lifetime)
            if state == "partial":
                strength = min(strength, supported[track.id].score)
            views.append(dict(id=track.id, species=track.last.species, box=box,
                              state=state, observed=not age, age=round(age, 4),
                              strength=round(strength, 3), velocity=track.state[2:].round(2).tolist(),
                              trail=list(track.trail), times=list(track.times)))
        # Bands are apparent foot heights, not verified terrain or platform IDs.
        bands = []
        for view in sorted(views, key=lambda v: v["box"][3]):
            y = view["box"][3]
            if not bands or y-bands[-1]["y"] > cfg.level_px:
                bands.append(dict(y=y, observed=[], inferred=[]))
            bands[-1]["observed" if view["observed"] else "inferred"].append(view["id"])
            view["band"] = len(bands)
        return dict(tracks=views, bands=bands, recovered=recovered, reset=reset)
