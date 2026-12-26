"""Causal, offline-only choices from V0.6 frames. No input or application imports."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Policy:
    cooldown: float
    deadzone: float
    grace: float
    gap: float
    reach: float
    margin: float
    step_px: float

    @classmethod
    def from_profile(cls, profile, report):
        combat = profile["combat"]
        local = profile["navigation"]["local_target"]
        scene = profile["vision"]["detection"]["scene"]
        if report["version"] != "0.6" or report["profile"] != profile["profile_name"]:
            raise ValueError("Expected a matching V0.6 profile")
        geometry = dict(reach=combat["attack_reach_x"], up=combat["attack_reach_up"],
                        down=combat["attack_reach_down"], floor_tolerance=local["floor_tolerance_px"],
                        feet_offset=local["feet_offset_px"])
        if any(report["density_settings"][k] != v for k, v in geometry.items()):
            raise ValueError("Replay reach differs from profile")
        return cls(combat["attack_cooldown_sec"], combat["facing_deadzone_px"],
                   local["max_age_sec"], scene["max_gap_sec"], geometry["reach"],
                   profile["navigation"]["local_patrol"]["edge_margin_px"]
                   * profile["vision"]["camera"]["pixels_per_minimap_px"], local["match_distance_px"])

    def __post_init__(self):
        if not all(isfinite(v) and v > 0 for v in vars(self).values()) or self.deadzone >= self.reach:
            raise ValueError("Invalid policy parameters")


class ScenePolicy:
    def __init__(self, settings):
        self.cfg = settings
        self.previous = None
        self.ready = float("-inf")
        self.clear()

    def clear(self):
        self.side = self.pending = None
        self.last_seen = float("-inf")
        self.recent = []

    def step(self, frame, stream):
        cfg = self.cfg
        now, seq = frame["captured"], frame["seq"]
        if not isfinite(now) or (self.previous and (seq <= self.previous[0] or now <= self.previous[1])):
            raise ValueError("Expected strictly ordered observations")
        gap = self.previous and (seq != self.previous[0]+1 or now-self.previous[1] > cfg.gap)
        self.previous = seq, now
        ref = frame["reference"]
        density = frame["streams"][stream]["density"]
        player = frame["player"]
        if (gap or not frame["registered"] or frame["view"] == "uncertain" or not ref
                or density["platform"] is None or player["state"] not in ("still", "moving")
                or not player["screen"] or not ref["left"] < ref["x"] < ref["right"]):
            self.clear()
            return dict(action="pause", reason="gap" if gap else "unavailable",
                        side=None, target_dx=None, eligible=False)

        # Current evidence alone can authorize a strike. Direction is requested,
        # never assumed to have been executed by the recorded character.
        nearby = []
        direct = []
        for p in density["projections"]:
            dx = p["x"] - ref["x"]
            if not (p.get("height_ok") and ref["left"] <= p["x"] <= ref["right"]):
                continue
            if abs(dx) <= cfg.reach:
                nearby.append(p)
            if p["observed"] and p["confirmed"] and abs(dx) > cfg.deadzone:
                direct.append(dx)
        hits = [dx for dx in direct if abs(dx) <= cfg.reach - cfg.deadzone]
        # A brief disappearance may veto a reversal, never authorize an
        # attack or a step toward the unobserved position.
        self.recent = [(at, d) for at, d in self.recent if now-at < cfg.grace]
        self.recent.extend((now, d) for d in direct)
        if any(p["observed"] for p in nearby):
            self.last_seen = now

        def result(action, reason, dx=None):
            side = None if dx is None else ("left" if dx < 0 else "right")
            return dict(action=action, reason=reason, side=side, target_dx=dx, eligible=bool(hits))

        if hits:
            self.pending = None
            aim = min(hits, key=lambda d: (self.side != ("left" if d < 0 else "right"), abs(d)))
            if now < self.ready:
                return result("wait", "cooldown", aim)
            self.ready = now + cfg.cooldown
            self.side = "left" if aim < 0 else "right"
            return result("attack", "direct", aim)

        if any(p["observed"] for p in nearby) or now-self.last_seen < cfg.grace or not direct:
            self.pending = None
            return result("wait", "unconfirmed" if nearby else "grace" if direct else "empty")

        # Discount at most one extra nearby target. Distant crowds cannot
        # outweigh a much shorter approach or cause repeated turn commands.
        choices = []
        for side, sign in (("left", -1), ("right", 1)):
            distances = sorted(d*sign for d in direct if d*sign > 0)
            if not distances:
                continue
            nearest = distances[0]
            group = len(distances) > 1 and distances[1]-nearest <= cfg.reach
            vx = player["velocity"][0] if player["velocity"] else 0
            # Prefer continuing a walk over reversing for a marginally closer target.
            cost = nearest - cfg.step_px * (int(group) + int(sign*vx > 0))
            choices.append((cost, nearest, side, nearest*sign))
        _, distance, side, dx = min(choices)
        if any(at < now and d*dx < 0 and abs(d) + cfg.step_px < distance
               for at, d in self.recent):
            self.pending = None
            return result("wait", "grace")
        edge = ref["x"]-ref["left"] if side == "left" else ref["right"]-ref["x"]
        if edge <= cfg.margin or distance-cfg.reach > edge-cfg.margin:
            self.pending = None
            return result("wait", "edge")
        if self.pending != side:
            self.pending = side
            return result("wait", "confirm_direction", dx)
        self.side = side
        return result(side, "approach", dx)


def simulate(report, profile, stream):
    policy = ScenePolicy(Policy.from_profile(profile, report))
    timer = gated = float("-inf")
    rows = []
    for index, frame in enumerate(report["frames"], 1):
        now = frame["captured"]
        choice = policy.step(frame, stream)
        periodic = now >= timer
        on_floor = now >= gated and choice["action"] != "pause"
        if periodic:
            timer = now + policy.cfg.cooldown
        if on_floor:
            gated = now + policy.cfg.cooldown
        rows.append(dict(frame=index, seconds=round(now-report["frames"][0]["captured"], 4),
                         timer=periodic, platform_timer=on_floor, **choice))
    return rows
