"""Attack geometry is independent of the support used for navigation."""
from src.decision.attack_strategy import ConeAttackRange, resolve_attack_range
from src.decision.throw_cone import ThrowCone
from src.decision.shot_feedback import ShotFeedback
from src.scene.surface import Surface
from src.decision.v126 import CrowdPolicy


class ThrowPolicy(CrowdPolicy):
    def __init__(self, previous, options, density, plate_offset, jumping, events=None):
        super().__init__(previous.cfg, previous.tracker, previous.tolerance, previous.bars,
                         previous.strikes, labels=previous.labels, similarity=previous.similarity)
        self.cone = ThrowCone(options)
        self.plate_offset = plate_offset
        self.origin_offset = density.feet_offset + plate_offset
        self.jumping = jumping
        self.shots = []
        self.last_target = float("-inf")
        self.stationary = options["stationary_without_support"]

        self.terrain = options.get("trajectory")
        apex = float(self.terrain["apex_lift_px"]) if self.terrain and "apex_lift_px" in self.terrain else 0.0
        self.attack_range = ConeAttackRange(
            self.cone,
            reach=float(self.cfg.reach),
            deadzone=float(self.cfg.deadzone),
            plate_offset=float(plate_offset),
            feet_offset=float(density.feet_offset),
            apex_lift_px=apex,
            vertical_padding=int(options.get("search_padding_px", 0)),
        )
        self.surface = None
        self.seen = float("-inf")
        self.upper_sightings = []
        self.frame_time = float("-inf")
        self.feedback = ShotFeedback(self.terrain, events, self.bars)
        self.reset_shots()

    def reset_shots(self):
        self.modes = {}
        self.rejected = []
        self.reposition = None

    def _range(self):
        self.attack_range = resolve_attack_range(self)
        return self.attack_range

    def upper_step(self, point, origin, feet):
        # A short local support span need not reach the monster's platform.
        # Require both the target centre and feet to rise, so a tall mob alone
        # does not trigger an apex shot.
        c = self.terrain
        if not self.jumping or not c or "step_rise_px" not in c:
            return False
        rise = c["step_rise_px"]
        return (self._range().allows_floor(feet, point["feet"])
                and origin - point["center_y"] >= rise and feet - point["feet"] >= rise)

    def terrain_mode(self, point, species, dx, dy, offset, grounded, upper=False):
        c = self.terrain
        rng = self._range()
        tx = point["x"]-offset[0]
        ty = point["center_y"]-offset[1]
        feet = point["feet"]-offset[1]
        surface = self.surface
        lift = c["apex_lift_px"] if grounded and self.jumping else 0
        mode = "normal"
        if surface:
            mode = surface.classify(tx-dx, ty-dy, tx, ty, c["clearance_px"], lift)
        if upper and lift and mode == "normal" and rng.contains(dx, dy+lift):
            mode = "high"
        attempt = self.feedback.near(species, tx, feet)
        if (attempt and attempt.mode == "high" and lift and dy < 0 and mode == "normal"):
            mode = "high"
        if attempt and attempt.misses >= c["misses"] and mode != "buried":
            if (attempt.mode == "normal" and lift and dy < 0 and surface
                    and surface.height(tx) is not None and surface.height(tx-dx) is not None
                    and surface.height(tx) < surface.height(tx-dx) and mode != "blocked"):
                mode = "high"
            else:
                mode = "retry_later"
        if mode == "high" and not rng.contains(dx, dy+lift):
            mode = "blocked"
        if mode not in ("normal", "high"):
            self.rejected.append((species, dx, dy, mode))
            if grounded and mode != "buried" and surface and surface.height(tx) is not None:
                self.reposition = "left" if dx < 0 else "right"
            return False
        if upper and mode == "high":
            self.upper_sightings.append((self.frame_time, species, tx, ty))
        self.modes[dx, dy] = (mode, (species, tx, feet), point["x"], point["feet"])
        return True

    def step(self, frame, stream):
        self.reset_shots()
        self.shots = []
        ref, pos = frame["reference"], frame["player"]["screen"]
        now = self.frame_time = frame["captured"]
        if self.terrain:
            self.upper_sightings = [s for s in self.upper_sightings
                                    if 0 <= now - s[0] <= self.terrain["surface_memory_sec"]]
        gap = self.previous and (frame["seq"] != self.previous[0]+1 or now-self.previous[1] > self.cfg.gap)
        if not pos or gap or not frame["registered"] or frame["view"] == "uncertain":
            self.last_target = float("-inf")
            if gap or not frame["registered"] or frame["view"] == "uncertain":
                self.surface = None
                self.feedback.attempts.clear()
                self.upper_sightings.clear()
            return super().step(frame, stream)

        source = frame["streams"][stream]
        points = source["density"]["projections"]
        rng = self._range()
        x, y = pos
        reachable = [p for p in points if rng.allows_floor(y - self.plate_offset, p["feet"])]
        if len(reachable) != len(points):
            points = reachable
            data = dict(source, density=dict(source["density"], projections=points))
            frame = dict(frame, streams={stream: data})
        origin = y-self.origin_offset
        current = {((a+c)/2, d): h["species"] for h in source["direct"] for a,b,c,d in [h["box"]]}
        offset = frame["offset"]
        if self.terrain:
            shape = getattr(getattr(self, "support", None), "surface", None)
            if shape:
                self.surface = Surface(*shape)
                self.seen = now
            elif now-self.seen > self.terrain["surface_memory_sec"]:
                self.surface = None
            if ref and (not self.surface or not self.surface.rise):
                # Only extrapolate a flat surface inside the measured span.
                l, r = ref["left"]-offset[0], ref["right"]-offset[0]
                self.surface = Surface(l, r, l, r, ref["feet"]-offset[1], 0)
                self.seen = now
            self.feedback.update(now, self.image, offset, current)
        candidates = rng.targets(points, x, origin, jumping=self.jumping and bool(ref))
        feet = y - self.plate_offset
        if ref and self.jumping and self.terrain and "step_rise_px" in self.terrain:
            # Nearby upper targets can be outside the low throw cone entirely.
            apex = origin - self.terrain["apex_lift_px"]
            seen = {id(p) for p in candidates}
            candidates.extend(p for p in rng.targets(points, x, apex)
                if id(p) not in seen and self.upper_step(p, origin, feet))
            candidates.sort(key=lambda p: abs(p["x"] - x))
        for p in candidates:
            species = current.get((p["x"], p["feet"]))
            if species and (not self.terrain or self.terrain_mode(
                    p, species, p["x"]-x, p["center_y"]-origin, offset, bool(ref),
                    upper=self.upper_step(p, origin, feet))):
                self.shots.append((p["x"]-x, p["center_y"]-origin, species))
        if self.shots:
            self.last_target = now
        if ref and self.shots:
            # Only the combat policy sees this copy. No movement can use the
            # widened interval and only fresh, confirmed hits are included.
            allowed = {(dx, dy) for dx, dy, _ in self.shots}
            targets = [dict(p, height_ok=True) for p in points
                       if (p["x"]-x, p["center_y"]-origin) in allowed and p["confirmed"] and p["observed"]]
            combat = dict(ref, left=min(ref["left"], *(p["x"] for p in targets)),
                          right=max(ref["right"], *(p["x"] for p in targets)))
            data = dict(source, density=dict(source["density"], projections=targets))
            frame = dict(frame, reference=combat, streams={stream: data})
        elif ref and self.rejected:
            # Do not let the legacy same-floor path reselect an excluded target.
            rejected = {(dx, dy) for _, dx, dy, _ in self.rejected}
            remaining = [p for p in points if (p["x"]-x, p["center_y"]-origin) not in rejected]
            data = dict(source, density=dict(source["density"], projections=remaining))
            frame = dict(frame, streams={stream: data})
        choice = super().step(frame, stream)
        if choice["reason"] == "empty" and now-self.last_target <= self.cfg.grace:
            choice["reason"] = "recheck_target"
        elif (choice["reason"] == "empty" and self.reposition and ref
              and abs(ref[self.reposition]-x) > self.cfg.margin):
            choice.update(action=self.reposition, side=self.reposition, reason="reposition")
        return choice

    def ground_path(self, row, offset, captured):
        """Only a fully observed ground ray can replace an authorized low arc."""
        ref, pos = row.get("platform"), row.get("position")
        dx, dy = row.get("target_dx"), row.get("target_dy")
        if (not ref or not pos or dx is None or dy is None or self.frame_time != captured
                or not self.terrain or not self.surface or self.seen != captured):
            return "unknown"
        if not self._range().in_range(dx, dy):
            return "cone"
        x, y = pos[0] - offset[0], pos[1] - self.origin_offset - offset[1]
        if self.surface.height(x) is None or self.surface.height(x + dx) is None:
            return "unknown"
        if not self.surface.clear(x, y, x + dx, y + dy, self.terrain["clearance_px"]):
            return "blocked"
        return "clear"

    def obstructed_fallback(self, row, offset, now):
        """A lost observation cannot turn a known upper shot into a flat shot."""
        if (not self.upper_sightings or not row.get("stationary") or not row.get("position")
                or row.get("action") != "attack" or row.get("supply") or row.get("travel")
                or row.get("target_dx") is None or row.get("target_dy") is None
                or row["target_dy"] > -self.terrain["step_rise_px"]):
            return False
        x = row["position"][0] + row["target_dx"] - offset[0]
        y = row["position"][1] - self.origin_offset + row["target_dy"] - offset[1]
        return any(0 <= now - at <= self.terrain["surface_memory_sec"]
                   and name == row.get("target_species")
                   and abs(x - tx) <= self.terrain["region_px"]
                   and abs(y - ty) <= self.terrain["floor_slop"]
                   for at, name, tx, ty in self.upper_sightings)

    def local_apex(self, row, direct=(), offset=(0, 0)):
        """Reuse a confirmed direct shot for this exact target, never a prediction."""
        if (not row.get("platform") or row.get("head_only") or not self.jumping
                or row.get("inference", {}).get("evidence") != "direct"):
            return
        dx = row.get("target_dx")
        if dx is None:
            return
        # Local tracking can acquire the current sprite before the density
        # projection is confirmed. Require an exact box on this same frame.
        pos = row.get("position")
        species = row.get("target_species")
        rng = self._range()
        if pos and self.terrain and rng.in_horizontal(dx):
            origin = pos[1] - self.origin_offset
            for hit in direct:
                if hit.get("species") != species:
                    continue
                l, top, r, bottom = hit["box"]
                x, cy = (l + r) / 2, (top + bottom) / 2
                dy = cy - origin
                if x - pos[0] != dx or dy != row.get("target_dy"):
                    continue
                point = dict(x=x, center_y=cy, feet=bottom)
                if (self.upper_step(point, origin, pos[1] - self.plate_offset)
                        and rng.contains(dx, dy + self.terrain["apex_lift_px"])
                        and (dx, dy) not in self.modes):
                    self.terrain_mode(point, species, dx, dy, offset, True, upper=True)
                break
        for (sx, sy), (mode, aim, x, feet) in self.modes.items():
            if mode == "high" and sx == dx and sy == row.get("target_dy") and aim[0] == species:
                row.update(throw_mode=mode, aim=aim, target_dy=sy, stationary=False,
                           target_hp=self.feedback.health(self.image, x, feet))
                return

    def prioritize(self, row, at):
        if row.get("travel") or row.get("phase") != "combat":
            return
        if self.rejected:
            row["excluded"] = self.rejected
        facing = row.get("facing")
        shots = [s for s in self.shots if facing == ("left" if s[0] < 0 else "right")]
        if (self.stationary and not row.get("platform") and row.get("reason") == "await_support"
                and shots and not row.get("head_only")):
            row.update(action="attack", reason="stationary", eligible=True, side=facing,
                       target_dx=shots[0][0], stationary=True)
        if row.get("eligible"):
            for dx, dy, species in self.shots:
                if dx == row.get("target_dx"):
                    row.update(target_species=species, target_dy=dy, combat_lock=True)
                    if (dx, dy) in self.modes:
                        mode, aim, x, feet = self.modes[dx, dy]
                        row.update(throw_mode=mode, aim=aim, target_hp=self.feedback.health(self.image, x, feet))
                    row["visible_side"] = sorted({s[2] for s in shots})
                    break
        if at-self.last_target <= self.cfg.grace:
            row["combat_lock"] = True
