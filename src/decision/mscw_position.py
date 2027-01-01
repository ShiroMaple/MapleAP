"""Feed MSCW measurements into the shared tracker, in one map space per run."""
from __future__ import annotations

from src.decision.minimap_scroll import TerrainReference
from src.decision.patrol_bounds import MinimapReader
from src.decision.position_fusion import PositionFusion
from src.vision.player_identity import identity_ink
from src.vision.position_observation import PositionVision


class MscwPosition(PositionFusion):
    def __init__(self, profile, stationary):
        super().__init__(profile["vision"]["camera"]["pixels_per_minimap_px"],
                         stationary=stationary, vision=PositionVision.mscw(profile))
        self.profile = profile
        self.reader = self.reference = self.terrain = self.ink = None

    def _identity(self, frame, plate):
        ink = identity_ink(frame, self.profile)
        if self.ink is None and plate is not None:
            self.ink = ink
        return bool(ink and ink == self.ink)

    def prepare_reader(self, home):
        self.reader = home.anchor.reader if home else MinimapReader(self.profile["profile_name"])

    def native(self, frame, at, plate, *, home=None, stationary=False, pose=False):
        # Stationary mode has no BoundedPatrol. Track the startup map even
        # when the optional return to origin is disabled.
        anchor = home.anchor if home is not None else None
        if self.reader is None:
            self.prepare_reader(home)
        if anchor and anchor.sample is not None and self.reference is not anchor.sample:
            self.reference, self.terrain = anchor.sample, anchor.terrain
        sample = self.reader.read(frame)
        self.sample, self.trace = sample, None
        if self.reference is None and sample is not None:
            self.reference = sample
            cfg = self.profile["vision"]["minimap"].get("horizontal_scroll")
            self.terrain = TerrainReference.capture(sample, cfg)
        same, marker, blocked = None, None, False
        if sample is not None:
            same = bool(self.reader.same_map(self.reference, sample))
            if same:
                x, y = sample.xy
                if self.terrain:
                    self.trace = self.terrain.align(sample)
                    x = self.trace["corrected_x"]
                    blocked = x is None
                if x is not None:
                    marker = x, y
        elif self.reference is not None:
            same = self.reader.header_matches(frame, self.reference)
        return self.observe(at, screen=plate, marker=marker, same_map=same, frame=frame,
                            blocked=blocked, identity=self._identity(frame, plate),
                            visual=stationary, space=id(self.reference), pose=pose)

    def bounded(self, pipe, frame, at, row, bounds, evidence):
        # BoundedPatrol already registered the dot against terrain, including
        # two-axis atlas corrections. Do not read a second, raw coordinate.
        visible = evidence.xy is not None and evidence.status != "map_mismatch"
        same = True if visible else None
        if evidence.status == "map_mismatch":
            same = False
        elif evidence.reason == "minimap_lost":
            if bounds.registered:
                same = bounds.reader.visible_title(frame)
            elif hasattr(bounds.reader, "header_matches"):
                same = bounds.reader.header_matches(frame, bounds.sample)
        plate = None if row.get("head_only") or row.get("local_reacquired") else row.get("position")
        good = ((row.get("camera") or {}).get("view") in ("stable", "shift")
                and not row.get("camera_rebuilding") and not row.get("travel"))
        return self.observe(at, screen=plate, marker=evidence.xy if visible else None,
                            same_map=same, identity=self._identity(frame, plate),
                            space=id(bounds), offset=getattr(pipe.scene, "offset", None),
                            blocked=evidence.status == "terrain_uncertain" and evidence.reason != "minimap_lost",
                            project=good, pose=row.get("facing") in ("left", "right"))

    def transfer(self, frame, at, row, pair, sample):
        """Do not carry a projected coordinate across a ladder or a drop."""
        plate = None if row.get("head_only") or row.get("local_reacquired") else row.get("position")
        same = None
        if sample is not None:
            same = bool(pair.reader.same_map(pair.sample, sample))
        elif getattr(pair.reader, "is_route_map", False) is True:
            same = pair.reader.visible_title(frame)
        elif hasattr(pair.reader, "header_matches"):
            same = pair.reader.header_matches(frame, pair.sample)
        return self.observe(at, screen=plate, marker=sample.xy if sample else None,
                            same_map=same, space=id(pair), project=False,
                            identity=self._identity(frame, plate), pose=row.get("facing") in ("left", "right"))
