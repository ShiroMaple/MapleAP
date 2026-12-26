"""Horizontal exploration within a continuously supported platform."""
from math import isfinite

import yaml

from src.decision.v09 import ROOT, Search, command


def settings(profile):
    name = profile["profile_name"]
    path = ROOT / "config/profiles" / name / "v111.yaml"
    if not path.is_file():
        raise ValueError(f"Missing exploration calibration for {name}")
    data = yaml.safe_load(path.read_text())
    if data["profile"] != name:
        raise ValueError("Wrong exploration profile")
    cfg = data["exploration"]
    for key in ("edge_lead_px", "edge_frames", "revisit_sec", "stalled_sec",
                "min_progress_px", "max_leg_sec", "floor_slop_px"):
        if not isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"Invalid exploration setting: {key}")
    if type(cfg["edge_frames"]) is not int or cfg["stalled_sec"] >= cfg["max_leg_sec"]:
        raise ValueError("Invalid exploration timing")
    return cfg


class HorizontalPatrol:
    def __init__(self, cfg, profile, policy, options, *, executing=True):
        self.executing = executing
        self.options = options
        self.buffer = policy.margin + options["edge_lead_px"]
        self.level = self.direction = self.fault = None
        self.left = self.right = None
        self.visited = set()
        self.rest_until = None
        self.reset()

    def reset(self):
        """Cancel pending observations, preserving the sweep across combat."""
        self.edge_frames = 0
        self.leg = None

    def step(self, row, at, offset, scan):
        ref = row.get("platform")
        c = self.options
        if not ref or row["action"] == "pause":
            self.reset()
            return
        feet = ref["feet"] - offset[1]
        if self.level is None:
            self.level = feet
        if abs(feet - self.level) > c["floor_slop_px"]:
            self.fault = "platform_changed"
            row.update(command("pause", self.fault))
            return
        x = ref["x"]
        world = x - offset[0]
        room = {"left": x-ref["left"], "right": ref["right"]-x}
        self.left = min(self.left, world) if self.left is not None else world
        self.right = max(self.right, world) if self.right is not None else world
        row["explored"] = [self.left, self.right]
        if not self._patrol_ready(row, at, offset, scan):
            self.leg = None
            self.edge_frames = 0
            if row["action"] in room and room[row["action"]] <= self.buffer:
                row.update(command("pause", "edge_guard"))
            return
        if self.direction is None:
            self.direction = max(room, key=room.get)
        side = self.direction
        # A temporarily truncated support can make both sides look blocked.
        # Never infer complete coverage from an interval too narrow to traverse.
        if max(room.values()) <= self.buffer:
            self.leg = None
            self.edge_frames = 0
            row.update(command("pause", "narrow_support"))
            return
        if room[side] <= self.buffer:
            self.leg = None
            self.edge_frames += 1
            row.update(command("pause", "edge_guard"))
            if self.edge_frames >= c["edge_frames"]:
                self.edge_frames = 0
                self._visual_edge(row, side, at)
            return
        self.edge_frames = 0
        if self.leg is None:
            self.leg = self.progress_at = at
            self.anchor = world
        advance = (world-self.anchor) * (1 if side == "right" else -1)
        if advance >= c["min_progress_px"]:
            self.progress_at, self.anchor = at, world
        if self.executing and self._stalled(at):
            self.fault = "exploration_stalled"
            row.update(command("pause", self.fault))
            return
        row.update(command(side, "explore", side))

    def _visual_edge(self, row, side, at):
        self.visited.add(side)
        self.direction = "right" if side == "left" else "left"
        row["edge_reached"] = side
        self._on_edge(at)

    def _stalled(self, at):
        return (at-self.progress_at >= self.options["stalled_sec"] or
                at-self.leg >= self.options["max_leg_sec"])

    def _patrol_ready(self, row, at, offset, scan):
        return row["reason"] == "empty" and row["action"] == "wait"

    def _on_edge(self, at):
        pass


class Explore(HorizontalPatrol):
    """V0.11.1–V0.13.2 timed search policy."""

    def __init__(self, cfg, profile, policy, options, *, executing=True):
        # Retain the calibrated distant scanner and its confirmation votes only.
        self.scan = Search(cfg, profile, policy)
        self.scan.cfg = dict(self.scan.cfg, patrol_timeout=0)
        super().__init__(cfg, profile, policy, options, executing=executing)

    def reset(self):
        self.scan.reset()
        super().reset()

    def _on_edge(self, at):
        if len(self.visited) == 2:
            self.rest_until = at + self.options["revisit_sec"]

    def _patrol_ready(self, row, at, offset, scan):
        self.scan.step(row, at, offset, scan)
        if row["reason"] != "empty" or self.scan.goal is not None:
            return False
        if self.scan.start is None or at-self.scan.start < self.scan.cfg["patrol_delay"]:
            return False
        if self.rest_until is not None:
            if at < self.rest_until:
                row.update(command("wait", "covered"))
                return False
            self.rest_until = None
            # Keep the current end marked. Recheck only once per cooldown.
            self.visited.discard(self.direction)
        return True
