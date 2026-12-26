"""V0.10 runtime: combat supply, warmup, active-species probe, and same-rope floor switch.

Builds on frozen V0.9 modules without modifying any V0.5-V0.9 frozen files.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import replace
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import yaml

from src.decision.rope_trip import Rope, RopeVision, Trip
from src.decision.v09 import Pose, Executor, Pipeline, ROOT, command
from src.vision.health import HealthBarReader
from src.vision.potion_stock import PotionStockMonitor


def v10_settings(profile: dict) -> dict:
    name = profile["profile_name"]
    path = ROOT / "config/profiles" / name / "v10.yaml"
    if not path.is_file():
        raise ValueError(f"No V0.10 overlay for {name}")
    cfg = yaml.safe_load(path.read_text())
    if not isinstance(cfg, dict) or cfg.get("profile") != name:
        raise ValueError("Wrong V0.10 calibration profile")
    kb = cfg["keybindings"]
    if "loadout" in profile:
        for key in ("potion_hp", "potion_mp"):
            kb[key] = profile["keybindings"][key]
    hp_key, mp_key = str(kb.get("potion_hp", "")).strip(), str(kb.get("potion_mp", "")).strip()
    if not hp_key or not mp_key or hp_key == mp_key:
        raise ValueError("Invalid V0.10 potion keybindings")
    sup = cfg["supply"]
    if not (0 < float(sup["hp_stop_pct"]) < float(sup["hp_heal_pct"]) < 100):
        raise ValueError("Invalid V0.10 HP thresholds")
    if not (0 < float(sup["mp_heal_pct"]) < 100):
        raise ValueError("Invalid V0.10 MP threshold")
    if float(sup["cooldown_sec"]) <= 0 or float(sup["pulse_sec"]) <= 0:
        raise ValueError("Invalid V0.10 supply timing")
    pr = cfg["probe"]
    if int(pr["full_scan_every"]) < 1 or float(pr["species_ttl_sec"]) <= 0:
        raise ValueError("Invalid V0.10 probe settings")
    wu = cfg["warmup"]
    if int(wu["frames"]) < 0 or float(wu["max_sec"]) <= 0:
        raise ValueError("Invalid V0.10 warmup settings")
    fs = cfg["floor_switch"]
    if (
        float(fs["min_climb_gain_px"]) <= 0
        or float(fs["empty_sec"]) <= 0
        or float(fs["scan_interval"]) <= 0
        or int(fs["max_switches_per_min"]) < 0
        or float(fs["min_combat_after_switch"]) < 0
        or float(fs["depart_fallback_sec"]) <= 0
    ):
        raise ValueError("Invalid V0.10 floor_switch settings")
    fb = cfg["rope_fallback"]
    if not (0 < fb["locked_knot_score"] <= 1 and 0 < fb["tail_score"] <= 1 and 0 < fb["shaft_fraction"] <= 1
            and 0 < fb["shaft_contrast"] <= 255
            and 0 < fb["min_exposed_px"]
            and 0 < fb["hanging_above_feet"] + fb["hanging_below_feet"] < fb["min_height"]
            and 0 <= fb["max_gap_px"] < fb["min_height"] <= fb["expected_height"] <= fb["max_height"]):
        raise ValueError("Invalid rope fallback calibration")
    rt_cfg = cfg["runtime"]
    if float(rt_cfg["max_gap_sec"]) < 0.25:
        raise ValueError("Invalid V0.10 runtime settings")
    pose_cfg = cfg["pose"]
    if not (0 < float(pose_cfg["back_similarity"]) < 1) or float(pose_cfg["back_separation"]) < 0.15:
        raise ValueError("Invalid V0.10 pose settings")
    return cfg


class V10Pose(Pose):
    """Accept second-frame rope-climbing 'back' silhouettes while keeping left/right strict."""

    def __init__(self, cfg, pose_cfg: dict):
        super().__init__(cfg)
        self.back_similarity = float(pose_cfg["back_similarity"])
        self.back_separation = float(pose_cfg["back_separation"])

    def classify(self, crop, scores):
        score, side = scores[-1]
        sep = score - scores[-2][0]
        if side == "back":
            return "back" if score >= self.back_similarity and sep >= self.back_separation else None
        return super().classify(crop, scores)


class ActiveSpeciesProbe:
    """Wrap TemplateProbe to scan recently seen species first and full-scan periodically."""

    def __init__(self, probe, probe_cfg: dict, clock=monotonic):
        self._probe = probe
        self.all_poses = list(probe.poses)
        self.has_candidates = bool(getattr(probe, "candidates", ()))
        self.poses_by_species: dict[str, list] = defaultdict(list)
        for pose in self.all_poses:
            self.poses_by_species[pose[0]].append(pose)
        self.full_scan_every = int(probe_cfg["full_scan_every"])
        self.species_ttl_sec = float(probe_cfg["species_ttl_sec"])
        self._clock = clock
        self.seen_at: dict[str, float] = {}
        self.calls = 0
        self.full_scans = 0
        self.fast_scans = 0

    @property
    def poses(self):
        return self.all_poses

    @property
    def settings(self):
        return self._probe.settings

    @property
    def iou(self):
        return self._probe.iou

    @property
    def identity(self):
        return self._probe.identity

    def detect(self, image):
        # Full scan for distant/departure/floor-switch discovery so new species are never missed.
        self._probe.poses = self.all_poses
        try:
            hits = self._probe.detect(image)
        finally:
            self._probe.poses = self.all_poses
        now = self._clock()
        for item in hits:
            self.seen_at[item["species"]] = now
        return hits

    def detect_with_support(self, image, minimum, **bounds):
        now = self._clock()
        self.calls += 1
        active = {s for s, t in self.seen_at.items() if now - t <= self.species_ttl_sec}
        do_full = (not active) or (self.calls % self.full_scan_every == 0)
        if do_full:
            selected = self.all_poses
            self.full_scans += 1
        else:
            selected = [p for s in active for p in self.poses_by_species.get(s, ())]
            if not selected:
                selected = self.all_poses
                self.full_scans += 1
            else:
                self.fast_scans += 1
        self._probe.poses = selected
        try:
            strong, weak = self._probe.detect_with_support(image, minimum, **bounds)
        finally:
            self._probe.poses = self.all_poses
        for item in strong + weak:
            self.seen_at[item["species"]] = now
        return strong, weak

    def stats(self) -> dict:
        return dict(
            calls=self.calls,
            full_scans=self.full_scans,
            fast_scans=self.fast_scans,
            active_species=sorted(self.seen_at.keys()),
        )


class SupplyGuard:
    """Two-level HP/MP supply logic with cooldowns and confirmed-depletion hard stop."""

    def __init__(self, supply_cfg: dict):
        self.hp_heal_pct = float(supply_cfg["hp_heal_pct"])
        self.hp_stop_pct = float(supply_cfg["hp_stop_pct"])
        self.mp_heal_pct = float(supply_cfg["mp_heal_pct"])
        self.cooldown_sec = float(supply_cfg["cooldown_sec"])
        self.stop_on_depleted = bool(supply_cfg["stop_on_depleted"])
        self.next_hp_at = float("-inf")
        self.next_mp_at = float("-inf")
        self.allow_mp_during_hp_cooldown = supply_cfg.get("allow_mp_during_hp_cooldown", False)
        self.animation = supply_cfg.get("hp_animation")
        self.last_health = None
        self.hp_sent = 0
        self.mp_sent = 0

    def evaluate(self, hp_pct: float | None, mp_pct: float | None, inventory, now: float) -> tuple[str | None, str | None]:
        if hp_pct is None or not 0 < hp_pct <= 100 or hp_pct <= self.hp_stop_pct:
            return "health", None
        # Apply anticipation only to supply timing. The stop uses measured HP.
        threshold = self.hp_heal_pct
        if self.animation and self.last_health and threshold:
            previous, seen = self.last_health
            if (0 < now-seen <= self.animation["max_gap_sec"]
                    and previous-hp_pct >= self.animation["min_drop"]):
                threshold = min(100, threshold+self.animation["anticipate_pct"])
        self.last_health = hp_pct, now
        if hp_pct < threshold:
            if self.stop_on_depleted and inventory is not None and inventory.hp == 0:
                return "hp_potion_depleted", None
            if now >= self.next_hp_at:
                return None, "potion_hp"
            if not self.allow_mp_during_hp_cooldown:
                return None, None
        if mp_pct is not None and 0 <= mp_pct <= 100 and mp_pct < self.mp_heal_pct:
            if self.stop_on_depleted and inventory is not None and inventory.mp == 0:
                return "mp_potion_depleted", None
            if now >= self.next_mp_at:
                return None, "potion_mp"
        return None, None

    def mark_sent(self, kind: str, now: float) -> None:
        if kind == "potion_hp":
            self.next_hp_at = now + self.cooldown_sec
            self.hp_sent += 1
        elif kind == "potion_mp":
            self.next_mp_at = now + self.cooldown_sec
            self.mp_sent += 1

    def stats(self) -> dict:
        return dict(hp_sent=self.hp_sent, mp_sent=self.mp_sent)


class V10RopeVision(RopeVision):
    def __init__(self, cfg, fallback=None):
        super().__init__(cfg)
        if fallback is None:
            fallback = v10_settings({"profile_name": cfg["profile"]})["rope_fallback"]
        self.fb = fallback

    def _continuous(self, evidence):
        indices = np.r_[-1, np.flatnonzero(evidence), len(evidence)]
        return (len(evidence) >= self.fb["min_exposed_px"]
                and evidence.mean() >= self.fb["shaft_fraction"]
                and np.max(np.diff(indices) - 1) <= self.fb["max_gap_px"])

    def _trace(self, gray, frame, support, x, end, hanging_at):
        fb, width = self.fb, self.c["shaft_width"]
        if x < width or x + width > gray.shape[1] or end < fb["min_height"]:
            return None
        shaft = gray[max(0, end - fb["max_height"]):end, x-width:x+width]
        evidence = np.ptp(shaft, axis=1)[::-1] >= fb["shaft_contrast"]
        # Only a confirmed back pose on this axis can occlude part of the shaft.
        # Require independently continuous evidence on BOTH exposed segments.
        depth = None
        if hanging_at and abs(hanging_at[0] - x) <= self.c["align"]:
            depth = end - hanging_at[1]
        heights = range(fb["min_height"], len(evidence) + 1)
        for height in sorted(heights, key=lambda h: abs(h - fb["expected_height"])):
            if depth is not None and 0 < depth < height:
                lo, hi = depth - fb["hanging_below_feet"], depth + fb["hanging_above_feet"]
                if lo <= 0 or not self._continuous(evidence[:lo]) or not self._continuous(evidence[hi:height]):
                    continue
            elif not self._continuous(evidence[:height]):
                continue
            top = end - height
            span = support.span(frame, x, top)
            if span and span[0] < x < span[1]:
                return Rope(x, top, end)
        return None

    def find(self, image, support, hanging_at=None):
        ropes = super().find(image, support, hanging_at)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        c, fb = self.c, self.fb
        scores = np.maximum.reduce([cv2.matchTemplate(gray, tail, cv2.TM_CCOEFF_NORMED)
                                    for tail in self.tails])
        peaks = (scores >= fb["tail_score"]) & (scores == cv2.dilate(scores, None))
        for v, u in sorted(zip(*np.nonzero(peaks)), key=lambda p: -scores[p]):
            x, end = int(u) + c["tail_axis"], int(v) + c["tail_end"]
            nearby = [r for r in ropes if abs(r.x-x) <= c["align"]]
            if any(r.end is not None and abs(r.end-end) <= c["align"] for r in nearby):
                continue
            rope = self._trace(gray, image, support, x, end, hanging_at)
            if rope and not any(abs(r.top-rope.top) <= c["align"] for r in nearby):
                ropes.append(rope)
        return ropes

    def obscured_tail(self, frame, support, rope, x, feet):
        """Tracking only. Require the locked tail inside the avatar and verify the exposed upper shaft."""
        c, fb = self.c, self.fb
        pad = c["align"]
        if (frame is None or rope.end is None or abs(x - rope.x) > pad
                or not feet - fb["hanging_above_feet"] <= rope.end <= feet + fb["hanging_below_feet"]):
            return False
        u, v = rope.x - c["knot_axis"], rope.top - c["knot_floor"]
        h, w = self.knots[0].shape
        if u < pad or v < pad or u+w+pad > frame.shape[1] or v+h+pad > len(frame):
            return False
        patch = cv2.cvtColor(frame[v-pad:v+h+pad, u-pad:u+w+pad], cv2.COLOR_BGR2GRAY)
        matches = (cv2.minMaxLoc(cv2.matchTemplate(patch, knot, cv2.TM_CCOEFF_NORMED))
                   for knot in self.knots)
        _, score, _, (mx, my) = max(matches, key=lambda match: match[1])
        if score < fb["locked_knot_score"]:
            return False
        axis, top = rope.x + mx - pad, rope.top + my - pad
        end = feet - fb["hanging_above_feet"]
        if abs(axis-x) > pad or end-top < fb["min_exposed_px"]:
            return False
        width = c["shaft_width"]
        shaft = cv2.cvtColor(frame[top:end, axis-width:axis+width], cv2.COLOR_BGR2GRAY)
        if not self._continuous(np.ptp(shaft, axis=1) >= fb["shaft_contrast"]):
            return False
        return any(support.span(frame, axis, level) for level in range(top-pad, top+pad+1))

    def destination_excluding(self, pipeline, frame, rope, current_feet):
        """Find a monster-occupied platform directly connected to rope, excluding current_feet."""
        c = self.c
        h = pipeline.cfg["search"]["scan_height"]
        top = max(0, rope.top - h)
        bottom = min(len(frame), rope.top + c["max_drop"])
        hits = pipeline.probe.detect(frame[top:bottom])
        levels = []
        for hit in hits:
            l, _, r, b = hit["box"]
            y = top + b
            if abs(y - rope.top) <= c["align"]:
                y = rope.top
            elif not (
                rope.top < y <= rope.top + c["max_drop"]
                and (rope.end is None or 0 <= y - rope.end <= c["max_grab_gap"])
            ):
                continue
            if abs(y - current_feet) <= 2 * c["align"]:
                continue
            span = pipeline.scene.support.span(frame, rope.x, y)
            if span and span[0] < (l + r) / 2 < span[1]:
                levels.append(y)
        return min(levels, key=lambda y: abs(current_feet - y), default=None)


class V10Trip(Trip):
    """Extend V0.9 Trip with bounded same-rope adjacent-platform switching when empty."""

    def __init__(self, cfg, v10_cfg, start, seconds, depart, park):
        super().__init__(cfg, start, seconds, depart, park)
        self.vision = V10RopeVision(cfg, v10_cfg["rope_fallback"])
        self.fs = v10_cfg["floor_switch"]
        if self.fs["min_climb_gain_px"] <= self.c["align"]:
            raise ValueError("Climb gain overlaps starting platform tolerance")
        self.ever_hung = False
        self.origin_world_feet = None
        self.landing_kind = None
        self.empty_since: float | None = None
        self.last_landed_at = start
        self.next_switch_scan = float("-inf")
        self.next_switch_at = float("-inf")
        self.switch_times: deque[float] = deque()
        self.switch_stage: str | None = None
        self.switch_until: float = float("-inf")
        self.switch_dest: int | None = None
        self.switch_dir: str | None = None
        self.switch_attempts = 0
        self.switch_successes = 0
        self.switch_aborts = 0
        self.switch_locked = None
        self.switch_seen = float("-inf")
        self.switch_jumps = 0
        self.switch_grab_until = float("-inf")
        self.switch_retry_at = float("-inf")
        self.switch_stable = 0
        self.depart_started_at: float | None = None

    def _can_consider_switch(self, at: float) -> bool:
        while self.switch_times and at - self.switch_times[0] > 60.0:
            self.switch_times.popleft()
        return (
            self.phase == "combat"
            and (self.until - at) > self.fs.get("reserve_sec", self.c["timeout"] + 5.0)
            and (at - self.last_landed_at) >= float(self.fs["min_combat_after_switch"])
            and at >= self.next_switch_at
            and len(self.switch_times) < int(self.fs["max_switches_per_min"])
        )

    def _abort_switch_to_combat(self, pipe, row, at: float, reason: str):
        self.phase = "combat"
        self.switch_stage = None
        self.switch_dest = None
        self.switch_dir = None
        self.switch_locked = None
        self.switch_stable = 0
        self.switch_grab_until = float("-inf")
        self.empty_since = None
        self.next_switch_at = at + 10.0
        self.switch_aborts += 1
        pipe.policy.clear()
        pipe.policy.ready = at + self.c["settle_sec"]
        row.update(command("pause", reason), travel=False, phase="combat", valid_until=self.until)

    def _check_landing(self, pipe, row, at, dy):
        ref = row["platform"]
        kind = None
        if ref and row["facing"] in ("left", "right"):
            feet = ref["feet"] - dy
            if self.switch_dir == "up" and self.ever_hung and self.origin_world_feet is not None:
                gain = self.origin_world_feet - feet
                row["climb_gain_px"] = gain
                if gain >= self.fs["min_climb_gain_px"]:
                    kind = "landed"
                elif abs(gain) <= self.c["align"]:
                    kind = "fell_back"
            elif (self.switch_dir == "down" and self.switch_dest is not None
                  and abs(feet - self.switch_dest) <= self.c["align"]):
                kind = "landed"

        if kind != self.landing_kind or kind is None:
            self.switch_stable = 0
            self.landing_kind = kind
        if kind is None:
            return
        self.switch_stable += 1
        if self.switch_stable < self.c["stable_frames"]:
            return
        if kind == "fell_back":
            self._abort_switch_to_combat(pipe, row, at, "switch_fell_back")
            return

        self.phase = "combat"
        self.origin = self.switch_locked
        self.switch_stage = self.switch_dest = self.switch_dir = self.switch_locked = None
        self.switch_stable = 0
        self.empty_since = None
        self.last_landed_at = at
        self.switch_successes += 1
        pipe.policy.clear()
        pipe.policy.ready = at + self.c["settle_sec"]
        row.update(command("pause", "switch_landed"), travel=False, phase="combat", valid_until=self.until)

    def _step_switch(self, pipe, row, frame, at: float):
        c = self.c
        row.update(phase="switch", valid_until=min(self.until, self.switch_until))
        row.update(command("pause", "observe_switch"), travel=True)
        if not row["position"]:
            self.switch_stable = 0
            return
        x, y = row["position"]
        feet = y - pipe.scene.support.cfg.plate_offset
        dx, dy = pipe.scene.offset
        ref = row["platform"]
        hanging = row["facing"] == "back"

        if at >= self.switch_until:
            if not hanging and ref is not None:
                self._abort_switch_to_combat(pipe, row, at, "switch_timeout_fallback")
            else:
                pipe.stop("switch_timeout")
            return

        if self.switch_stage == "climb" and not hanging and (ref or row["facing"] in ("left", "right")):
            self._check_landing(pipe, row, at, dy)
            return

        # Back poses, missing support and transient unknown poses break the streak.
        self.switch_stable = 0
        ropes = self.vision.find(frame, pipe.scene.support, (x, feet) if hanging else None)
        rope = self.switch_locked.shift(dx, dy) if self.switch_locked else None
        if rope:
            match = next(
                (r for r in ropes if abs(r.x - rope.x) <= c["align"] and abs(r.top - rope.top) <= c["align"]),
                None,
            )
            if match:
                self.switch_seen = at
                if rope.end is None and match.end is not None:
                    rope = type(rope)(rope.x, rope.top, match.end)
                    self.switch_locked = rope.shift(-dx, -dy)
            elif self.vision.tail_visible(frame, rope):
                self.switch_seen = at
                row["rope_evidence"] = "tail"
            elif hanging and self.vision.obscured_tail(frame, pipe.scene.support, rope, x, feet):
                self.switch_seen = at
                row["rope_evidence"] = "upper_shaft"
            if at - self.switch_seen > c["lock_sec"]:
                if not hanging and ref is not None:
                    self._abort_switch_to_combat(pipe, row, at, "switch_rope_lost_fallback")
                else:
                    pipe.stop("rope_lost")
                return
        else:
            if not hanging and ref is not None:
                self._abort_switch_to_combat(pipe, row, at, "switch_no_rope_fallback")
            return

        row["rope"] = [rope.x, rope.top, rope.end]
        if (hanging or (self.switch_stage == "climb" and ref is None and row["facing"] is None)) and abs(x - rope.x) <= c["align"]:
            self.switch_grab_until = float("-inf")
            if hanging:
                self.ever_hung = True
                row["confirmed_hang"] = True
            self.switch_stage = "climb"
            row.update(command(self.switch_dir, "to_platform"))
            return
        if at < self.switch_grab_until and not hanging and abs(x - rope.x) <= c["align"]:
            row.update(command("up", "catch_rope"))
            return
        if not ref or at < self.switch_retry_at or hanging:
            return
        if not self.vision.nearest([rope], ref, pipe.policy.cfg.margin):
            self._abort_switch_to_combat(pipe, row, at, "switch_detached_fallback")
            return
        if abs(x - rope.x) > c["align"]:
            action = "left" if x > rope.x else "right"
            row.update(command(action, "align_rope", action), fast_align=abs(x - rope.x) > c["fast_align_px"])
        elif abs(feet - rope.top) <= c["align"]:
            row.update(command("down", "mount_down"))
        elif self.switch_jumps < c["max_jumps"]:
            self.switch_grab_until = at + c["catch_sec"]
            self.switch_retry_at = at + c["retry_sec"]
            self.switch_jumps += 1
            row.update(command("grab", "mount_up"))
        else:
            self._abort_switch_to_combat(pipe, row, at, "switch_grab_failed_fallback")

    def step(self, pipe, row, frame, at: float):
        if self.phase == "switch":
            self._step_switch(pipe, row, frame, at)
            return

        if self.locked and row.get("position") and row.get("facing") == "back":
            x, y = row["position"]
            rope = self.locked.shift(*pipe.scene.offset)
            feet = y - pipe.scene.support.cfg.plate_offset
            if self.vision.obscured_tail(frame, pipe.scene.support, rope, x, feet):
                self.seen = at
                row["rope_evidence"] = "upper_shaft"
        prev_phase = self.phase
        super().step(pipe, row, frame, at)
        if (
            self.phase == "depart"
            and self.destination is None
            and self.locked is not None
            and row.get("facing") == "back"
        ):
            if self.depart_started_at is None:
                self.depart_started_at = at
            elif at - self.depart_started_at >= float(self.fs["depart_fallback_sec"]):
                dx, dy = pipe.scene.offset
                rope = self.locked.shift(dx, dy)
                if pipe.scene.support.span(frame, rope.x, rope.top):
                    self.destination = rope.top - dy
                    self.depart_direction = "up"
                    row.update(command("up", "to_platform"))
                    return
        if prev_phase == "depart" and self.phase == "combat":
            self.last_landed_at = at
            self.empty_since = None
        if self.phase != "combat" or not self._can_consider_switch(at):
            if self.phase != "combat":
                self.empty_since = None
            return

        reason = row.get("reason")
        if reason in ("direct", "approach", "distant", "confirm_direction", "cooldown", "unconfirmed"):
            self.empty_since = None
            return
        if reason not in ("empty", "sweep"):
            return

        if self.empty_since is None:
            self.empty_since = at
            return
        if at - self.empty_since < float(self.fs["empty_sec"]) or at < self.next_switch_scan:
            return
        self.next_switch_scan = at + float(self.fs["scan_interval"])

        ref = row.get("platform")
        if not ref or row.get("facing") == "back":
            return
        dx, dy = pipe.scene.offset
        ropes = self.vision.find(frame, pipe.scene.support, None)
        if self.origin:
            origin = self.origin.shift(dx, dy)
            if self.vision.tail_visible(frame, origin):
                ropes = [*ropes, origin]
        # A nearer rope leading to an empty floor must not hide an occupied one.
        candidates = list(dict.fromkeys(ropes))
        while candidates:
            rope = self.vision.nearest(candidates, ref, pipe.policy.cfg.margin)
            if not rope:
                return
            other = self.vision.destination_excluding(pipe, frame, rope, ref["feet"])
            if other is not None:
                break
            candidates.remove(rope)
        else:
            return
        self.phase = "switch"
        self.switch_stage = "mount"
        self.switch_until = min(self.until - 3.0, at + self.c["timeout"])
        self.switch_locked = rope.shift(-dx, -dy)
        self.switch_seen = at
        self.switch_dest = other - dy
        self.switch_dir = "up" if other < ref["feet"] else "down"
        self.origin_world_feet = ref["feet"] - dy
        self.ever_hung = False
        self.landing_kind = None
        row.update(switch_direction=self.switch_dir, origin_world_feet=self.origin_world_feet,
                   switch_dest=self.switch_dest)
        self.switch_jumps = 0
        self.switch_stable = 0
        self.switch_grab_until = float("-inf")
        self.switch_retry_at = float("-inf")
        self.switch_attempts += 1
        self.switch_times.append(at)
        self.empty_since = None
        row.update(command("pause", "switch_start"), travel=True, phase="switch", rope=[rope.x, rope.top, rope.end])

    def switch_stats(self) -> dict:
        return dict(
            attempts=self.switch_attempts,
            successes=self.switch_successes,
            aborts=self.switch_aborts,
        )


class V10Pipeline(Pipeline):
    background_discovery = False

    def __init__(self, profile: dict, plate, warning, window_id: int = 0):
        super().__init__(profile, plate, warning)
        self.v10_cfg = v10_settings(profile)
        max_gap = float(self.v10_cfg["runtime"]["max_gap_sec"])
        self.tracker = replace(self.tracker, max_gap_sec=max_gap)
        self.scene.tracker = self.tracker
        self.policy.cfg = replace(self.policy.cfg, gap=max_gap)
        self.pose = V10Pose(self.cfg, self.v10_cfg["pose"])
        self.window_id = window_id
        self.discovery = None
        if self.background_discovery:
            from src.vision.map_species import MapSpeciesProbe
            self.discovery = self.probe = MapSpeciesProbe(self.probe, self.v10_cfg["probe"])
        else:
            self.probe = ActiveSpeciesProbe(self.probe, self.v10_cfg["probe"])
        self.supply_guard = SupplyGuard(self.v10_cfg["supply"])
        self.stock_monitor = PotionStockMonitor()
        self.hp_reader = HealthBarReader()
        self.potion_stock_cfg = profile["vision"].get("potion_stock")
        self.potion_keys = (
            self.v10_cfg["keybindings"]["potion_hp"],
            self.v10_cfg["keybindings"]["potion_mp"],
        )
        self._stock_seq = 0

    def read_vitals(self, frame):
        if frame is None or frame.shape != (*self.size[::-1], 3):
            return None, None
        hp_box, mp_box, _ = self.hp_reader._resolve_boxes_from_config(*self.size)
        if not self.hp_reader._verify_box_activity(frame, hp_box, mp_box):
            return None, None
        hp_pct = float(self.hp_reader._measure_bar_fill(frame, hp_box, "red"))
        mp_pct = float(self.hp_reader._measure_bar_fill(frame, mp_box, "blue"))
        return hp_pct, mp_pct

    def warmup_frame(self, frame) -> None:
        """Warm up OpenCV/warning/pose caches without mutating scene sequence or stop state."""
        if frame is None or frame.shape != (*self.size[::-1], 3):
            return
        self.warning.poll(frame)
        if not self.background_discovery:
            self.probe.detect(frame)
        self.pose.read(frame, self.center)
        self.read_vitals(frame)

    def step(self, frame, captured, clock=monotonic):
        row = super().step(frame, captured, clock)
        if self.stop_reason or self.warning.waiting:
            return row
        hp_pct, mp_pct = self.read_vitals(frame)
        self._stock_seq += 1
        inventory = self.stock_monitor.observe(
            frame,
            profile=self.profile,
            window_id=self.window_id,
            sequence=self._stock_seq,
            captured_at=captured,
            settings=self.potion_stock_cfg,
            potion_keys=self.potion_keys,
        )
        stop_reason, supply_action = self.supply_guard.evaluate(hp_pct, mp_pct, inventory, captured)
        row["mp"] = mp_pct
        row["stock"] = (
            dict(hp=inventory.hp, mp=inventory.mp) if inventory is not None else None
        )
        row["supply"] = supply_action
        if stop_reason is not None:
            row.update(self.stop(stop_reason))
        return row


class V10Executor(Executor):
    def __init__(self, *args, supply_keys: dict, supply_guard: SupplyGuard, supply_pulse: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.supply_keys = {k: supply_keys[k] for k in ("potion_hp", "potion_mp")}
        self.supply_guard = supply_guard
        self.supply_pulse = float(supply_pulse)
        if not all(self.supply_keys.values()) or len(set(self.supply_keys.values())) != 2:
            raise ValueError("Invalid V0.10 supply keybindings")
        if self.supply_pulse <= 0:
            raise ValueError("Invalid V0.10 supply pulse")

    def supply_tap(self, kind: str, at: float) -> str:
        key = self.supply_keys[kind]
        pressed = False
        try:
            with self.lock:
                if not self.check():
                    return self.reason
                now = self.clock()
                if now < at:
                    return self.halt("clock")
                if now - at > self.cfg.grace:
                    return "supply_discarded"
                self.cancel.clear()
                self.active = kind
                self.last_press = now
                self.keys.key_down(key)
                pressed = True
                self.supply_guard.mark_sent(kind, now)
            self.cancel.wait(self.supply_pulse)
        finally:
            with self.lock:
                if pressed:
                    self.keys.key_up(key)
                self.active = None
        return self.reason or kind

    def apply(self, row, at, hp):
        supply_kind = row.get("supply")
        if supply_kind in ("potion_hp", "potion_mp"):
            self.processing = row
            self.last_press = None
            if not self.check():
                return self.reason
            return self.supply_tap(supply_kind, at)
        result = super().apply(row, at, hp)
        return result


class SmartFrameSaver:
    """Keep all key moments (startup, end, attacks, supply, transitions) and subsample idle combat."""

    def __init__(self, save_every: int = 1):
        if save_every < 1:
            raise ValueError("save_every must be >= 1")
        self.save_every = save_every
        self._keep_until = 3
        self.saved = 0
        self.skipped = 0

    def should_save(self, index: int, row: dict | None, force: bool = False) -> bool:
        if force or index <= 3 or index <= self._keep_until:
            return True
        if row is not None:
            if row.get("phase") != "combat":
                return True
            if row.get("sent") == "attack" or row.get("action") == "attack":
                self._keep_until = max(self._keep_until, index + 5)
                return True
            if row.get("supply") in ("potion_hp", "potion_mp") or row.get("sent") in ("potion_hp", "potion_mp"):
                self._keep_until = max(self._keep_until, index + 3)
                return True
        return (index % self.save_every) == 0
