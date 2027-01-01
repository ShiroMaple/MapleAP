"""Explicit two-floor route. Drop through marked overlap and climb only the marked shaft."""
import cv2

from src.decision.bounded_patrol import BoundedPatrol, _clear_combat_and_move_flags
from src.decision.rope_trip import Rope
from src.decision.v09 import command
from src.decision.v10 import V10Trip


class PairedPatrol:
    def __init__(self, reader, sample, floors, rope_x, options):
        self.reader, self.sample, self.floors = reader, sample, floors
        self.rope_x, self.options = rope_x, options
        self.scale = options["pixels_per_minimap_px"]
        self.clear_since = None
        self.arrivals = 0
        self.rope_start = False
        self.hang_since = None
        self.landing = 0
        self.settle = self.previous_gap = None

    def bind(self, pipe, name, sample):
        self.entry = None
        self.name = name
        self.target = "upper" if name == "lower" else "lower"
        self.clear_since = None
        self.landing = 0
        self.settle = self.previous_gap = None
        bp = BoundedPatrol(self.reader, sample, self.floors[name], self.options)
        pipe.patrol_bounds = bp
        pipe.patrol_lease_allowed = bp.allow_lease
        pipe.search.sweep_target = bp.endpoint

    def _project(self, pipe, row, xy):
        px, py = row["position"]
        x, y = xy
        top = py - pipe.scene.support.cfg.plate_offset + (self.floors["upper"].y-y)*self.scale
        return round(px+(self.rope_x-x)*self.scale), round(top)

    def _axis(self, trip, frame, x, top):
        # Correct minimap quantization near the annotated knot only. Another
        # ladder, even with higher confidence, is never a candidate.
        c = trip.c
        pad = round(self.scale+self.scale/2)
        u, v = x-c["knot_axis"], top-c["knot_floor"]
        left, start = max(0, u-pad), max(0, v-pad)
        best = self.options["paired_knot_score"]
        axis = x
        for knot in trip.vision.knots:
            h, w = knot.shape
            if u+pad+w <= left or v+pad+h <= start:
                continue
            roi = frame[start:v+pad+h, left:u+pad+w]
            if roi.shape[0] < h or roi.shape[1] < w:
                continue
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            _, score, _, (dx, _) = cv2.minMaxLoc(cv2.matchTemplate(gray, knot, cv2.TM_CCOEFF_NORMED))
            if score >= best:
                best, axis = score, left+dx+c["knot_axis"]
        return axis

    def _start_entry(self, trip, at, x):
        # Leave the knot only after climbing. Never shrink the user's sweep.
        b = self.floors[self.name]
        mid = (b.patrol_left + b.patrol_right) / 2
        inset = self.options["patrol_inset_px"] / self.scale
        lo, hi = max(b.patrol_left, b.left + inset), min(b.patrol_right, b.right - inset)
        target = min(mid, lo) if x < mid else max(mid, hi)
        if abs(x-target) > self.options["turn_margin_px"]:
            side = "right" if target > x else "left"
            self.entry = side, target, at + trip.c["retry_sec"]

    def _enter(self, pipe, row, state, at):
        if not self.entry:
            return False
        side, target, until = self.entry
        xy = state.get("xy")
        b = self.floors[self.name]
        if (at >= until or not xy or side not in state.get("allowed", ())
                or not b.left <= xy[0] <= b.right or abs(xy[1]-b.y) > b.height_tolerance
                or pipe.route.phase != "combat" or row.get("travel")
                or row.get("reason") in ("late_scan", "map_review", "position_recovery")
                or pipe.scene.pending_since is not None or pipe.warning.waiting
                or not row.get("position") or row.get("head_only")
                or row.get("facing") == "back" or row.get("paired_airborne")
                or (xy[0] >= target if side == "right" else xy[0] <= target)):
            self.entry = None
            return False
        if row.get("supply"):
            return False
        _clear_combat_and_move_flags(row)
        row.update(command(side, "paired_inward", side), marked_walk=side, entry_target=target)
        self.clear_since = None
        return True

    def after_combat(self, pipe, row, at):
        trip = pipe.route
        row["paired_floor"] = self.name
        row["paired_arrivals"] = self.arrivals
        tracker = getattr(pipe, "position_fusion", None)
        if tracker and (tracker.last != at or not tracker.fix.can_transfer):
            self.clear_since = self.entry = None
            return
        state = row.get("patrol_bounds") or {}
        xy = state.get("xy")
        b = self.floors[self.name]
        if self._enter(pipe, row, state, at):
            return
        if (row.get("floor_scan") in ("observed", "remembered", "discovering")
                or trip.phase != "combat" or row.get("supply") or row.get("travel")
                or row.get("eligible") or row.get("combat_lock") or row.get("hungry")
                or row.get("reason") not in ("explore", "local_patrol_bias", "await_spawn",
                                            "empty", "await_support", "edge_guard", "narrow_support",
                                            "turn_inward", "bounds_return")
                or not xy or not b.left <= xy[0] <= b.right or abs(xy[1]-b.y) > b.height_tolerance):
            self.clear_since = None
            return
        if self.clear_since is None:
            if row.get("floor_scan") != "clear":
                return
            self.clear_since = at
        if (row.get("floor_scan") != "clear" or at-self.clear_since < trip.options["clear_sec"] or not V10Trip._can_consider_switch(trip, at)
                or not row.get("position") or not row.get("platform") or row.get("head_only")
                or row.get("facing") not in ("left", "right") or pipe.scene.pending_since is not None):
            return
        # Reuse travel deadlines, bookkeeping and executor. Do not allow the
        # automatic drop/rope selector to substitute a different connection.
        x, top = self._project(pipe, row, xy)
        dest = trip.home + (self.floors[self.target].y-b.y)*self.scale
        _clear_combat_and_move_flags(row)
        row.pop("marked_walk", None)
        trip._mount(pipe, row, at, Rope(x, top, None), dest)
        row.update(phase="switch", paired_target=self.target)
        if trip.switch_dir == "down":
            row.pop("rope", None)
            row["passage"] = "drop"
        self.clear_since = None
        self.landing = 0
        self.settle = self.previous_gap = None

    def adopt_fall(self, trip, pipe, row, frame, at):
        """A fall onto the other marked floor isn't a successful rope traversal."""
        dest = self.floors[self.target]
        sample = self.reader.read(frame)
        if sample and self.reader.same_map(self.sample, sample):
            x, y = sample.xy
            if (dest.left <= x <= dest.right and abs(y-dest.y) <= dest.height_tolerance
                    and not row.get("head_only")):
                trip._adopt(pipe, row, at, "rebase_landing")
                self.bind(pipe, self.target, sample)
                row["paired_fall"] = self.name
                return
        row.update(command("pause", "confirm_landing"))

    def _transfer_sample(self, pipe, row, frame, at):
        sample = self.reader.read(frame)
        tracker = getattr(pipe, "position_fusion", None)
        if tracker:
            fix = tracker.transfer(frame, at, row, self, sample)
            return sample if fix.can_transfer else None
        return sample if sample is not None and self.reader.same_map(self.sample, sample) else None

    def start_hanging(self, trip, pipe, row, frame, at):
        row.update(command("pause", "paired_confirm_hang"), travel=True, paired_travel=True)
        sample = self._transfer_sample(pipe, row, frame, at)
        if at >= trip.until:
            pipe.stop("start_unconfirmed")
            return
        if (sample is None or not row.get("position") or row.get("facing") != "back"
                or abs(sample.xy[0]-self.rope_x) > self.options["turn_margin_px"]
                or not self.floors["upper"].y < sample.xy[1] < self.floors["lower"].y):
            trip.count = 0
            return
        trip.count += 1
        if trip.count >= trip.c["stable_frames"]:
            trip.phase, trip.switch_dir = "switch", "up"
            trip.switch_until = min(trip.until, trip.deadline)
            self.travel(trip, pipe, row, frame, at, sample=sample)

    def travel(self, trip, pipe, row, frame, at, *, sample=None):
        c = trip.c
        row.update(command("pause", "observe_switch"), travel=True, paired_travel=True,
                   paired_floor=self.name, paired_target=self.target, valid_until=trip.switch_until)
        if at >= trip.switch_until:
            pipe.stop("switch_timeout")
            return
        if sample is None:
            sample = self._transfer_sample(pipe, row, frame, at)
        if sample is None:
            self.landing = 0
            self.settle = self.previous_gap = None
            row["reason"] = "paired_marker_wait"
            return
        x, y = row["paired_xy"] = sample.xy
        if not row.get("position") or row.get("head_only") or pipe.scene.pending_since is not None:
            self.landing = 0
            self.settle = self.previous_gap = None
            return
        b, dest = self.floors[self.name], self.floors[self.target]
        grounded = row.get("platform") and row.get("facing") in ("left", "right")
        if (row.get("platform") and row.get("facing") != "back"
                and dest.left <= x <= dest.right and abs(y-dest.y) <= dest.height_tolerance):
            self.landing += 1
            row["reason"] = "confirm_landing"
            if self.landing >= c["stable_frames"]:
                if trip.switch_dir == "down" and not trip.drop_sent:
                    self.adopt_fall(trip, pipe, row, frame, at)
                    return
                if trip.drop_sent:
                    trip.drop_successes += 1
                if not self.rope_start:
                    trip.switch_successes += 1
                    self.arrivals += 1
                self.rope_start = False
                trip._adopt(pipe, row, at, "switch_landed")
                self.bind(pipe, self.target, sample)
                if self.name == "upper":
                    self._start_entry(trip, at, x)
                row.update(paired_floor=self.name, paired_arrivals=self.arrivals)
            return
        self.landing = 0
        if trip.switch_dir == "down":
            self._drop(trip, pipe, row, at, x, y, b, dest, grounded)
            return
        near = abs(x-self.rope_x) <= self.options["turn_margin_px"]
        if row.get("facing") == "back":
            if (near and self.floors["upper"].y-self.floors["upper"].height_tolerance
                    <= y <= self.floors["lower"].y+self.floors["lower"].height_tolerance):
                trip.ever_hung = True
                trip.switch_stage = "climb"
                row.update(command(trip.switch_dir, "to_platform"), confirmed_hang=True)
            return
        if near and at < trip.switch_grab_until:
            row.update(command("up", "catch_rope"))
            return
        if not grounded or not b.left <= x <= b.right or abs(y-b.y) > b.height_tolerance:
            self.settle = self.previous_gap = None
            return
        if at < trip.switch_retry_at:
            return
        px, top = self._project(pipe, row, sample.xy)
        axis = self._axis(trip, frame, px, top)
        delta = axis-row["position"][0]
        row["rope"] = [axis, top, None]
        if abs(delta) > c["align"]:
            self.settle = None
            prev, self.previous_gap = self.previous_gap, delta
            if (prev is not None and abs(delta) <= c["fast_align_px"]
                    and abs(delta) < abs(prev)):
                row.update(command("pause", "coast_to_rope"))
                return
            side = "right" if delta > 0 else "left"
            if (side == "left" and x <= b.left+self.options["turn_margin_px"]) or (
                    side == "right" and x >= b.right-self.options["turn_margin_px"]):
                return
            row.update(command(side, "align_rope", side), fast_align=abs(delta) > c["fast_align_px"])
        elif near and trip.switch_jumps < c["max_jumps"]:
            if self.settle is None or self.previous_gap != delta:
                self.settle, self.previous_gap = at, delta
            if at-self.settle < trip.drop_cfg["align_settle_sec"]:
                row.update(command("pause", "rope_settle"))
                return
            self.settle = self.previous_gap = None
            trip.switch_grab_until = at+c["catch_sec"]
            trip.switch_retry_at = at+c["retry_sec"]
            trip.switch_jumps += 1
            row.update(command("grab", "mount_up"))
        elif near:
            trip._abort_switch_to_combat(pipe, row, at, "switch_grab_failed_fallback")
            trip.next_switch_at = at + trip.options["retry_sec"]

    def _drop(self, trip, pipe, row, at, x, y, b, dest, grounded):
        cfg = trip.drop_cfg
        on_origin = grounded and b.left <= x <= b.right and abs(y - b.y) <= b.height_tolerance
        if trip.drop_sent:
            row.update(command("pause", "await_drop"))
            if on_origin and at - trip.drop_sent_at >= cfg["fail_detect_sec"]:
                self._abort_drop(trip, pipe, row, at, "drop_failed_origin")
            elif at >= trip.drop_wait_until:
                pipe.stop("drop_timeout")
            return
        dy = (dest.y - b.y) * self.scale
        edge = cfg["edge_margin_px"] / self.scale
        land = cfg["landing_margin_px"] / self.scale
        left = max(b.left + edge, dest.left + land)
        right = min(b.right - edge, dest.right - land)
        if b.patrol_left is not None:
            left = max(left, b.patrol_left)
        if b.patrol_right is not None:
            right = min(right, b.patrol_right)
        reason = None
        if not cfg["min_drop_px"] <= dy <= cfg["max_drop_px"]:
            reason = "paired_drop_height"
        elif right - left < cfg["min_overlap_px"] / self.scale:
            reason = "paired_drop_no_overlap"
        if reason is not None:
            self._abort_drop(trip, pipe, row, at, reason)
            return
        if not on_origin:
            self.settle = None
            return
        if x < left or x > right:
            self.settle = None
            side = "right" if x < left else "left"
            row.update(command(side, "drop_align", side))
            return
        if self.settle is None or self.previous_gap != x:
            self.settle, self.previous_gap = at, x
        if at - self.settle < cfg["align_settle_sec"]:
            row.update(command("pause", "drop_settle"))
            return
        self.settle = None
        wx = row["position"][0] - pipe.scene.offset[0]
        trip.drop_span = (wx + (left - x) * self.scale, wx + (right - x) * self.scale)
        trip.drop_dest = trip.switch_dest
        trip.drop_attempts += 1
        trip._emit_drop_jump(pipe, row, at, "paired_drop")

    def _abort_drop(self, trip, pipe, row, at, reason):
        self.settle = self.previous_gap = None
        trip.drop_aborts += 1
        trip._clear_drop_state()
        trip._abort_switch_to_combat(pipe, row, at, reason)
        trip.next_switch_at = at + trip.drop_cfg["drop_retry_sec"]
