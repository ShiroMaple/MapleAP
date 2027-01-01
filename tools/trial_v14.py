"""V0.14: decide on each fresh frame, prioritizing combat and same-floor targets."""
import math
from time import monotonic
from src.core import frame_work
from src.decision.shot_feedback import Attempt
import cv2
from collections import deque
from functools import partial
from queue import SimpleQueue, Empty
from src.vision.floor_drops import FloorDrops
from src.decision.drop_approach import DropApproach
from src.decision.attack_strategy import create_strategy, resolve_close_throw_cfg, validate_close_throw_cfg
from src.decision.adaptive_throw import ThrowSelection
from src.decision.runtime_bindings import load_pet_feed
from src.decision import knockback

from src.decision.buff_timers import BuffTimers
from src.decision.hang_recovery import HangRecovery
from src.decision.ledge_move import LEDGE_HOP_REASONS, LEDGE_MOVE_REASONS, LedgeMover, detect_ledges, ledge_settings
from src.decision.walk_smoothing import (
    LedgeFeedback,
    MoveLease,
    validate_walk_smoothing_runtime,
    walk_smoothing_settings,
)
from src.decision.v09 import NameplateUnavailable, command, drop_templates, locate, template
from src.scene.atlas_support import AtlasSupport
from src.scene.support import RampSupport, TexturedSupport, TileRunSupport
from src.scene.surface import Surface
from src.scene.grade import extend_grade
from src.scene.rock_path import rock_span
from src.scene.walk_history import WalkHistory
from src.scene.foreground import ForegroundSupport, endpoints_visible
from src.decision.occlusion_probe import OcclusionProbe
from src.decision.v10 import V10Trip
from src.decision.platform_search import PriorityPatrol
from src.decision.patrol_options import DEFAULT_SECONDS
from src.decision.stationary_pipeline import StationaryPlatform
from tools.trial_v132 import PassageExecutor, PassagePlatform, PassageTrip, TailImages, main


class ContourSupport(RampSupport):
    """Keep rope probes unchanged. Recover a missing seed at the player's feet."""

    def __init__(self, original, options, tile, contour):
        super().__init__(original, options, tile)
        self.contour = contour
        self.trace = None
        self.history = WalkHistory()
        self.steep_cfg = self.steep = None
        self.sweep_buffer = 0

    def _steep(self, image, x, y):
        if not self.steep_cfg:
            return None
        from src.scene.steep_grade import detect_steep_grade
        masks = (*self.ignore, *self.options.get("occlusions", ()))
        return detect_steep_grade(image, x, y, masks, self.steep_cfg)

    def ramp_span(self, image, x, y, offset=(0, 0)):
        # Lease checks must never reuse a previous decision frame.
        ramp = super().ramp_span(image, x, y, offset)
        if ramp is not None:
            return ramp
        fresh = self._steep(image, x, y)
        return fresh[:2] if fresh else None

    def update(self, image, player, offset):
        self.trace = self.steep = None
        if not player.get("screen") or player["state"] == "abrupt":
            self.history = WalkHistory()
        return super().update(image, player, offset)

    def _surface(self, image, x, y, offset):
        span, level = super()._surface(image, x, y, offset)
        if self.levels is None:
            masks = (*self.ignore, *self.options.get("occlusions", []))
            # At a short edge the slope test is already required. Keep the two
            # independent pixel operations in the current decision's pool.
            scheduled = False
            if self.steep_cfg and span and min(x-span[0], span[1]-x) <= self.sweep_buffer:
                from src.scene.steep_grade import detect_steep_grade
                scheduled = frame_work.prefetch(detect_steep_grade, image, x, y, masks, self.steep_cfg)
            self.trace = frame_work.timed("contour_ms", rock_span, image, x, y, masks, self.contour)
            if not span and self.trace and self.trace[1]-self.trace[0] >= self.cfg.min_span:
                span = self.trace
            # Only probe where a flat or material trace runs out of walking room.
            if self.steep_cfg and any(not s or min(x-s[0], s[1]-x) <= self.sweep_buffer
                                      for s in (span, self.trace or span)):
                if scheduled:
                    self.steep = frame_work.resolve("slope_ms", detect_steep_grade,
                                                    image, x, y, masks, self.steep_cfg)
                else:
                    self.steep = frame_work.timed("slope_ms", self._steep, image, x, y)
                if self.steep:
                    left, right, low, high = self.steep
                    self.levels = high-offset[1], low-offset[1]
                    # Settle on a common elevation while feet move along the incline.
                    pad = self.options["tolerance"]
                    if isinstance(self.level, (float, int)) and self.levels[0]-pad <= self.level <= self.levels[1]+pad:
                        level = self.level
                    else:
                        level = self.levels[1]
                    if not span:
                        span = (left, right)
        return span, level


class PriorityTrip(PassageTrip):
    def __init__(self, cfg, v10_cfg, start, seconds):
        super().__init__(cfg, v10_cfg, start, seconds)
        self.grade_observation = None
        self.bounded_flat_observation = None
        self.hang = HangRecovery(self.c["stable_frames"], self.c["timeout"])
        ledge_cfg = cfg.get("ledge_move")
        self.ledge = LedgeMover(ledge_cfg) if ledge_cfg else None
        self.ledge_feedback = None
        home_return_cfg = cfg.get("home_return")
        if home_return_cfg and ledge_cfg:
            from src.decision.home_return import HomeReturn
            self.home_return = HomeReturn(home_return_cfg, ledge_cfg)
        else:
            self.home_return = None

    @staticmethod
    def _valid_minimap_in_bounds(pipe, frame):
        pb = getattr(pipe, "patrol_bounds", None)
        if pb is None:
            return None
        reader = getattr(pb, "reader", None)
        ref_sample = getattr(pb, "sample", None)
        if reader is None or ref_sample is None:
            return None
        sample = reader.read(frame)
        if sample is None or not reader.same_map(ref_sample, sample):
            return None
        xy = getattr(sample, "xy", None)
        if not isinstance(xy, (tuple, list)) or len(xy) != 2:
            return None
        mx, my = xy
        if (isinstance(mx, bool) or isinstance(my, bool)
                or not isinstance(mx, (int, float)) or not isinstance(my, (int, float))):
            return None
        mx, my = float(mx), float(my)
        if not (math.isfinite(mx) and math.isfinite(my)):
            return None
        if abs(my - pb.y) > pb.same_layer_y or not (pb.left <= mx <= pb.right):
            return None
        return (mx, my)

    def _bounded_flat_evidence(self, pipe, row, frame, ref, support, span, current, trace, masks, grade_cfg, grade_ext):
        """Require fresh multi-frame flat support, in-bounds minimap, no slope, and no real step."""
        if (not trace or len(trace) != 2
                or getattr(self, "phase", "combat") != "combat"
                or (getattr(self, "home_return", None) is not None and self.home_return.active)
                or getattr(pipe, "stop_reason", None)
                or getattr(getattr(pipe, "warning", None), "waiting", False)
                or getattr(pipe, "rebuilding", False)
                or getattr(getattr(pipe, "scene", None), "pending_since", None) is not None
                or row.get("supply") or row.get("head_only") or row.get("camera_rebuilding")
                or row.get("facing") not in ("left", "right")
                or isinstance(support, AtlasSupport)
                or hasattr(support, "candidates")
                or getattr(support, "levels", None) is not None
                or getattr(support, "surface", None) is not None
                or self.home is None):
            return None
        ledge_cfg = pipe.cfg.get("ledge_move")
        if not ledge_cfg or getattr(pipe, "patrol_bounds", None) is None:
            return None
        min_frames = max(2, int(getattr(support.cfg, "settle_frames", 2)))
        if len(support.bounds) < min_frames:
            return None
        dx, dy = pipe.scene.offset
        x, y = ref["x"], ref["feet"]
        wy = y - dy
        if abs(wy - self.home) > pipe.search.options["floor_slop_px"]:
            return None
        inter_l = math.ceil(max(l for l, _ in support.bounds) + dx)
        inter_r = math.floor(min(r for _, r in support.bounds) + dx)
        safe_l = max(int(span[0]), inter_l)
        safe_r = min(int(span[1]), inter_r)
        buf = float(pipe.search.buffer)
        if not (safe_l < x < safe_r) or safe_r - safe_l <= 2 * buf:
            return None
        tl, tr = int(trace[0]), int(trace[1])
        if not (tl < tr and tl <= x < tr) or (tl <= safe_l and tr >= safe_r):
            return None
        probe_px = max(float(ledge_cfg["edge_probe_px"]), buf)
        unlock_left = tl > safe_l and x - tl <= probe_px and x - safe_l > buf and tl - safe_l > buf
        unlock_right = tr < safe_r and tr - x <= probe_px and safe_r - x > buf and safe_r - tr > buf
        if not (unlock_left or unlock_right):
            return None
        if grade_ext is None:
            grade_ext = extend_grade(frame, x, y, current, masks, grade_cfg)
        if grade_ext != current:
            return None
        xy = self._valid_minimap_in_bounds(pipe, frame)
        if xy is None:
            return None
        probe_sides = tuple(s for s, ok in (("left", unlock_left), ("right", unlock_right)) if ok)
        if detect_ledges(frame, dict(ref, left=tl, right=tr), masks, pipe.cfg.get("rock_path"), ledge_cfg,
                         sides=probe_sides, bounded_rock_step=True):
            return None
        return dict(
            safe=(safe_l, safe_r),
            unlock_left=unlock_left,
            unlock_right=unlock_right,
            probe_px=probe_px,
            buffer=buf,
            bounds_frames=len(support.bounds),
            xy=xy,
        )

    def _follow_grade(self, pipe, row, frame, at):
        """Only enlarge walking evidence, never the flat used to classify a shot."""
        previous, self.grade_observation = self.grade_observation, None
        prev_flat, self.bounded_flat_observation = self.bounded_flat_observation, None
        cfg = pipe.cfg.get("grade")
        ref = row.get("platform")
        if (not cfg or pipe.floor_strategy != "same" or frame is None or not ref
                or row.get("ramp") or row.get("travel") or not row.get("position")
                or getattr(pipe.scene.camera, "metrics", {}).get("view") not in ("stable", "shift")
                or getattr(pipe.scene.plate, "head_only", False)):
            return
        support = pipe.scene.support
        x, y = ref["x"], ref["feet"]
        span = ref["left"], ref["right"]
        # Never extend a historical median past an edge that has since disappeared.
        if not support.bounds:
            return
        dx, dy = pipe.scene.offset
        left, right = support.bounds[-1]
        current = int(left+dx), int(right+dx)
        if not current[0] < x < current[1]:
            return
        masks = (*support.ignore, *getattr(support, "options", {}).get("occlusions", []))
        trace = getattr(support, "trace", None)
        # A weak material match must not suppress the existing slope detector.
        grade_ext = None
        if not trace or max(x-trace[0], trace[1]-x) <= pipe.search.buffer:
            grade_ext = extend_grade(frame, x, y, current, masks, cfg)
            a, b = grade_ext
            if grade_ext != current and max(x-a, b-x) > pipe.search.buffer:
                trace = None
        flat_info = self._bounded_flat_evidence(
            pipe, row, frame, ref, support, span, current, trace, masks, cfg, grade_ext
        )
        if flat_info is not None:
            wx, wy = x-dx, y-dy
            fl, fr = flat_info["safe"]
            self.bounded_flat_observation = (at, wx, wy, fl-dx, fr-dx)
            if prev_flat is not None:
                flast, fpx, fpy, fplo, fphi = prev_flat
                if (0 < at-flast <= pipe.policy.cfg.grace
                        and fplo < wx < fphi
                        and fl-dx < fpx < fr-dx
                        and abs(wy-fpy) <= cfg["step_y"]):
                    inter_l = max(fl, math.ceil(fplo+dx))
                    inter_r = min(fr, math.floor(fphi+dx))
                    tl, tr = int(trace[0]), int(trace[1])
                    buf = flat_info["buffer"]
                    use_l = flat_info["unlock_left"] and x-inter_l > buf and tl-inter_l > buf
                    use_r = flat_info["unlock_right"] and inter_r-x > buf and inter_r-tr > buf
                    l = inter_l if use_l else max(inter_l, tl)
                    r = inter_r if use_r else min(inter_r, tr)
                    if (use_l or use_r) and l < x < r and inter_r-inter_l > 2*buf and max(x-l, r-x) > buf:
                        # Keep trace history so a real cliff/step next frame clips immediately.
                        self.grade_observation = (at, wx, wy, tl-dx, tr-dx, True)
                        row.pop("rock_span", None)
                        row.pop("rock_confirmed", None)
                        row["grade"] = "confirmed"
                        row["flat_span"] = span
                        row["grade_span"] = (l, r)
                        row["platform"] = dict(ref, left=l, right=r)
                        row["bounded_flat"] = dict(
                            span=[l, r],
                            bounds_span=[inter_l, inter_r],
                            rock_span=[tl, tr],
                            bounds_frames=flat_info["bounds_frames"],
                            minimap_xy=[flat_info["xy"][0], flat_info["xy"][1]],
                            unlocked_sides=[s for s, ok in (("left", use_l), ("right", use_r)) if ok],
                            probe_px=flat_info["probe_px"],
                            search_buffer=buf,
                        )
                        return
        if trace:
            row["rock_span"] = trace
            a, b = trace
        if not trace and (a, b) == current:
            return
        row["grade"] = "observed"
        wx, wy = x-dx, y-dy
        self.grade_observation = at, wx, wy, a-dx, b-dx, bool(trace)
        if previous is None:
            return
        last, px, py, lo, hi, was_rock = previous
        if was_rock != bool(trace):
            return
        if (not 0 < at-last <= pipe.policy.cfg.grace or not lo < wx < hi
                or not a-dx < px < b-dx or self.home is None
                or abs(wy-self.home) > pipe.search.options["floor_slop_px"]
                or abs(wy-py) > cfg["step_y"] + abs(wx-px)*cfg["max_slope"]):
            return
        # Require two consecutive views to agree on every added pixel.
        l, r = max(a, lo+dx), min(b, hi+dx)
        if trace and l < x < r:
            row["rock_confirmed"] = (l, r)
        if trace or l < span[0] or r > span[1]:
            row["grade"] = "confirmed"
            row["flat_span"] = span
            row["grade_span"] = (l, r)
            # A newly visible cliff takes precedence over a wide historical median.
            if trace:
                row["platform"] = dict(ref, left=l, right=r)
            else:
                row["platform"] = dict(ref, left=min(span[0], l), right=max(span[1], r))
        if wx != px and abs(wy-py) <= pipe.search.options["floor_slop_px"]:
            self.home = pipe.search.level = wy

    def step(self, pipe, row, frame, at):
        pair = getattr(pipe, "paired", None)
        if pair is not None:
            if at >= self.deadline:
                pipe.stop("deadline")
                return
            if self.phase == "switch":
                pair.travel(self, pipe, row, frame, at)
                return
            if pair.rope_start:
                pair.start_hanging(self, pipe, row, frame, at)
                return
            # Never let generic hang recovery climb an unmarked shaft.
            if row.get("facing") == "back":
                row.update(command("pause", "paired_unplanned_hang"), travel=True)
                if pair.hang_since is None:
                    pair.hang_since = at
                if at - pair.hang_since >= self.c["timeout"]:
                    pipe.stop("hang_timeout")
                return
            pair.hang_since = None
            # The plate can survive an occluded facing sprite after a fall.
            # Only rebind to the other marked floor, never infer a heading.
            if (self.phase == "combat" and self.home is not None and row.get("facing") is None
                    and row.get("platform") and row.get("position") and not row.get("head_only")
                    and pipe.scene.pending_since is None):
                level = row["platform"]["feet"] - pipe.scene.offset[1]
                if abs(level-self.home) > pipe.search.options["floor_slop_px"]:
                    row.update(command("pause", "confirm_landing"))
                    if self._stable(level):
                        pair.adopt_fall(self, pipe, row, frame, at)
                    return
        if self.ledge is not None and self.ledge_feedback is None and getattr(pipe, "ledge_events", None) is not None:
            self.ledge_feedback = LedgeFeedback(pipe.ledge_events)
        if self.home_return is not None and self.home_return.active:
            if pipe.stop_reason or pipe.warning.waiting:
                self.home_return.reset()
                if self.ledge_feedback is not None:
                    self.ledge_feedback.reset()
                return
            if at >= self.deadline:
                self.home_return.reset()
                if self.ledge_feedback is not None:
                    self.ledge_feedback.pending = None
                pipe.stop("deadline")
                return
            if self.home_return.stage == "hop_wait" and self.ledge_feedback is not None:
                saved_attempts = self.ledge.attempts if self.ledge is not None else None
                waiting = self.ledge_feedback.drain(self, row, at)
                if saved_attempts is not None and row.get("ledge_unexecuted"):
                    self.ledge.attempts = saved_attempts
                if waiting and at < self.home_return.deadline:
                    return
            elif self.ledge_feedback is not None:
                self.home_return.drain_approach_feedback(self.ledge_feedback.events, row, at)
            self.home_return.step_active(pipe, self, row, frame, at)
            if not self.home_return.active and self.ledge_feedback is not None:
                self.ledge_feedback.pending = None
            return
        if self.ledge is not None and self.ledge_feedback is not None:
            if pipe.stop_reason or pipe.warning.waiting:
                self.ledge_feedback.reset()
            elif self.ledge_feedback.drain(self, row, at):
                return
        if self.ledge is not None and self.phase == "ledge":
            if at >= self.deadline:
                pipe.stop("deadline")
                return
            self.ledge.step_active(pipe, self, row, at)
            if self.phase != "ledge" and self.ledge_feedback is not None:
                self.ledge_feedback.pending = None
            return
        if self.phase != "combat" and self.ledge_feedback is not None:
            self.ledge_feedback.clear_approaches()
        if (self.phase == "combat" and at < self.deadline and pipe.scene.pending_since is None):
            facing = row.get("facing")
            visible = row.get("position") is not None
            state = self.hang.step(at, visible and facing == "back",
                                   visible and facing in ("left", "right") and bool(row.get("platform")),
                                   self.deadline)
            if state == "hang_timeout":
                pipe.stop(state)
                return
            if state == "landed":
                self._adopt(pipe, row, at, "hang_landed")
                return
            if state:
                pipe.search.reset()
                row.update(command("up" if state == "climb" else "pause", "hang_"+state),
                           travel=True, valid_until=self.deadline)
                return
            support = pipe.scene.support
            if visible and row.get("platform") and isinstance(support, RampSupport) and support.levels:
                upper, lower = support.levels
                pad = support.options["tolerance"]
                steep = getattr(support, "steep", None)
                if (self.home is not None and upper-pad <= self.home <= lower+pad
                        and (not steep or self._valid_minimap_in_bounds(pipe, frame))):
                    self.home = pipe.search.level = row["platform"]["feet"]-pipe.scene.offset[1]
                    row["ramp"] = True
                    if steep:
                        # Widen only the walk after target selection, never the firing plane.
                        row["steep_grade"] = steep
                        row["platform"] = dict(row["platform"], left=steep[0], right=steep[1])
            # Ground height may drift by more than the flat-floor tolerance
            # while traversing a manually confirmed sloping platform.
            pb = getattr(pipe, "patrol_bounds", None)
            if (getattr(pb, "endpoint", None) and visible and row.get("platform")
                    and self.home is not None and facing in ("left", "right")
                    and not isinstance(support, AtlasSupport)):
                level = row["platform"]["feet"] - pipe.scene.offset[1]
                if (abs(level-self.home) > pipe.search.options["floor_slop_px"]
                        and self._valid_minimap_in_bounds(pipe, frame)):
                    self.home = pipe.search.level = level
                    row["marked_layer"] = True
            if self.ledge is not None and pipe.floor_strategy == "same" and not isinstance(support, AtlasSupport):
                masks = (*support.ignore, *getattr(support, "options", {}).get("occlusions", ()))
                self.ledge.try_same_layer(pipe, self, row, frame, masks, pipe.cfg.get("rock_path"))
            if not isinstance(support, AtlasSupport):
                frame_work.timed("grade_ms", self._follow_grade, pipe, row, frame, at)
        super().step(pipe, row, frame, at)

    def _fall(self, pipe, row, frame, at, level):
        if getattr(pipe, "paired", None) is not None:
            pipe.paired.adopt_fall(self, pipe, row, frame, at)
            return
        if (self.home_return is not None and self.ledge is not None
                and pipe.floor_strategy == "same"
                and self.home_return.try_start(pipe, self, row, frame, at, level)):
            return
        super()._fall(pipe, row, frame, at, level)

    def _explore(self, pipe, row, frame, at):
        # Called only on the bound platform; active travel/recovery owns other frames.
        if row.get("supply"):
            # Keep the next scan due. A missing scan cannot prove this floor clear.
            row["floor_scan"] = "supply_deferred"
            return
        if row["reason"] != "empty" or row["action"] != "wait":
            pipe.search.forget_scan()
            self.fallback_rope = False
            return
        if not pipe.search.inspect_floor(pipe, row, frame, at):
            return
        if pipe.floor_strategy in ("same", "paired") or row["facing"] not in ("left", "right"):
            return
        if at < self.next_switch_scan or not V10Trip._can_consider_switch(self, at):
            return
        self.next_switch_scan = at + self.fs["scan_interval"]
        self._choose_passage(pipe, row, frame, at)
        # If no passage was selected, HorizontalPatrol walks on this very frame.


_FLOOR_CHANGE_REASONS = frozenset((
    "hang_landed", "drop_landed", "drop_unexpected_landing",
    "switch_landed", "return_landed", "unexpected_landing", "rebase_landing",
    "ledge_landed", "ledge_unexpected_landing", "ledge_timeout_adopted",
))
_LOCAL_ATTACK_KEYS = frozenset((
    "action", "reason", "side", "eligible", "target_dx", "target_dy",
    "target_species", "visible_side", "throw_mode", "aim", "target_hp",
    "stationary", "combat_lock", "inference", "focus_evidence",
    "label_species", "close_throw",
))


def _close_throw_cfg(job, policy):
    return resolve_close_throw_cfg(job, policy)


def _local_battle_cfg(job):
    cfg = job.get("local_battle")
    if not cfg:
        return None
    if isinstance(cfg, dict) and not cfg.get("enabled", True):
        return None
    return cfg


class PriorityPlatform(PassagePlatform):
    version = "0.14"
    search_class = PriorityPatrol
    route_class = PriorityTrip

    def __init__(self, *args, shot_events=None, feed_events=None, local_events=None, explore_events=None, ledge_events=None, move_lease=None, floor_strategy="auto", seconds=DEFAULT_SECONDS, **kwargs):
        if floor_strategy not in ("auto", "same", "paired"):
            raise ValueError("Unknown floor strategy")
        super().__init__(*args, seconds=seconds, **kwargs)
        self.explore_events = explore_events
        if self.explore_events is not None:
            while True:
                try:
                    self.explore_events.get_nowait()
                except Empty:
                    break
        self.search.explore_events = self.explore_events
        self.ledge_events = ledge_events
        if self.ledge_events is not None:
            while True:
                try:
                    self.ledge_events.get_nowait()
                except Empty:
                    break
        self.move_lease = move_lease
        if self.move_lease is not None:
            self.move_lease.reset()
        self.floor_strategy = floor_strategy
        self.patrol_bounds = None
        self.patrol_lease_allowed = None
        probe = self.cfg.get("occlusion_probe")
        self.occlusion = OcclusionProbe(probe) if probe else None
        self.probing_until = float("-inf")
        if probe and not 0 < probe["pulse_sec"] < self.policy.cfg.grace:
            raise ValueError("Unsafe position recovery pulse")
        drops = self.cfg.get("floor_drops")
        if drops and floor_strategy == "same":
            self.search.drops = FloorDrops(drops, drop_templates(self.cfg))
            self.search.pickup = DropApproach(drops)
        self.feed_events = feed_events
        self.food = self.camera_profile.get("loadout", {}).get("character", {}).get("pet_food")
        if self.food:
            self.pet = load_pet_feed(self.camera_profile)
        job = self.camera_profile.get("loadout", {}).get("job", {})
        # The contour detector also settles flat spans. Keep its confirmation
        # period local to patrol, including on relocalization after a camera shift.
        if self.cfg.get("ramp_support") and "patrol_settle_frames" in job:
            self.cfg["ramp_support"] = dict(self.cfg["ramp_support"], settle_frames=job["patrol_settle_frames"])
        self._configure_support(self.scene)
        self.supply_guard.animation = job.get("hp_animation")
        self.supply_guard.allow_mp_during_hp_cooldown = job.get("allow_mp_during_hp_cooldown", False)
        self.attack_strategy = create_strategy(self.camera_profile)
        self.attack_strategy.configure(self, job, self.camera_profile)
        self.policy = self.attack_strategy.bind_policy(
            self.policy, job, self.scene.density,
            self.scene.support.cfg.plate_offset,
            "jump_combo" in self.camera_profile["keybindings"],
            shot_events, support=self.scene.support,
        )
        self.corner = self.cfg.get("ramp_support", {}).get("corner")
        if self.corner:
            self.cap = template(self.cfg, self.corner["template"])
            self.policy.corner = self.corner
            self.policy.support = self.scene.support
            self.policy.geometry = self.scene.density
        # Landing and renewed floor observations replace the post-landing timer.
        self.v10_cfg["floor_switch"]["min_combat_after_switch"] = 0
        ledge_cfg = ledge_settings(job)
        if ledge_cfg is not None and floor_strategy == "same":
            self.cfg = dict(self.cfg, ledge_move=ledge_cfg)
        from src.decision.home_return import home_return_settings
        home_return_cfg = home_return_settings(job)
        if home_return_cfg is not None and floor_strategy == "same" and self.cfg.get("ledge_move"):
            self.cfg = dict(self.cfg, home_return=home_return_cfg)
        ws_cfg = walk_smoothing_settings(job)
        if ws_cfg is not None:
            validate_walk_smoothing_runtime(ws_cfg, self.policy.cfg.grace, self.cfg.get("ledge_move"))
            self.cfg = dict(self.cfg, walk_smoothing=dict(ws_cfg, search_buffer=float(self.search.buffer)))
        pb_job = job.get("patrol_bounds")
        if floor_strategy == "same" and isinstance(pb_job, dict) and pb_job.get("enabled") is True and "minimap_recovery" in pb_job:
            from src.decision.bounded_patrol import validate_minimap_recovery_cfg
            mr_cfg = validate_minimap_recovery_cfg(pb_job.get("minimap_recovery"))
            if mr_cfg is not None:
                if not 0 < mr_cfg["pulse_sec"] < self.policy.cfg.grace:
                    raise ValueError("Unsafe minimap_recovery pulse duration")
                self.cfg = dict(self.cfg, minimap_recovery=mr_cfg)
        self._step_clock = monotonic
        self.local_events = local_events
        self.local_battle = None
        self.occlusion_review = None
        self._last_active_poses = ()
        self._last_active_poses_at = float("-inf")
        self._detect_at = None
        self._last_supply_eval = None
        self._last_local_at = None
        self._last_local_home = None
        self._last_local_scene = None
        self._local_relocalized = False
        self._local_reset_at = None
        self.close_throw = self.attack_strategy.close_throw_cfg(job, self.policy)
        if self.close_throw is not None:
            self.cfg = dict(self.cfg, close_throw=self.close_throw)
            if floor_strategy in ("same", "paired"):
                self.cfg["knockback"] = knockback.settings(job, self.policy.cfg.grace)
        local_cfg = _local_battle_cfg(job) if getattr(self, "combat_mode", "target") == "target" else None
        if local_cfg is not None:
            self.attack_strategy.validate_local_battle(local_cfg)
            from src.decision.local_battle import LocalBattle
            self.local_battle = LocalBattle(
                self.tracker, local_cfg, self.policy,
                self.cfg["repeat"]["repeat_sec"], self.policy.bars,
            )
            self.cfg = dict(self.cfg, local_battle=local_cfg)
            review = job.get("occlusion_review")
            probe = getattr(self.discovery, "_probe", None)
            if self.attack_strategy.supports_occlusion_review and review and getattr(probe, "occluded_matcher", None):
                from src.decision.occlusion_review import OcclusionReview
                self.occlusion_review = OcclusionReview(review, probe, self.policy, local_cfg["floor_tolerance_px"])
                self.cfg = dict(self.cfg, occlusion_review=review)
            self._wrap_supply_eval()
            if self.local_events is not None:
                while True:
                    try:
                        self.local_events.get_nowait()
                    except Empty:
                        break

    def _wrap_supply_eval(self):
        evaluate = self.supply_guard.evaluate

        def record(*args, **kwargs):
            result = evaluate(*args, **kwargs)
            self._last_supply_eval = result
            return result

        self.supply_guard.evaluate = record

    def visible_floor(self, frame, ref):
        """Only wait on a settled span with both endpoints inside the unobscured view."""
        if frame is None:
            return None
        support = self.scene.support
        l, r, y = ref["left"], ref["right"], ref["feet"]
        if isinstance(support, AtlasSupport):
            # A linked landing is part of the sweep, not an isolated spawn camp.
            if support.location["status"] != "ok" or not support.current or any(
                    support.current["id"] in (k["lower"], k["upper"]) for k in support.atlas.links):
                return None
        pad = support.cfg.window
        if l < pad or r + pad > frame.shape[1] or r-l <= 2*self.search.buffer:
            return None
        dx, dy = self.scene.offset
        if any(abs(a+dx-l) > pad or abs(b+dx-r) > pad for a, b in support.bounds):
            return None
        shape = getattr(support, "surface", None)
        if shape:
            _, _, start, end, top, rise = shape
            floor = Surface(l, r, start+dx, end+dx, top+dy, rise)
        else:
            floor = Surface(l, r, l, r, y, 0)
        bottom = floor.top + floor.rise
        if floor.top < self.cfg["search"]["scan_height"] or bottom + pad > len(frame):
            return None
        masks = getattr(support, "options", {}).get("occlusions", ())
        for a, t, b, base in (*support.ignore, *masks):
            if a <= r+pad and b >= l-pad and t <= bottom and base > floor.top:
                return None
        # A run of complete tiles proves support, never a physical endpoint.
        if self.tile_detector and self.tile_detector.tile_span(frame, ref["x"], y):
            return None
        return floor if isinstance(support, AtlasSupport) or endpoints_visible(support, frame, floor) else None

    def visible_targets(self, frame, floor):
        """Scan both landings and the incline. These observations only guide movement."""
        cfg = self.cfg["search"]
        slop = cfg["floor_slop"]
        pad = max(p[3] for p in self.discovery.active_poses)
        corner = self.corner if floor.rise and self.corner and floor.left <= self.corner["edge_px"] else None
        left = 0 if corner else max(0, floor.left-pad)
        top = max(0, floor.top-cfg["scan_height"]-getattr(self, "vertical_padding", 0))
        bottom = floor.top+floor.rise+slop
        hits = self.probe.detect(frame[top:bottom, left:floor.right+pad])
        points = []
        for hit in hits:
            a, b, c, d = hit["box"]
            x = left+(a+c)/2
            # A wall can truncate the walkable span before the last monster.
            # Only steer to the safe boundary, never extend it.
            if corner and x < floor.left and hit["species"] == corner["species"]:
                if abs(d+top-floor.top) <= corner["slop"]:
                    points.append(floor.left)
                continue
            ground = floor.height(x)
            if ground is None:
                continue
            if abs(d+top-ground) <= slop or (floor.top-cfg["scan_height"] <= top+(b+d)/2 < ground):
                points.append(x)
        if corner:
            cap = self.corner_hit(frame, floor.top)
            if cap and abs(cap["box"][3]-floor.top) <= corner["slop"]:
                points.append(floor.left)
        self.scan = points
        return points

    def _detect_with_poses(self, frame):
        result = super().detect(frame)
        c = self.corner
        if not c or not any(p[0] == c["species"] for p in self.discovery.active_poses):
            return result
        if self.route and self.route.phase != "combat":
            return result
        x, y = self.center
        if x > self.radius+c["edge_px"]:
            return result
        hit = self.corner_hit(frame, y)
        if hit and not any(h["species"] == c["species"] and h["box"][0] < c["width"]
                           for h in result["direct"]):
            result["direct"].append(hit)
        return result

    def detect(self, frame):
        if self.move_lease is not None and self.cfg.get("walk_smoothing"):
            self.move_lease.verify_and_renew(self, frame, self._detect_at, self._step_clock)
        discovery = getattr(self, "discovery", None)
        if self.local_battle is None or discovery is None:
            return self._detect_with_poses(frame)
        now = self._detect_at if self._detect_at is not None else monotonic()
        if discovery.active_poses:
            self._last_active_poses = tuple(discovery.active_poses)
            self._last_active_poses_at = now
            return self._detect_with_poses(frame)
        hold = max(self.tracker.overlay_memory_sec,
                   self.scene.options.get("landing_recovery_sec",
                                          self.scene.options.get("recovery_sec", 0.)))
        if (self._last_active_poses and 0 <= now - self._last_active_poses_at <= hold
                and not (self.route and self.route.phase != "combat")):
            saved = discovery.active_poses
            discovery.active_poses = self._last_active_poses
            try:
                return self._detect_with_poses(frame)
            finally:
                discovery.active_poses = saved
        return self._detect_with_poses(frame)

    def corner_hit(self, frame, y):
        c = self.corner
        top = max(0, y-self.above)
        crop = frame[top:y+self.below, :c["edge_px"]]
        if any(a < b for a, b in zip(crop.shape, self.cap.shape)):
            return None
        scores = cv2.matchTemplate(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), self.cap, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        a, b = u-c["offset"][0], top+v-c["offset"][1]
        if score >= c["score"] and a < 0:
            return dict(species=c["species"], box=[0,b,a+c["width"],b+c["height"]],
                        score=score, pose=c["template"], mirrored=False, source="external")

    def step(self, frame, captured, clock=monotonic):
        support = self.scene.support
        if isinstance(support, ContourSupport):
            sweep = getattr(self.search, "sweep_target", None)
            support.steep_cfg = self.cfg.get("steep_grade") if sweep and self.floor_strategy == "same" else None
            support.sweep_buffer = self.search.buffer if sweep else 0
        self._detect_at = captured
        self._step_clock = clock
        self._last_supply_eval = None
        self.direct = []
        try:
            row = super().step(frame, captured, clock)
        finally:
            self._detect_at = None
            self._step_clock = monotonic
        support = self.scene.support
        if row.get("paired_travel"):
            if row.get("supply"):
                row.update(command("pause", "paired_supply"), travel=False)
            return row
        if isinstance(support, AtlasSupport):
            loc = support.location
            row["atlas"] = dict(status=loc["status"], offset=loc.get("offset"),
                                floor=support.current["id"] if support.current else None,
                                landmarks=loc.get("match_count", 0))
        elif self.occlusion:
            self.recover_position(frame, row, captured)
        ref = row.get("platform")
        c = self.cfg.get("combat_recovery")
        history = getattr(self.scene.support, "history", None)
        walk = self.cfg.get("walk_history")
        if history and walk:
            if (row.get("travel") or row.get("head_only") or self.rebuilding
                    or not row.get("position") or row.get("phase") != "combat"
                    or row.get("camera", {}).get("view") not in ("stable", "shift")):
                self.scene.support.history = WalkHistory()
            elif ref and self.scene.support.bounds:
                dx, dy = self.scene.offset
                lo, hi = history.observe(captured, ref["x"]-dx, ref["feet"]-dy,
                                         self.scene.support.bounds[-1], walk)
                row["walked"] = (lo+dx, hi+dx)
        if (ref and c and self.floor_strategy == "same" and row.get("reason") == "narrow_support"
                and not self.stop_reason and not self.warning.waiting and not self.rebuilding
                and row.get("camera", {}).get("view") == "stable" and not row.get("head_only")):
            # Only step within the intersection of fresh ground observations.
            bounds = self.scene.support.bounds
            if len(bounds) >= self.scene.support.cfg.settle_frames:
                wx = ref["x"]-self.scene.offset[0]
                room = {"left": wx-max(l for l, _ in bounds), "right": min(r for _, r in bounds)-wx}
                if row.get("grade_span"):
                    left, right = row["grade_span"]
                    room["left"] = max(room["left"], ref["x"]-left)
                    room["right"] = max(room["right"], right-ref["x"])
                if row.get("rock_span"):
                    l, r = row["rock_span"]
                    room["left"] = min(room["left"], ref["x"]-l)
                    room["right"] = min(room["right"], r-ref["x"])
                target = getattr(self.search, "sweep_target", None)
                side = target or max(room, key=room.get)
                if room[side] >= c["step_clearance_px"]:
                    row["step_side"] = side
                elif walk and row.get("walked"):
                    # A shorter pulse needs either two contour views or an
                    # already walked return path, plus current braking room.
                    lo, hi = row["walked"]
                    if row.get("rock_confirmed"):
                        a, b = row["rock_confirmed"]
                        lo, hi = min(lo, a), max(hi, b)
                    safe = {"left": min(room["left"], ref["x"]-lo),
                            "right": min(room["right"], hi-ref["x"])}
                    side = target or max(safe, key=safe.get)
                    if safe[side] >= walk["probe_clearance_px"]:
                        row.update(step_side=side, probe_room=safe[side])
        if ref and self.scene.support.bounds and row.get("side") in ("left", "right"):
            left, right = self.scene.support.bounds[-1]
            x = ref["x"]-self.scene.offset[0]
            row["turn_room"] = x-left if row["side"] == "left" else right-x
        # Defer optional pet and close-throw work. Still calculate target
        # geometry for the same frame, even when a potion takes precedence.
        supply_priority = row.get("supply") and getattr(self, "prioritize_supply", False)
        if (not supply_priority and self.food and self.feed_events is not None
                and row.get("position") and not self.stop_reason):
            try:
                self.pet.sent(self.feed_events.get_nowait())
            except Empty:
                pass
            x, y = row["position"]
            w, h = self.food["radius"]
            crop = frame[max(0,y-h):y+h, max(0,x-w):x+w]
            self.pet.observe(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), captured)
            if self.pet.pending(captured):
                row["hungry"] = True
        if not self.stop_reason and not self.warning.waiting and self.scene.pending_since is None:
            self.attack_strategy.prioritize(row, captured, policy=self.policy, direct=self.direct, ref=ref)
        if self.local_battle is not None:
            frame_work.timed("combat_ms", self._step_local_battle, frame, row, captured, clock)
        if not supply_priority:
            if self.attack_strategy.obstructed_fallback(self.policy, row, self.scene.offset, captured):
                row.update(command("pause", "await_apex_target"), stationary=False)
            self._promote_close_throw(row, captured, clock)
        bounded = self.patrol_bounds is not None and not self.stop_reason and not self.warning.waiting
        if bounded:
            frame_work.timed("bounds_ms", self.patrol_bounds.prepare, self, row, frame, captured)
        elif getattr(self, "position_fusion", None) and not self.stop_reason and not self.warning.waiting:
            screen = None if row.get("head_only") or row.get("local_reacquired") else row.get("position")
            frame_work.timed("bounds_ms", self.position_fusion.native, frame, captured, screen)
        if self.route is not None and getattr(self.route, "ledge", None) is not None:
            if self.route.ledge_feedback is None and self.ledge_events is not None:
                self.route.ledge_feedback = LedgeFeedback(self.ledge_events)
            support = self.scene.support
            masks = (*support.ignore, *getattr(support, "options", {}).get("occlusions", ()))
            pending_hop = self.route.ledge_feedback.pending if self.route.ledge_feedback is not None else None
            if (pending_hop is None and not row.get("marked_walk") and row.get("reason") != "map_review"
                    and not (row.get("patrol_bounds") or {}).get("return_side")):
                moved = self.route.ledge.step_idle(
                    self, self.route, row, frame, captured, masks, self.cfg.get("rock_path")
                )
                if moved:
                    if self.route.ledge_feedback is not None:
                        self.route.ledge_feedback.register(
                            row, captured, self.route.deadline, self.policy.cfg.grace
                        )
                    for key in ("step_side", "probe_room", "edge_turn"):
                        row.pop(key, None)
                elif self.route.ledge_feedback is not None and self.route.ledge.approach_sig is None:
                    self.route.ledge_feedback.clear_approaches()
        if bounded and not self.stop_reason:
            frame_work.timed("bounds_check_ms", self.patrol_bounds.enforce, self, row, captured)
            if not self.stop_reason and getattr(self, "paired", None) is not None:
                self.paired.after_combat(self, row, captured)
        if self.move_lease is not None and self.cfg.get("walk_smoothing"):
            trace = self.move_lease.consume_trace()
            if trace is not None:
                row["track_renew"] = trace
        if (not self.stop_reason and not self.warning.waiting
                and self.scene.pending_since is None
                and self.search.check_stall(row, captured, self.scene.offset)):
            self.stop(self.search.fault)
        if row.get("reason") == "move_conflict_recheck" and self.move_lease is not None:
            self.move_lease.clear_auth()
        if (self.cfg.get("adaptive_throw") and self.close_throw and not self.stop_reason
                and row.get("eligible") and row.get("action") in ("attack", "wait")
                and not row.get("travel") and not row.get("supply")):
            if row.get("position"):
                row["throw_feet"] = row["position"][1] - self.policy.plate_offset
            row["ground_path"] = self.policy.ground_path(row, self.scene.offset, captured)
        return row

    def _promote_close_throw(self, row, captured, clock):
        blocked = bool(self.stop_reason or self.warning.waiting or self.scene.pending_since is not None)
        self.attack_strategy.promote_close_throw(
            row, captured, clock,
            policy=self.policy,
            direct=self.direct,
            close_throw=self.close_throw,
            offset=self.scene.offset,
            blocked=blocked,
        )

    def _drain_local_events(self, reset):
        if self.local_events is None or self.local_battle is None:
            return
        while True:
            try:
                sent_row, sent_at = self.local_events.get_nowait()
            except Empty:
                break
            if reset is not None:
                continue
            if self._local_reset_at is not None:
                sent_time = sent_row.get("time")
                if ((sent_time is not None and sent_time <= self._local_reset_at)
                        or sent_at < self._local_reset_at):
                    continue
            if self.occlusion_review:
                self.occlusion_review.sent(sent_row, sent_at)
                if sent_row.get("inference", {}).get("evidence") == "occluded":
                    continue
            self.local_battle.sent(sent_row, sent_at)

    def _local_reset_reason(self, row, captured):
        relocalized = self._local_relocalized or (
            self._last_local_scene is not None and self.scene is not self._last_local_scene
        )
        self._local_relocalized = False
        self._last_local_scene = self.scene
        if self.stop_reason:
            return self.stop_reason
        if self.warning.waiting:
            return "warning_waiting"
        if relocalized:
            self._last_active_poses = ()
            self._last_active_poses_at = float("-inf")
            return "relocalize"
        if self._last_local_at is not None and (
                captured <= self._last_local_at
                or captured - self._last_local_at > self.tracker.max_gap_sec):
            return "gap"
        phase = row.get("phase")
        if phase != "combat":
            return f"phase_{phase or 'unknown'}"
        if row.get("travel"):
            return row.get("reason") or "travel"
        reason = row.get("reason")
        if reason in _FLOOR_CHANGE_REASONS:
            return reason
        home = getattr(self.route, "home", None)
        if (home is not None and self._last_local_home is not None and not row.get("ramp")
                and abs(home - self._last_local_home) > self.search.options["floor_slop_px"]):
            return "floor_change"
        return None

    def _step_local_battle(self, frame, row, captured, clock):
        reset = self._local_reset_reason(row, captured)
        # Keep supply alerts active even though StablePlatform/ResetPlatform clear them during camera recovery.
        if (reset is None and self.scene.pending_since is not None and row.get("supply") is None
                and self._last_supply_eval is not None and self._last_supply_eval[0] is None
                and self._last_supply_eval[1] in ("potion_hp", "potion_mp")):
            row["supply"] = self._last_supply_eval[1]
        self._drain_local_events(reset)
        if reset is not None:
            self._local_reset_at = max(captured, self._local_reset_at or float("-inf"))
        self._last_local_at = captured
        home = getattr(self.route, "home", None)
        if home is not None:
            self._last_local_home = home

        # A screen-space proposal may replace the combat command, never the
        # route, platform geometry, safety state or supply decision.
        proposal = dict(row)
        uncertain = (row.get("camera", {}).get("view") == "uncertain"
                     or self.scene.pending_since is not None)
        reacquired = False
        if (reset is None and frame is not None and row.get("position") is None
                and uncertain and not row.get("head_only")
                and self.attack_strategy.supports_camera_reacquire
                and not getattr(self.local_battle, "prediction_only", False)):
            try:
                pos = locate(frame, self.camera_profile)
            except NameplateUnavailable:
                pos = None
            if pos is not None:
                reacquired = True
                proposal.update(position=pos, facing=self.pose.read(frame, pos))

        direct = list(self.direct) if reset is None else []
        self.local_battle.step(proposal, frame, direct, captured, self.scene.offset, reset=reset)
        if self.occlusion_review:
            if reset or direct or uncertain or reacquired or row.get("supply"):
                self.occlusion_review.last = None
            elif not proposal["inference"].get("adopted") and not row.get("eligible"):
                # Preserve the admission margin for a possible connected step.
                ref, side = row.get("platform"), row.get("facing")
                ledge, walk = self.cfg.get("ledge_move"), self.cfg.get("walk_smoothing")
                reserve = 0.
                if ref and side in ("left", "right") and ledge and walk:
                    room = abs(ref[side]-ref["x"])
                    if room <= ledge["approach_max_px"]:
                        hop = room <= max(ledge["up_takeoff_max_px"], ledge["down_takeoff_max_px"])
                        reserve = walk["min_hop_margin_sec" if hop else "min_approach_margin_sec"]
                self.occlusion_review.step(proposal, frame, captured, self.scene.offset, clock,
                                           reserve=reserve)
                if "occlusion_review" in proposal:
                    row["occlusion_review"] = proposal["occlusion_review"]
        info = proposal["inference"]
        row.update(inference=info, local_reacquired=reacquired)
        elapsed_ms = (clock() - captured) * 1000
        if "age_ms" in row and "process_ms" in row:
            extra = max(0, elapsed_ms - row["age_ms"])
            row["process_ms"] += extra
            row["age_ms"] += extra
        if reset is not None:
            return
        expired = (row.get("reason") == "late_scan"
                   or max(row.get("age_ms", 0), elapsed_ms) > self.policy.cfg.grace * 1000)
        if expired and row.get("action") == "attack":
            row.update(command("pause", "late_scan"), eligible=False)
            row.pop("stationary", None)
            row.pop("combat_lock", None)

        def reject(reason):
            if info.get("adopted"):
                info.update(adopted=False, reject_reason=reason)

        if expired:
            return reject("late_scan")
        if row.get("supply") or row.get("travel") or row.get("phase") != "combat":
            return reject("priority")
        if row.get("action") == "attack" and row.get("eligible"):
            return reject("direct_priority")
        action, reason, side = (proposal.get(k) for k in ("action", "reason", "side"))
        if getattr(self.local_battle, "prediction_only", False) and (
            info.get("adopted") or action != row.get("action") or reason != row.get("reason")
        ):
            if (action != "attack" or reason != "local_attack"
                    or info.get("evidence") != "predicted"
                    or uncertain or reacquired or not row.get("platform")):
                return reject("prediction_only")
        if action == "attack":
            if (reason != "local_attack" or proposal.get("eligible") is not True
                    or row.get("head_only") or row.get("camera_rebuilding")
                    or proposal.get("position") is None or side not in ("left", "right")
                    or proposal.get("facing") != side):
                return reject("unconfirmed_pose")
            row.update(position=proposal["position"], facing=side)
            proposal.update(stationary=True, combat_lock=True)
            if info.get("evidence") != "occluded" and not uncertain and not reacquired:
                self.attack_strategy.local_apex(self.policy, proposal, direct, self.scene.offset)
        elif reason == "local_patrol_bias":
            ref = row.get("platform")
            if (uncertain or not ref or side not in ("left", "right") or side != action
                    or row.get("action") not in ("left", "right")
                    or row.get("reason") not in ("explore", "distant")
                    or abs(ref[side] - ref["x"]) <= self.search.buffer):
                return reject("patrol_margin")
            self.search.direction = side
        elif reacquired:
            return reject("camera_recovery")
        elif (action, reason) == (row.get("action"), row.get("reason")):
            if action == "wait" and info.get("adopted"):
                row["side"] = side
            return
        elif action not in ("wait", "pause"):
            return reject("movement")
        for key in _LOCAL_ATTACK_KEYS.intersection(proposal):
            row[key] = proposal[key]
        if action == "pause":
            row["eligible"] = False
        for key in ("step_side", "probe_room", "edge_turn"):
            row.pop(key, None)

    def _minimap_recovery_active(self):
        pb = self.patrol_bounds
        return (
            self.floor_strategy == "same"
            and pb is not None
            and bool(getattr(pb, "recovery_enabled", False))
        )

    def recover_position(self, frame, row, at):
        probe = self.occlusion
        offset = self.scene.offset
        if (self.stop_reason or self.warning.waiting or self.scene.pending_since is not None
                or row.get("phase") != "combat" or row.get("travel") or row.get("head_only")
                or row.get("facing") == "back" or row.get("camera_rebuilding")):
            probe.reset()
            self.probing_until = float("-inf")
            return
        if row.get("position"):
            self.probing_until = float("-inf")
            if row.get("platform") and row["action"] != "pause":
                probe.remember(row["platform"], offset, at)
            else:
                probe.reset()
            return
        if self._minimap_recovery_active():
            # BoundedPatrol runs direct minimap yellow-dot recovery once per frame.
            return
        if (row.get("reason") != "position_recovery" or not probe.anchor
                or row.get("supply") or row.get("camera", {}).get("view") != "stable"):
            return
        x, y = (int(round(a+b)) for a, b in zip(probe.anchor, offset))
        if not (0 <= x < frame.shape[1] and 0 <= y < len(frame)):
            return
        span = self.scene.support.span(frame, x, y)
        if not span:
            return
        if at < self.probing_until:
            # Do not schedule a second key-down during the bounded pulse.
            row.update(command("wait", "probe_settle", self.probing_side), travel=True)
            return
        side = probe.next_side(at, offset, span)
        if side:
            self.probing_side = side
            self.probing_until = at+self.policy.cfg.grace
            row.update(command(side, "occlusion_probe", side), travel=True,
                       valid_until=min(self.probing_until, self.route.deadline))

    def use_atlas(self, atlas):
        if self.floor_strategy != "same" or not self.cfg.get("ledge_move") or not self.cfg.get("walk_smoothing"):
            raise ValueError("Atlas requires same-floor patrol with ledge feedback")
        self.atlas = atlas
        self._configure_support(self.scene)
        self.policy.support = self.scene.support

    def _configure_support(self, scene):
        scene.camera.patch = self.cfg.get("camera_patch")
        if getattr(self, "atlas", None) is not None:
            self.tile_detector = None
            scene.support = AtlasSupport(scene.support, self.atlas, self.cfg)
            return
        options = self.cfg.get("rock_support")
        if options:
            tile = template(self.cfg, options["template"])
            scene.support = TexturedSupport(scene.support, options, tile)
        self.tile_detector = None
        tiles = self.cfg.get("tile_run")
        if tiles and self.floor_strategy == "same":
            self.tile_detector = scene.support = TileRunSupport(scene.support, tiles, [
                template(self.cfg, path) for path in tiles["templates"]])
        overlays = self.cfg.get("foreground_support")
        if overlays and self.floor_strategy == "same":
            scene.support = ForegroundSupport(scene.support, [
                (template(self.cfg, c["template"]), c) for c in overlays])
        ramp = self.cfg.get("ramp_support")
        if ramp:
            args = scene.support, ramp, template(self.cfg, ramp["template"])
            contour = self.cfg.get("rock_path")
            scene.support = (ContourSupport(*args, contour) if contour and self.floor_strategy == "same"
                             else RampSupport(*args))

    def _relocalize(self, frame, now):
        fresh = super()._relocalize(frame, now)
        if fresh is not None:
            self._configure_support(fresh)
            self.attack_strategy.reset(self.policy, fresh.support)
            self._local_relocalized = True
            self._last_active_poses = ()
            self._last_active_poses_at = float("-inf")
        return fresh


class PriorityExecutor(PassageExecutor):
    """Serialize buffs and attacks on the guarded input thread."""

    def __init__(self, keys, bindings, *args, shot_events=None, feed_events=None, local_events=None, explore_events=None, ledge_events=None, move_lease=None, **kwargs):
        super().__init__(keys, bindings, *args, **kwargs)
        self.trajectory = kwargs["cfg"].get("trajectory")
        selection = kwargs["cfg"].get("adaptive_throw")
        self.throw_selection = ThrowSelection(**selection) if selection else None
        self.recovery_options = kwargs["cfg"].get("combat_recovery")
        self.walk = kwargs["cfg"].get("walk_history")
        if self.walk and self.recovery_options and not (
                self.cfg.margin < self.walk["probe_clearance_px"] < self.recovery_options["step_clearance_px"]
                and 0 < self.walk["probe_sec"] < self.recovery_options["step_sec"]):
            raise ValueError("Unsafe exploration pulse")
        self.lock_since = None
        self.step_after = float("-inf")
        c = self.recovery_options
        if c and not (0 < c["turn_clearance_px"] < self.cfg.margin
                      and c["step_clearance_px"] > self.cfg.margin
                      and 0 < c["turn_sec"] < c["step_sec"] < self.cfg.grace < c["retry_sec"] < c["unlock_sec"]):
            raise ValueError("Unsafe combat recovery settings")
        self.probe_options = kwargs["cfg"].get("occlusion_probe")
        self.minimap_recovery_options = kwargs["cfg"].get("minimap_recovery")
        if self.minimap_recovery_options and not 0 < float(self.minimap_recovery_options["pulse_sec"]) < self.cfg.grace:
            raise ValueError("Unsafe minimap_recovery pulse duration")
        self.ledge_options = kwargs["cfg"].get("ledge_move")
        if self.ledge_options and not all(
                0 < float(self.ledge_options[k]) < self.cfg.grace
                for k in ("approach_pulse_sec", "up_hold_sec", "down_hold_sec")):
            raise ValueError("Unsafe ledge_move pulse duration")
        self.shot_events = shot_events
        self.feed_events = feed_events
        self.local_events = local_events if _local_battle_cfg(kwargs["cfg"]) is not None else None
        self.explore_events = explore_events
        self.ledge_events = ledge_events
        self.move_lease = move_lease
        self.walk_smoothing = kwargs["cfg"].get("walk_smoothing")
        if self.walk_smoothing:
            validate_walk_smoothing_runtime(self.walk_smoothing, self.cfg.grace, self.ledge_options)
        self.burst_anchor = None
        self.knockback = kwargs["cfg"].get("knockback")
        self.inward_after = float("-inf")
        self.close_throw = validate_close_throw_cfg(kwargs["cfg"].get("close_throw"))
        if self.close_throw is not None and self.close_throw["min_frame_margin_sec"] >= self.cfg.grace:
            raise ValueError("Invalid close_throw.min_frame_margin_sec bounds")
        if self.move_lease is not None:
            self.move_lease.attach_executor(self)
        self._handled_ledge_token = None
        self._handled_ledge_tokens = set()
        self._handled_token_order = deque()
        self._hold_seq = 0
        self._active_hold_seq = None
        self.food_ready = float("-inf")
        if "pet_food" in bindings:
            self.bindings["pet_food"] = bindings["pet_food"]
        self.buffs = bindings.get("timed_buffs")
        if self.buffs:
            self.timers = BuffTimers(self.buffs["intervals_sec"])

    def release_move(self, reason):
        with self.lock:
            seq, held = self._active_hold_seq, self.held
            press_row = getattr(self, "press_row", None)
            super().release_move(reason)
            if held is not None and self.held is None:
                self._active_hold_seq = None
                if self.move_lease is not None:
                    self.move_lease.clear_auth()
                if self.explore_events is not None and seq is not None:
                    released_at = press_row.get("release_time", self.clock()) if press_row else self.clock()
                    self.explore_events.put(("stop", seq, held, released_at, reason))

    @staticmethod
    def _permitted(row, side):
        if side not in ("left", "right") or not row or "patrol_bounds" not in row:
            return True
        from src.decision.bounded_patrol import BoundedPatrol
        return BoundedPatrol.permits(row, side)

    def renew_move_lease(self, ev):
        """Extend the currently held movement key solely up to a verified real-time frame's grace."""
        with self.lock:
            if not self.check():
                return False
            now = self.clock()
            if not self._permitted(self.latest, ev.side):
                self.release_move("patrol_limit")
                return False
            if (self.held != ev.side or self.active != ev.side or not now < ev.valid_until):
                return False
            if ev.valid_until > self.until:
                self.until = ev.valid_until
                if self.press_row is not None:
                    self.press_row["lease_renewed"] = True
                    self.press_row["renew_count"] = int(self.press_row.get("renew_count", 0)) + 1
                    self.press_row["renew_until"] = ev.valid_until
            return True

    @staticmethod
    def _ledge_meta(row, press_at=None, release_at=None, hold_ms=None):
        return dict(
            check_at=row.get("ledge_check_at"),
            rem_ms=row.get("ledge_rem_ms"),
            need_ms=row.get("ledge_need_ms"),
            press_at=press_at,
            release_at=release_at,
            hold_ms=hold_ms,
        )

    def _emit_ledge_feedback(self, token, kind, *payload):
        if token is not None:
            action_kind = (
                payload[3] if kind == "sent" and len(payload) >= 4
                else payload[2] if kind == "aborted" and len(payload) >= 3
                else None
            )
            if action_kind != "ledge_approach":
                self._handled_ledge_token = token
            if token not in self._handled_ledge_tokens:
                self._handled_ledge_tokens.add(token)
                self._handled_token_order.append(token)
                if len(self._handled_token_order) > 256:
                    self._handled_ledge_tokens.discard(self._handled_token_order.popleft())
            if self.ledge_events is not None:
                self.ledge_events.put((kind, token, *payload))

    def _check_ledge_margin(self, row, at, now, token, is_hop):
        if not self.walk_smoothing or not self.ledge_options:
            return None
        action_kind = "ledge_hop" if is_hop else "ledge_approach"
        limit = min(at + self.cfg.grace, row.get("valid_until", float("inf")))
        rem = limit - now
        need = self.walk_smoothing["min_hop_margin_sec" if is_hop else "min_approach_margin_sec"]
        row["ledge_check_at"] = now
        row["ledge_rem_ms"] = round(rem * 1000, 1)
        row["ledge_need_ms"] = round(need * 1000, 1)
        if now >= at + self.cfg.grace or now >= row.get("valid_until", float("inf")):
            return None
        if rem < need:
            row["ledge_reject_reason"] = "insufficient_margin"
            self._emit_ledge_feedback(token, "aborted", "insufficient_margin", now, action_kind, self._ledge_meta(row))
            return "ledge_margin"
        if is_hop and self.last_cast is not None and now - self.last_cast < self.walk_smoothing["min_after_attack_sec"]:
            row["ledge_reject_reason"] = "cast_recovery"
            self._emit_ledge_feedback(token, "aborted", "cast_recovery", now, action_kind, self._ledge_meta(row))
            return "ledge_cast_wait"
        return None

    def key_sequence(self, action):
        if (self.processing and self.processing.get("travel")
                and self.processing.get("reason") in LEDGE_HOP_REASONS
                and action in ("left", "right")):
            return [self.bindings[action], self.travel["jump"]]
        return super().key_sequence(action)

    def publish(self, row, channel):
        with self.lock:
            if not self._permitted(row, self.held):
                self.release_move("patrol_limit")
            if not self._permitted(row, self.active):
                self.cancel.set()
            proc_reason = self.processing.get("reason") if self.processing else None
            row_reason = row.get("reason")
            harmless_ledge = (
                row_reason in ("await_ledge", "await_ledge_confirm")
                and row.get("phase") == "ledge"
                and not row.get("supply")
                and self._permitted(row, self.active)
                and self._permitted(row, self.latest.get("side") if self.latest else None)
            )
            if (self.active in ("left", "right") and proc_reason in LEDGE_HOP_REASONS):
                if harmless_ledge:
                    self.latest = row
                    channel.publish(row)
                    return
                self.cancel.set()
            elif (
                self.active is None
                and self.latest is not None
                and self.latest.get("reason") in LEDGE_HOP_REASONS
                and self.latest.get("ledge_token") is not None
                and self.latest.get("ledge_token") not in self._handled_ledge_tokens
                and row_reason == "await_ledge_confirm"
                and row.get("action") == "pause"
                and harmless_ledge
                and row.get("ledge_token") == self.latest.get("ledge_token")
                and 0 <= self.clock() - self.latest["time"] < self.cfg.grace
            ):
                # Keep the unstarted ledge hop intact until the execute thread consumes it.
                return
            elif (self.active in ("left", "right")
                    and ((proc_reason == "occlusion_probe" and row_reason != "probe_settle")
                         or (proc_reason == "ledge_approach"
                             and (row_reason != "ledge_approach" or row.get("action") != self.active))
                         or (proc_reason == "minimap_recovery"
                             and (row_reason != "minimap_recovery" or row.get("action") != self.active)))):
                self.cancel.set()
            super().publish(row, channel)
            if self.move_lease is not None:
                self.move_lease.publish_auth(
                    row,
                    cfg=self.walk_smoothing,
                    grace=self.cfg.grace,
                    margin=self.cfg.margin,
                    search_buffer=self.walk_smoothing.get("search_buffer", self.cfg.margin) if self.walk_smoothing else self.cfg.margin,
                )

    def _continue_low_throw(self, row, now):
        # Called only at cast time. Never poll for a landing or synthesize a
        # platform for navigation. Reuse the original safe launch area.
        anchor = self.burst_anchor
        if (not anchor or row.get("reason") != "stationary"
                or row.get("throw_mode") != "normal" or row.get("head_only")
                or row.get("camera_rebuilding") or row.get("local_reacquired")
                or row.get("camera", {}).get("view") != "stable"
                or (row.get("inference") or {}).get("evidence") != "direct"):
            return False
        side, origin, expires, bounds = anchor
        x, y = row["position"]
        limit = self.close_throw["floor_tolerance_px"]
        dy = row.get("target_dy")
        return (side == row["side"] and now <= expires
                and abs(x - origin[0]) <= limit and abs(y - origin[1]) <= limit
                and dy is not None and abs(dy) < self.trajectory["step_rise_px"])

    def _remember_low_throw(self, row):
        previous, self.burst_anchor = self.burst_anchor, None
        if (not self.close_throw or not self.trajectory or "step_rise_px" not in self.trajectory
                or row.get("throw_mode") != "normal" or not row.get("position")
                or row.get("attack_press_time") is None or row.get("jump_press_time") is None):
            return
        ref = row.get("platform")
        if row.get("continued_throw") and previous:
            origin, bounds = previous[1], previous[3]
        elif (ref and min(ref["x"] - ref["left"], ref["right"] - ref["x"])
              > max(self.cfg.margin, self.close_throw["min_edge_margin_px"])):
            origin = tuple(row["position"])
            bounds = ref["left"], ref["right"], ref["feet"]
        else:
            return
        self.burst_anchor = (row["side"], origin,
                             row["attack_press_time"] + self.repeat_sec + self.cfg.grace, bounds)

    def _avoid_knockback(self, row, at, hp):
        cfg = self.knockback
        if (not cfg or row.get("throw_mode") != "normal" or not row.get("eligible")
                or row.get("action") not in ("attack", "wait") or not row.get("position")
                or row.get("facing") != row.get("side") or row.get("head_only")
                or row.get("camera", {}).get("view") != "stable" or row.get("camera_rebuilding")
                or row.get("local_reacquired") or self.clock() < self.ready):
            return None
        ref = row.get("platform")
        if self._grounded(row):
            bounds = ref["left"], ref["right"], ref["feet"]
        elif row.get("stationary") and self._continue_low_throw(row, self.clock()):
            # Last launch area may veto a repeat but never authorizes a walk.
            anchor = self.burst_anchor
            if anchor is None:  # Supply may have revoked it during the check.
                return None
            bounds = anchor[3]
        else:
            return None
        side = knockback.inward_side(row, bounds, cfg, self.close_throw["floor_tolerance_px"])
        if not side:
            return None
        with self.lock:
            if not self.check():
                return self.reason
            if hp is None or not self.hp_min < hp <= 100:
                return self.halt("health")
            now = self.clock()
            if self.latest is not row:
                return "superseded"
            if not 0 <= now-at < self.cfg.grace or now >= row.get("valid_until", float("inf")):
                return "discarded"
            self.burst_anchor = None
            row["knockback_inward"] = side
            # At most one pulse per cast interval. If still threatened, fire
            # immediately on foot, without waiting for platform confirmation.
            if (not ref or now < self.inward_after or abs(ref[side]-ref["x"]) <= self.cfg.margin
                    or min(at+self.cfg.grace, row.get("valid_until", float("inf")))-now < cfg["pulse_sec"]):
                row.update(action="attack", stationary=True, close_throw=False)
                return None
            self.release_move("knockback")
            self.processing, self.last_press = row, None
            self.pending = self.previous = self.candidate = self.prepared_for = None
            row.update(action="wait", reason="knockback_step", eligible=False, side=side)
        result = self.tap(side, cfg["pulse_sec"], at)
        if result == side:
            self.turn_done = self.clock()
            self.inward_after = self.turn_done + self.repeat_sec
        return result

    def stationary_attack(self, row, at, hp):
        with self.lock:
            if not self.check():
                return self.reason
            if hp is None or not self.hp_min < hp <= 100:
                return self.halt("health")
            self.release_move("stationary")
            self.pending = self.candidate = self.previous = self.prepared_for = None
            self.processing = row
            if (self.latest is not row or not row.get("eligible") or not row.get("position")
                    or row.get("action") != "attack" or row.get("side") not in ("left", "right")
                    or row["side"] != row.get("facing") or self.clock() < self.ready
                    or (self.turn_done is not None and at < self.turn_done)):
                return "idle"
            from src.decision.bounded_patrol import marked_low_throw
            marked = False
            if self.jump_combo and self.close_throw and row.get("reason") != "timed_attack":
                remaining = self.cfg.grace - (self.clock() - at)
                enough = remaining >= self.close_throw["min_frame_margin_sec"]
                marked = enough and marked_low_throw(row, self.close_throw)
                if self.throw_selection and (row.get("inference") or {}).get("evidence") == "predicted":
                    row["marked_check"] = dict(
                        result="frame_margin" if not enough else "authorized" if marked else "not_authorized",
                        remaining_ms=round(1000 * remaining, 2),
                        required_ms=round(1000 * self.close_throw["min_frame_margin_sec"], 2))
            if marked:
                row.update(stationary=False, throw_mode="normal", marked_low=True)
            elif row.get("reason") != "timed_attack" and self._continue_low_throw(row, self.clock()):
                row.update(stationary=False, continued_throw=True)
        result = self.tap("attack", self.strike, at)
        if result == "attack":
            self.last_cast = self.last_press
            self.ready = self.last_cast + self.repeat_sec
        return result

    def _try_close_throw(self, row, at, hp):
        c = self.close_throw
        if (not c or not row.get("close_throw") or not self.jump_combo
                or row.get("stationary") or row.get("throw_mode") == "high"
                or row.get("action") not in ("attack", "wait")
                or row.get("reason") not in ("direct", "cooldown", "local_attack")
                or row.get("phase") != "combat" or row.get("travel") or row.get("supply")
                or row.get("head_only") or row.get("camera_rebuilding")
                or not row.get("eligible") or not row.get("position")):
            return None
        side, ref = row.get("side"), row.get("platform")
        if (side not in ("left", "right") or row.get("facing") != side
                or not ref or not ref["left"] < ref["x"] < ref["right"]):
            return None
        room = ref["x"] - ref["left"] if side == "left" else ref["right"] - ref["x"]
        with self.lock:
            if not self.check():
                return self.reason
            if hp is None or not self.hp_min < hp <= 100:
                return self.halt("health")
            now = self.clock()
            if self.latest is not row:
                return "superseded"
            if now < at:
                return self.halt("clock")
            if not now < at + self.cfg.grace:
                return "discarded"
            if now >= row.get("valid_until", float("inf")):
                return "phase_end"
            if room <= max(self.cfg.margin, c["min_edge_margin_px"]):
                return "edge"
            if now < self.ready:
                return None
            if self.turn_done is not None and at < self.turn_done:
                return "await_fresh"
            remaining = min(at + self.cfg.grace, row.get("valid_until", float("inf"))) - now
            if remaining < c["min_frame_margin_sec"]:
                row["close_throw_reject"] = "insufficient_margin"
                return "close_throw_margin"
            self.release_move("close_throw")
            self.pending = self.candidate = self.previous = self.prepared_for = None
            self.processing, self.last_press = row, None
        result = self.tap("attack", self.strike, at)
        if result == "attack" and self.last_press is not None:
            if self.last_cast is not None:
                row["cast_gap_ms"] = round((self.last_press - self.last_cast) * 1000)
            self.last_cast = self.last_press
            self.ready = self.last_cast + self.repeat_sec
            self.prepared_for = None
        return result

    def timed_combo(self, row):
        if self.trajectory and row.get("throw_mode") == "high" and row.get("platform"):
            return self.trajectory["high_jump"]

    def attack_form(self, row, at):
        form = super().attack_form(row, at)
        if not self.throw_selection or not self.jump_combo or not self.close_throw:
            return form
        baseline = "ground" if form == "ground" else "high" if self.timed_combo(row) else "low"
        selected = self.throw_selection.choose(row, baseline, self.clock() - at, self.close_throw)
        # The selection can drop a jump, never create one or change its delay.
        return selected if selected in ("ground", "skip") else form

    def tap(self, action, duration, at):
        row = self.processing
        if not self._permitted(row, action):
            self.release_move("patrol_limit")
            self.last_press = self.pending = None
            row["patrol_rejected"] = action
            return "patrol_limit"
        if row.get("reason") == "occlusion_probe" and row.get("travel"):
            duration = self.probe_options["pulse_sec"]
        elif row.get("reason") == "minimap_recovery" and row.get("travel") and self.minimap_recovery_options:
            duration = float(self.minimap_recovery_options["pulse_sec"])
        elif self.ledge_options and row.get("travel"):
            reason = row.get("reason")
            if reason == "ledge_hop_up":
                duration = float(self.ledge_options["up_hold_sec"])
            elif reason == "ledge_hop_down":
                duration = float(self.ledge_options["down_hold_sec"])
            elif reason == "ledge_approach":
                duration = float(self.ledge_options["approach_pulse_sec"])
        track_hold = (self.explore_events is not None and action in ("left", "right")
                      and row.get("action") == action and not row.get("travel"))
        ev = None
        if track_hold and self.move_lease is not None and self.walk_smoothing:
            with self.lock:
                if not self.check():
                    return self.reason
                if self.move_lease.is_vetoed(at, action):
                    return "track_vetoed"
                now = self.clock()
                ev = self.move_lease.fresh_evidence(at, action, now)
                if (
                    ev is not None
                    and self.latest is row
                    and self.held == action
                    and now >= at + self.cfg.grace
                    and now < self.until <= ev.at + self.cfg.grace
                ):
                    self.expired = 0
                    return "hold_" + action
        if track_hold:
            with self.lock:
                prev_held = self.held
                prev_press = getattr(self, "press_row", None)
                result = super().tap(action, duration, at)
                if (
                    ev is not None
                    and result in (action, "hold_" + action)
                    and self.held == action
                    and self.until < ev.valid_until
                ):
                    self.until = ev.valid_until
                    if self.press_row is not None:
                        self.press_row["lease_renewed"] = True
                        self.press_row["renew_count"] = int(self.press_row.get("renew_count", 0)) + 1
                        self.press_row["renew_until"] = ev.valid_until
                if (result == action and self.held == action
                        and (prev_held != action or self.press_row is not prev_press)
                        and self.last_press is not None):
                    self._hold_seq += 1
                    self._active_hold_seq = self._hold_seq
                    self.explore_events.put(("start", self._active_hold_seq, action,
                                             self.last_press, row.get("reason")))
        else:
            result = super().tap(action, duration, at)
        if action == "attack" and "throw_choice" in row:
            jumped = row.get("jump_press_time") is not None
            pressed = result == "attack" or row.get("attack_press_time") is not None
            row["throw_choice"]["pressed"] = (
                ("jump_attack" if pressed else "jump_only") if jumped else ("attack" if pressed else "none"))
            if pressed and self.last_press is not None:
                row["throw_choice"]["actual_ms"] = round((self.last_press - at) * 1000, 2)
        if result == "attack":
            jumped = row.get("jump_press_time") is not None
            if jumped:
                high = bool(self.timed_combo(row))
                row["cast_mode"] = "high" if high else "low"
                row["cast_reason"] = ("terrain" if high else
                                      "marked_prediction" if row.get("marked_low") and
                                      (row.get("inference") or {}).get("evidence") == "predicted"
                                      else "paired_close" if row.get("marked_low") and row.get("paired_floor")
                                      else "marked_close" if row.get("marked_low")
                                      else "repeat" if row.get("continued_throw")
                                      else "close" if row.get("close_throw") else "standard")
                if row.get("paired_floor") and self.move_lease and self.knockback:
                    start = row["jump_press_time"]
                    self.move_lease.paired_jump = (row["paired_floor"], start,
                                                   start + self.knockback["lookahead_sec"])
            else:
                row["cast_mode"] = "ground"
                evidence = (row.get("inference") or {}).get("evidence")
                row["cast_reason"] = ("no_combo" if not self.jump_combo else
                                      "knockback" if row.get("knockback_inward") else
                                      "adaptive" if (row.get("throw_choice") or {}).get("baseline") == "low" else
                                      "prediction" if evidence == "predicted" else
                                      "no_support" if not row.get("platform") else
                                      "edge" if (row.get("patrol_bounds") or {}).get("state") not in (None, "inside")
                                      else row.get("reason"))
            # The physical cast still counts. Its old platform must not
            # authorize a new jump after an intervening supply notice.
            with self.lock:
                if not self._preempted_by_supply(at):
                    self._remember_low_throw(row)
        elif action != "attack" or row.get("jump_press_time") is not None:
            self.burst_anchor = None
        if (result == "attack" and self.shot_events is not None and row.get("aim")
                and self.last_press is not None):
            self.shot_events.put(Attempt(*row["aim"], row["throw_mode"], self.last_press,
                                         row.get("target_hp", 1.)))
        if (result == "attack" and self.local_events is not None
                and self.last_press is not None):
            self.local_events.put((row, self.last_press))
        return result

    def _short_step(self, row, at, hp):
        """When a walking lease would be too long, take one bounded step."""
        c = self.recovery_options
        side = row.get("step_side")
        if (not c or side not in ("left", "right") or row.get("reason") != "narrow_support"
                or row.get("action") != "pause" or row.get("phase") != "combat"
                or row.get("combat_lock") or row.get("travel") or row.get("supply")
                or not self._grounded(row) or at < self.step_after or at < self.ready):
            return None
        ref = row["platform"]
        probe = self.walk and row.get("probe_room", 0) >= self.walk["probe_clearance_px"]
        clearance = self.walk["probe_clearance_px"] if probe else c["step_clearance_px"]
        if abs(ref[side]-ref["x"]) < clearance:
            return None
        if hp is None or not self.hp_min < hp <= 100:
            return self.halt("health")
        self.release_move("short_step")
        self.processing, self.pending = row, None
        self.candidate = self.previous = self.prepared_for = None
        result = self.tap(side, self.walk["probe_sec"] if probe else c["step_sec"], at)
        if result == side:
            self.step_after = self.clock()+c["retry_sec"]
            row["short_step"] = side
        return result

    def _near_edge_turn(self, row, at, hp):
        """A confirmed facing correction is a tap, never a walking lease."""
        c = self.recovery_options
        side, ref = row.get("side"), row.get("platform")
        if (not c or not ref or not row.get("position") or row.get("head_only")
                or not row.get("eligible") or row.get("focus_evidence") == "label"
                or row.get("action") not in ("attack", "wait") or side not in ("left", "right")
                or row.get("facing") not in ("left", "right") or row["facing"] == side
                or not ref["left"] < ref["x"] < ref["right"]
                or row.get("turn_room", self.cfg.margin) < c["turn_clearance_px"]
                or not c["turn_clearance_px"] <= abs(ref[side]-ref["x"]) <= self.cfg.margin):
            return None
        with self.lock:
            now = self.clock()
            if (self.latest is not row or not 0 <= now-at < self.cfg.grace
                    or not self.candidate or self.candidate[0] != side
                    or not 0 < at-self.candidate[1] <= self.cfg.grace
                    or now < self.ready or self.turn_done is not None and
                    now-self.turn_done < c["retry_sec"]):
                return None
            if hp is None or not self.hp_min < hp <= 100:
                return self.halt("health")
            self.release_move("edge_turn")
            self.processing, self.last_press = row, None
            self.pending = self.candidate = self.previous = self.prepared_for = None
        result = self.tap(side, c["turn_sec"], at)
        if result == side:
            row["edge_turn"] = side
            self.turn_done = self.clock()
        return result

    def _combat_priority(self, row, at):
        """Measure progress by actual casts. A blocked turn is not a cast."""
        if (row.get("phase") != "combat" or row.get("travel") or row.get("supply")
                or not row.get("combat_lock")):
            self.lock_since = None
            return False
        if self.lock_since is None:
            self.lock_since = at
        c = self.recovery_options
        if not c:
            return True
        since = self.lock_since
        if self.last_cast is not None:
            since = max(since, self.last_cast)
        if at-since < c["unlock_sec"] or not self._grounded(row):
            return True
        if row["action"] == "pause" or (row.get("eligible") and row.get("side") == row.get("facing")):
            return True
        # Rebuild the turn decision from fresh observations. Give outstanding
        # utility tasks a chance before starting the next bounded attempt.
        self.pending = self.candidate = self.previous = self.prepared_for = None
        self.lock_since = None
        row["combat_recheck"] = True
        return False

    @staticmethod
    def _grounded(row):
        ref = row.get("platform")
        return (ref and row.get("position") and not row.get("head_only")
                and row.get("facing") in ("left", "right")
                and not row.get("camera_rebuilding") and ref["left"] < ref["x"] < ref["right"])

    def _utility_grounded(self, row):
        return bool(row.get("platform"))

    def apply(self, row, at, hp):
        if row.get("reason") == "map_review":
            self.release_move("map_review")
            return "map_review"
        if self.burst_anchor and (row.get("phase") != "combat" or row.get("travel")
                                  or row.get("supply") or row.get("camera_rebuilding")
                                  or row.get("camera", {}).get("view") == "shift"):
            self.burst_anchor = None
        if row.get("supply") in ("potion_hp", "potion_mp") and hasattr(self, "yield_to_supply"):
            return super().apply(row, at, hp)
        # A fresh inward return takes precedence over starting a buff or feed.
        # Keep any already-running buff recovery and the normal movement guards.
        retreat = (row.get("patrol_bounds") or {}).get("return_side")
        if (retreat and not row.get("travel") and not row.get("supply")
                and (row.get("action") == "pause"
                     or (row.get("reason") == "bounds_return" and row.get("action") == retreat))):
            self.burst_anchor = self.lock_since = None
            if row["action"] == "pause" or not self.buffs or at >= self.timers.blocked_until:
                return super().apply(row, at, hp)
        if row.get("travel") and row.get("reason") in LEDGE_MOVE_REASONS and not row.get("supply"):
            is_hop = row.get("reason") in LEDGE_HOP_REASONS
            action_kind = "ledge_hop" if is_hop else "ledge_approach"
            token = row.get("ledge_token")
            self.release_move("ledge_move")
            if row.get("action") in ("left", "right"):
                with self.lock:
                    self.last_press = None
                    if not self.check():
                        row["ledge_reject_reason"] = self.reason
                        self._emit_ledge_feedback(token, "aborted", self.reason, self.clock(), action_kind, self._ledge_meta(row))
                        return self.reason
                    if hp is None or not self.hp_min < hp <= 100:
                        reason = self.halt("health")
                        row["ledge_reject_reason"] = reason
                        self._emit_ledge_feedback(token, "aborted", reason, self.clock(), action_kind, self._ledge_meta(row))
                        return reason
                    now = self.clock()
                    if self.latest is not None and self.latest is not row:
                        row["ledge_reject_reason"] = "superseded"
                        self._emit_ledge_feedback(token, "aborted", "superseded", now, action_kind, self._ledge_meta(row))
                        return "superseded"
                    blocked = self._check_ledge_margin(row, at, now, token, is_hop)
                    if blocked is not None:
                        return blocked
                result = super().apply(row, at, hp)
                now = self.clock()
                press_at = self.last_press
                held_sec = max(0.0, now - press_at) if press_at is not None else 0.0
                hold_ms = round(held_sec * 1000, 1) if press_at is not None else None
                cancelled = self.cancel.is_set()
                min_hold = (
                    self.walk_smoothing["min_hop_margin_sec" if is_hop else "min_approach_margin_sec"]
                    if self.walk_smoothing else 0.0
                )
                if press_at is not None:
                    row["ledge_press_at"] = press_at
                    row["ledge_release_at"] = now
                    row["ledge_hold_ms"] = hold_ms
                meta = self._ledge_meta(row, press_at=press_at, release_at=now if press_at is not None else None, hold_ms=hold_ms)
                if (
                    result == row["action"]
                    and press_at is not None
                    and not self.reason
                    and not (cancelled and held_sec < min_hold)
                ):
                    self._emit_ledge_feedback(token, "sent", press_at, held_sec, now, action_kind, meta)
                else:
                    abort_reason = (
                        self.reason
                        or ("insufficient_margin" if result == "ledge_margin" else None)
                        or ("ledge_interrupted" if (result == row["action"] and cancelled) else str(result))
                    )
                    row["ledge_reject_reason"] = abort_reason
                    self._emit_ledge_feedback(token, "aborted", abort_reason, now, action_kind, meta)
                return result
            self.last_press = None
            row["ledge_reject_reason"] = "invalid_action"
            self._emit_ledge_feedback(token, "aborted", "invalid_action", self.clock(), action_kind, self._ledge_meta(row))
            return "idle"
        if (self._combat_priority(row, at)
                and (not self.buffs or at >= self.timers.blocked_until)):
            avoid = self._avoid_knockback(row, at, hp)
            if avoid is not None:
                return avoid
            if row.get("stationary"):
                return self.stationary_attack(row, at, hp)
            close = self._try_close_throw(row, at, hp)
            if close is not None:
                return close
            turn = self._near_edge_turn(row, at, hp)
            return turn if turn is not None else super().apply(row, at, hp)
        # A travel veto only prevents movement. All safety pauses remain binding.
        walking_only = (row.get("action") == "pause"
                        and row.get("reason") in ("narrow_support", "edge_guard")
                        and self._grounded(row))
        if (walking_only and not row.get("hungry") and at >= self.food_ready
                and (not self.buffs or (at >= self.timers.blocked_until and self.timers.due(at) is None))):
            step = self._short_step(row, at, hp)
            if step is not None:
                return step
        # Space food and buffs apart without blocking a new target or potion.
        if at < self.food_ready:
            return super().apply(row, at, hp)
        if (row.get("hungry") and self.feed_events is not None and "pet_food" in self.bindings
                and row.get("phase") == "combat" and self._utility_grounded(row) and not row.get("supply")
                and not row.get("travel") and (row.get("action") != "pause" or walking_only)
                and (not self.buffs or self.last_cast is None or
                     at >= self.last_cast + self.buffs["after_attack_sec"])
                and (not self.buffs or at >= self.timers.blocked_until)):
            if hp is None or not self.hp_min < hp <= 100:
                return self.halt("health")
            with self.lock:
                self.release_move("pet_food")
                self.pending = self.candidate = self.previous = self.prepared_for = None
                self.processing = row
            result = self.tap("pet_food", self.strike, at)
            if result == "pet_food":
                sent = self.clock()
                self.feed_events.put(sent)
                self.food_ready = sent + (self.buffs["after_buff_sec"] if self.buffs else self.strike)
            return result
        if (not self.buffs or row.get("supply") or row.get("travel")
                or row.get("phase") != "combat"):
            return super().apply(row, at, hp)
        if row.get("marked_walk") and not row.get("platform") and at >= self.timers.blocked_until:
            return super().apply(row, at, hp)
        # Never hold a safe search move behind a buff waiting for pose confirmation.
        if ((row.get("action") == "pause" and not walking_only) or
                (row.get("action") in ("left", "right") and not row.get("eligible")
                 and row.get("facing") is None and row.get("platform")
                 and at >= self.timers.blocked_until)):
            return super().apply(row, at, hp)
        now = self.clock()
        name = self.timers.due(now)
        if name is None and at >= self.timers.blocked_until:
            return super().apply(row, at, hp)

        self.last_press = self.pending = self.previous = self.candidate = self.prepared_for = None
        key = None
        try:
            with self.lock:
                if not self.check():
                    return self.reason
                if hp is None or not self.hp_min < hp <= 100:
                    return self.halt("health")
                self.release_move("buff")
                if self.latest is not row or not 0 <= self.clock()-at <= self.cfg.grace:
                    return "superseded"
                if at < self.timers.blocked_until:
                    return "buff_recovery"
                if self.last_cast is not None and at < self.last_cast + self.buffs["after_attack_sec"]:
                    return "buff_wait_attack"
                if not self._utility_grounded(row) or not (
                        row.get("facing") in ("left", "right")
                        or self.pose_missing and row.get("facing") is None and row.get("position")
                        and not row.get("head_only") and not row.get("camera_rebuilding")):
                    return "buff_wait_ground"
                self._turn_receipt = None
                key = self.buffs["keys"][name]
                self.processing = row
                self.active = "buff"
                self.cancel.clear()
                self.last_press = self.clock()
                row["buff"] = name
                self.keys.key_down(key)
            self.cancel.wait(self.strike)
        finally:
            if key is not None:
                with self.lock:
                    self.keys.key_up(key)
                    self.active = None
        if self.reason:
            return self.reason
        self.timers.sent(name, self.last_press, self.buffs["after_buff_sec"])
        self.ready = max(self.ready, self.timers.blocked_until)
        return "buff_" + name


class StationaryExecutor(PriorityExecutor):
    """Execute stationary jump-throws and short turn taps while reusing supply, buff, and safety guards."""

    def __init__(self, *args, loot_events=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.return_pulse = kwargs["cfg"].get("return_pulse")
        self.loot_cfg = kwargs["cfg"].get("stationary_loot")
        self.loot_events = loot_events
        self.loot_enabled = bool(self.loot_cfg)
        self.loot_pulse = None
        if self.loot_enabled:
            self.loot_pulse = float(self.loot_cfg["pulse_sec"])
            if not 0 < self.loot_pulse < self.cfg.grace:
                raise ValueError("Invalid stationary loot pulse")
            raw_loot_key = self.loot_cfg.get("loot_key")
            loot_key = raw_loot_key.strip().lower() if isinstance(raw_loot_key, str) else ""
            if not loot_key:
                raise ValueError("Invalid stationary loot key")
            bindings = args[1] if len(args) > 1 else kwargs.get("bindings", {})
            reserved = set(self.bindings.values())
            for k in ("up", "down", "jump", "pet_food"):
                val = bindings.get(k)
                if isinstance(val, str) and val.strip():
                    reserved.add(val.strip().lower())
            if self.buffs:
                reserved.update(self.buffs["keys"].values())
            exit_hide = bindings.get("exit_hide")
            if isinstance(exit_hide, dict) and isinstance(exit_hide.get("key"), str) and exit_hide["key"].strip():
                reserved.add(exit_hide["key"].strip().lower())
            if loot_key in reserved:
                raise ValueError("Conflicting stationary loot key")
            self.bindings["loot"] = loot_key
        self.direct_stationary = kwargs["cfg"].get("direct_stationary", False)
        if not self.direct_stationary and (not self.jump_combo or not self.trajectory or "high_jump" not in self.trajectory):
            raise ValueError("--stationary requires jump_combo and trajectory.high_jump")
        self.knockback = None
        self.close_throw = None
        self.recovery_options = None
        self.ledge_options = None
        self.walk_smoothing = None
        self.probe_options = None
        self.minimap_recovery_options = None
        self.move_lease = None
        self.explore_events = None
        self.ledge_events = None
        self.local_events = None
        self.shot_events = None

    def _utility_grounded(self, row):
        return bool(
            row.get("position")
            and not row.get("head_only")
            and (row.get("facing") in ("left", "right") or self.pose_missing and row.get("facing") is None)
        )

    def timed_combo(self, row):
        if self.trajectory and row.get("throw_mode") == "high" and row.get("stationary_mode"):
            return self.trajectory["high_jump"]
        return None

    def tap(self, action, duration, at):
        row = self.processing
        if action in ("left", "right") and (
            row.get("action") != "attack"
            or row.get("stationary_turn") is not True
            or duration > self.turn
        ):
            return "stationary_move_blocked"
        if action == "loot" and (
            not self.loot_enabled
            or row.get("reason") != "stationary_loot_pick"
            or row.get("stationary_loot_pick") is not True
            or "loot" not in self.bindings
            or duration > self.strike
        ):
            return "stationary_move_blocked"
        if action not in ("attack", "left", "right", "pet_food", "loot"):
            return "stationary_move_blocked"
        return super().tap(action, duration, at)

    def publish(self, row, channel):
        with self.lock:
            proc_reason = self.processing.get("reason") if self.processing else None
            if (self.active in ("left", "right") and proc_reason in ("stationary_return", "stationary_loot")
                    and (row.get("reason") != proc_reason or row.get("supply") or row.get("hungry")
                         or row.get("action") == "pause" or row.get("side") != self.active)):
                self.cancel.set()
            elif (self.active == "loot" and proc_reason == "stationary_loot_pick"
                    and (row.get("reason") != "stationary_loot_pick" or row.get("supply")
                         or row.get("hungry") or row.get("action") == "pause")):
                self.cancel.set()
            super().publish(row, channel)

    def _apply_stationary_loot(self, row, at, hp):
        from src.decision.v09 import Executor

        is_pick = row.get("reason") == "stationary_loot_pick"
        with self.lock:
            self.processing = row
            self.last_press = None
            if not self.check():
                row["loot_reject_reason"] = self.reason
                return self.reason
            if hp is None or not self.hp_min < hp <= 100:
                reason = self.halt("health")
                row["loot_reject_reason"] = reason
                return reason
            now = self.clock()
            if self.latest is not row:
                self.pending = None
                row["loot_reject_reason"] = "superseded"
                return "superseded"
            if now < at:
                reason = self.halt("clock")
                row["loot_reject_reason"] = reason
                return reason
            if now - at > self.cfg.grace:
                self.pending = None
                self.expired += 1
                result = self.halt("expired") if self.expired >= self.max_expired else "discarded"
                row["loot_reject_reason"] = result
                return result
            if now >= row.get("valid_until", float("inf")):
                self.pending = None
                row["loot_reject_reason"] = "phase_end"
                return "phase_end"
            if not self.loot_enabled:
                row["loot_reject_reason"] = "disabled"
                return "loot_blocked"
            if row.get("supply"):
                row["loot_reject_reason"] = "supply"
                return "loot_blocked"
            if row.get("hungry"):
                row["loot_reject_reason"] = "hungry"
                return "loot_blocked"
            if row.get("action") != "wait" or not self._utility_grounded(row):
                row["loot_reject_reason"] = "ungrounded"
                return "loot_blocked"
            if now < self.ready:
                row["loot_reject_reason"] = "cast_cooldown"
                return "loot_blocked"
            if self.turn_done is not None and at < self.turn_done:
                row["loot_reject_reason"] = "await_fresh"
                return "await_fresh"
            if is_pick:
                if row.get("stationary_loot_pick") is not True or "loot" not in self.bindings:
                    row["loot_reject_reason"] = "invalid_pick"
                    return "loot_blocked"
                duration = self.strike
                target_action = "loot"
            else:
                side = row.get("side")
                if not self.loot_pulse or row.get("stationary_loot_move") is not True or side not in ("left", "right"):
                    row["loot_reject_reason"] = "invalid_side"
                    return "loot_blocked"
                duration = self.loot_pulse
                target_action = side
            row["valid_until"] = min(at + self.cfg.grace, row["valid_until"])
            if now >= row["valid_until"]:
                row["loot_reject_reason"] = "expired"
                return "discarded"
            self.pending = None
        result = self.tap("loot", duration, at) if is_pick else Executor.tap(self, target_action, duration, at)
        if result == target_action and self.last_press is not None:
            self.expired = 0
            self.turn_done = self.clock()
            if is_pick:
                if self.loot_events is not None:
                    self.loot_events.put((self.last_press, row.get("loot_target_x")))
                return "loot_pick"
            prefix = "loot_return_" if row.get("loot_stage") == "returning" else "loot_approach_"
            return prefix + target_action
        row["loot_reject_reason"] = result
        return result

    def _apply_stationary(self, row, at, hp):
        if row.get("reason") in ("stationary_loot", "stationary_loot_pick"):
            return self._apply_stationary_loot(row, at, hp)
        if row.get("reason") == "stationary_return":
            # Use the interruptible single tap, never the patrol hold/renew path.
            from src.decision.v09 import Executor
            with self.lock:
                self.processing = row
                self.last_press = None
                if not self.check():
                    row["return_reject_reason"] = self.reason
                    return self.reason
                if hp is None or not self.hp_min < hp <= 100:
                    reason = self.halt("health")
                    row["return_reject_reason"] = reason
                    return reason
                now = self.clock()
                if self.latest is not row:
                    self.pending = None
                    row["return_reject_reason"] = "superseded"
                    return "return_blocked"
                if now < at:
                    reason = self.halt("clock")
                    row["return_reject_reason"] = reason
                    return reason
                if now - at > self.cfg.grace:
                    self.pending = None
                    self.expired += 1
                    result = self.halt("expired") if self.expired >= self.max_expired else "discarded"
                    row["return_reject_reason"] = result
                    return result
                if now >= row.get("valid_until", float("inf")):
                    self.pending = None
                    row["return_reject_reason"] = "phase_end"
                    return "phase_end"
                is_handover = row.get("stationary_return_handover") is True
                pulse = self.return_pulse if self.return_pulse else (self.loot_pulse if is_handover else None)
                side = row.get("side")
                if not pulse:
                    row["return_reject_reason"] = "disabled"
                    return "return_blocked"
                if side not in ("left", "right"):
                    row["return_reject_reason"] = "invalid_side"
                    return "return_blocked"
                if row.get("action") != "wait" or not self._utility_grounded(row):
                    row["return_reject_reason"] = "ungrounded"
                    return "return_blocked"
                if row.get("supply"):
                    row["return_reject_reason"] = "supply"
                    return "return_blocked"
                if row.get("hungry"):
                    row["return_reject_reason"] = "hungry"
                    return "return_blocked"
                if now < self.ready:
                    row["return_reject_reason"] = "cast_cooldown"
                    return "return_blocked"
                if self.turn_done is not None and at < self.turn_done:
                    row["return_reject_reason"] = "await_fresh"
                    return "await_fresh"
                row["valid_until"] = min(at + self.cfg.grace, row["valid_until"])
                if now >= row["valid_until"]:
                    row["return_reject_reason"] = "expired"
                    return "discarded"
                self.pending = None
            result = Executor.tap(self, side, pulse, at)
            if result == side and self.last_press is not None:
                self.expired = 0
                self.turn_done = self.clock()
                return "return_" + side
            row["return_reject_reason"] = result
            return result
        with self.lock:
            self.processing = row
            self.last_press = None
            if not self.check():
                return self.reason
            if hp is None or not self.hp_min < hp <= 100:
                return self.halt("health")
            now = self.clock()
            if self.latest is not row:
                self.pending = None
                return "superseded"
            if now < at:
                return self.halt("clock")
            if row.get("action") == "wait":
                self.pending = None
                if 0 <= now - at <= self.cfg.grace:
                    self.expired = 0
                return "idle"
            if now - at > self.cfg.grace:
                self.pending = None
                self.expired += 1
                return self.halt("expired") if self.expired >= self.max_expired else "discarded"
            if now >= row.get("valid_until", float("inf")):
                self.pending = None
                return "phase_end"
            self.expired = 0
            side, facing = row.get("side"), row.get("facing")
            if (
                row.get("action") != "attack"
                or row.get("eligible") is not True
                or not row.get("position")
                or row.get("head_only")
                or side not in ("left", "right")
                or not (facing in ("left", "right") or self._direct_without_pose(row))
                or row.get("throw_mode") not in (
                    ("ground",) if self.direct_stationary or self.pose_missing else ("normal", "high"))
            ):
                self.pending = None
                return "idle"
            if now < self.ready:
                return "idle"
            if self.turn_done is not None and at < self.turn_done:
                return "await_fresh"
            if facing != side and not self._can_follow_turn(row, at):
                self.pending = None
                # A delayed pose update must not turn consecutive taps into walking.
                if self.turn_done is not None and at - self.turn_done < self.repeat_sec:
                    return "await_turn"
                row["stationary_turn"] = True
                need_turn = True
            else:
                self.pending = None
                need_turn = False
        if need_turn:
            result = self.tap(side, self.turn, at)
            if result == side:
                self.turn_done = self.clock()
            return result
        result = self.tap("attack", self.strike, at)
        if result == "attack" and self.last_press is not None:
            if self.last_cast is not None:
                row["cast_gap_ms"] = round((self.last_press - self.last_cast) * 1000)
            self.last_cast = self.last_press
            self.ready = self.last_press + self.repeat_sec
        return result

    def apply(self, row, at, hp):
        self.burst_anchor = None
        if row.get("supply") in ("potion_hp", "potion_mp"):
            return super().apply(row, at, hp)
        with self.lock:
            self.processing = row
            self.last_press = None
            if not self.check():
                return self.reason
            if hp is None or not self.hp_min < hp <= 100:
                return self.halt("health")
        if row.get("phase") != "combat" or row.get("travel"):
            self.pending = None
            return "idle"
        if row.get("action") == "pause":
            self.pending = None
            return "idle"
        if row.get("action") not in ("attack", "wait"):
            self.pending = None
            return "stationary_move_blocked"
        if at >= self.food_ready:
            hungry_ready = (
                row.get("hungry")
                and self.feed_events is not None
                and "pet_food" in self.bindings
                and self._utility_grounded(row)
                and (not self.buffs or (
                    at >= self.timers.blocked_until
                    and (self.last_cast is None or at >= self.last_cast + self.buffs["after_attack_sec"])
                ))
            )
            if hungry_ready:
                return super().apply(row, at, hp)
            if self.buffs and (at < self.timers.blocked_until or self.timers.due(self.clock()) is not None):
                return super().apply(row, at, hp)
        return self._apply_stationary(row, at, hp)


def stationary_variant(platform_class=StationaryPlatform, *, executor_class=StationaryExecutor):
    strikes, feeds, loots = SimpleQueue(), SimpleQueue(), SimpleQueue()
    return (
        partial(platform_class, feed_events=feeds, loot_events=loots),
        partial(executor_class, strikes=strikes, feed_events=feeds, loot_events=loots),
        TailImages,
    )


def variant(platform_class=PriorityPlatform, *, executor_class=PriorityExecutor):
    """Each run owns one set of channels, shared only by its planner and executor."""
    channels = dict(strikes=SimpleQueue(), feed_events=SimpleQueue(), shot_events=SimpleQueue(),
                    local_events=SimpleQueue(), explore_events=SimpleQueue(),
                    ledge_events=SimpleQueue(), move_lease=MoveLease())
    return partial(platform_class, **channels), partial(executor_class, **channels), TailImages


if __name__ == "__main__":
    from tools.native_routes import LocalEditor
    from tools.route_channel import bind_channel
    with bind_channel(LocalEditor()):
        main(variant=variant(), stationary_variant=stationary_variant(), description=__doc__,
             custom_trial=True, floor_strategy=True, default_seconds=DEFAULT_SECONDS)
