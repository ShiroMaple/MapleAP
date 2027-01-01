"""MSCW stationary planner. It has no input controller or dependency on the CLI."""
import math
from contextlib import nullcontext
from dataclasses import asdict, replace
from queue import Empty
from time import monotonic
from types import SimpleNamespace

import cv2

from src.core import frame_work
from src.safety.lie_detector import WarningScanDelayed
from src.decision.patrol_options import DEFAULT_SECONDS
from src.decision.attack_strategy import RectAttackRange
from src.decision.recovery_v132 import RecoveringPlate, recovery_settings
from src.decision.runtime_bindings import load_pet_feed
from src.decision.scene_policy import Policy, ScenePolicy
from src.decision.stationary import select_stationary_target, validate_stationary_profile
from src.decision.stationary_plate import StationaryPlate
from src.decision.throw_cone import ThrowCone
from src.decision.v09 import NameplateUnavailable, command, locate, settings as v09_settings, template
from src.decision.v10 import V10Pipeline, V10Pose, v10_settings
from src.decision.v112 import settings as v112_settings
from src.decision.v132 import passage_settings
from src.safety.supply import SupplyGuard, inspect_supply_frame
from src.scene.aggregate import DensitySettings
from src.scene.dynamic import Seed
from src.scene.motion import MotionSettings, Nameplate
from src.vision.edge_targets import detect_edge_targets
from src.vision.health import HealthBarReader
from src.vision.map_species import MapSpeciesProbe
from src.vision.mob_templates import TemplateProbe, with_candidate_templates
from src.vision.potion_stock import PotionStockMonitor


class StationaryPlatform:
    """Stationary combat using fresh detections and the selected profile's attack geometry."""

    version = "0.14"

    def __init__(
        self,
        profile,
        plate,
        warning,
        *,
        window_id=0,
        executing=False,
        seconds=DEFAULT_SECONDS,
        include_candidates=False,
        hp_pct=None,
        mp_pct=None,
        floor_strategy="auto",
        feed_events=None,
        stationary_return=False,
        stationary_return_priority_px=None,
        stationary_loot=False,
        loot_events=None,
    ):
        del executing, floor_strategy
        if seconds <= 0:
            raise ValueError("Expected a positive duration in seconds")
        cone_cfg = validate_stationary_profile(profile)
        if include_candidates:
            profile = with_candidate_templates(profile)
        self.seconds = seconds
        self.deadline = None
        self.warning = warning
        self.stop_reason = None
        self.profile = profile["profile_name"]
        self.camera_profile = dict(profile, stationary_edge_plate=True)
        self.window_id = window_id
        self.feed_events = feed_events
        self.stability = v112_settings(profile)
        self.cfg = v09_settings(profile)
        self.v10_cfg = v10_settings(profile)
        options = passage_settings(profile)
        supply = self.v10_cfg["supply"]
        supply["hp_stop_pct"] = float(options["supply"]["hp_stop_pct"])
        if not 0 < supply["hp_stop_pct"] < 100:
            raise ValueError("Invalid trial health stop threshold")
        defaults = profile["loadout"]["character"]["supply"]
        for key, value in (("hp_heal_pct", hp_pct), ("mp_heal_pct", mp_pct)):
            threshold = float(defaults[key] if value is None else value)
            if not 0 <= threshold <= 100:
                raise ValueError(f"{key} must be between 0 and 100")
            supply[key] = threshold
        self.supply_guard = SupplyGuard(supply)
        job = profile["loadout"]["job"]
        self.supply_guard.animation = job.get("hp_animation")
        self.supply_guard.allow_mp_during_hp_cooldown = job.get("allow_mp_during_hp_cooldown", False)
        vision = profile["vision"]
        detection = vision["detection"]
        self.size = tuple(detection["mob_appearance"]["frame_size"])
        self.glyph_min = vision["player_tracker"]["glyph_min_gray"]
        self.motion = MotionSettings(**detection["motion"])
        if not self.motion.support or "plate_offset" not in self.motion.support:
            raise ValueError("Missing plate_offset for stationary mode")
        local = profile["navigation"]["local_target"]
        combat = profile["combat"]
        max_gap = float(self.v10_cfg["runtime"]["max_gap_sec"])
        density = DensitySettings(
            **detection["density"],
            reach=combat["attack_reach_x"],
            up=combat["attack_reach_up"],
            down=combat["attack_reach_down"],
            feet_offset=local["feet_offset_px"],
            floor_tolerance=local["floor_tolerance_px"],
        )
        base_policy = Policy.from_profile(
            profile,
            dict(version="0.6", profile=self.profile, density_settings=asdict(density)),
        )
        policy_cfg = replace(base_policy, gap=max_gap)
        base_scene_policy = ScenePolicy(policy_cfg)
        self.plate_offset = float(self.motion.support["plate_offset"])
        self.origin_offset = float(density.feet_offset + self.plate_offset)
        self.pose_missing = not profile["loadout"]["character"].get("poses_ready", True)
        # With no calibrated facing, use only a fresh, same-layer target.
        # Acknowledging a direction tap must never authorize a jump.
        self.direct_stationary = not cone_cfg
        if self.direct_stationary or self.pose_missing:
            self.cone = RectAttackRange(reach=density.reach, deadzone=base_scene_policy.cfg.deadzone,
                                        up=density.up, down=density.down, floor_tolerance=density.floor_tolerance,
                                        feet_offset=density.feet_offset, plate_offset=self.plate_offset)
            self.vertical_padding = 0
        else:
            self.cone = ThrowCone(cone_cfg)
            self.vertical_padding = int(cone_cfg["search_padding_px"])
        self.trajectory = dict(cone_cfg.get("trajectory", {}))
        self.policy = base_scene_policy
        self.age_limit = float(local["max_age_sec"])
        self.center = plate
        self.pose = V10Pose(self.cfg, self.v10_cfg["pose"])
        raw_probe = TemplateProbe.for_live(detection)
        self.discovery = self.probe = MapSpeciesProbe(raw_probe, self.v10_cfg["probe"])
        self.radius = round(density.reach + self.motion.search_px)
        self.above = max(p[4] for p in self.probe.poses) + self.motion.search_px
        self.below = round(density.floor_tolerance + self.motion.search_px)
        self.minimum = self.probe.settings["min_fraction"]
        self.stock_monitor = PotionStockMonitor()
        self.hp_reader = HealthBarReader()
        self.potion_stock_cfg = vision.get("potion_stock")
        self.potion_keys = (
            self.v10_cfg["keybindings"]["potion_hp"],
            self.v10_cfg["keybindings"]["potion_mp"],
        )
        self._stock_seq = 0
        self.recovery = recovery_settings(profile)
        self.plate_cfg = vision["player_tracker"].get("stationary_recovery")
        self.calibrated_plate = None
        if self.plate_cfg:
            self.recovery = replace(self.recovery, timeout_s=self.plate_cfg["timeout_s"],
                                    confirm_step_px=self.plate_cfg["confirm_step_px"])
            self.calibrated_plate = template(self.cfg, self.cfg["plate"])
        self.lost_at = None
        self.previous = None
        self.food = profile["loadout"]["character"].get("pet_food")
        if self.food:
            self.pet = load_pet_feed(profile)
        self.scene = SimpleNamespace(
            seed=Seed(plate, auto_floor=False),
            plate=None,
            last=None,
            recoveries=0,
            camera=SimpleNamespace(metrics={"view": "stationary"}),
        )
        self.search = SimpleNamespace(options={"mode": "stationary"})
        repeat_sec = float(job["repeat_sec"])
        if not math.isfinite(repeat_sec) or repeat_sec < base_scene_policy.cfg.cooldown:
            raise ValueError("Invalid repeat interval")
        self.cfg = dict(
            profile=self.cfg["profile"],
            character=self.cfg["character"],
            pose=self.cfg["pose"],
            search=dict(interval=self.cfg["search"]["interval"], max_expired=self.cfg["search"]["max_expired"]),
            rope=self.cfg["rope"],
            repeat=dict(repeat_sec=repeat_sec),
            follow=dict(casts={}),
            trajectory=self.trajectory,
            stationary=True,
            direct_stationary=self.direct_stationary,
        )
        self._max_gap_sec = max_gap
        self.return_policy = None
        self.return_enabled = bool(stationary_return)
        self.loot_policy = None
        self.loot_events = loot_events if stationary_loot else None
        if stationary_return or stationary_loot:
            from src.decision.stationary_return import StationaryReturn
            self.return_policy = StationaryReturn(
                profile, persistent=bool(stationary_return), priority_px=stationary_return_priority_px
            )
            if stationary_return:
                self.cfg["return_pulse"] = float(job["knockback"]["pulse_sec"])
                if not 0 < self.cfg["return_pulse"] < self.policy.cfg.grace:
                    raise ValueError("Invalid stationary return pulse")
        if stationary_loot:
            from src.decision.stationary_loot import StationaryLoot
            self.loot_policy = StationaryLoot(profile, self.return_policy, loot_events=self.loot_events)
            self.cfg["stationary_loot"] = dict(
                loot_key=self.loot_policy.cfg["loot_key"],
                pulse_sec=self.loot_policy.pulse_sec,
            )

    def _stationary_movement(self, frame, row, hp, at):
        """Give the current trip exclusive direction control through its final frame."""
        home, loot = self.return_policy, self.loot_policy
        can_move = not row.get("supply") and not row.get("hungry") and row["action"] != "pause"

        if loot is not None and home.origin is not None and loot.active:
            intent = loot.step(
                frame, row, hp, at,
                combat_idle=row["action"] == "wait" and row["reason"] == "empty",
                supply_active=bool(row.get("supply")),
                hungry_active=bool(row.get("hungry")),
                return_active=False,
            )
            loot_status = row.get("stationary_loot", {}).get("status")
            if not loot.active and loot_status == "return_timeout":
                home.begin_loot_handover(at, hp)
                row["return_status"] = "loot_timeout_handover"
                return
            arrived = loot_status == "returned"
            home.yield_to_loot(at, hp, arrived_origin=arrived)
            if self.return_enabled:
                row["return_status"] = "loot_active"
            if intent and can_move:
                row.update(intent)
            return

        if home.origin is None or self.return_enabled or home.handover_active:
            direction = home.step(frame, row, hp, at)
            if direction and can_move and (self.return_enabled or row.get("stationary_return_handover") is True):
                row.update(command("wait", "stationary_return", direction))
                return
            if can_move and row.get("return_hold_attack"):
                row.update(command("wait", "stationary_return_settling"))
                return
            if (
                loot is not None
                and self.return_enabled
                and home.at_origin
                and not home.active
                and not home.handover_active
            ):
                intent = loot.step(
                    frame, row, hp, at,
                    combat_idle=row["action"] == "wait" and row["reason"] == "empty",
                    supply_active=bool(row.get("supply")),
                    hungry_active=bool(row.get("hungry")),
                    return_active=False,
                )
                if loot.active:
                    home.yield_to_loot(at, hp)
                    row["return_status"] = "loot_active"
                    if intent and can_move:
                        row.update(intent)
            return

        if loot is not None:
            intent = loot.step(
                frame, row, hp, at,
                combat_idle=row["action"] == "wait" and row["reason"] == "empty",
                supply_active=bool(row.get("supply")),
                hungry_active=bool(row.get("hungry")),
                return_active=False,
            )
            if loot.active:
                home.yield_to_loot(at, hp)
                if intent and can_move:
                    row.update(intent)

    def read_vitals(self, frame):
        return V10Pipeline.read_vitals(self, frame)

    def warmup_frame(self, frame):
        if frame is None or frame.shape != (*self.size[::-1], 3):
            return
        self.warning.poll(frame)
        self.pose.read(frame, self.center)
        self.read_vitals(frame)

    def detect(self, frame):
        return detect_edge_targets(self, frame)

    def stop(self, reason):
        self.stop_reason = self.stop_reason or reason
        return dict(
            action="pause",
            reason=self.stop_reason,
            side=None,
            eligible=False,
            target_dx=None,
            phase="combat",
            travel=False,
            platform=None,
            stationary_mode=True,
        )

    def _edge_position(self, x):
        w = self.motion.plate_size[0]
        return x < w // 2 or x + w - w // 2 > self.size[0]

    def _stationary_facing(self, frame, position):
        if self.pose_missing:
            return None
        x, y = position
        if not self._edge_position(x):
            return self.pose.read(frame, position)
        cfg = self.pose.cfg
        if not cfg.get("face_crop"):
            return None
        l, t, r, b = cfg["face_crop"]
        dx, dy, right, bottom = cfg["region"]
        scores = []
        for side in ("left", "right"):
            sample = self.pose.samples[side]
            h, w = sample.shape
            roi = frame[max(0, y+dy+t):y+bottom-h+b, max(0, x+dx+l):x+right-w+r]
            if y+bottom-h+b <= 0 or roi.shape[0] < b-t or roi.shape[1] < r-l:
                return None
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            score = cv2.matchTemplate(gray, sample[t:b, l:r], cv2.TM_CCOEFF_NORMED).max()
            scores.append((score, side))
        (other, _), (best, side) = sorted(scores)
        if best >= cfg["similarity"] and best-other >= cfg["separation"]:
            return side
        return None

    def _locate_plate(self, frame):
        # Preserve the strict half-name edge check. While a contrast match
        # is being confirmed, keep its tracker across frames.
        seed = self.scene.seed.plate if self.scene.last is None else self.center
        if self._edge_position(seed[0]) and not getattr(self.scene.plate, "contrast", False):
            try:
                point = locate(frame, self.camera_profile)
            except NameplateUnavailable:
                if not self.plate_cfg:
                    self.scene.plate = None
                    return None
            else:
                self.scene.plate = None
                if self._edge_position(point[0]):
                    return point
                self.scene.seed = replace(self.scene.seed, plate=point)
                seed = point
        gray = frame_work.grayscale(frame)
        if self.scene.plate is None:
            raw_plate = Nameplate(gray, seed, self.motion, self.glyph_min, calibrated=self.calibrated_plate)
            plate = (StationaryPlate(raw_plate, self.recovery, self.plate_cfg)
                     if self.plate_cfg else RecoveringPlate(raw_plate, self.recovery))
            head = self.camera_profile.get("loadout", {}).get("character", {}).get("head_recovery")
            if head:
                plate.configure_head(head, self.pose.samples)
            self.scene.plate = plate
            if not self.plate_cfg:
                return plate.center
        pos, _ = self.scene.plate.locate(gray, (0, 0))
        return pos

    def step(self, frame, captured, clock=monotonic):
        if self.stop_reason:
            return self.stop(self.stop_reason)
        if frame is None or frame.shape != (*self.size[::-1], 3):
            return self.stop("capture")
        start = clock()
        frame_work.note("input_age_ms", round((start - captured) * 1000, 3))
        if not 0 <= start - captured <= self.age_limit:
            return self.stop("stale_capture")
        if self.previous is not None and not 0 < captured - self.previous <= self._max_gap_sec:
            return self.stop("capture_gap")
        self.previous = captured
        self.scene.last = captured
        if self.deadline is None:
            self.deadline = captured + self.seconds
        if captured >= self.deadline:
            return self.stop("deadline")
        try:
            if frame_work.timed("warning_ms", self.warning.poll, frame)[0]:
                return self.stop("human_required")
            before = clock()
            # Only revoke obsolete motion here. The plate, position timeout,
            # return policy and final freshness checks can still veto the row.
            supply_check = None
            if not self.warning.waiting:
                supply_check = inspect_supply_frame(self, frame, captured)
                frame_work.note("supply_check_age_ms", round((clock() - captured) * 1000, 3))
            position = frame_work.timed("plate_ms", self._locate_plate, frame)
            if position is not None:
                self.center = position
            head_only = bool(getattr(self.scene.plate, "head_only", False))
            tracker = getattr(self, "position_fusion", None)
            fix = None
            facing = None
            if supply_check is not None and position is not None and not head_only:
                facing = frame_work.timed("facing_ms", self._stationary_facing, frame, position)
            if tracker and not self.warning.waiting:
                fix = frame_work.timed("bounds_ms", tracker.native, frame, captured,
                                       None if head_only else position, stationary=True,
                                       home=self.return_policy, pose=facing in ("left", "right"))
                if fix.visual:
                    position, head_only = tuple(map(round, fix.screen)), False
                    facing = frame_work.timed("facing_ms", self._stationary_facing, frame, position)
                elif not fix.located:
                    position = facing = None
            observations = dict(direct=[], partial_candidates=[])
            if supply_check is not None:
                if position is not None and not head_only:
                    # A potion takes exclusive priority. Only stationary target
                    # selection can be omitted here, never moving camera masks.
                    _, stopped, readings = supply_check
                    if not stopped and not readings["supply"] and (
                            facing in ("left", "right") or self.pose_missing and facing is None):
                        observations = frame_work.timed("detect_ms", self.detect, frame)
            elif (self.warning.waiting and self.return_enabled and self.return_policy.origin is None
                  and position is not None and not head_only):
                facing = frame_work.timed("facing_ms", self._stationary_facing, frame, position)
            after = clock()
            direct = observations.get("direct", ())
            self.direct = direct
            row = dict(
                **command("wait", "empty"),
                phase="combat",
                travel=False,
                platform=None,
                position=position,
                facing=facing,
                pose_missing=self.pose_missing and position is not None and not head_only and (
                    not fix or not fix.aligned_only),
                head_only=head_only,
                stationary_mode=True,
                stationary=False,
                mobs=len(direct),
                camera=dict(view="stationary"),
                valid_until=self.deadline,
            )
            if getattr(self.scene.plate, "contrast", False):
                row["plate_contrast"] = True
            if self.warning.waiting:
                row.update(command("pause", "warning_startup"))
                if self.return_enabled:
                    frame_work.timed("return_ms", self.return_policy.observe_startup, frame, row, captured)
            elif position is None:
                if self.lost_at is None:
                    self.lost_at = captured
                elapsed = captured - self.lost_at
                row.update(command("pause", "position_recovery"), position_lost_s=round(elapsed, 3))
                expired = fix.expired if fix else elapsed >= self.recovery.timeout_s
                if expired:
                    row.update(self.stop("position_lost"), supply=None)
                    return row
            else:
                if self.lost_at is not None:
                    row["position_recovered_s"] = round(captured - self.lost_at, 3)
                    self.lost_at = None
                if head_only:
                    row.update(command("pause", "head_only"))
                elif facing == "back":
                    row.update(command("pause", "hanging"))
                elif facing not in ("left", "right") and not self.pose_missing:
                    row.update(command("wait", "face_unconfirmed"))
                elif not self.discovery.active_poses:
                    row.update(command("wait", "discovering"))
                else:
                    target = select_stationary_target(
                        direct,
                        position,
                        facing,
                        cone=self.cone,
                        plate_offset=self.plate_offset,
                        origin_offset=self.origin_offset,
                        deadzone=self.policy.cfg.deadzone,
                        reach=self.policy.cfg.reach,
                        step_rise_px=self.trajectory.get("step_rise_px", 0),
                        apex_lift_px=self.trajectory.get("apex_lift_px", 0),
                        allow_unknown_facing=self.pose_missing,
                    )
                    if target is not None and (not fix or not fix.aligned_only or target["side"] == facing):
                        row.update(
                            command("attack", "stationary_" + target["throw_mode"], target["side"]),
                            eligible=True,
                            stationary=target["throw_mode"] == "ground",
                            stationary_mode=True,
                            **target,
                        )
            if supply_check is not None and not self.warning.waiting and not self.stop_reason:
                hp_pct, stop_reason, readings = supply_check
                row.update(readings)
                if stop_reason is not None:
                    row.update(self.stop(stop_reason))
                    return row
                if self.food and self.feed_events is not None and position is not None:
                    try:
                        self.pet.sent(self.feed_events.get_nowait())
                    except Empty:
                        pass
                    if not readings["supply"]:
                        x, y = position
                        w, h = self.food["radius"]
                        crop = frame[max(0, y - h):y + h, max(0, x - w):x + w]
                        self.pet.observe(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), captured)
                        if self.pet.pending(captured):
                            row["hungry"] = True
                if self.return_policy is not None and (not fix or (
                        fix.can_correct and (not fix.visual or self.return_policy.origin is not None))):
                    observed = (self.return_policy.anchor.observed(frame, tracker.sample, tracker.trace)
                                if fix else nullcontext())
                    with observed:
                        frame_work.timed("return_ms", self._stationary_movement, frame, row, hp_pct, captured)
            end = clock()
            frame_work.note("check_age_ms", round((end - captured) * 1000, 3))
            row.update(
                warning_ms=(before - start) * 1000,
                detect_ms=(after - before) * 1000,
                process_ms=(end - start) * 1000,
                age_ms=(end - captured) * 1000,
            )
            if end - captured > self.age_limit:
                row.update(self.stop("stale_result"))
            elif row["age_ms"] > self.policy.cfg.grace * 1000:
                row.update(command("pause", "late_scan"))
            return row
        except WarningScanDelayed:
            return self.stop("warning_ocr_pending")
        except Exception:
            self.stop("pipeline_error")
            raise
