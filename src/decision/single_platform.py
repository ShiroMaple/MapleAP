"""Desktop adapter for the V0.12.7 combat pipeline. No travel or trial recorder."""
from collections import deque
from dataclasses import replace
import logging
from math import isfinite
from queue import SimpleQueue
import sys
from threading import get_ident
from time import monotonic, sleep

import cv2

from src.core.config import config
from src.core.context import context
from src.decision.scene_loop import SceneLoop
from src.decision.session_recovery import suspension
from src.decision.patrol_bounds import MinimapReader
from src.vision.player_identity import identity_ink
from src.decision.v09 import NameplateUnavailable, command, locate
from src.decision.v10 import SupplyGuard
from src.decision.v112 import trial_profile
from src.safety.lie_detector import ProfileWarningStrategy, WarningScanDelayed
from src.safety.appearance import AppearanceWatch
from src.safety.notifier import announce_appearance
from src.vision.mob_templates import with_candidate_templates
from tools.trial_v127 import BundledPlatform, CrowdExecutor

logger = logging.getLogger("MSAP.SinglePlatform")
MODE = "single_platform"


def calibrated_frame(frame, profile, system):
    """Keep native game pixels. Windows captures the client, macOS the whole window."""
    sizes = profile["navigation"][MODE]["capture_sizes"]
    width, height = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    h, w = frame.shape[:2]
    if ([w, h] not in sizes.get(system, []) or w != width or h > height
            or frame.shape != (h, w, 3)):
        raise ValueError(f"Unsupported {system} capture {w}x{h}, expected {sizes.get(system)}")
    return frame if h == height else cv2.copyMakeBorder(
        frame, height-h, 0, 0, 0, cv2.BORDER_CONSTANT)


class SameFloor:
    """Replace the trial's rope/return route. Never grant travel on a lost reference."""
    phase = "combat"
    home = None
    switch_successes = 0

    def __init__(self, timeout):
        self.timeout = timeout
        self.missing = None

    def step(self, pipe, row, frame, at):
        ref = row.get("platform")
        if not ref or not row.get("position") or row.get("facing") == "back":
            if self.missing is None:
                self.missing = at
            row.update(command("pause", "await_support"))
            if at - self.missing >= self.timeout:
                pipe.stop("platform_lost")
            return
        self.missing = None
        feet = ref["feet"] - pipe.scene.offset[1]
        if self.home is None:
            self.home = feet
        elif abs(feet-self.home) > pipe.search.options["floor_slop_px"]:
            row.update(pipe.stop("platform_changed"))


class PlatformCombat(BundledPlatform):
    background_discovery = True

    def __init__(self, profile, plate, warning, window, strikes):
        options = profile["navigation"][MODE]
        if options.get("include_candidates") is True:
            profile = with_candidate_templates(profile)
        super().__init__(trial_profile(profile, options["attack_reach_px"]), plate, warning,
                         window_id=window, executing=True, strikes=strikes)
        logger.info("Single-platform candidates=%s species=%d poses=%d",
                    options.get("include_candidates"), len(self.probe.poses_by_species), len(self.probe.poses))
        self.route = SameFloor(options["support_timeout_sec"])
        self.attack = profile["navigation"]["enable_dynamic_hunting"]
        keys = profile["keybindings"]
        self.potion_keys = (keys["potion_hp"], keys["potion_mp"])
        monitor = profile["safety"]["health_monitor"]
        supply = dict(self.v10_cfg["supply"], cooldown_sec=monitor["cooldown_seconds"])
        for kind in ("hp", "mp"):
            enabled = monitor["enabled"] and monitor[kind+"_enabled"]
            threshold = monitor[kind+"_threshold"]
            if not 0 < threshold <= 100:
                raise ValueError("Invalid potion threshold")
            supply[kind+"_heal_pct"] = threshold if enabled else 0
        if not isfinite(supply["cooldown_sec"]) or supply["cooldown_sec"] <= 0:
            raise ValueError("Invalid potion cooldown")
        self.supply_guard = SupplyGuard(supply)

    def step(self, frame, captured, clock=monotonic):
        row = super().step(frame, captured, clock)
        if row.get("travel") or row.get("action") not in ("attack", "left", "right", "pause", "wait"):
            row.update(self.stop("unexpected_travel"))
        elif not self.attack and (row.get("eligible") or row["action"] == "attack"):
            row.update(command("wait", "attack_disabled"))
        return row


class PlatformExecutor(CrowdExecutor):
    dispatcher = None

    def apply(self, row, at, hp):
        if row.get("travel") or row["action"] not in ("attack", "left", "right", "pause", "wait"):
            return self.halt("unexpected_travel")
        if self.latest is not row:
            return "superseded"
        self.dispatcher = get_ident()
        try:
            return super().apply(row, at, hp)
        finally:
            self.dispatcher = None


class PlatformSession:
    def __init__(self, profile, window, keys):
        self.profile, self.window, self.keys = profile, window, keys
        self.executor = None
        self.waiting = False
        self._warning = self._appearance = self._supply = None
        self._reference = self._ink = None
        opts = profile["navigation"].get(MODE, {})
        safety = profile["safety"]
        if (opts.get("enabled") is not True or not window or not safety["focus_guard"]["enabled"]
                or not safety["lie_detector"]["enabled"]):
            raise ValueError("Single-platform combat requires profile support, game window, focus and warning guards")
        from src.core.game_profiles import calibration_id
        if profile["profile_name"] != calibration_id(profile["active_profile"]):
            raise ValueError("Profile mismatch")
        self.timeout = opts["support_timeout_sec"]
        if not isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Invalid support timeout")
        bindings = profile["keybindings"]
        used = [bindings[k].strip().lower() for k in ("left", "right", "attack", "potion_hp", "potion_mp")]
        if not all(used) or len(set(used)) != len(used):
            raise ValueError("Missing or conflicting combat bindings")
        self.deadline = monotonic()+3600*float(safety["session"]["max_runtime_hours"])
        if not isfinite(self.deadline) or self.deadline <= monotonic():
            raise ValueError("Invalid session runtime limit")
        self._reader = MinimapReader(profile["profile_name"])

    def changed(self):
        return (config.get("active_profile") != self.profile["active_profile"]
                or config.get("navigation.patrol_mode") != MODE
                or config.get("navigation.single_platform") != self.profile["navigation"][MODE]
                or config.get("navigation.enable_dynamic_hunting") != self.profile["navigation"]["enable_dynamic_hunting"]
                or config.get("keybindings") != self.profile["keybindings"]
                or config.get("safety.health_monitor") != self.profile["safety"]["health_monitor"]
                or not config.get("safety.focus_guard.enabled")
                or not config.get("safety.lie_detector.enabled"))

    def permits_input(self):
        e = self.executor
        return bool(e and not e.stopped.is_set() and e.dispatcher == get_ident() and not e.guard())

    def interrupt(self, reason):
        if self.executor:
            self.executor.halt(reason)

    def _next(self, after):
        frame, seq = context.latest_frame, context.latest_frame_seq
        if frame is None or seq <= after:
            return None
        identity = context.capture_identity(frame, seq)
        if not identity:
            return None
        captured, window = identity
        if window != self.window:
            raise RuntimeError("Game window changed")
        try:
            return seq, captured, calibrated_frame(frame, self.profile, sys.platform)
        except ValueError:
            return seq, captured, None

    def _source(self, first):
        packet = first
        while not self.executor.stopped.is_set():
            yield packet
            seq = packet[0]
            while not self.executor.stopped.is_set():
                packet = self._next(seq)
                if packet is not None:
                    break
                sleep(.005)

    def run(self, guard):
        """Each resume needs a new seed and fresh observations from the pinned window."""
        self.waiting = False
        profile = self.profile
        if self._warning is None:
            self._warning = ProfileWarningStrategy(profile["safety"]["lie_detector"])
            self._appearance = AppearanceWatch(profile)
        else:
            self._warning.invalidate()
        warning, appearance = self._warning, self._appearance
        strikes = SimpleQueue()
        start, seq = monotonic(), context.latest_frame_seq
        pipe = None
        confirmed = None
        while monotonic()-start < self.timeout:
            if monotonic() >= self.deadline:
                return "runtime_limit"
            reason = guard()
            if reason:
                self.waiting = reason == "focus"
                return reason
            packet = self._next(seq)
            if packet is None:
                sleep(.01)
                continue
            seq, at, frame = packet
            if frame is None:
                confirmed = None
                continue
            try:
                if warning.poll(frame)[0]:
                    return "human_required"
            except WarningScanDelayed:
                self.waiting = True
                return "warning_ocr_pending"
            if appearance.poll(frame, at):
                announce_appearance(appearance.hit)
                return "appearance_alert"
            try:
                plate = locate(frame, profile)
            except NameplateUnavailable:
                confirmed = None
                continue
            if pipe is None:
                pipe = PlatformCombat(profile, plate, warning, self.window, strikes)
                pipe.warmup_frame(frame)
                continue
            if warning.waiting:
                confirmed = None
                continue
            if self._supply is not None:
                hp = pipe.read_vitals(frame)[0]
                if hp is not None and 0 <= hp <= self._supply.hp_stop_pct:
                    return "health"
                sample = self._reader.read(frame)
                scale = profile["vision"]["camera"]["pixels_per_minimap_px"]
                if (hp is None or not self._supply.hp_stop_pct < hp <= 100
                        or not self._ink or identity_ink(frame, profile) != self._ink
                        or not sample or not self._reference or not self._reader.same_map(self._reference, sample)
                        or abs(sample.xy[1]-self._reference.xy[1])*scale > pipe.search.options["floor_slop_px"]
                        or not 0 <= monotonic()-at <= pipe.policy.cfg.grace):
                    confirmed = None
                    continue
                if confirmed is None or not 0 < at-confirmed <= pipe.policy.cfg.gap:
                    confirmed = at
                    continue
                pipe.supply_guard = self._supply
            else:
                self._reference = self._reader.read(frame)
                self._ink = identity_ink(frame, profile)
                self._supply = pipe.supply_guard
            pipe.center = plate
            pipe.scene.seed = replace(pipe.scene.seed, plate=plate)
            break
        else:
            self.waiting = True
            return "startup_unconfirmed"

        e = PlatformExecutor(
            self.keys, profile["keybindings"], profile["input"]["humanizer"], pipe.policy.cfg,
            guard, self.deadline, pipe.supply_guard.hp_stop_pct, cfg=pipe.cfg, strikes=strikes,
            supply_keys=profile["keybindings"], supply_guard=pipe.supply_guard,
            supply_pulse=pipe.v10_cfg["supply"]["pulse_sec"])
        e.skip_aligned_turn = True
        self.executor = e
        logger.info("Single-platform ready, attack=%s reach=%s HP/MP keys=%s",
                    pipe.attack, pipe.policy.cfg.reach, pipe.potion_keys)

        def report(index, image):
            row = loop.rows[-1]
            context.set_decision_analysis(dict(patrol_mode=MODE, execution_mode="live",
                state=row["reason"], action=row["action"], position=row.get("position"),
                platform=row.get("platform"), mobs=row.get("mobs"), hp=row["hp"], mp=row.get("mp")))

        loop = SceneLoop(e, pipe, lambda f: pipe.read_vitals(f)[0], report, appearance=appearance,
                         discovery=pipe.discovery)
        loop.rows = deque(maxlen=128)
        try:
            loop.run(self._source(packet))
            self.waiting = bool(suspension(loop))
            if self.waiting:
                context.set_decision_analysis(dict(patrol_mode=MODE, state="waiting", action="pause",
                                                   reason=e.reason))
            if appearance.hit:
                announce_appearance(appearance.hit)
            return e.reason
        finally:
            logger.info("Single-platform end=%s captured=%s supplies=%s",
                        e.reason, loop.captured, pipe.supply_guard.stats())
            self.executor = None
