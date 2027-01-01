"""In-process MSCW recovery. The original session owns the window and time budget."""
from __future__ import annotations

from dataclasses import replace
import json
import logging
from time import monotonic

from src.decision.patrol_bounds import MinimapReader
from src.decision.scene_loop import SceneLoop
from src.decision.session_recovery import WaitState
from src.decision.v09 import NameplateUnavailable, locate
from src.safety.lie_detector import WarningScanDelayed
from src.vision.player_identity import identity_ink
from tools import patrol_platform


class PatrolRecovery(WaitState):
    def __init__(self, observer, monitor, profile, first, window, pid, patrol, paired, atlas, *, log=None):
        super().__init__(observer, monitor)
        self.profile, self.window, self.pid = profile, window, pid
        self.patrol, self.paired, self.atlas = patrol, paired, atlas
        self.identity = identity_ink(first, profile)
        self.reader = patrol.reader if patrol else MinimapReader(profile["profile_name"])
        self.reference = patrol.sample if patrol else self.reader.read(first)
        self.last_resume = None
        self.repeats = 0
        self.log = log

    def _record(self, event, now, **fields):
        if self.log is None:
            return
        record = dict(event=event, time=now, elapsed_sec=round(now-self.entered, 4),
                      reason=self.reason, probes=self.probes, stage=self.stage, **fields)
        try:
            with self.log.open("a", encoding="utf8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        except (OSError, ValueError, TypeError):
            logging.getLogger(__name__).warning("Recovery diagnostics unavailable", exc_info=True)
            self.log = None

    def location(self, frame, pipe):
        self.stage = "identity"
        if not self.identity or identity_ink(frame, self.profile) != self.identity:
            return None
        self.stage = "map"
        current = self.reader.read(frame)
        if self.reference is None and not self.patrol:
            self.reference = getattr(getattr(pipe, "position_fusion", None), "reference", None)
        unbound = (self.reference is None and pipe.cfg.get("stationary") and not self.patrol
                   and not getattr(pipe, "return_policy", None) and self.atlas is None)
        if not unbound and (self.reference is None or current is None
                            or not self.reader.same_map(self.reference, current)):
            return None
        self.stage = "bounds"
        floor = None
        if self.paired:
            from tools.paired_setup import floor_at
            floor = floor_at(self.patrol.floors, current.xy)
            if not floor or self.patrol.start_at(self.patrol.floors, self.patrol.rope, current.xy) != floor:
                return None
        elif self.patrol:
            b = self.patrol.bounds
            x, y = current.xy
            if self.patrol.terrain is not None:
                x = self.patrol.terrain.align(current)["corrected_x"]
            tol = b.height_tolerance if b.height_tolerance is not None else self.patrol.options["start_y_tolerance_px"]
            if x is None or not b.left <= x <= b.right or abs(y - b.y) > tol:
                return None
        elif getattr(pipe, "return_policy", None) and pipe.return_policy.origin is not None:
            home = pipe.return_policy
            status, dx = home.anchor.map_offset(frame)
            if status != "ok" or abs(dx) > home.max_dx_px:
                return None
        elif not unbound and (pipe.cfg.get("stationary") or self.reason in (
                "platform_changed", "platform_lost", "unexpected_travel")):
            tol = self.profile["loadout"]["job"]["patrol_bounds"]["start_y_tolerance_px"]
            if abs(self.reference.xy[1] - current.xy[1]) > tol:
                return None
        self.stage = "nameplate"
        try:
            plate = locate(frame, getattr(pipe, "camera_profile", self.profile))
        except NameplateUnavailable:
            # The stationary tracker also has a calibrated two-frame contrast
            # check at the screen edge. Never accept the head-only fallback.
            if not pipe.cfg.get("stationary") or getattr(pipe, "calibrated_plate", None) is None:
                return None
            plate = pipe._locate_plate(frame)
            if plate is None or getattr(pipe.scene.plate, "head_only", False):
                return None
        if self.atlas is not None:
            self.stage = "floor"
            support = pipe.scene.support
            loc = self.atlas.locate(frame)
            if loc["status"] != "ok" or not support._floor(
                    plate[0], plate[1]-support.cfg.plate_offset, loc["offset"]):
                return None
        return plate, floor

    def wait(self, reason, loop, cap, capture, guard, build, index, *, clock=monotonic,
             pump=None):
        """No input backend calls while waiting. Release, then acquire two new observations."""
        self.enter(reason)
        self.entered, self.probes, self.stage = clock(), 0, "release"
        cause = loop.stop_timing
        terrain = cause.get("minimap_terrain") or {}
        source = "pipeline" if loop.pipeline.stop_reason == loop.executor.reason else "executor"
        self._record("waiting", self.entered, frame=cause.get("frame"), source=source,
                     pipeline_reason=loop.pipeline.stop_reason, executor_reason=loop.executor.reason,
                     terrain_reason=terrain.get("reason"), timeout_sec=terrain.get("timeout_sec"),
                     deadline_source=terrain.get("deadline_source"),
                     deadline=terrain.get("deadline"), lost_sec=(cause.get("patrol_bounds") or {}).get("lost_sec"))
        result = None
        try:
            result = self._probe(loop, cap, capture, guard, build, index, clock, pump)
            return result
        finally:
            self._record("confirmed" if result else "ended", clock(), frame=index,
                         terminal=None if result else loop.executor.reason)

    def _probe(self, loop, cap, capture, guard, build, index, clock, pump):
        pump = pump or patrol_platform.pump_events
        pipe, actor = loop.pipeline, loop.executor
        if pipe.cfg.get("stationary"):
            pipe.scene.plate = None
        warning = pipe.warning
        warning.invalidate()
        self.repeats = (min(5, self.repeats + 1) if self.last_resume is not None
                        and clock() - self.last_resume < 3 else 0)
        next_probe = clock() + .1 * (2 ** self.repeats)
        candidate = previous_floor = None
        next_preview = next_probe
        next_report = self.entered + 1.
        first_fix = False
        dirty = False
        terminal = None

        def check():
            nonlocal terminal
            cause = terminal or guard()
            if cause and cause != "focus":
                terminal = cause
            return cause

        while True:
            stop = check()
            if stop and stop != "focus":
                actor.reason = stop
                return None
            if loop.errors or clock() >= actor.deadline:
                actor.reason = "worker_error" if loop.errors else "deadline"
                return None
            now = clock()
            if now >= next_report:
                self._record("checking", now)
                next_report = now + 1.
            if stop or now < next_probe:
                if stop:
                    self.stage = "focus"
                    self.last = None
                    dirty = True
                pump(.04)
                continue
            next_probe = clock() + .12
            self.probes += 1
            self.stage = "capture"
            at, frame = capture(cap)
            if (frame is None or cap.hwnd != self.window or patrol_platform.window_pid(self.window) != self.pid
                    or not 0 <= clock() - at <= actor.cfg.grace or check()):
                self.last = None
                dirty = True
                continue
            self.monitor.capture()
            if clock() >= next_preview:
                preview = getattr(self.observer, "waiting_frame", None)
                if callable(preview):
                    preview(frame)
                next_preview = clock() + .4
            if dirty:
                warning.invalidate()
                dirty = False
            delayed = False
            try:
                alert = warning.poll(frame)[0]
            except WarningScanDelayed:
                # The outstanding scan retains authority to report a positive.
                delayed, alert = True, False
                dirty = True
            if alert or loop.appearance.poll(frame, at):
                actor.reason = "human_required" if alert else "appearance_alert"
                loop._incident("incident", (index, at, frame), actor.reason)
                loop.stop_timing = dict(frame=index)
                return None
            self.stage = "health"
            hp, _ = pipe.read_vitals(frame)
            if hp is None or not 0 <= hp <= 100:
                self.last = None
                continue
            if hp <= actor.hp_min:
                actor.reason = "health"
                loop._incident("incident", (index, at, frame), "health")
                loop.stop_timing = dict(frame=index, hp=hp, status="health_low")
                return None
            if delayed or warning.waiting:
                self.stage = "warning"
                self.last = None
                continue
            position = self.location(frame, pipe)
            if not position:
                self.last = None
                continue
            plate, floor = position
            self.stage = "confirm"
            if not first_fix:
                self._record("first_fix", clock())
                first_fix = True
            if candidate is None:
                candidate = build(plate)
            if floor != previous_floor:
                previous_floor, self.last = floor, None
            if check() or not 0 <= clock() - at <= actor.cfg.grace:
                self.last = None
                continue
            if not self.confirm(at, actor.cfg.gap):
                continue
            fresh, executor = candidate
            fresh.center = plate
            fresh.scene.seed = replace(fresh.scene.seed, plate=plate)
            if self.patrol is not None:
                if self.paired:
                    self.patrol.start = floor
                self.patrol.bind(fresh, frame)
            if check() or loop.errors or clock() >= actor.deadline or not 0 <= clock() - at <= actor.cfg.grace:
                self.last = None
                continue
            self.last_resume = clock()
            return fresh, executor, at, frame


def carry_pipeline(old, new):
    """Preserve configuration, real cooldowns and the original stationary anchor only."""
    new.supply_guard = old.supply_guard
    new.supply_guard.last_health = None
    if getattr(old, "local_battle", None) is not None:
        new.local_battle.one_shot = old.local_battle.one_shot
    if getattr(old, "return_policy", None) is not None:
        new.return_policy.inherit_origin(old.return_policy)


def carry_actor(old, new):
    for field in ("timers", "ready", "food_ready", "last_cast", "skip_aligned_turn", "strike_samples"):
        if hasattr(old, field):
            setattr(new, field, getattr(old, field))


def fresh_loop(old, actor, pipe):
    new = SceneLoop(actor, pipe, lambda frame: pipe.read_vitals(frame)[0], old.save,
                    appearance=old.appearance, discovery=pipe.discovery, observer=old.observer)
    for field in ("rows", "telemetry", "review", "clips", "accounting", "captured",
                  "unsaved", "recent_timings", "errors"):
        setattr(new, field, getattr(old, field))
    return new
