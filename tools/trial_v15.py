"""Unified patrol and stationary CLI. Keep the existing module name for saved commands."""
from time import monotonic

from src.decision.patrol_options import apply_support_options, configure_run
from src.decision.player_evidence import PlayerEvidence
from src.decision.mscw_position import MscwPosition
from src.decision.v09 import command
from src.version import __version__
from tools import trial_v111 as runner
from tools.patrol_handoff import StartupHandoff
from tools.patrol_macros import AssistedInput
from tools.trial_v14 import (
    DEFAULT_SECONDS,
    PriorityExecutor,
    StationaryExecutor as BaseStationaryExecutor,
    StationaryPlatform as BaseStationaryPlatform,
    stationary_variant as base_stationary_variant,
    variant as base_variant,
)
from tools.trial_v141 import MemoryPlatform


class _RunOptions:
    """Apply the CLI defaults to offline consumers of either factory as well."""
    version = __version__
    prioritize_supply = True
    _stationary_run = False

    def __init__(self, profile, *args, **kwargs):
        opts = profile.get("loadout", {})
        self.combat_mode = opts.get("combat_mode", "target")
        prepared = configure_run(
            profile,
            predict_attacks=opts.get("predict_attacks", False),
            one_shot=opts.get("one_shot", False),
            stationary=self._stationary_run,
        )
        prepared = apply_support_options(
            prepared,
            disabled_buffs=opts.get("disabled_buffs", ()),
            no_pet_food=opts.get("no_pet_food", False),
        )
        if prepared["loadout"]["no_pet_food"]:
            prepared["loadout"]["character"].pop("pet_food", None)
        super().__init__(prepared, *args, **kwargs)
        self._player_evidence = PlayerEvidence(self.recovery.timeout_s)
        self.position_fusion = MscwPosition(prepared, self._stationary_run)
        if self._stationary_run or self.floor_strategy == "auto":
            self.position_fusion.prepare_reader(getattr(self, "return_policy", None))

    def detect(self, frame):
        if self.combat_mode != "target":
            lease = getattr(self, "move_lease", None)
            if lease is not None and self.cfg.get("walk_smoothing"):
                lease.verify_and_renew(self, frame, self._detect_at, self._step_clock)
            return dict(direct=[], partial_candidates=[])
        return super().detect(frame)

    def targets(self, frame, ref):
        return super().targets(frame, ref) if self.combat_mode == "target" else []

    def visible_targets(self, frame, floor):
        return super().visible_targets(frame, floor) if self.combat_mode == "target" else []

    def step(self, frame, captured, clock=monotonic):
        self._player_evidence.begin(self.scene, captured)
        row = super().step(frame, captured, clock)
        tracker = self.position_fusion
        if tracker.last == captured:
            fix = tracker.fix
            row["localization"] = fix.summary()
            if not self.stop_reason and not self.warning.waiting and row.get("reason") != "map_review":
                if fix.expired:
                    row.update(self.stop("position_lost"), supply=None)
                elif self._position_hold(fix, row):
                    if getattr(self, "move_lease", None) is not None:
                        self.move_lease.clear_auth()
                    if row.get("action") != "pause":
                        row.update(command("pause", "position_recovery"))
                    row.update(travel=False, eligible=False, stationary=False, close_throw=False)
                    for flag in ("step_side", "edge_turn", "probe_room", "drop_x"):
                        row.pop(flag, None)
        if self.combat_mode != "target":
            row["combat_mode"] = self.combat_mode
            # A non-target run can never authorize a cached target or a turn.
            if row.get("eligible") or row.get("action") == "attack":
                row.update(command("pause", "combat_disabled"), combat_lock=False, stationary=False)
        self._player_evidence.finish(self.scene, row, captured)
        return row

    @staticmethod
    def _position_hold(fix, row):
        if row.get("supply"):
            return False
        if fix.state == "screen":
            if row.get("action") == "attack":
                return row.get("side") not in ("left", "right") or row["side"] != row.get("facing")
            return row.get("action") not in ("pause", "wait") or bool(row.get("side") or row.get("step_side"))
        return not fix.located or not fix.can_patrol


class Platform(_RunOptions, MemoryPlatform):
    pass


class StationaryPlatform(_RunOptions, BaseStationaryPlatform):
    _stationary_run = True


class _SupplyFirst:
    """Two steps, one actuator. The early notice only removes permission.

    Map, plate, terrain, warning and stop checks still own the final row.
    A veto never resumes the old move or consumes a potion cooldown.
    """
    _supply_barrier = float("-inf")

    def yield_to_supply(self, kind, captured):
        with self.lock:
            if (self.stopped.is_set() or kind not in ("potion_hp", "potion_mp")
                    or captured <= self._supply_barrier
                    or (self.latest and self.latest.get("time", -1) >= captured)):
                return
            self._supply_barrier = captured
            self._revoke_macro(kind)
            self.release_move("supply_review")
            if self.move_lease is not None:
                self.move_lease.clear_auth()
            self.pending = self.candidate = self.previous = self.prepared_for = None
            self.burst_anchor = None
            # In-flight pulses check identity under this same lock. This
            # barrier never enters the queue or the decision history.
            self.latest = dict(action="pause", reason="supply_review", side=None,
                               eligible=False, phase="combat", time=captured, supply=kind)
            if self.active not in (None, "potion_hp", "potion_mp") or self.timing_jump:
                self.cancel.set()
            if self.timing_jump:
                self._combo_cancel_reason = self._combo_cancel_reason or kind
                self._combo_frame.notify_all()

    def apply(self, row, at, hp):
        review = row.get("reason") == "map_review"
        if review or at < self._supply_barrier:
            with self.lock:
                if not self.check():
                    return self.reason
                if hp is None or not self.hp_min < hp <= 100:
                    return self.halt("health")
                self.last_press = None
                if review:
                    self.release_move("map_review")
                    self.pending = None
                    return "map_review"
                return "superseded"
        return super().apply(row, at, hp)


class PatrolExecutor(_SupplyFirst, AssistedInput, PriorityExecutor):
    _last_patrol_move = None

    def _timed_ground(self, row, at):
        side = row.get("action")
        if (side not in ("left", "right") or side != self._last_patrol_move
                or row.get("reason") not in ("explore", "sweep")
                or row.get("phase") != "combat" or row.get("travel") or row.get("supply")
                or row.get("hungry") or row.get("eligible") or row.get("combat_lock")
                or at < max(self.ready, self.food_ready, self._supply_barrier)
                or (self.buffs and (at < self.timers.blocked_until or self.timers.due(at) is not None))
                or row.get("side") != side or row.get("facing") != side or not self._grounded(row)
                or not self._permitted(row, side)
                or row.get("patrol_bounds", {}).get("state") not in (None, "inside")):
            return False
        ref = row["platform"]
        return min(ref["x"] - ref["left"], ref["right"] - ref["x"]) > self.cfg.margin

    def apply(self, row, at, hp):
        if row.get("combat_mode") != "timed":
            self._last_patrol_move = None
            return super().apply(row, at, hp)
        # Use the ordinary ground-attack path with its input, focus, health,
        # frame and cooldown checks. Never turn a return or a jump into a cast.
        if self._timed_ground(row, at):
            row.update(action="attack", reason="timed_attack", stationary=True,
                       eligible=True, combat_lock=True)
        self._last_patrol_move = None
        result = super().apply(row, at, hp)
        side = row.get("action")
        if (side in ("left", "right") and result in (side, "hold_" + side)
                and row.get("reason") in ("explore", "sweep") and not row.get("travel")):
            self._last_patrol_move = side
        return result


class StationaryExecutor(_SupplyFirst, AssistedInput, BaseStationaryExecutor):
    pass


def variant(platform_class=Platform):
    return base_variant(platform_class, executor_class=PatrolExecutor)


def stationary_variant(platform_class=StationaryPlatform):
    return base_stationary_variant(platform_class, executor_class=StationaryExecutor)


def main(*, observer=None):
    extra = {} if observer is None else {"observer": observer}
    try:
        runner.main(
            variant=variant(),
            stationary_variant=stationary_variant(),
            description=__doc__,
            custom_trial=True,
            floor_strategy=True,
            default_seconds=DEFAULT_SECONDS,
            integrated=True,
            **extra,
        )
    except StartupHandoff as transition:
        if observer is None:
            raise
        reason = observer.stop_reason() or transition.reason
        observer.event("stopping", reason=reason)
        observer.event("final", reason=reason, elapsed=0, support=transition.support)


if __name__ == "__main__":
    import sys
    if sys.platform == "win32":
        from src.core.frame_work import limit_worker_threads
        limit_worker_threads()
    from tools.native_routes import LocalEditor
    from tools.route_channel import bind_channel
    with bind_channel(LocalEditor()):
        main()
