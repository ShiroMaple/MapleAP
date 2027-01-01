"""Battle-map lifecycle and prioritized behavior decisions.

The controller consumes snapshots and returns intent. Observers and executors
own the application side effects.
"""

from dataclasses import dataclass, replace
from enum import Enum

from src.decision import movement
from src.decision.resources import INVENTORY_MAX_AGE, Hud, Inventory, PotionRule, PotionState, Resource, observe_stock, should_use


class Session(Enum):
    STOPPED = "stopped"
    RUNNING = "running"
    PAUSED = "paused"
    FOCUS_BLOCKED = "focus_blocked"


class Action(Enum):
    HOLD = "hold"
    POTION = "potion"
    RECOVER = "recover"
    ATTACK = "attack"
    MOVE = "move"
    ADVANCE_WAYPOINT = "advance_waypoint"
    ROUTE_STEP = "route_step"


@dataclass(frozen=True)
class Limits:
    movement: movement.Limits
    hp: PotionRule
    mp: PotionRule
    inventory_max_age: float = INVENTORY_MAX_AGE


@dataclass(frozen=True)
class Frame:
    captured_at: float
    # None represents evidence that is insufficient to confirm the battle map.
    battle_map: bool | None
    approach: movement.Observation | None = None
    attack_target: str | None = None
    hud: Hud | None = None
    inventory: Inventory | None = None
    route_step: bool = False


@dataclass(frozen=True)
class Snapshot:
    now: float
    requested: Session
    goal_id: str | None
    frame: Frame | None = None


@dataclass(frozen=True)
class State:
    session: Session = Session.STOPPED
    movement_state: movement.MovementState = movement.MovementState()
    hp: PotionState = PotionState()
    mp: PotionState = PotionState()
    previous_action: Action = Action.HOLD
    previous_target: str | None = None
    last_interrupt_at: float | None = None
    combat_since: float | None = None
    patrol_until: float | None = None
    recovery_sample: movement.Observation | None = None


@dataclass(frozen=True)
class Decision:
    state: State
    action: Action
    reason: str
    release_input: bool
    alerts: tuple[Resource, ...] = ()
    potion: Resource | None = None
    target: str | None = None


def _fresh(now: float, captured_at: float, limits: Limits) -> bool:
    return 0 <= now - captured_at <= limits.movement.observation_max_age


def _interrupt_move(state: State, snapshot: Snapshot, limits: Limits) -> movement.MovementState:
    return movement.decide(
        state.movement_state,
        movement.Snapshot(snapshot.now, snapshot.goal_id, interruption=movement.Interruption.PAUSED),
        limits.movement,
    ).state


def _finish(
    state: State,
    action: Action,
    reason: str,
    alerts: tuple[Resource, ...] = (),
    *,
    cancel: bool = False,
    potion: Resource | None = None,
    target: str | None = None,
) -> Decision:
    release = cancel or (
        state.previous_action is not Action.HOLD
        and (state.previous_action is not action or state.previous_target != target)
    )
    state = replace(state, previous_action=action, previous_target=target)
    return Decision(state, action, reason, release, alerts, potion, target)


def _select_behavior(
    state: State, snapshot: Snapshot, frame: Frame, limits: Limits, alerts: tuple[Resource, ...],
    stock: Inventory | None,
) -> Decision:
    # Priority selector: first eligible child owns the tick.
    hud = frame.hud
    if (
        hud is not None
        and _fresh(snapshot.now, hud.captured_at, limits)
        and (state.last_interrupt_at is None or hud.captured_at > state.last_interrupt_at)
    ):
        for resource, potion_state, rule, percent, quantity in (
            (Resource.HP, state.hp, limits.hp, hud.hp, stock.hp if stock is not None else None),
            (Resource.MP, state.mp, limits.mp, hud.mp, stock.mp if stock is not None else None),
        ):
            # A recent confirmed zero can prevent a key press while a post-focus
            # inventory reading is still pending for the alert.
            if quantity != 0 and should_use(potion_state, rule, hud, percent, snapshot.now):
                updated = replace(potion_state, last_use_at=snapshot.now, used_hud_sequence=hud.sequence)
                state = replace(state, **{resource.value: updated})
                state = replace(
                    state, movement_state=_interrupt_move(state, snapshot, limits), last_interrupt_at=snapshot.now
                )
                return _finish(state, Action.POTION, "potion_due", alerts, potion=resource)

    progress = movement.decide(
        state.movement_state,
        movement.Snapshot(snapshot.now, snapshot.goal_id, frame.approach),
        limits.movement,
    )
    if progress.intent is movement.Intent.PAUSE:
        state = replace(state, movement_state=progress.state, session=Session.PAUSED)
        return _finish(state, Action.HOLD, progress.reason, alerts, cancel=True)
    if progress.intent is movement.Intent.RECOVER:
        target = f"{snapshot.goal_id}:{progress.state.attempts}"
        return _finish(replace(state, movement_state=progress.state), Action.RECOVER, progress.reason, alerts, target=target)

    if progress.state.phase is movement.Phase.RECOVERING:
        return _finish(replace(state, movement_state=progress.state), Action.HOLD, progress.reason, alerts)

    # A new encounter gets its own combat window once the character has
    # actually moved toward the waypoint. A missed detection alone is not progress.
    reference = state.movement_state.progress_reference
    updated_reference = progress.state.progress_reference
    if (
        state.combat_since is not None
        and state.previous_action is Action.MOVE
        and progress.intent is movement.Intent.MOVE
        and reference is not None
        and updated_reference is not None
        and reference.remaining_distance - updated_reference.remaining_distance >= limits.movement.min_progress
    ):
        state = replace(state, combat_since=None)

    if state.patrol_until is not None and snapshot.now >= state.patrol_until:
        state = replace(state, patrol_until=None)
    if frame.attack_target is not None and state.patrol_until is None:
        since = state.combat_since if state.combat_since is not None else snapshot.now
        if snapshot.now - since < limits.movement.progress_timeout:
            state = replace(state, combat_since=since, movement_state=_interrupt_move(state, snapshot, limits))
            return _finish(state, Action.ATTACK, "target_in_reach", alerts, target=frame.attack_target)
        if frame.approach is not None:
            window = min(1.5, limits.movement.progress_timeout / 2)
            state = replace(state, combat_since=None, patrol_until=snapshot.now + window)

    state = replace(state, movement_state=progress.state)
    if progress.intent is movement.Intent.COMPLETE:
        state = replace(state, combat_since=None, patrol_until=None)
        return _finish(state, Action.ADVANCE_WAYPOINT, progress.reason, alerts, target=snapshot.goal_id)
    if progress.intent is movement.Intent.MOVE:
        reason = "resume_patrol_after_combat" if state.patrol_until is not None else progress.reason
        return _finish(state, Action.MOVE, reason, alerts, target=snapshot.goal_id)
    if frame.route_step and snapshot.goal_id is None:
        return _finish(state, Action.ROUTE_STEP, "routine_control_step", alerts)
    return _finish(state, Action.HOLD, progress.reason, alerts)


def decide(state: State, snapshot: Snapshot, limits: Limits) -> Decision:
    """Advance the session state, evaluate alarms, then choose one input owner."""
    if snapshot.requested is Session.STOPPED:
        stopped = State(last_interrupt_at=snapshot.now)
        return Decision(stopped, Action.HOLD, "stopped", state.session is not Session.STOPPED)

    if snapshot.requested is not Session.RUNNING:
        cancelled = replace(
            state,
            session=snapshot.requested,
            last_interrupt_at=snapshot.now,
            recovery_sample=None,
            combat_since=None,
            patrol_until=None,
            movement_state=_interrupt_move(state, snapshot, limits),
        )
        return _finish(cancelled, Action.HOLD, snapshot.requested.value, cancel=state.session is not snapshot.requested)

    motion = state.movement_state
    if motion.goal_id == snapshot.goal_id and motion.phase is movement.Phase.FAILED:
        # Exhausting attempts suspends this goal. Only real progress in a
        # later observation can grant a new attempt budget on the same goal.
        frame = snapshot.frame
        obs = frame.approach if frame else None
        previous = motion.last_observation
        if (not obs or not previous or frame.battle_map is not True
                or obs.goal_id != snapshot.goal_id or obs.sequence <= previous.sequence
                or obs.captured_at <= previous.captured_at or not _fresh(snapshot.now, obs.captured_at, limits)
                or not _fresh(snapshot.now, frame.captured_at, limits)
                or (state.last_interrupt_at is not None and obs.captured_at <= state.last_interrupt_at)
                or not 0 <= obs.remaining_distance <= max(limits.movement.arrival_tolerance,
                                                         previous.remaining_distance - limits.movement.min_progress)):
            return _finish(replace(state, session=Session.PAUSED, recovery_sample=None),
                           Action.HOLD, "recovery_limit_reached")
        first = state.recovery_sample
        if (not first or obs.sequence <= first.sequence
                or not 0 < obs.captured_at - first.captured_at <= limits.movement.observation_max_age):
            return _finish(replace(state, session=Session.PAUSED, recovery_sample=obs),
                           Action.HOLD, "recovery_confirming")
        state = replace(state, movement_state=movement.MovementState(goal_id=snapshot.goal_id),
                        combat_since=None, patrol_until=None, recovery_sample=None)

    if state.movement_state.goal_id != snapshot.goal_id:
        state = replace(state, combat_since=None, patrol_until=None, recovery_sample=None)
    state = replace(state, session=Session.RUNNING)
    frame = snapshot.frame
    if frame is None or not _fresh(snapshot.now, frame.captured_at, limits):
        state = replace(state, movement_state=_interrupt_move(state, snapshot, limits))
        return _finish(state, Action.HOLD, "waiting_for_observation")
    if state.last_interrupt_at is not None and frame.captured_at <= state.last_interrupt_at:
        return _finish(state, Action.HOLD, "waiting_after_interruption")
    if frame.battle_map is not True:
        state = replace(state, movement_state=_interrupt_move(state, snapshot, limits))
        return _finish(state, Action.HOLD, "battle_map_unconfirmed")

    alerts: tuple[Resource, ...] = ()
    stock = frame.inventory
    if stock is not None and not 0 <= snapshot.now - stock.captured_at <= limits.inventory_max_age:
        stock = None
    if stock is not None and (state.last_interrupt_at is None or stock.captured_at > state.last_interrupt_at):
        hp, alert_hp = observe_stock(state.hp, stock.hp, stock.captured_at)
        mp, alert_mp = observe_stock(state.mp, stock.mp, stock.captured_at)
        state = replace(state, hp=hp, mp=mp)
        alerts = tuple(resource for resource, alert in ((Resource.HP, alert_hp), (Resource.MP, alert_mp)) if alert)

    return _select_behavior(state, snapshot, frame, limits, alerts, stock)
