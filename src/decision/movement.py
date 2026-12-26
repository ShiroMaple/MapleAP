"""Decide whether to continue moving, recover, or wait for trustworthy feedback."""

from dataclasses import dataclass, replace
from enum import Enum
from math import isfinite


class Phase(Enum):
    WAITING = "waiting"
    MOVING = "moving"
    RECOVERING = "recovering"
    ARRIVED = "arrived"
    FAILED = "failed"


class Intent(Enum):
    HOLD = "hold"
    MOVE = "move"
    RECOVER = "recover"
    COMPLETE = "complete"
    PAUSE = "pause"


class Interruption(Enum):
    STOPPED = "stopped"
    PAUSED = "paused"
    FOCUS_BLOCKED = "focus_blocked"


@dataclass(frozen=True)
class Limits:
    observation_max_age: float
    progress_timeout: float
    recovery_timeout: float
    min_progress: float
    arrival_tolerance: float
    max_recovery_attempts: int
    recovery_enabled: bool = True

    def __post_init__(self) -> None:
        positive = (
            self.observation_max_age,
            self.progress_timeout,
            self.recovery_timeout,
            self.min_progress,
        )
        if any(not isfinite(value) or value <= 0 for value in positive):
            raise ValueError("Observation age, timeouts and minimum progress must be finite and positive")
        if not isfinite(self.arrival_tolerance) or self.arrival_tolerance < 0:
            raise ValueError("Arrival tolerance must be finite and nonnegative")
        if not isinstance(self.max_recovery_attempts, int) or self.max_recovery_attempts < 0:
            raise ValueError("Recovery attempt limit must be a nonnegative integer")


@dataclass(frozen=True)
class Observation:
    goal_id: str
    sequence: int
    captured_at: float
    remaining_distance: float


@dataclass(frozen=True)
class Snapshot:
    now: float
    goal_id: str | None
    observation: Observation | None = None
    interruption: Interruption | None = None


@dataclass(frozen=True)
class MovementState:
    goal_id: str | None = None
    phase: Phase = Phase.WAITING
    attempts: int = 0
    last_observation: Observation | None = None
    progress_reference: Observation | None = None
    recovery_started_at: float | None = None
    require_sample_after: float | None = None


@dataclass(frozen=True)
class Decision:
    state: MovementState
    intent: Intent
    reason: str


def _waiting(state: MovementState) -> MovementState:
    return replace(state, phase=Phase.WAITING, progress_reference=None, recovery_started_at=None)


def _hold(state: MovementState, reason: str) -> Decision:
    return Decision(_waiting(state), Intent.HOLD, reason)


def _observation_is_usable(snapshot: Snapshot, limits: Limits) -> bool:
    observation = snapshot.observation
    return (
        observation is not None
        and observation.goal_id == snapshot.goal_id
        and observation.sequence >= 0
        and 0 <= snapshot.now - observation.captured_at <= limits.observation_max_age
        and isfinite(observation.remaining_distance)
        and observation.remaining_distance >= 0
    )


def _attempt_recovery(
    state: MovementState, observation: Observation, now: float, limits: Limits, reason: str
) -> Decision:
    if state.attempts >= limits.max_recovery_attempts:
        return Decision(replace(state, phase=Phase.FAILED), Intent.PAUSE, "recovery_limit_reached")

    recovering = replace(
        state,
        phase=Phase.RECOVERING,
        attempts=state.attempts + 1,
        progress_reference=observation,
        recovery_started_at=now,
    )
    return Decision(recovering, Intent.RECOVER, reason)


def _continue_recovery(
    state: MovementState, observation: Observation, snapshot: Snapshot, limits: Limits
) -> Decision:
    reference = state.progress_reference
    started_at = state.recovery_started_at
    assert reference is not None and started_at is not None
    deadline = started_at + limits.recovery_timeout

    if observation.captured_at > started_at:
        if observation.remaining_distance <= limits.arrival_tolerance:
            return _complete(state)
        if reference.remaining_distance - observation.remaining_distance >= limits.min_progress:
            moving = replace(
                state, phase=Phase.MOVING, progress_reference=observation, recovery_started_at=None
            )
            return Decision(moving, Intent.MOVE, "progress_after_recovery")
        if observation.captured_at >= deadline:
            return _attempt_recovery(state, observation, snapshot.now, limits, "recovery_no_progress")

    if snapshot.now >= deadline:
        return Decision(state, Intent.HOLD, "awaiting_recovery_observation")
    return Decision(state, Intent.RECOVER, "recovery_in_progress")


def _complete(state: MovementState) -> Decision:
    return Decision(replace(state, phase=Phase.ARRIVED), Intent.COMPLETE, "goal_reached")


def decide(state: MovementState, snapshot: Snapshot, limits: Limits) -> Decision:
    """Choose the next intent and state without reading a clock or sending input.

    Times use the same monotonic clock. The caller supplies a new goal ID for each
    waypoint visit and whenever the session, route, map or Profile changes.
    Movement intents are idempotent. A recovery attempt is identified by the
    goal ID and attempt count. HOLD means no movement may continue.
    """
    if snapshot.goal_id != state.goal_id:
        state = MovementState(goal_id=snapshot.goal_id)

    if snapshot.interruption is not None:
        if state.phase in (Phase.ARRIVED, Phase.FAILED):
            return Decision(state, Intent.HOLD, snapshot.interruption.value)
        interrupted = replace(state, require_sample_after=snapshot.now)
        return _hold(interrupted, snapshot.interruption.value)

    if state.goal_id is None:
        return _hold(state, "no_goal")
    if state.phase is Phase.ARRIVED:
        return Decision(state, Intent.COMPLETE, "goal_reached")
    if state.phase is Phase.FAILED:
        return Decision(state, Intent.PAUSE, "recovery_limit_reached")

    if not _observation_is_usable(snapshot, limits):
        return _hold(state, "observation_unavailable")
    observation = snapshot.observation
    assert observation is not None
    if state.require_sample_after is not None and observation.captured_at <= state.require_sample_after:
        return _hold(state, "awaiting_post_interruption_observation")

    previous = state.last_observation
    if previous is not None:
        if observation == previous:
            if state.phase is Phase.RECOVERING:
                return _continue_recovery(state, observation, snapshot, limits)
            if state.phase is Phase.MOVING:
                return Decision(state, Intent.MOVE, "awaiting_motion_observation")
            return Decision(state, Intent.HOLD, "awaiting_fresh_observation")
        if observation.sequence <= previous.sequence or observation.captured_at <= previous.captured_at:
            return _hold(state, "observation_out_of_order")
        if observation.captured_at - previous.captured_at > limits.observation_max_age:
            state = _waiting(state)

    state = replace(state, last_observation=observation, require_sample_after=None)
    if state.phase is Phase.RECOVERING:
        return _continue_recovery(state, observation, snapshot, limits)
    if observation.remaining_distance <= limits.arrival_tolerance:
        return _complete(state)

    reference = state.progress_reference
    if (
        reference is None
        or reference.remaining_distance - observation.remaining_distance >= limits.min_progress
    ):
        moving = replace(state, phase=Phase.MOVING, progress_reference=observation)
        return Decision(moving, Intent.MOVE, "moving_toward_goal")
    if limits.recovery_enabled and observation.captured_at - reference.captured_at >= limits.progress_timeout:
        return _attempt_recovery(state, observation, snapshot.now, limits, "progress_timeout")
    return Decision(state, Intent.MOVE, "awaiting_motion_observation")
