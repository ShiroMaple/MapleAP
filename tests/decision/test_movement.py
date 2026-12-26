"""Deterministic movement and recovery replays using synthetic observations."""

from dataclasses import replace

import pytest

from src.decision.movement import (
    Intent,
    Interruption,
    Limits,
    MovementState,
    Observation,
    Phase,
    Snapshot,
    decide,
)


LIMITS = Limits(
    observation_max_age=2.0,
    progress_timeout=3.0,
    recovery_timeout=2.0,
    min_progress=1.0,
    arrival_tolerance=0.5,
    max_recovery_attempts=2,
)
GOAL = "session-a/waypoint-1"


def tick(at, distance, *, goal=GOAL):
    return Snapshot(at, goal, Observation(goal, int(at * 10), at, distance))


def replay(*snapshots, limits=LIMITS):
    state = MovementState()
    decisions = []
    for snapshot in snapshots:
        decision = decide(state, snapshot, limits)
        decisions.append(decision)
        state = decision.state
    return decisions


def stalled():
    return tuple(tick(at, 10) for at in (0, 1, 2, 3))


def test_normal_progress_and_arrival_replay_is_deterministic():
    snapshots = (tick(0, 10), tick(1, 8), tick(2, 5), tick(3, 2), tick(4, 0.5))
    decisions = replay(*snapshots)
    assert decisions == replay(*snapshots)
    assert [decision.intent for decision in decisions] == [Intent.MOVE] * 4 + [Intent.COMPLETE]
    assert decisions[-1].state.phase is Phase.ARRIVED
    assert decisions[-1].state.attempts == 0


def test_sub_threshold_jitter_does_not_reset_the_stall_timer():
    decisions = replay(tick(0, 10), tick(1, 9.6), tick(2, 10.3), tick(3, 9.8))
    assert [decision.intent for decision in decisions] == [Intent.MOVE] * 3 + [Intent.RECOVER]
    assert decisions[-1].reason == "progress_timeout"


def test_continuous_small_gains_eventually_reset_the_stall_timer():
    decisions = replay(tick(0, 10), tick(1, 9.6), tick(2, 9.3), tick(3, 8.9), tick(4, 8.8))
    assert all(decision.intent is Intent.MOVE for decision in decisions)
    assert decisions[-1].state.progress_reference == tick(3, 8.9).observation


def test_recovery_owns_movement_until_new_observation_confirms_progress():
    decisions = replay(*stalled(), tick(4, 9.6), tick(5, 8.5), tick(6, 0))
    assert [decision.intent for decision in decisions[3:]] == [
        Intent.RECOVER, Intent.RECOVER, Intent.MOVE, Intent.COMPLETE,
    ]
    assert [decision.state.attempts for decision in decisions[3:]] == [1, 1, 1, 1]
    assert decisions[5].reason == "progress_after_recovery"


def test_recovery_retries_are_bounded_and_terminal_until_goal_changes():
    next_goal = "session-a/waypoint-2"
    decisions = replay(*stalled(), tick(4, 10), tick(5, 10), tick(6, 10), tick(7, 10),
                       tick(8, 0), tick(9, 11, goal=next_goal))
    assert [decision.state.attempts for decision in decisions[3:]] == [1, 1, 2, 2, 2, 2, 0]
    assert decisions[5].reason == "recovery_no_progress"
    assert [decision.intent for decision in decisions[7:]] == [Intent.PAUSE, Intent.PAUSE, Intent.MOVE]
    assert decisions[7].state.phase is Phase.FAILED


def test_zero_attempt_budget_pauses_without_recovery():
    decision = replay(*stalled(), limits=replace(LIMITS, max_recovery_attempts=0))[-1]
    assert decision.intent is Intent.PAUSE
    assert decision.state.attempts == 0


def test_repeated_or_stale_frames_cannot_trigger_recovery():
    first = tick(0, 10)
    decisions = replay(first, replace(first, now=2), replace(first, now=3), tick(4, 10))
    assert [decision.intent for decision in decisions] == [Intent.MOVE, Intent.MOVE, Intent.HOLD, Intent.MOVE]
    assert [decision.state.attempts for decision in decisions] == [0, 0, 0, 0]


def test_fresh_observation_after_long_sampling_gap_starts_a_new_progress_window():
    decisions = replay(tick(0, 10), tick(5, 10), tick(6, 10), tick(7, 10), tick(8, 10))
    assert [decision.intent for decision in decisions] == [Intent.MOVE] * 4 + [Intent.RECOVER]


def test_late_frames_cannot_confirm_recovery_that_had_not_started():
    delayed_stall = replace(tick(3, 10), now=4)
    delayed_progress = replace(tick(3.5, 0), now=4.1)
    decisions = replay(*stalled()[:3], delayed_stall, delayed_progress, tick(4.5, 0))
    assert [decision.intent for decision in decisions[3:]] == [Intent.RECOVER, Intent.RECOVER, Intent.COMPLETE]


def test_recovery_deadline_holds_until_new_evidence_without_spending_an_attempt():
    post_start = tick(4, 10)
    decisions = replay(*stalled(), post_start, replace(post_start, now=5), tick(5.5, 10))
    assert [decision.intent for decision in decisions[4:]] == [Intent.RECOVER, Intent.HOLD, Intent.RECOVER]
    assert [decision.state.attempts for decision in decisions[4:]] == [1, 1, 2]
    assert decisions[5].reason == "awaiting_recovery_observation"


def test_requested_wait_cancels_motion_and_discards_the_old_goal():
    decisions = replay(*stalled(), Snapshot(4, None), Snapshot(5, None))
    assert [decision.intent for decision in decisions[-2:]] == [Intent.HOLD, Intent.HOLD]
    assert decisions[-1].state == MovementState()


@pytest.mark.parametrize("interruption", list(Interruption))
def test_interruption_wins_over_recovery_and_requires_a_post_interruption_sample(interruption):
    before_resume = tick(4, 10)
    decisions = replay(*stalled(), replace(before_resume, interruption=interruption),
                       replace(before_resume, now=4.1), tick(5, 10))
    assert [decision.intent for decision in decisions[3:]] == [
        Intent.RECOVER, Intent.HOLD, Intent.HOLD, Intent.MOVE,
    ]
    assert decisions[4].reason == interruption.value
    assert decisions[5].reason == "awaiting_post_interruption_observation"
    assert decisions[-1].state.attempts == 1


def test_interruption_on_stall_boundary_prevents_recovery_from_starting():
    decisions = replay(*stalled()[:3], replace(tick(3, 10), interruption=Interruption.FOCUS_BLOCKED))
    assert decisions[-1].intent is Intent.HOLD
    assert decisions[-1].state.attempts == 0


def test_goal_change_invalidates_old_observation_and_resets_attempts():
    next_goal = "session-b/waypoint-1"
    old_observation = tick(4, 0).observation
    decisions = replay(*stalled(), Snapshot(4, next_goal, old_observation), tick(5, 11, goal=next_goal))
    assert decisions[-2].intent is Intent.HOLD
    assert decisions[-1].intent is Intent.MOVE
    assert decisions[-1].state.attempts == 0


@pytest.mark.parametrize(
    "bad_observation",
    [
        None,
        Observation(GOAL, 40, 4.1, 0),
        Observation(GOAL, 40, 4, float("nan")),
        Observation(GOAL, 40, 4, -1),
        Observation(GOAL, 10, 3.5, 0),
        Observation(GOAL, 40, 2.5, 0),
    ],
    ids=["missing", "future", "non_finite_distance", "negative_distance", "old_sequence", "old_capture_time"],
)
def test_unusable_observation_stops_movement_without_claiming_arrival(bad_observation):
    decisions = replay(*stalled(), Snapshot(4, GOAL, bad_observation))
    assert decisions[-1].intent is Intent.HOLD
    assert decisions[-1].state.phase is Phase.WAITING
    assert decisions[-1].state.attempts == 1


ACCEPTANCE_LIMITS = replace(LIMITS, progress_timeout=5.0)
LAST_FRAME = tick(1, 10)
ACCEPTANCE_REPLAYS = {
    "frozen": (
        tick(0, 12), LAST_FRAME,
        *(replace(LAST_FRAME, now=second) for second in range(2, 8)),
        tick(8, 8), tick(9, 0),
    ),
    "stalled": (*(tick(second, 10) for second in (0, 1, 2, 3, 4, 6)), tick(7, 8), tick(8, 0)),
}


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("frozen", [Intent.MOVE] * 4 + [Intent.HOLD] * 4 + [Intent.MOVE, Intent.COMPLETE]),
        ("stalled", [Intent.MOVE] * 5 + [Intent.RECOVER, Intent.MOVE, Intent.COMPLETE]),
    ],
    ids=["frozen_observation", "fresh_observations_without_progress"],
)
def test_recovery_acceptance(case, expected):
    decisions = replay(*ACCEPTANCE_REPLAYS[case], limits=ACCEPTANCE_LIMITS)

    assert [decision.intent for decision in decisions] == expected
    assert decisions[-1].state.attempts == (1 if case == "stalled" else 0)


def test_disabled_watchdog_preserves_movement_and_arrival():
    limits = replace(LIMITS, recovery_enabled=False)
    decisions = replay(*(tick(at, 10) for at in range(7)), tick(7, 0), limits=limits)
    assert [step.intent for step in decisions] == [Intent.MOVE] * 7 + [Intent.COMPLETE]
