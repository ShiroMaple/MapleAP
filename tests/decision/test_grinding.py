"""Replay complete battle-map sessions with a simulated executor."""

from dataclasses import replace

import pytest

from src.decision import grinding, movement
from src.decision.grinding import Action, Frame, Session, Snapshot
from src.decision.resources import Hud, Inventory, PotionRule, Resource


LIMITS = grinding.Limits(
    movement=movement.Limits(2, 3, 2, 1, 0.5, 1),
    hp=PotionRule(45, 2),
    mp=PotionRule(25, 2),
)


def tick(second, distance, *, goal="lap-1/point-1", target=None, hp=90, mp=80, stock=None):
    return Snapshot(
        second,
        Session.RUNNING,
        goal,
        Frame(
            second,
            True,
            movement.Observation(goal, int(second * 10), second, distance),
            target,
            Hud(int(second * 10), second, hp, mp),
            stock,
        ),
    )


def replay(*snapshots):
    decisions = []
    state = grinding.State()
    for snapshot in snapshots:
        result = grinding.decide(state, snapshot, LIMITS)
        decisions.append(result)
        state = result.state
    return decisions


def test_complete_route_replay_preserves_waypoint_during_combat_and_potion_interrupt():
    checkpoints = ["lap-1/start", "lap-1/far-end", "lap-1/return"]
    state = grinding.State()
    decisions = []
    next_index = 0
    # The simulated executor only visits the next waypoint when asked to advance.
    for at, distance, options in (
        (0, 5, {}), (1, 0, {}), (2, 9, {}),
        (3, 8, {"target": "mob-1"}),
        (4, 8, {"target": "mob-1", "hp": 32, "stock": Inventory(4, hp=3)}),
        (5, 8, {"target": "mob-1", "hp": 80}),
        (6, 8, {"stock": Inventory(6, hp=0)}),
        (7, 0, {"stock": Inventory(7, hp=0)}),
        (8, 6, {}), (9, 0, {}),
    ):
        snapshot = tick(at, distance, goal=checkpoints[next_index], **options)
        result = grinding.decide(state, snapshot, LIMITS)
        decisions.append(result)
        state = result.state
        if result.action is Action.ADVANCE_WAYPOINT:
            next_index += 1

    assert [entry.action for entry in decisions] == [
        Action.MOVE, Action.ADVANCE_WAYPOINT, Action.MOVE, Action.ATTACK,
        Action.POTION, Action.ATTACK, Action.MOVE, Action.ADVANCE_WAYPOINT,
        Action.MOVE, Action.ADVANCE_WAYPOINT,
    ]
    advanced = [entry.target for entry in decisions if entry.action is Action.ADVANCE_WAYPOINT]
    assert advanced == checkpoints
    assert next_index == len(checkpoints)
    assert decisions[4].potion is Resource.HP
    assert decisions[4].release_input
    assert decisions[5].target == "mob-1"
    assert decisions[6].state.movement_state.goal_id == checkpoints[1]
    assert [alert for entry in decisions for alert in entry.alerts] == [Resource.HP]


def test_confirmed_restock_rearms_alert_but_unknown_and_stale_stock_do_not():
    decisions = replay(
        tick(0, 10, stock=Inventory(0, hp=0)),
        tick(1, 9, stock=Inventory(1, hp=None)),
        tick(3, 8, stock=Inventory(0, hp=5)),
        tick(4, 7, stock=Inventory(4, hp=0), hp=35),
        tick(5, 6, stock=Inventory(5, hp=4)),
        tick(6, 5, stock=Inventory(6, hp=0, mp=0)),
    )
    assert [entry.alerts for entry in decisions] == [
        (Resource.HP,), (), (), (), (), (Resource.HP, Resource.MP),
    ]
    assert decisions[3].action is Action.MOVE


def test_manual_potion_use_still_gets_a_depletion_alert():
    limits = replace(LIMITS, mp=replace(LIMITS.mp, enabled=False))
    stock_positive = tick(0, 10, mp=10, stock=Inventory(0, mp=2))
    before = grinding.decide(grinding.State(), stock_positive, limits)
    stock_empty = tick(1, 8, mp=10, stock=Inventory(1, mp=0))
    after = grinding.decide(before.state, stock_empty, limits)
    still_empty = grinding.decide(after.state, tick(2, 6, stock=Inventory(2, mp=0)), limits)

    assert before.action is after.action is Action.MOVE
    assert after.alerts == (Resource.MP,)
    assert still_empty.alerts == ()


def test_potion_priority_cooldown_and_post_cast_observation():
    low = tick(0, 9, target="mob-1", hp=30, mp=10)
    decisions = replay(
        low,
        replace(low, now=0.5),
        tick(1, 9, target="mob-1", hp=30, mp=10),
        tick(1.5, 9, target="mob-1", hp=30, mp=10),
        tick(2, 9, target="mob-1", hp=30, mp=10),
    )
    assert [entry.action for entry in decisions] == [
        Action.POTION, Action.HOLD, Action.POTION, Action.ATTACK, Action.POTION,
    ]
    assert [entry.potion for entry in decisions if entry.potion] == [Resource.HP, Resource.MP, Resource.HP]


@pytest.mark.parametrize("interruption", [Session.PAUSED, Session.FOCUS_BLOCKED, Session.STOPPED])
def test_safety_interrupt_releases_inputs_before_any_combat_or_potion(interruption):
    fight = tick(0, 8, target="mob-1")
    danger = tick(1, 8, target="mob-1", hp=20)
    held = replace(danger, requested=interruption)
    decisions = replay(fight, held, replace(held, now=1.1))
    assert decisions[0].action is Action.ATTACK
    assert decisions[1].release_input
    assert all(entry.action is Action.HOLD for entry in decisions[1:])
    assert not decisions[2].release_input


def test_resume_waits_for_new_frame_and_ignores_pre_interrupt_health_reading():
    old = tick(1, 8, target="mob-1", hp=20)
    resumed = tick(2, 8, target="mob-1")
    resumed = replace(resumed, frame=replace(resumed.frame, hud=old.frame.hud))
    decisions = replay(
        tick(0, 9),
        replace(old, requested=Session.FOCUS_BLOCKED),
        replace(old, now=1.5),
        resumed,
    )
    assert [entry.action for entry in decisions] == [Action.MOVE, Action.HOLD, Action.HOLD, Action.ATTACK]
    assert decisions[2].reason == "waiting_after_interruption"


def test_known_zero_blocks_potion_while_waiting_for_post_focus_stock():
    blocked = replace(tick(1, 8, hp=20), requested=Session.FOCUS_BLOCKED)
    buffered = tick(1.1, 8, hp=20, stock=Inventory(0.9, hp=0))
    confirmed = tick(1.6, 7, hp=20, stock=Inventory(1.6, hp=0))
    blocked, buffered, confirmed = replay(blocked, buffered, confirmed)

    assert blocked.action is Action.HOLD
    assert buffered.action is Action.MOVE and not buffered.alerts
    assert confirmed.action is Action.MOVE and confirmed.alerts == (Resource.HP,)


def test_unknown_map_or_stale_frame_holds_with_no_input():
    ready = tick(0, 6, target="mob-1", hp=20)
    unknown = replace(ready, frame=replace(ready.frame, battle_map=None))
    decisions = replay(unknown, replace(ready, now=4))
    assert [entry.action for entry in decisions] == [Action.HOLD, Action.HOLD]


def test_recovery_owns_tick_then_rejoins_combat_when_progress_returns():
    decisions = replay(
        tick(0, 10), tick(1, 10), tick(2, 10),
        tick(3, 10, target="mob-1"),
        tick(4, 8, target="mob-1"),
        tick(5, 8),
    )
    assert [entry.action for entry in decisions] == [
        Action.MOVE, Action.MOVE, Action.MOVE, Action.RECOVER, Action.ATTACK, Action.MOVE,
    ]
    assert decisions[3].release_input
    assert decisions[4].release_input


def test_persistent_targets_leave_time_to_patrol_without_blocking_potions():
    decisions = replay(
        tick(0, 12, target="mob-1"), tick(1, 12), tick(2, 12, target="mob-2"),
        tick(3, 12, target="mob-2"), tick(3.3, 10, target="mob-2", hp=24),
        tick(3.7, 8, target="mob-2"), tick(4.6, 6, target="mob-2"),
    )
    assert [step.action for step in decisions] == [
        Action.ATTACK, Action.MOVE, Action.ATTACK, Action.MOVE, Action.POTION, Action.MOVE, Action.ATTACK,
    ]
    assert decisions[3].reason == "resume_patrol_after_combat"
    assert decisions[5].reason == "resume_patrol_after_combat"


def test_observed_patrol_progress_allows_combat_at_the_next_encounter():
    decisions = replay(
        tick(0, 15, target="mob-1"),
        tick(1, 15),
        tick(2, 12),
        tick(3, 9, target="mob-2"),
    )
    assert [step.action for step in decisions] == [Action.ATTACK, Action.MOVE, Action.MOVE, Action.ATTACK]
    assert decisions[-1].target == "mob-2"


def test_failed_recovery_does_not_rearm_from_one_sample():
    decisions = replay(
        *(tick(at, 10) for at in range(6)),
        tick(6, 9, target="mob-1", hp=20),
        tick(7, 9, goal="lap-1/new-point"),
    )
    assert decisions[5].reason == "recovery_limit_reached"
    assert decisions[5].state.session is Session.PAUSED
    assert decisions[6].action is Action.HOLD
    assert decisions[6].state.session is Session.PAUSED
    assert decisions[7].action is Action.MOVE


def test_failed_recovery_waits_for_consecutive_fresh_progress_on_original_goal():
    decisions = replay(*(tick(at, 10) for at in range(6)), tick(6, 9), tick(7, 10),
                       tick(8, 9), tick(9, 8))
    assert all(item.action is Action.HOLD for item in decisions[5:9])
    assert decisions[-1].action is Action.MOVE
    assert decisions[-1].state.session is Session.RUNNING


def test_new_run_after_stop_requires_new_observation():
    frame_at_stop = tick(1, 8, target="mob-1")
    decisions = replay(
        tick(0, 9, target="mob-1"),
        replace(frame_at_stop, requested=Session.STOPPED),
        replace(frame_at_stop, now=1.5),
        tick(2, 8, target="mob-1"),
    )
    assert [entry.action for entry in decisions] == [Action.ATTACK, Action.HOLD, Action.HOLD, Action.ATTACK]
