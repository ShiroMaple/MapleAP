"""Offline tests for V0.14 execution-feedback exploration stall tracking."""
import json
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import yaml

from src.decision.loadout import resolve
from src.decision.scene_loop import SceneLoop
from src.decision.v09 import ROOT, command
from tools import trial_v14


RECORDS_DIR = ROOT / "tests/fixtures/recordings_assassin"
REAL_RECORDS = (
    "record_20261222_211957",
    "record_20261222_215036",
    "record_20261222_215055",
)
TIMING = dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003)


def _profile():
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    return resolve(base, "assassin", "assassin_main", attack_key="jump+a", execute=True)


def _make_pair(*, executing=True, clock_fn=None, hp_min=25.0, guard=None, buffs=True):
    profile = _profile()
    if not buffs:
        profile["keybindings"].pop("timed_buffs", None)
    pipe_cls, ex_cls, _ = trial_v14.variant()
    pipe = pipe_cls(
        profile, (500, 610), Mock(waiting=False),
        executing=executing, floor_strategy="same",
    )
    pipe.discovery.active_poses = pipe.probe.poses
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase, pipe.route.home = "combat", 600
    keys = Mock()
    clock = clock_fn if clock_fn is not None else Mock(return_value=0.0)
    ex = ex_cls(
        keys,
        profile["keybindings"],
        TIMING,
        pipe.policy.cfg,
        guard if guard is not None else (lambda: None),
        500.0,
        hp_min,
        clock=clock,
        cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"],
        supply_guard=Mock(),
        supply_pulse=0.001,
    )
    ex.cancel.wait = Mock()
    return pipe, ex, keys, profile


def _row(at, x, *, left=0, right=1500, feet=600, facing="right", action="wait", reason="empty", **extra):
    out = dict(
        phase="combat",
        position=(x, feet + 10),
        facing=facing,
        camera=dict(view="stable"),
        platform=dict(left=left, right=right, feet=feet, x=x),
        world_x=x,
        world_feet=feet,
        supply=None,
        travel=False,
        age_ms=10.0,
        process_ms=10.0,
        time=at,
        **command(action, reason),
    )
    out.update(extra)
    return out


def _tick_pipe(pipe, at, x, *, left=0, right=1500, feet=600, facing="right",
               pre_override=None, override=None, supply=None, hungry=False, travel=False,
               monkeypatch=None, pending_since=None, warning_waiting=False,
               clock_fn=None):
    frame = np.zeros((796, 1366, 3), dtype=np.uint8)
    pipe.warning.waiting = warning_waiting
    pipe.scene.pending_since = pending_since

    def fake_super_step(self, f, captured, clock):
        row = _row(captured, x, left=left, right=right, feet=feet, facing=facing,
                   supply=supply, travel=travel)
        if pre_override is not None:
            row.update(pre_override)
        if not self.stop_reason and not self.warning.waiting and self.scene.pending_since is None:
            if not travel:
                self.search.step(row, captured, self.scene.offset, lambda ref: [])
            if self.search.fault:
                self.stop(self.search.fault)
        if hungry:
            row["hungry"] = True
        if override is not None:
            row.update(override)
        return row

    if monkeypatch is not None:
        monkeypatch.setattr(trial_v14.PassagePlatform, "step", fake_super_step)
        # Keep local_battle inactive for deterministic row overrides unless configured.
        pipe.local_battle = None
    else:
        raise ValueError("monkeypatch required")
    return pipe.step(frame, at, clock=clock_fn or (lambda: at + 0.01))


def _replay_real_record(record_name, *, extra_ticks=()):
    path = RECORDS_DIR / record_name / "trial.json"
    if not path.is_file():
        pytest.skip(f"Missing real record: {path}")
    data = json.loads(path.read_text())
    t0 = data["start"]
    pipe, ex, keys, _ = _make_pair(executing=True)
    # Use the actual real timestamps relative to t0.
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase = "combat"
    ex.deadline = 500.0
    ex.buffs = None  # Replay recorded sent outcomes directly through executor lease hooks.
    channel = Mock()

    def feed_recorded(r):
        plat = r.get("platform")
        dt = r["time"] - t0
        dec = r.get("decided", r["time"]) - t0
        ex.clock.return_value = dec
        sim = dict(
            phase="combat",
            position=r.get("position"),
            facing=r.get("facing"),
            platform=plat,
            world_x=r.get("world_x"),
            world_feet=r.get("world_feet"),
            supply=r.get("supply"),
            travel=bool(r.get("travel")),
            time=dt,
            **(command("wait", "empty") if r["reason"] == "explore"
               else command(r["action"], r["reason"], r.get("side"))),
        )
        pipe.search.step(sim, dt, (0, 0), lambda ref: [])
        pipe.search.check_stall(sim, dt, (0, 0))
        if pipe.search.fault:
            pipe.stop(pipe.search.fault)
            return sim
        recorded_sent = r["sent"]
        ex.publish(sim, channel)
        if recorded_sent in ("left", "right", "hold_left", "hold_right"):
            press_dt = (r["press_time"] - t0) if r.get("press_time") else dec
            ex.clock.return_value = press_dt
            ex.latest = sim
            assert ex.apply(sim, dt, 90.0) == recorded_sent
        elif recorded_sent.startswith("buff_") or recorded_sent == "pet_food":
            ex.release_move("buff")
        elif recorded_sent in ("superseded", "idle"):
            # Executor did not start a walk; preserve real key state.
            pass
        return sim

    last = None
    for r in data["rows"]:
        if r.get("reason") == "warning_startup" or not r.get("platform"):
            continue
        if pipe.route.home is None:
            pipe.route.home = r["platform"]["feet"]
        last = feed_recorded(r)
        assert not pipe.stop_reason, (
            f"{record_name} stopped prematurely at frame {r['frame']} t+{r['time']-t0:.3f}: {pipe.stop_reason}"
        )

    for extra in extra_ticks:
        last = feed_recorded(extra)
        if pipe.stop_reason:
            break
    return pipe, ex, keys, data, last


@pytest.mark.parametrize("record_name", REAL_RECORDS)
def test_real_stop_records_do_not_false_stall_during_startup_buffs(record_name):
    pipe, ex, keys, data, last = _replay_real_record(record_name)
    assert data["stats"]["stop"] == "exploration_stalled"
    assert pipe.stop_reason is None
    assert pipe.search.fault is None
    assert last["reason"] == "explore"
    assert pipe.search.direction in ("left", "right")
    if record_name == "record_20261222_215036":
        assert last["action"] == "right"
        assert keys.key_down.call_args_list == [call("right")]
    else:
        keys.key_down.assert_not_called()


def test_real_215036_advances_after_buff_and_stalls_only_after_real_walk_limit():
    path = RECORDS_DIR / "record_20261222_215036/trial.json"
    if not path.is_file():
        pytest.skip(f"Missing real record: {path}")
    data = json.loads(path.read_text())
    t0 = data["start"]
    press_t = next(r["press_time"] - t0 for r in data["rows"] if r["sent"] == "right")
    stalled_sec = yaml.safe_load((ROOT / "config/profiles/mscw_classic/v111.yaml").read_text())["exploration"]["stalled_sec"]

    # Case 1: character keeps moving right after the late start -> no stall past stalled_sec.
    advance_ticks = []
    for i in range(1, 18):
        t = 2.930 + i * 0.1
        x = 881 + i * 5
        advance_ticks.append(dict(
            frame=72 + i, time=t0 + t, decided=t0 + t + 0.02,
            action="wait", reason="empty", side=None, facing="right",
            platform=dict(left=751, right=1175, feet=560, x=x),
            world_x=x, world_feet=560, sent="hold_right",
        ))
    pipe_ok, _, _, _, last_ok = _replay_real_record("record_20261222_215036", extra_ticks=advance_ticks)
    assert pipe_ok.stop_reason is None
    assert last_ok["reason"] == "explore"
    assert last_ok["time"] - press_t > stalled_sec
    assert pipe_ok.search.right >= 960

    # Case 2: character freezes at x=881 after press=2.809 -> stops at press_t + stalled_sec.
    stuck_ticks = []
    for i in range(1, 30):
        t = 2.930 + i * 0.05
        stuck_ticks.append(dict(
            frame=72 + i, time=t0 + t, decided=t0 + t + 0.02,
            action="wait", reason="empty", side=None, facing="right",
            platform=dict(left=751, right=1175, feet=560, x=881),
            world_x=881, world_feet=560, sent="hold_right",
        ))
    pipe_stuck, _, _, _, last_stuck = _replay_real_record("record_20261222_215036", extra_ticks=stuck_ticks)
    assert pipe_stuck.stop_reason == "exploration_stalled"
    assert last_stuck["reason"] == "exploration_stalled"
    elapsed_since_press = last_stuck["time"] - press_t
    assert stalled_sec <= elapsed_since_press < stalled_sec + 0.1


def test_buff_pause_accumulates_instead_of_resetting_and_keeps_memory(monkeypatch):
    clock = Mock(return_value=0.0)
    pipe, ex, keys, _ = _make_pair(executing=True, clock_fn=clock)
    channel = Mock()

    def step_exec(at, x, *, run_apply=True):
        clock.return_value = at + 0.01
        row = _tick_pipe(pipe, at, x, left=0, right=1500, monkeypatch=monkeypatch, clock_fn=lambda: at + 0.01)
        if pipe.stop_reason:
            return row, None
        ex.publish(row, channel)
        sent = None
        if run_apply:
            clock.return_value = at + 0.01
            ex.latest = row
            sent = ex.apply(row, at, 90.0)
        return row, sent

    # Two startup buffs block walking for ~1.6s without triggering stalled.
    r, sent = step_exec(0.0, 500)
    assert r["action"] == "right" and r["reason"] == "explore"
    assert sent == "buff_haste"
    for t in (0.2, 0.4, 0.6, 0.75):
        r, sent = step_exec(t, 500)
        assert sent == "buff_recovery" and not pipe.stop_reason
    r, sent = step_exec(0.81, 500)
    assert sent == "buff_booster" and not pipe.stop_reason
    for t in (1.0, 1.2, 1.4, 1.60):
        r, sent = step_exec(t, 500)
        assert sent == "buff_recovery" and not pipe.stop_reason
    assert pipe.search.direction == "right"
    assert pipe.search.left == 500 and pipe.search.right == 500

    # Walk starts at t=1.63; stuck until t=2.23 (0.6s active).
    r, sent = step_exec(1.62, 500)
    assert sent == "right"
    for t in (1.80, 2.00, 2.22):
        r, sent = step_exec(t, 500)
        assert sent == "hold_right" and not pipe.stop_reason

    # Mid-leg buff releases key at t=2.24 and blocks until 3.04 (0.8s pause).
    ex.timers._next_due["haste"] = 0.0
    r, sent = step_exec(2.23, 500)
    assert sent == "buff_haste"
    for t in (2.40, 2.60, 2.80, 3.00):
        r, sent = step_exec(t, 500)
        assert sent == "buff_recovery" and not pipe.stop_reason
    assert pipe.search.direction == "right"
    assert pipe.search.left == 500 and pipe.search.right == 500

    # Walking resumes at t=3.06; only ~0.9s remaining (NOT a fresh 1.5s!).
    r, sent = step_exec(3.05, 500)
    assert sent == "right" and not pipe.stop_reason
    for t in (3.20, 3.40, 3.60, 3.85):
        r, sent = step_exec(t, 500)
        assert not pipe.stop_reason
    r, sent = step_exec(3.98, 500)
    assert pipe.stop_reason == "exploration_stalled"
    assert r["reason"] == "exploration_stalled"


def test_superseded_await_fresh_idle_and_repeated_presses_cannot_extend_stall(monkeypatch):
    clock = Mock(return_value=0.0)
    pipe, ex, keys, _ = _make_pair(executing=True, clock_fn=clock, buffs=False)
    channel = Mock()

    # Case 1: Key stays held while apply returns superseded / await_fresh / idle.
    r = _tick_pipe(pipe, 0.0, 500, monkeypatch=monkeypatch)
    ex.publish(r, channel)
    ex.latest = r
    assert ex.apply(r, 0.0, 90.0) == "right"
    for t, label in ((0.4, "superseded"), (0.8, "await_fresh"), (1.2, "idle")):
        clock.return_value = t
        r = _tick_pipe(pipe, t, 500, monkeypatch=monkeypatch)
        assert not pipe.stop_reason
        ex.publish(r, channel)
        assert label in ("superseded", "await_fresh", "idle")
    clock.return_value = 1.51
    r = _tick_pipe(pipe, 1.51, 500, monkeypatch=monkeypatch)
    assert pipe.stop_reason == "exploration_stalled"

    # Case 2: Repeated fresh key presses (press 0.3s, release expired, repeat) still stall at 1.5s active.
    clock2 = Mock(return_value=0.0)
    pipe2, ex2, keys2, _ = _make_pair(executing=True, clock_fn=clock2, buffs=False)
    presses = 0
    stopped_at = None
    for i in range(10):
        start = i * 0.5
        clock2.return_value = start
        r = _tick_pipe(pipe2, start, 500, monkeypatch=monkeypatch)
        if pipe2.stop_reason:
            stopped_at = start
            break
        ex2.publish(r, channel)
        ex2.latest = r
        assert ex2.apply(r, start, 90.0) == "right"
        presses += 1

        mid = start + 0.3
        clock2.return_value = mid
        r = _tick_pipe(pipe2, mid, 500, monkeypatch=monkeypatch)
        if pipe2.stop_reason:
            stopped_at = mid
            break
        ex2.release_move("expired")
    assert pipe2.stop_reason == "exploration_stalled"
    assert presses == 5
    assert stopped_at == pytest.approx(2.3, abs=0.01)


def test_local_overrides_supply_and_hungry_do_not_false_stall_or_wipe_memory(monkeypatch):
    clock = Mock(return_value=0.0)
    pipe, ex, keys, _ = _make_pair(executing=True, clock_fn=clock, buffs=False)
    pipe.search.visited.add("left")
    channel = Mock()

    # Never pressed a walk key; repeated local_hold / supply / hungry for > 3s must not stall.
    cases = [
        (0.0, dict(override=command("wait", "local_hold", "right"))),
        (0.6, dict(supply="potion_hp")),
        (1.2, dict(hungry=True)),
        (1.8, dict(override=command("attack", "local_attack", "right"))),
        (2.4, dict(override=command("wait", "local_hold", "right"))),
    ]
    for at, kw in cases:
        clock.return_value = at
        r = _tick_pipe(pipe, at, 500, monkeypatch=monkeypatch, **kw)
        assert not pipe.stop_reason
        ex.publish(r, channel)
    assert pipe.search.direction == "right"
    assert pipe.search.visited == {"left"}
    assert pipe.search.left == 500 and pipe.search.right == 500

    # Walk for 0.6s stuck, then local_hold pauses (does NOT reset stall accumulator).
    clock.return_value = 3.0
    r = _tick_pipe(pipe, 3.0, 500, monkeypatch=monkeypatch)
    ex.publish(r, channel)
    ex.latest = r
    assert ex.apply(r, 3.0, 90.0) == "right"

    clock.return_value = 3.6
    r = _tick_pipe(pipe, 3.6, 500, override=command("wait", "local_hold", "right"), monkeypatch=monkeypatch)
    assert not pipe.stop_reason
    ex.publish(r, channel)
    assert ex.held is None

    # Wait 2.0s in local_hold: still not stalled.
    clock.return_value = 5.6
    r = _tick_pipe(pipe, 5.6, 500, override=command("wait", "local_hold", "right"), monkeypatch=monkeypatch)
    assert not pipe.stop_reason

    # Resume walking at 5.7: remaining stall budget is 0.9s (stalls at 6.6).
    clock.return_value = 5.7
    r = _tick_pipe(pipe, 5.7, 500, monkeypatch=monkeypatch)
    ex.publish(r, channel)
    ex.latest = r
    assert ex.apply(r, 5.7, 90.0) == "right"
    clock.return_value = 6.5
    _tick_pipe(pipe, 6.5, 500, monkeypatch=monkeypatch)
    assert not pipe.stop_reason
    clock.return_value = 6.61
    _tick_pipe(pipe, 6.61, 500, monkeypatch=monkeypatch)
    assert pipe.stop_reason == "exploration_stalled"


def test_local_attack_on_stall_frame_defers_and_resets_leg_not_direction(monkeypatch):
    clock = Mock(return_value=0.0)
    pipe, ex, _, _ = _make_pair(executing=True, clock_fn=clock, buffs=False)
    pipe.search.visited.add("left")
    channel = Mock()

    r = _tick_pipe(pipe, 0.0, 500, monkeypatch=monkeypatch)
    ex.publish(r, channel)
    ex.latest = r
    assert ex.apply(r, 0.0, 90.0) == "right"

    # At t=1.6, local_attack overrides explore -> must NOT fire exploration_stalled.
    clock.return_value = 1.6
    r = _tick_pipe(pipe, 1.6, 500, override=command("attack", "local_attack", "right"), monkeypatch=monkeypatch)
    assert not pipe.stop_reason and r["reason"] == "local_attack"
    ex.publish(r, channel)
    assert pipe.search.direction == "right"
    assert pipe.search.visited == {"left"}

    # After combat override, next walk gets a fresh leg budget.
    clock.return_value = 1.7
    r = _tick_pipe(pipe, 1.7, 500, monkeypatch=monkeypatch)
    ex.publish(r, channel)
    ex.latest = r
    assert ex.apply(r, 1.7, 90.0) == "right"
    clock.return_value = 3.1
    _tick_pipe(pipe, 3.1, 500, monkeypatch=monkeypatch)
    assert not pipe.stop_reason
    clock.return_value = 3.21
    _tick_pipe(pipe, 3.21, 500, monkeypatch=monkeypatch)
    assert pipe.stop_reason == "exploration_stalled"


def test_local_patrol_bias_hold_is_tracked_across_direction_switch(monkeypatch):
    clock = Mock(return_value=0.0)
    pipe, ex, _, _ = _make_pair(executing=True, clock_fn=clock, buffs=False)
    channel = Mock()

    # Initial explore goes right.
    r = _tick_pipe(pipe, 0.0, 500, monkeypatch=monkeypatch)
    ex.publish(r, channel)
    ex.latest = r
    assert ex.apply(r, 0.0, 90.0) == "right"

    # local_patrol_bias switches direction to left and initiates the left hold.
    clock.return_value = 0.2
    pipe.search.direction = "left"
    r = _tick_pipe(pipe, 0.2, 500, override=command("left", "local_patrol_bias", "left"), monkeypatch=monkeypatch)
    assert not pipe.stop_reason
    ex.publish(r, channel)
    ex.latest = r
    assert ex.apply(r, 0.2, 90.0) == "left"

    # Subsequent explore frames only get hold_left (no new key_down), yet stall is still caught at 0.2 + 1.5 = 1.7.
    clock.return_value = 0.4
    r = _tick_pipe(pipe, 0.4, 500, monkeypatch=monkeypatch)
    ex.publish(r, channel)
    ex.latest = r
    assert ex.apply(r, 0.4, 90.0) == "hold_left"
    clock.return_value = 1.69
    _tick_pipe(pipe, 1.69, 500, monkeypatch=monkeypatch)
    assert not pipe.stop_reason
    clock.return_value = 1.71
    _tick_pipe(pipe, 1.71, 500, monkeypatch=monkeypatch)
    assert pipe.stop_reason == "exploration_stalled"


def test_max_leg_counts_only_actual_cruise_time(monkeypatch):
    clock = Mock(return_value=0.0)
    pipe, ex, _, _ = _make_pair(executing=True, clock_fn=clock, buffs=False)
    pipe.search.options = dict(pipe.search.options, stalled_sec=1.5, max_leg_sec=4.0)
    channel = Mock()

    # Wait 5s with no walk pressed (e.g. buff recovery): max_leg does not trip.
    for t in (0.0, 2.5, 5.0):
        clock.return_value = t
        _tick_pipe(pipe, t, 500, monkeypatch=monkeypatch)
        assert not pipe.stop_reason

    # Walk with steady progress for 2.0s.
    clock.return_value = 5.0
    r = _tick_pipe(pipe, 5.0, 500, monkeypatch=monkeypatch)
    ex.publish(r, channel)
    ex.latest = r
    assert ex.apply(r, 5.0, 90.0) == "right"
    for i in range(1, 5):
        t = 5.0 + i * 0.5
        clock.return_value = t
        _tick_pipe(pipe, t, 500 + i * 20, monkeypatch=monkeypatch)
        assert not pipe.stop_reason

    # Pause walk for 3.0s (buff release); wall clock passes 4.0s easily without tripping max_leg.
    clock.return_value = 7.0
    ex.release_move("buff")
    clock.return_value = 10.0
    _tick_pipe(pipe, 10.0, 580, monkeypatch=monkeypatch)
    assert not pipe.stop_reason

    # Resume walking for 2.0s -> total active leg time reaches 4.0s -> exploration_stalled.
    clock.return_value = 10.0
    r = _tick_pipe(pipe, 10.0, 580, monkeypatch=monkeypatch)
    ex.publish(r, channel)
    ex.latest = r
    assert ex.apply(r, 10.0, 90.0) == "right"
    for i in range(1, 4):
        t = 10.0 + i * 0.5
        clock.return_value = t
        _tick_pipe(pipe, t, 580 + i * 20, monkeypatch=monkeypatch)
        assert not pipe.stop_reason
    clock.return_value = 12.01
    _tick_pipe(pipe, 12.01, 660, monkeypatch=monkeypatch)
    assert pipe.stop_reason == "exploration_stalled"


def test_async_start_after_capture_and_closed_pulse_and_approach_reuse(monkeypatch):
    clock = Mock(return_value=0.0)
    pipe, ex, _, _ = _make_pair(executing=True, clock_fn=clock, buffs=False)
    channel = Mock()

    # Frame captured at 1.00; key_down happened slightly later at 1.05 -> elapsed clamped to 0.0.
    _tick_pipe(pipe, 1.00, 500, monkeypatch=monkeypatch)
    pipe.explore_events.put(("start", 1, "right", 1.05, "explore"))
    _tick_pipe(pipe, 1.02, 500, monkeypatch=monkeypatch)
    assert pipe.search._leg_elapsed(1.02) == (0.0, 0.0)

    # Full start->stop pulse drained in one batch still charges exact duration (0.40s).
    pipe.explore_events.put(("stop", 1, "right", 1.45, "buff"))
    _tick_pipe(pipe, 2.00, 500, monkeypatch=monkeypatch)
    assert pipe.search._leg_elapsed(2.00) == pytest.approx((0.40, 0.40))

    # Release arriving between search.step and check_stall prevents false stall at 1.49s.
    pipe.explore_events.put(("start", 2, "right", 2.00, "explore"))
    _tick_pipe(pipe, 2.05, 500, monkeypatch=monkeypatch)
    orig_step = pipe.search.step

    def inject_release_after_step(row, at, offset, scan):
        result = orig_step(row, at, offset, scan)
        pipe.explore_events.put(("stop", 2, "right", 3.09, "buff"))
        return result

    pipe.search.step = inject_release_after_step
    try:
        _tick_pipe(pipe, 3.20, 500, monkeypatch=monkeypatch)
    finally:
        pipe.search.step = orig_step
    assert not pipe.stop_reason
    assert pipe.search._leg_elapsed(3.20) == pytest.approx((1.49, 1.49))

    # Approach hold reused by explore (hold_right) charges only from explore start, not approach start.
    clock2 = Mock(return_value=0.0)
    pipe2, ex2, _, _ = _make_pair(executing=True, clock_fn=clock2, buffs=False)
    r = _tick_pipe(pipe2, 0.0, 500, pre_override=command("right", "approach", "right"), monkeypatch=monkeypatch)
    ex2.publish(r, channel)
    ex2.latest = r
    assert ex2.apply(r, 0.0, 90.0) == "right"
    # Keep the approach lease fresh while moving for 0.6s before explore takes over.
    for t in (0.2, 0.4):
        clock2.return_value = t
        r = _tick_pipe(pipe2, t, 500, pre_override=command("right", "approach", "right"), monkeypatch=monkeypatch)
        ex2.publish(r, channel)
        ex2.latest = r
        assert ex2.apply(r, t, 90.0) == "hold_right"
    clock2.return_value = 0.6
    r = _tick_pipe(pipe2, 0.6, 500, monkeypatch=monkeypatch)
    assert not pipe2.stop_reason
    ex2.publish(r, channel)
    ex2.latest = r
    assert ex2.apply(r, 0.6, 90.0) == "hold_right"
    clock2.return_value = 2.09
    _tick_pipe(pipe2, 2.09, 500, monkeypatch=monkeypatch)
    assert not pipe2.stop_reason
    clock2.return_value = 2.11
    _tick_pipe(pipe2, 2.11, 500, monkeypatch=monkeypatch)
    assert pipe2.stop_reason == "exploration_stalled"


def test_async_sceneloop_with_startup_buffs_advancing_and_stuck(monkeypatch):
    def run_sim(advancing):
        pipe, ex, keys, _ = _make_pair(executing=True, clock_fn=trial_v14.monotonic)
        # Keep real buff exclusion while shrinking wait duration for fast offline test.
        ex.buffs = dict(ex.buffs, after_buff_sec=0.18, after_attack_sec=0.18)
        ex.timers = trial_v14.BuffTimers(ex.buffs["intervals_sec"])
        pipe.search.options = dict(pipe.search.options, stalled_sec=0.25, max_leg_sec=2.0)
        ex.cancel.wait = lambda _: None
        start_x = 500
        frame_idx = [0]
        last_captured = [None]

        def fake_super_step(self, f, captured, clock):
            last_captured[0] = captured
            if advancing and keys.key_down.call_args_list and keys.key_down.call_args_list[-1] == call("right"):
                x = start_x + frame_idx[0] * 12
            else:
                x = start_x
            frame_idx[0] += 1
            row = _row(captured, x, left=0, right=2000, feet=600, facing="right")
            if not self.stop_reason and not self.warning.waiting and self.scene.pending_since is None:
                self.search.step(row, captured, self.scene.offset, lambda ref: [])
                if self.search.fault:
                    self.stop(self.search.fault)
            return row

        monkeypatch.setattr(trial_v14.PassagePlatform, "step", fake_super_step)
        pipe.local_battle = None
        loop = SceneLoop(ex, pipe, lambda _: 90.0, lambda i, f: None)
        t_base = trial_v14.monotonic()
        ex.deadline = t_base + 1.2

        def frames():
            import time
            i = 0
            while not ex.stopped.is_set():
                i += 1
                yield i, trial_v14.monotonic(), np.zeros((796, 1366, 3), dtype=np.uint8)
                time.sleep(0.02)

        rows = loop.run(frames())
        return ex.reason, keys, rows, last_captured[0]

    ok_reason, ok_keys, ok_rows, _ = run_sim(advancing=True)
    assert ok_reason == "deadline"
    pressed = [c.args[0] for c in ok_keys.key_down.call_args_list]
    assert pressed[:3] == ["1", "2", "right"]
    assert any(r["sent"] == "hold_right" for r in ok_rows)

    stuck_reason, stuck_keys, stuck_rows, stuck_at = run_sim(advancing=False)
    assert stuck_reason == "exploration_stalled"
    pressed_stuck = [c.args[0] for c in stuck_keys.key_down.call_args_list]
    assert pressed_stuck[:3] == ["1", "2", "right"]
    # Stop must happen after the walk key was pressed, never during the initial buffs.
    first_right = next(r["press_time"] for r in stuck_rows if r["sent"] == "right")
    assert stuck_rows[-1]["time"] - first_right < 0.25 <= stuck_at - first_right


def test_direct_instance_compatibility_queue_isolation_and_safety_guards(monkeypatch):
    # Direct PriorityPlatform without explore_events keeps legacy HorizontalPatrol stall timing.
    profile = _profile()
    pipe_legacy = trial_v14.PriorityPlatform(
        profile, (500, 610), Mock(waiting=False),
        executing=True, strikes=SimpleQueue(), floor_strategy="same",
    )
    pipe_legacy.discovery.active_poses = pipe_legacy.probe.poses
    pipe_legacy.route = pipe_legacy.route_class(pipe_legacy.cfg, pipe_legacy.v10_cfg, 0.0, 120.0)
    pipe_legacy.route.phase, pipe_legacy.route.home = "combat", 600
    assert pipe_legacy.explore_events is None
    _tick_pipe(pipe_legacy, 0.0, 500, monkeypatch=monkeypatch)
    _tick_pipe(pipe_legacy, 1.6, 500, monkeypatch=monkeypatch)
    assert pipe_legacy.stop_reason == "exploration_stalled"

    # Two variant() calls have independent queues, and leftovers are drained on init.
    p_a, e_a, _ = trial_v14.variant()
    p_b, _, _ = trial_v14.variant()
    assert p_a.keywords["explore_events"] is e_a.keywords["explore_events"]
    assert p_a.keywords["explore_events"] is not p_b.keywords["explore_events"]
    shared = p_a.keywords["explore_events"]
    shared.put(("start", 99, "right", 0.0, "explore"))
    reused = p_a(profile, (500, 610), Mock(waiting=False), executing=True)
    assert reused.explore_events.empty()

    # Safety guards: low HP, focus loss, lie detector warning, camera recovery, and edge_guard.
    clock = Mock(return_value=0.0)
    pipe, ex, keys, _ = _make_pair(executing=True, clock_fn=clock, buffs=False)
    channel = Mock()
    r = _tick_pipe(pipe, 0.0, 500, monkeypatch=monkeypatch)
    ex.publish(r, channel)
    ex.latest = r
    assert ex.apply(r, 0.0, 90.0) == "right"

    # Warning waiting and camera_recovery never trigger exploration_stalled.
    _tick_pipe(pipe, 2.0, 500, warning_waiting=True, monkeypatch=monkeypatch)
    assert not pipe.stop_reason
    _tick_pipe(pipe, 2.1, 500, pending_since=2.1, monkeypatch=monkeypatch)
    assert not pipe.stop_reason

    # Edge guard pauses without stalling.
    _tick_pipe(pipe, 2.2, 1490, right=1500, monkeypatch=monkeypatch)
    assert not pipe.stop_reason

    # Low HP halts immediately and releases held move key.
    assert ex.apply(r, 0.0, 20.0) == "health"
    assert ex.held is None
    keys.release_all.assert_called_once()
    stop_event = pipe.explore_events.get_nowait()
    assert stop_event[0] == "stop" and stop_event[4] == "health"

    # Focus loss halts immediately and releases keys.
    pipe_f, ex_f, keys_f, _ = _make_pair(executing=True, guard=lambda: "focus", buffs=False)
    assert ex_f.apply(_row(0.0, 500, action="right", reason="explore", side="right"), 0.0, 90.0) == "focus"
    keys_f.release_all.assert_called_once()
