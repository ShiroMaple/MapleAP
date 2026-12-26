"""Offline tests for V0.15 unlimited duration, sentinel safety, and PatrolJournal."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from threading import enumerate as enum_threads
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from src.decision.exit_hide import run_exit_hide
from src.decision.hang_recovery import HangRecovery
from src.decision.loadout import resolve
from src.decision.scene_loop import SceneLoop
from src.decision.v09 import command
from tools import patrol_bounds_editor, patrol_journal, trial_v111 as runner, trial_v14, trial_v15
from tools.patrol_journal import (
    PatrolJournal,
    ROWS_STORAGE_FORMAT,
    UNBOUNDED_SECONDS,
    load_trial_rows,
    sanitize_row,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_profile(job: str, character: str, attack_key: str | None = None, *, execute: bool = False):
    raw = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf8"))
    return resolve(raw, job, character, execute=execute, attack_key=attack_key)


def _patch_trial_env(monkeypatch, tmp_path):
    from src.decision import patrol_bounds as pb
    from tools import paired_editor

    # Route to the simulated capture backend below on every host.
    monkeypatch.setattr("tools.patrol_platform.is_windows", lambda: False)
    cap = Mock(hwnd=1)
    cap.find_window.return_value = 1
    cap.grab_frame.return_value = np.zeros((150, 160, 3), np.uint8)
    for name, attrs in {
        "Quartz": dict(
            CGPreflightScreenCaptureAccess=lambda: True,
            CGPreflightPostEventAccess=lambda: True,
        ),
        "src.capture.macos": dict(MacOSCapturer=lambda: cap),
        "src.capture.macos_window": dict(
            window_by_id=lambda _: SimpleNamespace(pid=10),
            is_window_focused=lambda *_: True,
            visible_windows=lambda: [SimpleNamespace(window_id=1, pid=10)],
        ),
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))
    for flag in ("is_running", "lie_detector_active", "is_paused"):
        monkeypatch.setattr(runner.context, flag, False)
    monkeypatch.setattr(runner, "FocusGuard", Mock(return_value=Mock(_is_key_pressed=lambda _: False)))
    monkeypatch.setattr(runner, "AppearanceWatch", lambda _: SimpleNamespace(hit=None, poll=lambda *_: False))
    monkeypatch.setattr(runner, "wait_for_plate", lambda *a, **kw: (100.0, np.zeros((150, 160, 3), np.uint8), (300, 610)))
    monkeypatch.setattr(trial_v14.PassagePlatform, "warmup_frame", lambda *_: None)
    monkeypatch.setattr(trial_v14.StationaryPlatform, "warmup_frame", lambda *_: None)
    monkeypatch.setattr(pb, "get_runtime_root", lambda: str(tmp_path))
    sample = pb.MiniSample(np.zeros((150, 160, 3), np.uint8), (54.0, 91.0), np.ones((3, 5)))
    monkeypatch.setattr(pb.MinimapReader, "read", lambda self, frame: sample)

    def edit_single(profile, character, snapshot, options, *, cancelled=None):
        b = pb.Bounds(30.0, 120.0, 91.0, 2.0)
        pb.save_bounds(profile, character, snapshot, b, options, replace_current=True)
        return b

    pair = dict(
        upper=dict(left=32.0, right=78.0, patrol_left=42.0, patrol_right=66.0,
                   height_tolerance=4.0, tolerance=2.0, y=72.0),
        lower=dict(left=20.0, right=110.0, patrol_left=32.0, patrol_right=98.0,
                   height_tolerance=4.0, tolerance=2.0, y=91.0),
        rope_x=36.0,
    )

    def edit_pair(frame, snap, plate, options, previous, save, *, cancelled=None):
        save(pair)
        return pair

    monkeypatch.setattr(patrol_bounds_editor, "edit_bounds", edit_single)
    monkeypatch.setattr(paired_editor, "edit_pair", edit_pair)
    return cap


class _RecorderObserver:
    def __init__(self):
        self.events = []

    def stop_reason(self):
        return None

    def event(self, kind, **payload):
        self.events.append((kind, payload))


def _assert_no_journal_threads():
    alive = [t.name for t in enum_threads() if t.name == "PatrolJournalWriter" and t.is_alive()]
    assert alive == []


def test_cli_unlimited_and_jump_macros_exclusivity_and_v14_isolation(monkeypatch):
    run_mock = Mock()
    monkeypatch.setattr(runner, "run", run_mock)

    # V15 accepts --unlimited and passes unlimited=True.
    monkeypatch.setattr(sys, "argv", [
        "trial_v15", "--profile", "mscw_classic", "--read-only",
        "--unlimited", "--output", "/tmp/unused_out",
    ])
    trial_v15.main()
    parsed = run_mock.call_args.args[0]
    assert parsed.unlimited is True
    assert parsed.jump_macros is False
    run_mock.reset_mock()

    # V15 accepts --jump-macros (store_true, default False).
    monkeypatch.setattr(sys, "argv", [
        "trial_v15", "--profile", "mscw_classic", "--read-only",
        "--jump-macros", "--output", "/tmp/unused_out",
    ])
    trial_v15.main()
    parsed = run_mock.call_args.args[0]
    assert parsed.unlimited is False
    assert parsed.seconds == 180
    assert parsed.jump_macros is True
    run_mock.reset_mock()

    # V15 rejects mutually exclusive --unlimited + --seconds.
    monkeypatch.setattr(sys, "argv", [
        "trial_v15", "--profile", "mscw_classic", "--read-only",
        "--unlimited", "--seconds", "30", "--output", "/tmp/unused_out",
    ])
    with pytest.raises(SystemExit) as exc:
        trial_v15.main()
    assert exc.value.code == 2
    run_mock.assert_not_called()

    # V15 still rejects non-positive --seconds.
    for bad in ("0", "-10"):
        monkeypatch.setattr(sys, "argv", [
            "trial_v15", "--profile", "mscw_classic", "--read-only",
            "--seconds", bad, "--output", "/tmp/unused_out",
        ])
        with pytest.raises(SystemExit) as exc:
            trial_v15.main()
        assert exc.value.code == 2
        run_mock.assert_not_called()

    # V14 entry rejects both --unlimited and --jump-macros.
    for flag in ("--unlimited", "--jump-macros"):
        monkeypatch.setattr(sys, "argv", [
            "trial_v14", "--profile", "mscw_classic", "--read-only",
            flag, "--output", "/tmp/unused_out",
        ])
        with pytest.raises(SystemExit) as exc:
            runner.main(variant=trial_v14.variant(), custom_trial=True,
                        floor_strategy=True, default_seconds=trial_v14.DEFAULT_SECONDS)
        assert exc.value.code == 2
        run_mock.assert_not_called()

    # Direct runner.run() refuses unlimited on non-integrated entry.
    monkeypatch.undo()
    direct_args = SimpleNamespace(
        unlimited=True, profile="mscw_classic", execute=False,
        check_startup=False, check_loadout=False, scene="manual_test",
    )
    with pytest.raises(ValueError, match="--unlimited"):
        runner.run(direct_args, integrated=False)


@pytest.mark.parametrize(
    "mode,extra_args",
    [
        ("auto", ("--floor-strategy", "auto")),
        ("same", ("--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a", "--floor-strategy", "same")),
        ("paired", ("--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a", "--floor-strategy", "paired")),
        ("stationary", ("--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a", "--stationary")),
    ],
)
def test_v15_unlimited_across_all_modes_and_finite_unchanged(monkeypatch, tmp_path, capsys, mode, extra_args):
    _patch_trial_env(monkeypatch, tmp_path)
    seen = []

    def fake_run(loop, _frames):
        seen.append((loop.pipeline, loop.executor, isinstance(loop.rows, PatrolJournal)))
        loop.rows.append({
            "frame": 1,
            "time": 100.0,
            "action": "wait",
            "reason": "empty",
            "sent": "idle",
            "valid_until": UNBOUNDED_SECONDS if loop.executor.deadline == UNBOUNDED_SECONDS else loop.executor.deadline,
            "capture_ms": 1.5,
            "warning_ms": 0.5,
            "detect_ms": 2.0,
            "process_ms": 3.0,
            "age_ms": 4.5,
        })
        loop.executor.halt("manual")

    monkeypatch.setattr(runner.SceneLoop, "run", fake_run)

    # 1) Unlimited run
    obs_unlim = _RecorderObserver()
    out_unlim = tmp_path / f"{mode}_unlim"
    monkeypatch.setattr(sys, "argv", [
        "trial_v15", "--profile", "mscw_classic", *extra_args,
        "--read-only", "--unlimited", "--output", str(out_unlim),
    ])
    trial_v15.main(observer=obs_unlim)
    captured_unlim = capsys.readouterr().out
    assert "测试 不限时长" in captured_unlim
    assert str(UNBOUNDED_SECONDS) not in captured_unlim

    rt_u, ex_u, used_journal = seen[-1]
    assert used_journal is True
    assert rt_u.seconds == UNBOUNDED_SECONDS
    assert ex_u.deadline == UNBOUNDED_SECONDS
    assert math.isfinite(rt_u.seconds) and math.isfinite(ex_u.deadline)

    running_u = dict(obs_unlim.events)["running"]
    assert running_u["seconds"] is None

    raw_text = (out_unlim / "trial.json").read_text(encoding="utf8")
    assert "Infinity" not in raw_text
    assert "NaN" not in raw_text
    assert str(UNBOUNDED_SECONDS) not in raw_text
    data_u = json.loads(raw_text)
    assert data_u["seconds"] is None
    assert data_u["unlimited"] is True
    assert data_u["rows"] == []
    assert data_u["rows_storage"] == ROWS_STORAGE_FORMAT
    assert data_u["row_count"] == 1
    assert data_u["stats"]["frames"] == 1
    assert data_u["stats"]["actions"] == {"wait": 1}
    assert data_u["stats"]["sent"] == {"idle": 1}
    assert "latency_sampling" in data_u["stats"]
    rows_u = load_trial_rows(out_unlim / "trial.json")
    assert len(rows_u) == 1
    assert rows_u[0]["valid_until"] is None
    shard_text = (out_unlim / data_u["row_shards"][0]["file"]).read_text(encoding="utf8")
    assert "Infinity" not in shard_text and "NaN" not in shard_text and str(UNBOUNDED_SECONDS) not in shard_text
    _assert_no_journal_threads()

    # 2) Finite run preserves legacy schema and differs in hashes
    obs_fin = _RecorderObserver()
    out_fin = tmp_path / f"{mode}_fin"
    monkeypatch.setattr(sys, "argv", [
        "trial_v15", "--profile", "mscw_classic", *extra_args,
        "--read-only", "--seconds", "180", "--output", str(out_fin),
    ])
    trial_v15.main(observer=obs_fin)
    captured_fin = capsys.readouterr().out
    assert "测试 180 秒" in captured_fin
    rt_f, ex_f, used_journal_f = seen[-1]
    assert used_journal_f is False
    running_f = dict(obs_fin.events)["running"]
    assert rt_f.seconds == 180
    assert ex_f.deadline == pytest.approx(running_f["start"] + 180.0)
    assert running_f["seconds"] == 180

    data_f = json.loads((out_fin / "trial.json").read_text(encoding="utf8"))
    assert data_f["seconds"] == 180
    assert "unlimited" not in data_f
    assert "row_shards" not in data_f
    assert "rows_storage" not in data_f
    assert "journal" not in data_f
    assert "latency_sampling" not in data_f["stats"]
    assert len(data_f["rows"]) == 1
    assert data_f["settings_sha256"] != data_u["settings_sha256"]
    assert data_f["base_sha256"] != data_u["base_sha256"]
    assert load_trial_rows(out_fin / "trial.json") == data_f["rows"]


def test_sentinel_keeps_far_future_open_and_safety_deadlines_active(monkeypatch):
    start = 100.0
    far_future = start + 200_000.0  # > 55 hours

    # IEEE-754 stability of sentinel arithmetic.
    assert start + UNBOUNDED_SECONDS == UNBOUNDED_SECONDS
    assert UNBOUNDED_SECONDS - far_future == UNBOUNDED_SECONDS

    # HangRecovery still times out at its own finite timeout when deadline is UNBOUNDED_SECONDS.
    hang = HangRecovery(confirm_frames=2, timeout=3.0)
    assert hang.step(far_future, True, False, UNBOUNDED_SECONDS) == "confirm_hang"
    assert hang.step(far_future + 0.1, True, False, UNBOUNDED_SECONDS) == "climb"
    assert hang.step(far_future + 3.1, True, False, UNBOUNDED_SECONDS) == "hang_timeout"

    # StationaryPlatform does not hit deadline far in the future, yet finite seconds still stops.
    profile = _load_profile("assassin", "assassin_main", "jump+a", execute=False)
    warning = Mock(waiting=False, poll=Mock(return_value=(False, 0.0)))
    frame = np.zeros((*reversed(profile["vision"]["detection"]["mob_appearance"]["frame_size"]), 3), np.uint8)
    st_unlim = trial_v15.StationaryPlatform(profile, (400, 300), warning, seconds=UNBOUNDED_SECONDS)
    st_unlim.read_vitals = lambda _f: (90.0, 90.0)
    st_unlim._locate_plate = lambda _f: (400, 300)
    st_unlim._stationary_facing = lambda _f, _p: "right"
    st_unlim.detect = lambda _f: dict(direct=[], partial_candidates=[])
    row = st_unlim.step(frame, far_future, clock=lambda: far_future)
    assert st_unlim.stop_reason is None
    assert row["valid_until"] == UNBOUNDED_SECONDS
    # Sanitizer converts sentinel without mutating the live row.
    cleaned = sanitize_row(row)
    assert cleaned["valid_until"] is None
    assert row["valid_until"] == UNBOUNDED_SECONDS
    # Finite deadline stops immediately once elapsed.
    st_fin = trial_v15.StationaryPlatform(profile, (400, 300), warning, seconds=10)
    st_fin.read_vitals = lambda _f: (90.0, 90.0)
    st_fin._locate_plate = lambda _f: (400, 300)
    st_fin._stationary_facing = lambda _f, _p: "right"
    st_fin.detect = lambda _f: dict(direct=[], partial_candidates=[])
    st_fin.step(frame, start, clock=lambda: start)
    st_fin.previous = start + 9.9
    st_fin.step(frame, start + 10.0, clock=lambda: start + 10.0)
    assert st_fin.stop_reason == "deadline"

    # Safety guards still fire under UNBOUNDED_SECONDS executor deadline.
    keys = Mock()
    guard_state = {"reason": None}
    now = [far_future]
    _, ex_factory, _ = trial_v15.stationary_variant()
    st_unlim.policy.cfg = st_unlim.policy.cfg
    from src.decision.patrol_options import executor_bindings
    from src.decision.loadout import input_timing
    from src.core.config import config
    timing = input_timing(profile, config.get("input.humanizer"))
    executor = ex_factory(
        keys,
        executor_bindings(profile),
        timing,
        st_unlim.policy.cfg,
        lambda: guard_state["reason"],
        UNBOUNDED_SECONDS,
        st_unlim.supply_guard.hp_stop_pct,
        cfg=st_unlim.cfg,
        supply_keys=st_unlim.v10_cfg["keybindings"],
        supply_guard=st_unlim.supply_guard,
        supply_pulse=st_unlim.v10_cfg["supply"]["pulse_sec"],
        clock=lambda: now[0],
    )
    assert executor.check() is True
    guard_state["reason"] = "focus"
    assert executor.check() is False
    assert executor.reason == "focus"
    keys.release_all.assert_called()

    # Expired row is still discarded/clamped to finite at + grace even when valid_until is sentinel.
    executor2 = ex_factory(
        Mock(),
        executor_bindings(profile),
        timing,
        st_unlim.policy.cfg,
        lambda: None,
        UNBOUNDED_SECONDS,
        st_unlim.supply_guard.hp_stop_pct,
        cfg=st_unlim.cfg,
        supply_keys=st_unlim.v10_cfg["keybindings"],
        supply_guard=st_unlim.supply_guard,
        supply_pulse=st_unlim.v10_cfg["supply"]["pulse_sec"],
        clock=lambda: now[0],
    )
    stale_row = {
        **command("attack", "stationary_normal", "right"),
        "eligible": True, "position": (400, 300), "facing": "right", "head_only": False,
        "throw_mode": "normal", "phase": "combat", "travel": False, "valid_until": UNBOUNDED_SECONDS,
    }
    executor2.buffs = None
    executor2.latest = stale_row
    now[0] = far_future + executor2.cfg.grace + 0.5
    assert executor2.apply(stale_row, far_future, 90.0) == "discarded"

    # BoundedPatrol deadline helper ignores finite sentinel far in the future.
    from src.decision.bounded_patrol import _deadline_expired
    assert _deadline_expired(SimpleNamespace(route=SimpleNamespace(deadline=UNBOUNDED_SECONDS)), far_future) is False
    assert _deadline_expired(SimpleNamespace(route=SimpleNamespace(deadline=far_future)), far_future) is True

    # PassagePlatform._relocalize retains unbounded deadline without overflow.
    m_profile = _load_profile("assassin", "assassin_main", "jump+a", execute=False)
    plat_factory, _, _ = trial_v15.variant()
    mem_plat = plat_factory(m_profile, (400, 300), warning, seconds=UNBOUNDED_SECONDS, floor_strategy="same")
    mem_plat.route = mem_plat.route_class(mem_plat.cfg, mem_plat.v10_cfg, far_future, UNBOUNDED_SECONDS)
    assert mem_plat.route.deadline == UNBOUNDED_SECONDS
    from tools import trial_v132
    monkeypatch.setattr(trial_v132, "locate", lambda *_: (402, 302))
    fresh = mem_plat._relocalize(frame, far_future + 1.0)
    assert fresh is not None
    assert mem_plat.route.deadline == UNBOUNDED_SECONDS


def test_journal_write_failure_halts_safely_and_blocks_exit_hide(monkeypatch, tmp_path):
    # Point output_dir to a regular file path so mkdir for shard_dir fails with OSError.
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf8")
    loop_errors = []
    keys = Mock()
    stopped = SimpleNamespace(flag=False, is_set=lambda: stopped.flag)
    executor = SimpleNamespace(
        reason=None,
        stopped=stopped,
        active=None,
        held=None,
        timing_jump=False,
        hp_min=20.0,
        last_cast=None,
        processing=None,
        latest=None,
        press_row=None,
        halt=lambda reason: (
            setattr(executor, "reason", executor.reason or reason),
            setattr(stopped, "flag", True),
            keys.release_all(),
        ),
    )

    journal = PatrolJournal(
        blocker,
        keep_recent=2,
        batch_size=3,
        executor=executor,
        on_error=lambda exc: (loop_errors.append(f"journal_error:{exc!r}"), executor.halt("worker_error")),
    )
    journal.start()
    for i in range(1, 25):
        journal.append({"frame": i, "time": float(i), "action": "wait", "reason": "empty", "sent": "idle"})
    deadline = time.monotonic() + 2.0
    while not journal.failed and time.monotonic() < deadline:
        time.sleep(0.02)
    assert journal.failed is True
    assert executor.reason == "worker_error"
    assert stopped.is_set() is True
    keys.release_all.assert_called()
    assert loop_errors

    # Post-failure appends remain bounded in memory.
    for i in range(25, 100):
        journal.append({"frame": i, "time": float(i), "action": "wait", "reason": "empty", "sent": "idle"})
    assert len(journal._pending) <= journal.keep_recent + journal.batch_size

    meta = journal.finish()
    _assert_no_journal_threads()
    assert meta["errors"]
    assert meta["dropped_rows"] == 99
    assert meta["persisted_rows"] == 0
    assert journal.stats["frames"] == 99

    hide = run_exit_hide(
        {"key": "4", "settle_sec": 0.0, "after_attack_sec": 0.0, "poll_sec": 0.01,
         "max_frame_age_sec": 1.0, "press_sec": 0.05},
        execute=True,
        executor=executor,
        keys=keys,
        guard=lambda: None,
        cap=Mock(),
        window=1,
        warning=Mock(),
        read_hp=lambda _: 90.0,
        rows=journal,
        errors=loop_errors,
    )
    assert hide["reason"] in ("loop_error", "stop_reason:worker_error")
    keys.key_down.assert_not_called()


def test_scene_loop_end_to_end_with_small_window_journal(monkeypatch, tmp_path):
    orig_journal = patrol_journal.PatrolJournal
    monkeypatch.setattr(
        runner,
        "PatrolJournal",
        lambda *args, **kwargs: orig_journal(*args, keep_recent=3, batch_size=4, **kwargs),
    )
    _patch_trial_env(monkeypatch, tmp_path)

    class _FakeExecutor:
        def __init__(self, *args, **kwargs):
            from threading import Event
            self.cfg = SimpleNamespace(gap=1.0, cooldown=0.5)
            self.deadline = args[5]
            self.hp_min = args[6]
            self.reason = None
            self.stopped = Event()
            self.last_press = None
            self.held = None
            self.press_row = None
            self.processing = None
            self.latest = None
            self.keys = args[0]

        def check(self):
            return not self.stopped.is_set()

        def halt(self, reason):
            self.reason = self.reason or reason
            self.stopped.set()
            self.keys.release_all()

        def publish(self, row, channel):
            self.latest = row
            channel.publish(row)

        def apply(self, row, at, hp):
            self.processing = row
            if row["frame"] == 2:
                self.held = "right"
                self.press_row = row
                self.last_press = at + 0.01
                row["pressed_action"] = "right"
                return "right"
            if row["frame"] == 10 and self.held == "right":
                self.press_row.update(release_time=at + 0.02, release_reason="edge")
                self.held = None
                return "idle"
            if row["frame"] == 18:
                self.halt("manual")
                return "manual"
            return "idle"

    base_plat, _, base_imgs = trial_v15.stationary_variant()
    fake_stationary = (base_plat, _FakeExecutor, base_imgs)
    def fake_step(self, frame, at, clock=None):
        n = getattr(self, "_n", 0) + 1
        self._n = n
        return dict(
            **command("right" if n == 2 else "wait", "explore" if n == 2 else "empty", "right" if n == 2 else None),
            phase="combat", travel=False, platform=None, valid_until=UNBOUNDED_SECONDS,
            warning_ms=0.2, detect_ms=0.5, process_ms=0.7, age_ms=0.9,
        )

    monkeypatch.setattr(trial_v15.StationaryPlatform, "step", fake_step)
    monkeypatch.setattr(trial_v15.StationaryPlatform, "read_vitals", lambda *_: (90.0, 90.0))

    # Supply bounded frame stream directly via SceneLoop.
    real_run = SceneLoop.run

    def bounded_run(self, _frames):
        img = np.zeros((150, 160, 3), np.uint8)
        now = time.monotonic()
        def gen():
            for i in range(1, 19):
                yield i, now - 0.001 + i * 0.0001, img
                time.sleep(0.005)
        return real_run(self, gen())

    monkeypatch.setattr(SceneLoop, "run", bounded_run)

    # Bypass trial_v15.main's captured default stationary_variant by calling runner.main directly.
    out = tmp_path / "e2e_unlim"
    monkeypatch.setattr(sys, "argv", [
        "trial_v15", "--profile", "mscw_classic", "--job", "assassin", "--character", "assassin_main",
        "--attack-key", "jump+a", "--stationary", "--read-only", "--unlimited", "--output", str(out),
    ])
    runner.main(
        variant=trial_v15.variant(),
        stationary_variant=fake_stationary,
        custom_trial=True,
        floor_strategy=True,
        default_seconds=trial_v15.DEFAULT_SECONDS,
        integrated=True,
    )
    _assert_no_journal_threads()
    data = json.loads((out / "trial.json").read_text(encoding="utf8"))
    assert data["seconds"] is None
    assert data["unlimited"] is True
    assert data["row_count"] == data["stats"]["frames"]
    assert data["row_shards"]
    rows = load_trial_rows(out / "trial.json")
    assert len(rows) == data["row_count"]
    row2 = next(r for r in rows if r["frame"] == 2)
    assert row2["release_reason"] == "edge"
    assert "release_time" in row2
    assert row2["valid_until"] is None
