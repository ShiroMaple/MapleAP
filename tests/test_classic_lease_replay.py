"""Replay the two CN input-deadline races without a desktop, game or recording."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from src.decision.classic_patrol import ClassicRoute
from src.decision.patrol_bounds import Bounds
from tests.test_classic_actuator import (
    FakeClock,
    FakeContext,
    FakeObserver,
    RecordingInput,
    _confirm_ocr,
    _merged_profile,
    _wait_until,
)
from tests.test_classic_patrol import _make_cn_client
from tools import classic_session as session
from tools.classic_actuator import ClassicActuator


@pytest.mark.parametrize("watchdog_first", [False, True])
@pytest.mark.parametrize(
    "direction,first_ms,gap_ms,last_ms,dx,expected",
    [
        ("left", 187, 281, 172, -463.5, "left"),
        ("right", 188, 250, 203, 26.5, "attack"),
    ],
)
def test_expired_previous_walk_and_independently_fresh_next_plan(
    tmp_path,
    monkeypatch,
    watchdog_first,
    direction,
    first_ms,
    gap_ms,
    last_ms,
    dx,
    expected,
):
    """Old command is 453 ms old. The new image is only 172 or 203 ms old."""
    profile = _merged_profile()
    observer, keys, clock = FakeObserver(), RecordingInput(), FakeClock()
    observer.decision = lambda *_a, **_kw: None
    route = ClassicRoute(profile)
    bounds = Bounds(34, 112, 57, 2, 42, 104, 2.5)
    positions = (75, 73) if direction == "left" else (78, 80)
    frames = [_make_cn_client(profile, marker_xy=(x, 57)) for x in positions]
    ages = iter((first_ms, last_ms))
    offsets = iter((-486.5 if direction == "left" else 82.5, dx))
    player = SimpleNamespace(x=600, y=460, score=0.95)

    def read(_frame):
        cx = player.x + next(offsets)
        return player, [{"species": "red_snail", "score": 0.95, "box": [cx - 17.5, 427, cx + 17.5, 461]}]

    def grab():
        ms = next(ages)
        clock.advance(ms / 1000)
        if ms == last_ms and watchdog_first:
            assert _wait_until(lambda: ("up", direction) in keys.events)
        return frames[int(ms == last_ms)]

    monkeypatch.setattr(session, "ClassicScene", lambda *_: SimpleNamespace(read=read))
    args = SimpleNamespace(
        combat="target", range_px=76, hp_pct=None, mp_pct=None, record=False, execute=True, seconds=0.45
    )
    policy = session._RunPolicy(args, profile, "thief", frames[0], None)
    actuator = ClassicActuator(
        profile,
        21,
        17,
        observer,
        execute=True,
        clock=clock,
        input_controller=keys,
        context_state=FakeContext(),
        window_finder=lambda: (21, 17),
        front_probe=lambda *_: True,
        hotkey_probe=lambda _: False,
        ocr_runner=lambda _: [],
        recovery_sec=route.options["recover_timeout_sec"],
    )
    with actuator:
        _confirm_ocr(actuator, clock, frames[0])
        clock.advance(0.05)
        # Inject the observed scheduling gap without changing the process clock or sleeping.
        monkeypatch.setattr(
            session,
            "time",
            SimpleNamespace(monotonic=clock, sleep=lambda _: clock.advance((gap_ms - first_ms) / 1000)),
        )
        with nullcontext() if watchdog_first else actuator._lock:
            result = session._loop(
                args,
                observer,
                SimpleNamespace(grab_frame=grab),
                route,
                route.read(frames[0]),
                bounds,
                actuator,
                tmp_path,
                policy=policy,
            )
        assert result == ("completed", 2)
        rows = [json.loads(line) for line in (tmp_path / "trial.jsonl").read_text().splitlines()]
        assert [r["sent"] for r in rows] == [direction, expected]
        assert rows[1]["timing"]["prior_walk_age_ms"] == 453
        assert rows[1]["timing"]["frame_age_ms"] == last_ms
        assert rows[1]["hold"]["walk_expired"] == rows[1]["hold"]["recoveries"] == 1
        assert rows[1]["hold"]["last_expiry"]["late_ms"] == pytest.approx(3.0, abs=0.1)
        key = profile["classic_controls"]["keybindings"][expected]
        assert keys.events[:3] == [("down", direction), ("up", direction), ("down", key)]
        assert len([e for e in keys.events if e[0] == "down"]) == 2
    assert not keys.held


def test_capture_age_excludes_only_confirmed_pre_capture_work():
    assert session._capture_stamp(SimpleNamespace(), 20.0, 20.5) == 20.0
    assert session._capture_stamp(SimpleNamespace(request_started_at=20.1), 20.0, 20.5) == 20.1
    for stamp in (19.9, 20.51, float("nan"), "later", True):
        assert session._capture_stamp(SimpleNamespace(request_started_at=stamp), 20.0, 20.5) is None


def test_slow_capture_does_not_count_released_time_as_stalled_motion(tmp_path, monkeypatch):
    profile, clock, keys = _merged_profile(), FakeClock(), RecordingInput()
    observer = FakeObserver()
    observer.decision = lambda *_a, **_kw: None
    route = ClassicRoute(profile)
    frame = _make_cn_client(profile, marker_xy=(72, 57))
    bounds = Bounds(34, 112, 57, 2, 42, 104, 2.5)
    stale = profile["classic_controls"]["timing"]["stale_frame_sec"]
    # A single lost interval longer than the stuck timer, within the recovery window.
    delay = profile["classic_patrol"]["stuck_timeout_sec"] + 0.1
    assert stale < delay < route.options["recover_timeout_sec"]
    cap = SimpleNamespace()
    stamps = iter((0.0, delay))

    def grab():
        clock.advance(next(stamps))
        cap.request_started_at = clock()
        clock.advance(0.02)
        return frame

    cap.grab_frame = grab
    with ClassicActuator(
        profile,
        21,
        17,
        observer,
        execute=True,
        clock=clock,
        input_controller=keys,
        context_state=FakeContext(),
        window_finder=lambda: (21, 17),
        front_probe=lambda *_: True,
        hotkey_probe=lambda _: False,
        ocr_runner=lambda _: [],
        recovery_sec=route.options["recover_timeout_sec"],
    ) as actuator:
        _confirm_ocr(actuator, clock, frame)
        clock.advance(0.1)
        monkeypatch.setattr(session, "time", SimpleNamespace(monotonic=clock, sleep=clock.advance))
        args = SimpleNamespace(combat="walk", record=False, execute=True, seconds=delay)
        result = session._loop(args, observer, cap, route, route.read(frame), bounds, actuator, tmp_path)
        assert result == ("completed", 2)
        rows = [json.loads(line) for line in (tmp_path / "trial.jsonl").read_text().splitlines()]
        assert [r["sent"] for r in rows] == ["right", "right"]
        assert rows[-1]["timing"]["lookup_ms"] == pytest.approx(delay * 1000)
        assert rows[-1]["timing"]["frame_age_ms"] == 20
        assert keys.events == [("down", "right"), ("up", "right"), ("down", "right")]
    assert not keys.held
