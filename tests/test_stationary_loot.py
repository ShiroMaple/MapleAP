"""Offline regression tests for optional --stationary-loot sweep and return."""
from copy import deepcopy
from pathlib import Path
from queue import SimpleQueue
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import cv2
import numpy as np
import pytest
import yaml

from src.version import __version__ as APP_VERSION
from src.decision.loadout import resolve
from src.decision.stationary import StationaryForeground
from src.decision.stationary_loot import StationaryLoot, connected_span, stationary_loot_settings
from src.decision.stationary_return import StationaryReturn
from src.decision.v09 import ROOT, command
from src.scene.support import Support
from tools import trial_v111 as runner, trial_v14

TIMING = dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003)


def _profile(*, attack_key="jump+a"):
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    return resolve(base, "assassin", "assassin_main", attack_key=attack_key, execute=True)


def _make_base_scene(size=(1366, 796), seed=11):
    w, h = size
    rng = np.random.default_rng(seed)
    canvas = rng.integers(30, 140, size=(h, w, 3), dtype=np.uint8)
    for gy in range(40, h - 40, 64):
        for gx in range(40, w - 40, 64):
            color = tuple(int(v) for v in rng.integers(150, 250, size=3))
            cv2.rectangle(canvas, (gx, gy), (gx + 14, gy + 14), color, -1)
            cv2.rectangle(canvas, (gx + 20, gy + 18), (gx + 30, gy + 28), (20, 20, 20), -1)
    # Keep the test floor row uniformly neutral so only drawn ledges create floor edges.
    canvas[568:582, :] = (100, 100, 100)
    return canvas


def _draw_floor(base, *, y=574, left=0, right=416, gap=None):
    img = base.copy()
    img[y - 3 : y, left:right] = (30, 30, 30)
    img[y : y + 4, left:right] = (230, 230, 230)
    if gap is not None:
        gl, gr = gap
        img[y - 3 : y + 4, gl:gr] = base[y - 3 : y + 4, gl:gr]
    return img


def _shift_frame(img, dx, dy):
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, matrix, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)


def _row(pos=(20, 584), facing="right", **extra):
    data = {
        "phase": "combat",
        "travel": False,
        "position": pos,
        "facing": facing,
        "head_only": False,
        "supply": None,
        "hungry": False,
        "valid_until": 500.0,
        **command("wait", "empty"),
    }
    data.update(extra)
    return data


def _init_origin(ret, frame, *, pos=(20, 584), start_at=1.0, dt=0.1, hp=100.0):
    at = start_at
    for _ in range(ret.origin_confirm_frames):
        row = _row(pos=pos)
        assert ret.step(frame, row, hp, at) is None
        at += dt
    assert ret.origin == pos
    return at


class _StubDrops:
    def __init__(self, initial=()):
        self.points = list(initial)
        self.calls = []

    def detect(self, _frame, floor):
        self.calls.append((floor.left, floor.right, floor.top))
        return [float(x) for x in self.points if floor.left <= x <= floor.right]


class _StubForeground:
    def __init__(self, span=None, max_x=220):
        self.result = span
        self.cfg = {"max_x": max_x} if span is not None else None
        self.calls = []

    def span(self, _frame, x, _floor):
        self.calls.append(x)
        if self.cfg and x <= self.cfg["max_x"]:
            return self.result
        return None


def _make_loot(profile=None, *, drops=(), fg=None):
    profile = profile or _profile()
    ret = StationaryReturn(profile)
    if fg is not None:
        ret.foreground = fg
    q = SimpleQueue()
    stub_drops = _StubDrops(drops)
    loot = StationaryLoot(profile, ret, loot_events=q, drops=stub_drops)
    return profile, ret, loot, stub_drops, q


def _make_executor(*, loot_enabled=True, buffs=True, pet_food=True, clock_val=1.0):
    profile = _profile()
    loots = SimpleQueue()
    feeds = SimpleQueue()
    pipe_cls, ex_cls, _ = trial_v14.stationary_variant()
    pipe = pipe_cls(
        profile,
        (20, 584),
        Mock(waiting=False, poll=Mock(return_value=(False, 0.0))),
        stationary_loot=loot_enabled,
        loot_events=loots,
        feed_events=feeds,
    )
    bindings = deepcopy(profile["keybindings"])
    if not buffs:
        bindings.pop("timed_buffs", None)
    if not pet_food:
        bindings.pop("pet_food", None)
    keys = Mock()
    ex = ex_cls(
        keys,
        bindings,
        TIMING,
        pipe.policy.cfg,
        lambda: None,
        500.0,
        25.0,
        clock=Mock(return_value=clock_val),
        cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"],
        supply_guard=Mock(),
        supply_pulse=0.001,
        loot_events=loots,
        feed_events=feeds,
    )
    ex.cancel.wait = Mock()
    return pipe, ex, keys, loots, feeds


BASE = _make_base_scene()
FLOOR = _draw_floor(BASE, y=574, left=0, right=416)
RIGHT_ONLY_FLOOR = _draw_floor(BASE, y=574, left=96, right=416)
GAPPED_FLOOR = _draw_floor(BASE, y=574, left=260, right=416)


def test_stationary_loot_settings_validation_and_config_reuse():
    profile = _profile()
    cfg = stationary_loot_settings(profile)
    job = profile["loadout"]["job"]
    assert cfg["loot_key"] == "z"
    assert cfg["interval_sec"] == 60.0
    assert cfg["pulse_sec"] == job["knockback"]["pulse_sec"]
    assert cfg["return_arrival_px"] == job["knockback"]["contact_px"]
    assert cfg["return_timeout_sec"] == job["home_return"]["timeout_sec"]
    assert cfg["max_dx_px"] >= 390.0

    for mutate in (
        lambda p: p["loadout"]["job"].pop("stationary_loot"),
        lambda p: p["loadout"]["job"]["stationary_loot"].update(interval_sec=0),
        lambda p: p["loadout"]["job"]["stationary_loot"].update(max_loot_presses=-1),
        lambda p: p["keybindings"].update(loot=""),
        lambda p: p["loadout"]["job"].pop("knockback"),
        lambda p: p["loadout"]["job"].update(home_return={"enabled": False, "timeout_sec": 4.0, "max_attempts": 2}),
    ):
        bad = deepcopy(profile)
        mutate(bad)
        with pytest.raises(ValueError):
            stationary_loot_settings(bad)


def test_connected_span_merges_real_overlap_and_rejects_gaps():
    profile = _profile()
    motion = profile["vision"]["detection"]["motion"]
    studio = profile["vision"]["detection"]["sample_studio"]
    sup = Support(motion["support"], studio["ignore_rects"] + motion.get("ignore_rects", []))

    # Overlapping foreground (0, 220) + right normal span merges from BOTH ends.
    fg_ok = _StubForeground((0, 220), max_x=220)
    right_span = sup.span(RIGHT_ONLY_FLOOR, 340, 574)
    assert right_span is not None and right_span[0] < 220 < right_span[1]
    assert connected_span(sup, fg_ok, RIGHT_ONLY_FLOOR, 20, 574, anchor_x=20) == ((0, right_span[1]), True)
    assert connected_span(sup, fg_ok, RIGHT_ONLY_FLOOR, 340, 574, anchor_x=20) == ((0, right_span[1]), True)
    assert fg_ok.cfg["max_x"] == 220

    # Real gap (220..260) must NEVER be bridged.
    gap_right = sup.span(GAPPED_FLOOR, 340, 574)
    assert gap_right is not None and gap_right[0] > 220
    assert connected_span(sup, fg_ok, GAPPED_FLOOR, 20, 574, anchor_x=20) == ((0, 220), False)
    assert connected_span(sup, fg_ok, GAPPED_FLOOR, 340, 574, anchor_x=20) == (gap_right, False)

    # Weak grazing overlap (< support.cfg.window == 21) must NOT merge.
    narrow_floor = _draw_floor(BASE, y=574, left=210, right=416)
    assert connected_span(sup, fg_ok, narrow_floor, 20, 574, anchor_x=20) == ((0, 220), False)

    # Missing foreground template match must NOT extend.
    fg_miss = _StubForeground(None, max_x=220)
    assert connected_span(sup, fg_miss, RIGHT_ONLY_FLOOR, 20, 574, anchor_x=20) == (None, False)
    assert connected_span(sup, fg_miss, RIGHT_ONLY_FLOOR, 340, 574, anchor_x=20) == (right_span, False)

    # Real-frame regression when local recording is available.
    sample = Path("tests/fixtures/recordings_assassin/stationary_record_20261223_233609/966.jpg")
    if sample.is_file():
        img = cv2.imread(str(sample))
        real_fg = StationaryForeground(profile)
        assert real_fg.cfg["max_x"] == 220
        assert real_fg.span(img, 20, 574) == (0, 220)
        span_left, merged_left = connected_span(sup, real_fg, img, 20, 574, anchor_x=20)
        span_right, merged_right = connected_span(sup, real_fg, img, 340, 574, anchor_x=20)
        assert merged_left and merged_right
        assert span_left[0] == 0 and span_right[0] == 0
        assert 400 <= span_left[1] <= 430 and span_right == span_left


def test_continuous_combat_60s_cycle_and_single_frame_noise_filter():
    _, ret, loot, drops, _ = _make_loot(drops=[], fg=_StubForeground((0, 220)))
    at = _init_origin(ret, RIGHT_ONLY_FLOOR, pos=(20, 584))

    # Single-frame false positive at 340 disappears before confirmation -> no timer.
    drops.points = [340.0]
    r = _row((20, 584), action="attack", reason="stationary_normal")
    assert loot.step(RIGHT_ONLY_FLOOR, r, 100.0, at, combat_idle=False) is None
    assert r["stationary_loot"]["first_drop_at"] is None
    drops.points = []
    at += 0.4
    r = _row((20, 584), action="attack", reason="stationary_normal")
    assert loot.step(RIGHT_ONLY_FLOOR, r, 100.0, at, combat_idle=False) is None
    assert r["stationary_loot"]["first_drop_at"] is None

    # Confirmed drop starts timer at first observed timestamp.
    first_at = at + 0.4
    drops.points = [340.0]
    assert loot.step(RIGHT_ONLY_FLOOR, _row((20, 584)), 100.0, first_at, combat_idle=False) is None
    t = first_at + 0.4
    r2 = _row((20, 584))
    assert loot.step(RIGHT_ONLY_FLOOR, r2, 100.0, t, combat_idle=False) is None
    assert r2["stationary_loot"]["first_drop_at"] == pytest.approx(first_at, abs=0.001)
    assert not loot.active

    # Stay in continuous combat until 60s elapses, then preempt immediately.
    cmd = None
    r_c = None
    while t < first_at + loot.interval_sec + 1.0:
        t += 0.2
        r_c = _row((20, 584), action="attack", reason="stationary_normal")
        cmd = loot.step(RIGHT_ONLY_FLOOR, r_c, 100.0, t, combat_idle=False)
        if t < first_at + loot.interval_sec:
            assert cmd is None
            assert not loot.active
        elif cmd is not None:
            break
    assert cmd is not None
    assert cmd["reason"] == "stationary_loot" and cmd["side"] == "right"
    assert r_c["stationary_loot"]["trigger"] == "cycle"
    assert r_c["stationary_loot"]["target_x"] == pytest.approx(340.0)
    assert r_c["stationary_loot"]["fg_merged"] is True


def test_idle_early_trigger_edge_margin_and_full_round_trip_with_bounded_loot():
    _, ret, loot, drops, loot_q = _make_loot(drops=[372.0, 402.0], fg=_StubForeground((0, 220)))
    at = _init_origin(ret, RIGHT_ONLY_FLOOR, pos=(20, 584))

    # Drop at 402 is only 14px from edge 416 (< drop_edge_margin_px=24) -> excluded; 372 is accepted.
    assert loot.step(RIGHT_ONLY_FLOOR, _row((20, 584)), 100.0, at, combat_idle=True) is None
    at += 0.35
    assert loot.step(RIGHT_ONLY_FLOOR, _row((20, 584)), 100.0, at, combat_idle=True) is None
    # Idle early trigger waits until idle_delay_sec=1.0.
    while not loot.active:
        at += 0.2
        r = _row((20, 584))
        cmd = loot.step(RIGHT_ONLY_FLOOR, r, 100.0, at, combat_idle=True)
    assert cmd["reason"] == "stationary_loot" and cmd["side"] == "right"
    assert r["stationary_loot"]["trigger"] == "idle"
    assert r["stationary_loot"]["target_x"] == pytest.approx(372.0)
    assert r["stationary_loot"]["targets"] == []

    # Step rightward across max_x=220 toward 372.
    for px in (120, 220, 300):
        at += 0.1
        r = _row((px, 584))
        cmd = loot.step(RIGHT_ONLY_FLOOR, r, 100.0, at, combat_idle=False)
        assert cmd["reason"] == "stationary_loot" and cmd["side"] == "right"

    # Arrive within arrival_px=28 -> wait for pet first (NO loot key yet).
    at += 0.1
    r_arr = _row((350, 584))
    cmd = loot.step(RIGHT_ONLY_FLOOR, r_arr, 100.0, at, combat_idle=False)
    assert cmd["reason"] == "stationary_loot_wait"
    assert r_arr["stationary_loot"]["status"] == "arrived_wait_pet"

    at += 0.2
    cmd = loot.step(RIGHT_ONLY_FLOOR, _row((350, 584)), 100.0, at, combat_idle=False)
    assert cmd["reason"] == "stationary_loot_wait"

    # After pet_wait_sec=0.8, residual drop still present -> exactly max_loot_presses (3) picks via loot_events.
    at += 0.2
    for press_idx in range(loot.max_loot_presses):
        while True:
            at += 0.15
            r_pick = _row((350, 584))
            cmd = loot.step(RIGHT_ONLY_FLOOR, r_pick, 100.0, at, combat_idle=False)
            if cmd["reason"] == "stationary_loot_pick":
                break
            assert cmd["reason"] == "stationary_loot_wait"
        # Simulate executor confirming the loot tap.
        loot_q.put((at, 372.0))
        at += 0.1
        # Immediate next frame drains event and waits loot_press_interval_sec before next press.
        cmd_wait = loot.step(RIGHT_ONLY_FLOOR, _row((350, 584)), 100.0, at, combat_idle=False)
        assert cmd_wait["reason"] == "stationary_loot_wait"
        assert loot._loot_presses == press_idx + 1

    # After 3 presses and interval, pile is marked visited and loot switches to returning (NO HP drop required!).
    at += 0.3
    r_exh = _row((350, 584))
    cmd = loot.step(RIGHT_ONLY_FLOOR, r_exh, 100.0, at, combat_idle=False)
    assert cmd["reason"] == "stationary_loot_wait"
    assert r_exh["stationary_loot"]["exit_reason"] == "loot_exhausted"
    assert loot.stage == "returning"

    # Return leg walks left across the rock boundary using connected_span(..., anchor_x=20) with hp still 100.
    for px in (350, 260, 150, 70):
        at += 0.1
        r_ret = _row((px, 584))
        cmd = loot.step(RIGHT_ONLY_FLOOR, r_ret, 100.0, at, combat_idle=False)
        assert cmd["reason"] == "stationary_loot" and cmd["side"] == "left"
        assert r_ret["loot_stage"] == "returning"
        assert r_ret["stationary_loot"]["fg_merged"] is True

    # Arriving within return_arrival_px=26 finishes cleanly.
    at += 0.1
    r_done = _row((40, 584))
    assert loot.step(RIGHT_ONLY_FLOOR, r_done, 100.0, at, combat_idle=False) is None
    assert not loot.active and r_done["stationary_loot"]["status"] == "returned"

    # Even after the detector memory expires, cap the sweep frequency.
    assert loot._cooldown_until > at + loot.absent_sec
    # An uncollectable pile must not trigger another sweep during the cooldown.
    for _ in range(100):
        at += 0.2
        r_sup = _row((40, 584))
        assert loot.step(RIGHT_ONLY_FLOOR, r_sup, 100.0, at, combat_idle=True) is None
        assert not loot.active


def test_pet_pickup_and_disappearance_return_without_loot_key():
    _, ret, loot, drops, _ = _make_loot(drops=[340.0], fg=_StubForeground((0, 220)))
    at = _init_origin(ret, RIGHT_ONLY_FLOOR, pos=(20, 584))
    for _ in range(10):
        at += 0.2
        cmd = loot.step(RIGHT_ONLY_FLOOR, _row((20, 584)), 100.0, at, combat_idle=True)
        if cmd is not None:
            break
    assert loot.stage == "approach"

    # A short template miss is insufficient. Sustained absence starts return.
    drops.points = []
    at += 0.1
    assert loot.step(RIGHT_ONLY_FLOOR, _row((120, 584)), 100.0, at)["reason"] == "stationary_loot"
    at += 0.1
    assert loot.step(RIGHT_ONLY_FLOOR, _row((120, 584)), 100.0, at)["reason"] == "stationary_loot"
    at += loot.scan_interval_sec
    r_gone = _row((120, 584))
    assert loot.step(RIGHT_ONLY_FLOOR, r_gone, 100.0, at)["reason"] == "stationary_loot_wait"
    assert r_gone["stationary_loot"]["exit_reason"] == "disappeared"
    assert loot.stage == "returning"

    at += 0.1
    cmd = loot.step(RIGHT_ONLY_FLOOR, _row((120, 584)), 100.0, at)
    assert cmd["reason"] == "stationary_loot" and cmd["side"] == "left"


def test_hazards_camera_layer_gap_supply_and_timeouts_refuse_walking():
    _, ret, loot, drops, _ = _make_loot(drops=[340.0], fg=_StubForeground((0, 220)))
    at = _init_origin(ret, RIGHT_ONLY_FLOOR, pos=(20, 584))
    for _ in range(10):
        at += 0.2
        if loot.step(RIGHT_ONLY_FLOOR, _row((20, 584)), 100.0, at, combat_idle=True) is not None:
            break
    assert loot.stage == "approach"

    # Supply and hungry preempt without emitting walk key.
    at += 0.1
    r_sup = _row((180, 584), supply="potion_hp")
    assert loot.step(RIGHT_ONLY_FLOOR, r_sup, 50.0, at, supply_active=True) is None
    assert r_sup["stationary_loot"]["status"] == "supply_active"

    at += 0.1
    r_hun = _row((180, 584), hungry=True)
    assert loot.step(RIGHT_ONLY_FLOOR, r_hun, 80.0, at, hungry_active=True) is None
    assert r_hun["stationary_loot"]["status"] == "hungry_active"

    # Camera shift and uncertain frame hold without walking.
    at += 0.1
    r_sh = _row((180, 584))
    assert loot.step(_shift_frame(RIGHT_ONLY_FLOOR, 20, 0), r_sh, 80.0, at)["reason"] == "stationary_loot_wait"
    assert r_sh["stationary_loot"]["status"] == "camera_shift"

    at += 0.1
    r_un = _row((180, 584))
    assert loot.step(np.full_like(RIGHT_ONLY_FLOOR, 120), r_un, 80.0, at)["reason"] == "stationary_loot_wait"
    assert r_un["stationary_loot"]["status"] == "camera_uncertain"

    # Layer change stops immediately and transitions to returning without walking on the wrong layer.
    at += 0.1
    r_lay = _row((180, 584 + 18))
    assert loot.step(RIGHT_ONLY_FLOOR, r_lay, 80.0, at)["reason"] == "stationary_loot_wait"
    assert r_lay["stationary_loot"]["status"] == "layer_changed"
    assert loot.stage == "returning"

    # Disconnected gap on return leg refuses to walk across the gap.
    at += 0.1
    r_gap = _row((340, 584))
    assert loot.step(GAPPED_FLOOR, r_gap, 80.0, at)["reason"] == "stationary_loot_wait"
    assert r_gap["stationary_loot"]["status"] == "origin_disconnected"

    # Return timeout exits cleanly back to idle with cooldown.
    deadline = loot._return_deadline
    while at < deadline:
        at += 0.2
        loot.step(GAPPED_FLOOR, _row((340, 584)), 80.0, at)
    assert not loot.active
    assert loot._cooldown_until > at


def test_stationary_platform_loot_alone_and_combined_with_return_no_fighting(monkeypatch):
    profile = _profile()
    loots = SimpleQueue()
    pipe_cls, _, _ = trial_v14.stationary_variant()
    pipe = pipe_cls(
        profile,
        (20, 584),
        Mock(waiting=False, poll=Mock(return_value=(False, 0.0))),
        stationary_return=True,
        stationary_loot=True,
        loot_events=loots,
    )
    stub_drops = _StubDrops([340.0])
    pipe.return_policy.foreground = _StubForeground((0, 220))
    pipe.loot_policy.drops = stub_drops
    pipe.discovery.active_poses = (("echopus",),)

    monkeypatch.setattr(pipe, "_stationary_facing", lambda _f, _p: "right")
    monkeypatch.setattr(pipe, "detect", lambda _f: dict(direct=[], partial_candidates=[]))
    monkeypatch.setattr(pipe.stock_monitor, "observe", lambda *a, **kw: None)

    pos = [20, 584]
    hp = [100.0]
    monkeypatch.setattr(pipe, "_locate_plate", lambda _f: tuple(pos))
    monkeypatch.setattr(pipe, "read_vitals", lambda _f: (hp[0], 90.0))

    # Lock origin.
    t = 1.0
    for _ in range(pipe.return_policy.origin_confirm_frames):
        pipe.step(RIGHT_ONLY_FLOOR, t, clock=lambda: t + 0.01)
        t += 0.1
    assert pipe.return_policy.origin == (20, 584)

    # Trigger loot trip in idle.
    row = None
    for _ in range(10):
        row = pipe.step(RIGHT_ONLY_FLOOR, t, clock=lambda: t + 0.01)
        if pipe.loot_policy.active:
            break
        t += 0.2
    assert pipe.loot_policy.active and row["reason"] == "stationary_loot" and row["side"] == "right"
    assert row["return_status"] == "loot_active"

    # Simulate getting hit mid-loot while far right: StationaryReturn MUST NOT steal direction!
    pos[0] = 200
    hp[0] = 75.0
    t += 0.1
    row_hit = pipe.step(RIGHT_ONLY_FLOOR, t, clock=lambda: t + 0.01)
    assert row_hit["reason"] == "stationary_loot" and row_hit["side"] == "right"
    assert row_hit["return_status"] == "loot_active"

    # Drop vanishes -> loot switches to returning, still owns direction.
    stub_drops.points = []
    for _ in range(4):
        t += 0.1
        pipe.step(RIGHT_ONLY_FLOOR, t, clock=lambda: t + 0.01)
    assert pipe.loot_policy.stage == "returning"

    # Arrive back at origin: return_policy stays synced with NO capture_gap or stale hit return!
    pos[0] = 30
    t += 0.1
    row_done = pipe.step(RIGHT_ONLY_FLOOR, t, clock=lambda: t + 0.01)
    assert not pipe.loot_policy.active
    assert row_done["stationary_loot"]["status"] == "returned"
    pos[0] = 120
    t += 0.1
    row_after = pipe.step(RIGHT_ONLY_FLOOR, t, clock=lambda: t + 0.01)
    assert row_after["reason"] != "stationary_return"


def test_stationary_platform_loot_alone_returns_without_return_flag(monkeypatch):
    profile = _profile()
    loots = SimpleQueue()
    pipe_cls, _, _ = trial_v14.stationary_variant()
    pipe = pipe_cls(
        profile,
        (20, 584),
        Mock(waiting=False, poll=Mock(return_value=(False, 0.0))),
        stationary_return=False,
        stationary_loot=True,
        loot_events=loots,
    )
    stub_drops = _StubDrops([340.0])
    pipe.return_policy.foreground = _StubForeground((0, 220))
    pipe.loot_policy.drops = stub_drops
    pipe.discovery.active_poses = (("echopus",),)
    monkeypatch.setattr(pipe, "_stationary_facing", lambda _f, _p: "right")
    monkeypatch.setattr(pipe, "detect", lambda _f: dict(direct=[], partial_candidates=[]))
    monkeypatch.setattr(pipe.stock_monitor, "observe", lambda *a, **kw: None)
    pos = [20, 584]
    monkeypatch.setattr(pipe, "_locate_plate", lambda _f: tuple(pos))
    monkeypatch.setattr(pipe, "read_vitals", lambda _f: (100.0, 90.0))

    t = 1.0
    for _ in range(pipe.return_policy.origin_confirm_frames):
        r = pipe.step(RIGHT_ONLY_FLOOR, t, clock=lambda: t + 0.01)
        assert r["reason"] != "stationary_return"
        t += 0.1
    assert pipe.return_policy.origin == (20, 584)

    for _ in range(10):
        r = pipe.step(RIGHT_ONLY_FLOOR, t, clock=lambda: t + 0.01)
        if pipe.loot_policy.active:
            break
        t += 0.2
    assert pipe.loot_policy.active and r["reason"] == "stationary_loot" and r["side"] == "right"
    assert "return_status" not in r

    # Disappearance returns to origin without any HP drop or return_status.
    stub_drops.points = []
    pos[0] = 200
    for _ in range(4):
        t += 0.1
        pipe.step(RIGHT_ONLY_FLOOR, t, clock=lambda: t + 0.01)
    assert pipe.loot_policy.stage == "returning"
    t += 0.1
    r_ret = pipe.step(RIGHT_ONLY_FLOOR, t, clock=lambda: t + 0.01)
    assert r_ret["reason"] == "stationary_loot" and r_ret["side"] == "left" and r_ret["loot_stage"] == "returning"
    assert "return_status" not in r_ret

    # Once back in idle, knockback return stays disabled even after HP drop.
    pos[0] = 25
    t += 0.1
    pipe.step(RIGHT_ONLY_FLOOR, t, clock=lambda: t + 0.01)
    assert not pipe.loot_policy.active
    monkeypatch.setattr(pipe, "read_vitals", lambda _f: (70.0, 90.0))
    pos[0] = 140
    for _ in range(4):
        t += 0.1
        r_idle = pipe.step(RIGHT_ONLY_FLOOR, t, clock=lambda: t + 0.01)
        assert r_idle["reason"] != "stationary_return"
        assert "return_status" not in r_idle


def test_stationary_executor_loot_keys_priority_and_rejections():
    _, ex, keys, loots, feeds = _make_executor(loot_enabled=True, buffs=True, pet_food=True, clock_val=5.0)
    # Pre-mark buffs not due yet.
    ex.timers.sent("haste", 0.0, 0.8)
    ex.timers.sent("booster", 0.0, 0.8)

    # Blocked direct tap without loot flags.
    ex.processing = _row(action="wait", reason="empty", side="right")
    assert ex.tap("right", ex.move, 5.0) == "stationary_move_blocked"
    assert ex.tap("loot", ex.strike, 5.0) == "stationary_move_blocked"
    assert not keys.mock_calls

    # Approach move sends single short right tap and enforces fresh-frame gate.
    move_r = _row(
        action="wait",
        reason="stationary_loot",
        side="right",
        stationary_loot_move=True,
        loot_stage="approach",
        loot_target_x=340.0,
    )
    ex.latest = move_r
    ex.clock.return_value = 5.01
    assert ex.apply(move_r, 5.0, 90.0) == "loot_approach_right"
    assert keys.mock_calls == [call.key_down("right"), call.key_up("right")]

    keys.reset_mock()
    stale_move = _row(
        action="wait",
        reason="stationary_loot",
        side="right",
        stationary_loot_move=True,
        loot_stage="approach",
        loot_target_x=340.0,
    )
    ex.latest = stale_move
    ex.clock.return_value = 5.02
    assert ex.apply(stale_move, 5.005, 90.0) == "await_fresh"
    assert stale_move["loot_reject_reason"] == "await_fresh"
    assert not keys.mock_calls

    # Manual loot pick sends configured "z" key and emits loot_events feedback.
    keys.reset_mock()
    pick_r = _row(
        action="wait",
        reason="stationary_loot_pick",
        side=None,
        stationary_loot_pick=True,
        loot_stage="recheck",
        loot_target_x=340.0,
    )
    ex.latest = pick_r
    ex.clock.return_value = 5.20
    assert ex.apply(pick_r, 5.19, 90.0) == "loot_pick"
    assert keys.mock_calls == [call.key_down("z"), call.key_up("z")]
    assert loots.get_nowait() == (pytest.approx(5.20), 340.0)

    # Return move sends left tap.
    keys.reset_mock()
    ret_r = _row(
        action="wait",
        reason="stationary_loot",
        side="left",
        stationary_loot_move=True,
        loot_stage="returning",
    )
    ex.latest = ret_r
    ex.clock.return_value = 5.40
    assert ex.apply(ret_r, 5.39, 90.0) == "loot_return_left"
    assert keys.mock_calls == [call.key_down("left"), call.key_up("left")]

    # Supply, pet food, and due buff preempt loot.
    keys.reset_mock()
    sup_r = _row(action="wait", reason="stationary_loot", side="right", supply="potion_hp", stationary_loot_move=True)
    ex.latest = sup_r
    ex.clock.return_value = 5.60
    assert ex.apply(sup_r, 5.59, 90.0) == "potion_hp"
    assert keys.mock_calls == [call.key_down("shift"), call.key_up("shift")]

    keys.reset_mock()
    hun_r = _row(action="wait", reason="stationary_loot", side="right", hungry=True, stationary_loot_move=True)
    ex.latest = hun_r
    ex.clock.return_value = 5.80
    assert ex.apply(hun_r, 5.79, 90.0) == "pet_food"
    assert keys.mock_calls == [call.key_down("5"), call.key_up("5")]
    assert feeds.get_nowait() == pytest.approx(5.80)

    keys.reset_mock()
    buff_r = _row(action="wait", reason="stationary_loot", side="right", stationary_loot_move=True)
    ex.latest = buff_r
    ex.clock.return_value = 105.0
    assert ex.apply(buff_r, 104.99, 90.0) == "buff_booster"
    assert keys.mock_calls == [call.key_down("2"), call.key_up("2")]

    # Interrupt mid-tap cancels immediately when supply/pause/opposite arrives.
    ex.clock.return_value = 106.0
    ex.timers.sent("booster", 105.0, 0.8)
    keys.reset_mock()
    walk_r = _row(action="wait", reason="stationary_loot", side="right", stationary_loot_move=True, loot_stage="approach")
    ex.latest = walk_r

    def interrupt(_dt):
        ex.publish(_row(action="wait", reason="stationary_loot", side="left", stationary_loot_move=True), Mock())
        assert ex.cancel.is_set()

    ex.cancel.wait.side_effect = interrupt
    assert ex.apply(walk_r, 105.99, 90.0) == "loot_approach_right"
    assert keys.mock_calls == [call.key_down("right"), call.key_up("right")]

    # Expired frame rejected cleanly with loot_reject_reason.
    keys.reset_mock()
    exp_r = _row(action="wait", reason="stationary_loot", side="right", stationary_loot_move=True)
    ex.latest = exp_r
    ex.clock.return_value = 108.0
    assert ex.apply(exp_r, 107.0, 90.0) == "discarded"
    assert exp_r["loot_reject_reason"] == "discarded"
    assert not keys.mock_calls

    # Focus loss halts and releases all keys.
    ex.guard = lambda: "focus"
    foc_r = _row(action="wait", reason="stationary_loot", side="right", stationary_loot_move=True)
    ex.latest = foc_r
    assert ex.apply(foc_r, 108.0, 90.0) == "focus"
    keys.release_all.assert_called_once()


def test_stationary_executor_loot_disabled_blocks_loot_commands():
    pipe, ex, keys, _, _ = _make_executor(loot_enabled=False, buffs=False, pet_food=False)
    assert "stationary_loot" not in pipe.cfg
    assert pipe.loot_policy is None
    assert not ex.loot_enabled

    r = _row(action="wait", reason="stationary_loot", side="right", stationary_loot_move=True)
    ex.latest = r
    assert ex.apply(r, 1.0, 90.0) == "loot_blocked"
    assert r["loot_reject_reason"] == "disabled"
    assert not keys.mock_calls


@pytest.mark.parametrize("args,baseline", [
    (("--stationary-loot",), False),
    (("--stationary", "--stationary-loot"), True),
])
def test_cli_rejects_invalid_stationary_loot_flags(trial_cli, args, baseline):
    with pytest.raises(SystemExit) as exc:
        trial_cli("bad", *args, baseline=baseline)
    assert exc.value.code in (1, 2)


@pytest.mark.parametrize("trial_cli", ["0.14", APP_VERSION], indirect=True)
def test_cli_stationary_loot_alone_and_with_return_records_metadata(trial_cli, monkeypatch):
    cap = Mock(hwnd=1)
    cap.find_window.return_value = 1
    cap.grab_frame.return_value = object()
    for name, attrs in {
        "Quartz": dict(CGPreflightScreenCaptureAccess=lambda: True),
        "src.capture.macos": dict(MacOSCapturer=lambda: cap),
        "src.capture.macos_window": dict(window_by_id=lambda _: SimpleNamespace(pid=10),
                                         is_window_focused=None, visible_windows=None),
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))
    for flag in ("is_running", "lie_detector_active", "is_paused"):
        monkeypatch.setattr(runner.context, flag, False)
    monkeypatch.setattr(runner, "FocusGuard", Mock(return_value=Mock(_is_key_pressed=lambda _: False)))
    monkeypatch.setattr(runner, "AppearanceWatch", lambda _: SimpleNamespace(hit=None, poll=lambda *_: False))
    monkeypatch.setattr(runner, "wait_for_plate", lambda *a, **kw: (0.0, None, (20, 584)))
    monkeypatch.setattr(trial_v14.StationaryPlatform, "warmup_frame", lambda *_: None)

    from tools import patrol_setup
    monkeypatch.setattr(patrol_setup, "PatrolSetup", Mock(side_effect=AssertionError("PatrolSetup must not run")))
    monkeypatch.setattr(runner.SceneLoop, "run", lambda loop, frames: None)

    off = trial_cli("off", "--stationary", "--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a")
    alone = trial_cli("alone", "--stationary", "--stationary-loot", "--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a")
    both = trial_cli("both", "--stationary", "--stationary-return", "--stationary-loot", "--job", "assassin", "--character", "assassin_main", "--attack-key", "jump+a")

    assert off["stationary_loot"] is False and "stationary_loot" not in off["stats"]
    assert alone["stationary_loot"] is True and alone["stationary_return"] is False
    assert both["stationary_loot"] is True and both["stationary_return"] is True
    assert "stationary_loot" in alone["stats"] and "stationary_loot" in both["stats"]
    assert off["settings_sha256"] != alone["settings_sha256"] != both["settings_sha256"]


def test_idle_sweep_requires_original_map_and_home_position():
    _, ret, loot, _, _ = _make_loot(drops=[340.0], fg=_StubForeground((0, 220)))
    at = _init_origin(ret, RIGHT_ONLY_FLOOR)
    ret.anchor.sample = object()
    for status, offset, x, expected in (
        ("map_changed", None, 20, "map_changed"),
        ("ok", 140, 20, "anchor_mismatch"),
        ("ok", 140, 160, "away_from_origin"),
    ):
        at += 0.1
        ret.anchor.map_offset = Mock(return_value=(status, offset))
        row = _row((x, 584))
        assert loot.step(RIGHT_ONLY_FLOOR, row, 100.0, at, combat_idle=True) is None
        assert row["stationary_loot"]["status"] == expected
        assert not loot.active
