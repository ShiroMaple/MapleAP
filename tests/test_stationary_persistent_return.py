"""Offline tests for persistent StationaryReturn, anchor integration, loot handover, and executor safety."""
from copy import deepcopy
from queue import SimpleQueue
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import cv2
import numpy as np
import pytest
import yaml

from src.decision.loadout import resolve
from src.decision.stationary_loot import StationaryLoot
from src.decision.stationary_return import StationaryReturn
from src.decision.v09 import ROOT, command
from tools import trial_v14

TIMING = dict(down_time_min=0.001, down_time_mean=0.002, down_time_max=0.003)


class _FakeAnchor:
    def __init__(self, _profile):
        self.profile = _profile
        self.sample = None
        self.lock_calls = []
        self.check_calls = []
        self.response = ("ok", 0.0, (0, 1200))

    def lock(self, frame, pos):
        self.lock_calls.append((frame.shape, tuple(pos)))

    def check(self, frame, pos, origin, view, delta):
        self.check_calls.append((frame.shape, tuple(pos), tuple(origin), view, tuple(delta)))
        if callable(self.response):
            return self.response(frame, pos, origin, view, delta)
        return self.response


def _install_fake_anchor(monkeypatch):
    created = []

    def factory(profile):
        inst = _FakeAnchor(profile)
        created.append(inst)
        return inst

    monkeypatch.setitem(
        sys.modules,
        "src.decision.stationary_anchor",
        SimpleNamespace(StationaryAnchor=factory),
    )
    return created


def _profile(*, attack_key="jump+a"):
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    return resolve(base, "assassin", "assassin_main", attack_key=attack_key, execute=True)


def _make_base_scene(size=(1366, 796), seed=19):
    w, h = size
    rng = np.random.default_rng(seed)
    canvas = rng.integers(30, 140, size=(h, w, 3), dtype=np.uint8)
    for gy in range(40, h - 40, 64):
        for gx in range(40, w - 40, 64):
            color = tuple(int(v) for v in rng.integers(150, 250, size=3))
            cv2.rectangle(canvas, (gx, gy), (gx + 14, gy + 14), color, -1)
            cv2.rectangle(canvas, (gx + 20, gy + 18), (gx + 30, gy + 28), (20, 20, 20), -1)
    canvas[568:582, :] = (100, 100, 100)
    return canvas


def _draw_floor(base, *, y=574, left=0, right=416):
    img = base.copy()
    img[y - 3 : y, left:right] = (30, 30, 30)
    img[y : y + 4, left:right] = (230, 230, 230)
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
    assert ret.at_origin is True
    return at


class _StubDrops:
    def __init__(self, initial=()):
        self.points = list(initial)

    def detect(self, _frame, floor):
        return [float(x) for x in self.points if floor.left <= x <= floor.right]


class _StubForeground:
    def __init__(self, span=(0, 220), max_x=220):
        self.result = span
        self.cfg = {"max_x": max_x} if span is not None else None

    def span(self, _frame, x, _floor):
        if self.cfg and x <= self.cfg["max_x"]:
            return self.result
        return None


def _make_pipe(monkeypatch, *, stationary_return=False, stationary_loot=False, pos=(20, 584), drops=()):
    profile = _profile()
    loots = SimpleQueue()
    feeds = SimpleQueue()
    pipe_cls, ex_cls, _ = trial_v14.stationary_variant()
    pipe = pipe_cls(
        profile,
        pos,
        Mock(waiting=False, poll=Mock(return_value=(False, 0.0))),
        stationary_return=stationary_return,
        stationary_loot=stationary_loot,
        loot_events=loots,
    )
    if pipe.return_policy is not None:
        pipe.return_policy.foreground = _StubForeground((0, 220))
    stub_drops = _StubDrops(drops)
    if pipe.loot_policy is not None:
        pipe.loot_policy.drops = stub_drops
    pipe.discovery.active_poses = (("echopus",),)
    pos_box = [pos[0], pos[1]]
    hp_box = [100.0]
    monkeypatch.setattr(pipe, "_locate_plate", lambda _f: tuple(pos_box))
    monkeypatch.setattr(pipe, "_stationary_facing", lambda _f, _p: "right")
    monkeypatch.setattr(pipe, "detect", lambda _f: dict(direct=[], partial_candidates=[]))
    monkeypatch.setattr(pipe, "read_vitals", lambda _f: (hp_box[0], 90.0))
    monkeypatch.setattr(pipe.stock_monitor, "observe", lambda *a, **kw: None)

    bindings = deepcopy(profile["keybindings"])
    bindings.pop("timed_buffs", None)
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
        clock=Mock(return_value=1.0),
        cfg=pipe.cfg,
        supply_keys=pipe.v10_cfg["keybindings"],
        supply_guard=Mock(),
        supply_pulse=0.001,
        loot_events=loots,
        feed_events=feeds,
    )
    ex.cancel.wait = Mock()
    return pipe, ex, keys, pos_box, hp_box, stub_drops


BASE = _make_base_scene()
FLOOR = _draw_floor(BASE, y=574, left=0, right=416)


def _attack_row(pos=(180, 584)):
    return _row(pos, action="attack", reason="stationary_normal", eligible=True, side="right")


def test_warning_startup_can_measure_but_never_move_or_rebase_after_knockback(monkeypatch):
    anchors = _install_fake_anchor(monkeypatch)
    pipe, _, keys, pos, *_ = _make_pipe(monkeypatch, stationary_return=True, stationary_loot=True)
    pipe.warning.waiting = True
    pipe.detect = Mock(side_effect=AssertionError("combat detection during startup"))
    at = 1.
    for _ in range(pipe.return_policy.origin_confirm_frames):
        row = pipe.step(FLOOR, at, clock=lambda: at)
        assert (row["action"], row["reason"], row["side"]) == ("pause", "warning_startup", None)
        at += 0.1
    assert pipe.return_policy.origin == (20, 584)
    pos[:] = [180, 584]
    for _ in range(10):
        row = pipe.step(FLOOR, at, clock=lambda: at)
        assert row["action"] == "pause" and row["side"] is None
        at += 0.1
    assert anchors[0].check_calls == [] and not keys.mock_calls
    assert pipe.return_policy.origin == (20, 584)
    pipe.warning.waiting = False
    pipe.detect = Mock(return_value=dict(direct=[], partial_candidates=[]))
    anchors[0].response = ("ok", 160, (0, 416))
    row = pipe.step(FLOOR, at, clock=lambda: at)
    assert row["return_status"] == "settling" and not pipe.return_policy.active


def test_priority_uses_verified_world_dx_and_keeps_the_original_anchor_on_live_edit(monkeypatch):
    from src.decision.live_settings import LiveSettings

    anchors = _install_fake_anchor(monkeypatch)
    pipe, ex, keys, *_ = _make_pipe(monkeypatch, stationary_return=True)
    home = pipe.return_policy
    at = _init_origin(home, FLOOR)
    anchor = anchors[0]
    anchor.response = ("ok", 64, (0, 416))
    for _ in range(4):
        r = _attack_row()
        pipe._stationary_movement(FLOOR, r, 99, at)
        assert r["action"] == "attack" and r["return_status"] == "attack_priority"
        assert r["return_attempts"] == 0 and r["return_priority_px"] == 64
        assert r["return_observation"]["screen_dx"] == 160
        at += 0.1
    with pytest.raises(ValueError):
        LiveSettings(50, 50, True, False, 421).apply(pipe, ex)
    assert home.priority_px == 64
    LiveSettings(50, 50, True, False, 63).apply(pipe, ex)
    assert home.origin == (20, 584) and home.priority_px == 63
    r = _attack_row()
    pipe._stationary_movement(FLOOR, r, 99, at)
    assert r["action"] == "wait" and r["reason"] == "stationary_return"
    assert r["side"] == "left" and not r["eligible"]
    ex.clock = lambda: at
    ex.latest = r
    assert ex.apply(r, at, 99) == "return_left"
    assert keys.mock_calls == [call.key_down("left"), call.key_up("left")]
    # An already active return does not release movement at the outer boundary.
    anchor.response = ("ok", 40, (0, 416))
    r = _attack_row()
    pipe._stationary_movement(FLOOR, r, 99, at + 0.1)
    assert r["reason"] == "stationary_return" and r["return_attempts"] == 1
    anchor.response = ("ok", home.arrival_px, None)
    r = _attack_row()
    pipe._stationary_movement(FLOOR, r, 99, at + 0.2)
    assert r["return_status"] == "returned" and r["action"] == "attack"
    assert r["return_attempts"] == 0


def test_priority_may_settle_but_cannot_override_uncertainty_or_supply(monkeypatch):
    anchors = _install_fake_anchor(monkeypatch)
    pipe, *_ = _make_pipe(monkeypatch, stationary_return=True)
    home = pipe.return_policy
    at = _init_origin(home, FLOOR)
    anchor = anchors[0]
    anchor.response = ("ok", 100, (0, 416))
    row = _attack_row()
    pipe._stationary_movement(FLOOR, row, 99, at)
    assert row["reason"] == "stationary_return_settling"
    assert row["side"] is None and row["action"] == "wait" and not home.active
    for i, status in enumerate(("camera_uncertain", "minimap_lost", "layer_changed", "origin_disconnected")):
        anchor.response = (status, 100, None)
        row = _attack_row()
        pipe._stationary_movement(FLOOR, row, 99, at + (i+1)*0.1)
        assert row["return_status"] == status and row["action"] == "attack"
        assert not home.active
    anchor.response = ("ok", 100, (0, 416))
    row = _attack_row()
    row["supply"] = "potion_hp"
    pipe._stationary_movement(FLOOR, row, 49, at + 0.5)
    assert row["return_status"] == "supply_active" and row["return_attempts"] == 0
    # Within the boundary no enemy is needed to trigger an idle return.
    anchor.response = ("ok", 40, (0, 416))
    row = _row((180, 584))
    pipe._stationary_movement(FLOOR, row, 99, at + 0.6)
    assert row["reason"] == "stationary_return" and row["side"] == "left"


def test_camera_following_knockback_must_settle_in_world_space(monkeypatch):
    anchors = _install_fake_anchor(monkeypatch)
    ret = StationaryReturn(_profile(), persistent=True)
    at = _init_origin(ret, FLOOR, pos=(210, 584))
    anchor = anchors[0]
    anchor.terrain = object()
    anchor.check = Mock()
    for offset in range(80, 160, 10):
        anchor.check.return_value = ("ok", offset, (0, 416))
        r = _attack_row((210, 584))
        assert ret.step(FLOOR, r, 90, at) is None
        assert r["return_status"] == "settling" and r["return_attempts"] == 0
        at += 0.1
    assert r["return_observation"]["world_step_px"] == 10
    assert not r.get("return_hold_attack")  # a prolonged disturbance cannot starve combat forever
    assert ret.step(FLOOR, _attack_row((210, 584)), 90, at) is None
    assert ret.step(FLOOR, _attack_row((210, 584)), 90, at + 0.1) == "left"


def test_scrolling_map_requires_matching_current_ground_and_connected_floor(monkeypatch):
    home = StationaryReturn(_profile(), persistent=True)
    # The horizontal scene translation exceeds the single-frame optical-flow
    # budget. The minimap player stays centered as its terrain scrolls left.
    frame = _draw_floor(BASE, y=574, left=200, right=1160)
    origin = (710, 584)
    at = _init_origin(home, frame, pos=origin)
    anchor = home.anchor
    anchor.sample = SimpleNamespace(xy=(110, 135))
    anchor.reader = Mock()
    anchor.reader.read.return_value = SimpleNamespace(xy=(110, 135))
    anchor.reader.same_map.return_value = True
    anchor.terrain = Mock()
    anchor.terrain.align.return_value = dict(corrected_x=120, reason="ok", shift_x=-10)
    shifted = _shift_frame(frame, -156, 14)
    monkeypatch.setattr(home.camera, "inspect", _uncertain_camera(home.camera))
    pos = (710, 598)
    at = _settle_at(home, shifted, pos=pos, at=at)
    row = _attack_row(pos)
    assert home.step(shifted, row, 90, at) == "left"
    assert row["return_dx"] == 156 and row["return_origin"] == origin
    assert row["return_observation"]["ground_match"]["delta"] == [-156, 14]
    assert row["minimap_terrain"]["shift_x"] == -10
    # Texture votes never authorize crossing a gap or accepting an unrelated scene.
    broken = shifted.copy()
    broken[580:596, 580:665] = 0
    row = _attack_row(pos)
    assert home.step(broken, row, 90, at + 0.1) is None
    assert row["return_status"] == "origin_disconnected"
    row = _attack_row(pos)
    assert home.step(np.zeros_like(frame), row, 90, at + 0.2) is None
    assert row["return_status"] == "camera_uncertain"
    assert "ground_failure" in row["return_observation"]["ground_match"]
    anchor.terrain.align.return_value = dict(corrected_x=None, reason="terrain_ambiguous")
    row = _attack_row(pos)
    assert home.step(shifted, row, 90, at + 0.3) is None
    assert row["return_status"] == "terrain_uncertain"
    assert "ground_match" not in row["return_observation"]


def _uncertain_camera(camera):
    inspect = camera.inspect
    def uncertain(gray, boxes, reset=False):
        inspect(gray, boxes, reset=True)
        return "uncertain", (0, 0), 0.
    return uncertain


def test_default_legacy_mode_locks_anchor_without_calling_check(monkeypatch):
    anchors = _install_fake_anchor(monkeypatch)
    profile = _profile()
    ret = StationaryReturn(profile)
    assert len(anchors) == 1
    assert ret.anchor is anchors[0]
    assert ret.persistent is False
    assert ret.max_dx_px == profile["loadout"]["job"]["knockback"]["reach_px"]

    at = _init_origin(ret, FLOOR, pos=(20, 584))
    assert anchors[0].lock_calls == [(FLOOR.shape, (20, 584))]

    # Legacy mode does NOT call anchor.check and still requires recent HP drop.
    for x in (140, 140, 140):
        row = _row((x, 584))
        assert ret.step(FLOOR, row, 100.0, at) is None
        at += 0.1
    assert row["return_status"] == "no_recent_hit"
    assert anchors[0].check_calls == []


def test_persistent_config_validation(monkeypatch):
    _install_fake_anchor(monkeypatch)
    profile = _profile()
    ret = StationaryReturn(profile, persistent=True)
    loot_cfg = profile["loadout"]["job"]["stationary_loot"]
    assert ret.max_dx_px == loot_cfg["max_dx_px"]
    assert ret.cooldown_sec == loot_cfg["abort_cooldown_sec"]

    for mutate in (
        lambda p: p["loadout"]["job"].pop("stationary_loot"),
        lambda p: p["loadout"]["job"]["stationary_loot"].update(max_dx_px=0),
        lambda p: p["loadout"]["job"]["stationary_loot"].update(abort_cooldown_sec=-1),
    ):
        bad = deepcopy(profile)
        mutate(bad)
        with pytest.raises(ValueError):
            StationaryReturn(bad, persistent=True)


def _settle_at(ret, frame, *, pos=(180, 584), hp=100.0, at=1.3, dt=0.1, facing="right"):
    """Move to pos, absorb the abrupt jump frame, and wait settle_confirm_frames - 1 still frames."""
    r = _row(pos, facing=facing)
    assert ret.step(frame, r, hp, at) is None
    assert r["return_status"] == "settling"
    at += dt
    for _ in range(ret.settle_confirm_frames - 1):
        r_wait = _row(pos, facing=facing)
        assert ret.step(frame, r_wait, hp, at) is None
        assert r_wait["return_status"] == "settling"
        at += dt
    return at


def test_persistent_return_uses_anchor_without_hp_drop_and_enforces_span(monkeypatch):
    anchors = _install_fake_anchor(monkeypatch)
    ret = StationaryReturn(_profile(), persistent=True)
    anchor = anchors[0]
    at = _init_origin(ret, FLOOR, pos=(20, 584))
    assert anchor.lock_calls == [(FLOOR.shape, (20, 584))]

    # Camera shifted frame: anchor.check receives actual _compare_anchor (view, delta).
    # Origin is off-screen left while current screen span covers player at x=180.
    shifted = _shift_frame(FLOOR, -60, 0)
    anchor.response = ("ok", 340.0, (0, 356))
    at = _settle_at(ret, shifted, pos=(180, 584), at=at)
    r_go = _row((180, 584))
    assert ret.step(shifted, r_go, 100.0, at) == "left"
    assert r_go["return_status"] == "returning"
    assert r_go["return_dx"] == 340.0
    assert r_go["return_span"] == [0, 356]
    last_call = anchor.check_calls[-1]
    assert last_call[1] == (180, 584)
    assert last_call[2] == (20, 584)
    assert last_call[3] == "shift" and last_call[4] != (0, 0)

    # Opposite side (dx < 0) moves right without HP drop.
    at += 0.1
    anchor.response = ("ok", -120.0, (0, 356))
    r_right = _row((180, 584))
    assert ret.step(FLOOR, r_right, 100.0, at) == "right"

    # Non-ok status, None span, span missing px, span edge, malformed tuple all refuse to walk.
    for resp, expected in (
        (("camera_shift", 120.0, (0, 356)), "camera_shift"),
        (("ok", 120.0, None), "no_support"),
        (("ok", 120.0, (250, 356)), "no_support"),
        (("ok", 120.0, (180, 356)), "span_edge"),
        (("ok", float("nan"), (0, 356)), "anchor_invalid_dx"),
        (("bad",), "anchor_invalid"),
    ):
        # Reset brief-occlusion timer between independent single-frame refusal assertions.
        ret._occluded_since = None
        at += 0.1
        anchor.response = resp
        anchor.terrain_trace = {"raw_xy": (110.5, 135.5), "reason": "ok", "shift_x": -5}
        r_bad = _row((180, 584))
        assert ret.step(FLOOR, r_bad, 100.0, at) is None
        assert r_bad["return_status"] == expected
        assert r_bad["minimap_terrain"] == anchor.terrain_trace
        assert r_bad["return_observation"]["screen_dx"] == 160
        if expected == "camera_shift":
            assert r_bad["return_observation"]["anchor_dx"] == 120
            assert r_bad["return_observation"]["camera_delta"] == [0, 0]
        assert ret.active is True

    # Arrival succeeds on status=="ok" and abs(dx) <= arrival_px even when span is None!
    at += 0.1
    anchor.response = ("ok", 12.0, None)
    r_arr = _row((32, 584))
    assert ret.step(FLOOR, r_arr, 100.0, at) is None
    assert r_arr["return_status"] == "returned"
    assert ret.active is False
    assert ret.at_origin is True


def test_brief_occlusion_preserves_target_and_long_occlusion_cools_down(monkeypatch):
    anchors = _install_fake_anchor(monkeypatch)
    ret = StationaryReturn(_profile(), persistent=True)
    anchor = anchors[0]
    at = _init_origin(ret, FLOOR, pos=(20, 584))

    anchor.response = ("ok", 160.0, (0, 416))
    at = _settle_at(ret, FLOOR, pos=(180, 584), at=at)
    assert ret.step(FLOOR, _row((180, 584)), 100.0, at) == "left"
    assert ret._attempts == 1
    deadline = ret._return_deadline

    # Brief occlusion (no_plate + anchor rejection) < occlusion_grace_sec emits None and preserves target.
    at += 0.1
    r_np = _row(None)
    assert ret.step(FLOOR, r_np, 100.0, at) is None
    assert r_np["return_status"] == "no_plate" and ret.active is True
    at += 0.15
    anchor.response = ("pillar_occluded", None, None)
    r_po = _row((180, 584))
    assert ret.step(FLOOR, r_po, 100.0, at) is None
    assert r_po["return_status"] == "pillar_occluded" and ret.active is True

    # Recover before occlusion_grace_sec -> immediately resumes Attempt 1 with unchanged deadline.
    at += 0.1
    anchor.response = ("ok", 160.0, (0, 416))
    r_rec = _row((180, 584))
    assert ret.step(FLOOR, r_rec, 100.0, at) == "left"
    assert ret._attempts == 1
    assert ret._return_deadline == deadline

    # Prolonged occlusion >= occlusion_grace_sec aborts with occlusion_timeout and cooldown.
    anchor.response = ("anchor_occluded", None, None)
    occ_start = at + 0.1
    t = occ_start
    last_row = None
    while t - occ_start < ret.occlusion_grace_sec + 0.15:
        last_row = _row((180, 584))
        assert ret.step(FLOOR, last_row, 100.0, t) is None
        if last_row["return_status"] == "occlusion_timeout":
            break
        t += 0.1
    assert last_row["return_status"] == "occlusion_timeout"
    assert last_row["return_cause"] == "anchor_occluded"
    assert ret.active is False

    # During cooldown, refuses to move even after anchor recovers.
    anchor.response = ("ok", 160.0, (0, 416))
    r_cd = _row((180, 584))
    assert ret.step(FLOOR, r_cd, 100.0, t + 0.2) is None
    assert r_cd["return_status"] == "cooldown"


def test_timeout_round_cooldown_max_attempts_and_no_progress(monkeypatch):
    anchors = _install_fake_anchor(monkeypatch)
    ret = StationaryReturn(_profile(), persistent=True)
    anchor = anchors[0]
    at = _init_origin(ret, FLOOR, pos=(20, 584))

    # Start Attempt 1 at dx = 180. Progressing by 2px (< min_progress_px) must NOT reset stall timer.
    dx_val = 180.0
    anchor.response = lambda *_a: ("ok", dx_val, (0, 416))
    at = _settle_at(ret, FLOOR, pos=(200, 584), at=at)
    start1 = at
    assert ret.step(FLOOR, _row((200, 584)), 100.0, at) == "left"
    assert ret._attempts == 1

    last_status = None
    while at - start1 < ret.no_progress_sec + 0.4:
        at += 0.15
        dx_val = 178.0 if int(at * 10) % 2 else 180.0
        r = _row((200, 584))
        side = ret.step(FLOOR, r, 100.0, at)
        last_status = r["return_status"]
        if side is None:
            break
    assert last_status == "no_progress"
    assert ret.active is False

    # Wait out round cooldown (advance in <= max_gap_sec steps).
    cd_end = ret._cooldown_until
    while at + 0.2 < cd_end:
        at += 0.2
        r_cd = _row((200, 584))
        assert ret.step(FLOOR, r_cd, 100.0, at) is None
        assert r_cd["return_status"] == "cooldown"

    # After cooldown, Attempt 2 starts without HP drop.
    at = cd_end + 0.05
    dx_val = 180.0
    r2 = _row((200, 584))
    assert ret.step(FLOOR, r2, 100.0, at) == "left"
    assert ret._attempts == 2

    # Meaningful shrinkage at walking speed resets stall timer; then holding flat hits no_progress or timeout.
    at += 0.2
    dx_val = 150.0
    assert ret.step(FLOOR, _row((170, 584)), 100.0, at) == "left"
    at += 0.2
    r_np = _row((170, 584))
    while at < ret._return_deadline:
        at = min(ret._return_deadline, at + 0.15)
        r_np = _row((170, 584))
        side = ret.step(FLOOR, r_np, 100.0, at)
        if side is None:
            break
    assert r_np["return_status"] in ("no_progress", "timeout")
    assert ret.active is False

    # Attempt 3 must never start even after cooldown expires.
    cd2 = ret._cooldown_until
    while at < cd2 + 0.1:
        at = min(cd2 + 0.1, at + 0.2)
        r_max = _row((170, 584))
        assert ret.step(FLOOR, r_max, 100.0, at) is None
        assert r_max["return_status"] == "max_attempts"

    # Returning to origin resets attempts and cooldown cleanly.
    at += 0.1
    dx_val = 10.0
    r_home = _row((30, 584))
    assert ret.step(FLOOR, r_home, 100.0, at) is None
    assert r_home["return_status"] == "at_origin"
    assert ret._attempts == 0


def test_real_hazards_and_capture_gap_stop_active_return(monkeypatch):
    anchors = _install_fake_anchor(monkeypatch)
    ret = StationaryReturn(_profile(), persistent=True)
    anchor = anchors[0]
    at = _init_origin(ret, FLOOR, pos=(20, 584))

    for hazard in ("layer_changed", "too_far", "map_mismatch", "map_changed"):
        anchor.response = ("ok", 160.0, (0, 416))
        ret._attempts = 0
        ret._cooldown_until = float("-inf")
        for _ in range(ret.settle_confirm_frames + 1):
            ret.step(FLOOR, _row((180, 584)), 100.0, at)
            at += 0.1
            if ret.active:
                break
        assert ret.active is True
        anchor.response = (hazard, None, None)
        r_h = _row((180, 584))
        assert ret.step(FLOOR, r_h, 100.0, at) is None
        assert r_h["return_status"] == hazard
        assert ret.active is False
        assert ret._cooldown_until > at
        at += 0.1

    # Hanging on a rope while active stops immediately.
    anchor.response = ("ok", 160.0, (0, 416))
    ret._attempts = 0
    ret._cooldown_until = float("-inf")
    for _ in range(ret.settle_confirm_frames + 1):
        ret.step(FLOOR, _row((180, 584)), 100.0, at)
        at += 0.1
        if ret.active:
            break
    assert ret.active is True
    r_rope = _row((180, 584), facing="back")
    assert ret.step(FLOOR, r_rope, 100.0, at) is None
    assert r_rope["return_status"] == "hanging"
    assert ret.active is False
    at += 0.1

    # Capture gap stops active return and enters cooldown.
    ret._attempts = 0
    ret._cooldown_until = float("-inf")
    for _ in range(ret.settle_confirm_frames + 1):
        ret.step(FLOOR, _row((180, 584)), 100.0, at)
        at += 0.1
        if ret.active:
            break
    assert ret.active is True
    at += ret.max_gap_sec + 0.1
    r_gap = _row((180, 584))
    assert ret.step(FLOOR, r_gap, 100.0, at) is None
    assert r_gap["return_status"] == "capture_gap"
    assert ret.active is False
    assert ret._cooldown_until > at


def test_combined_blocks_loot_before_return_and_hands_over_on_loot_timeout(monkeypatch):
    anchors = _install_fake_anchor(monkeypatch)
    pipe, ex, keys, pos, hp, drops = _make_pipe(
        monkeypatch, stationary_return=True, stationary_loot=True, pos=(20, 584), drops=[340.0]
    )
    anchor = anchors[0]
    anchor.response = lambda _f, p, o, _v, _d: ("ok", float(p[0] - o[0]), (0, 416))

    t = 1.0
    for _ in range(pipe.return_policy.origin_confirm_frames):
        pipe.step(FLOOR, t, clock=lambda: t + 0.01)
        t += 0.1
    assert pipe.return_policy.origin == (20, 584)

    # Displaced before loot starts -> persistent return runs and loot MUST NOT start!
    pos[0] = 260
    r_off = None
    for _ in range(8):
        r_off = pipe.step(FLOOR, t, clock=lambda: t + 0.01)
        assert not pipe.loot_policy.active
        assert "stationary_loot" not in r_off
        t += 0.2
    assert r_off["reason"] == "stationary_return" and r_off["side"] == "left"

    # Once back at origin, loot may start.
    pos[0] = 20
    r_loot = None
    for _ in range(12):
        r_loot = pipe.step(FLOOR, t, clock=lambda: t + 0.01)
        if pipe.loot_policy.active:
            break
        t += 0.2
    assert pipe.loot_policy.active and r_loot["reason"] == "stationary_loot"

    # While loot is active, getting knocked further right + losing HP does not steal control.
    pos[0] = 220
    hp[0] = 70.0
    t += 0.1
    r_mid = pipe.step(FLOOR, t, clock=lambda: t + 0.01)
    assert r_mid["reason"] == "stationary_loot" and r_mid["return_status"] == "loot_active"

    # Force loot into returning from x=350 (dx=330 > legacy 200) and expire its return deadline.
    pos[0] = 350
    pipe.loot_policy._enter_returning(t, "disappeared", visit_current=False)
    t_to = t
    r_to = None
    while t_to < pipe.loot_policy._return_deadline + 0.2:
        t_to += 0.15
        r_to = pipe.step(FLOOR, t_to, clock=lambda: t_to + 0.01)
        if not pipe.loot_policy.active:
            break
    assert not pipe.loot_policy.active
    assert r_to["stationary_loot"]["status"] == "return_timeout"
    assert r_to["return_status"] == "loot_timeout_handover"
    assert pipe.return_policy.handover_active is True

    # Handover returns from x=350 (dx=330 > legacy 200) without any new HP drop via anchor.check.
    checks_before = len(anchor.check_calls)
    r_h = None
    for _ in range(pipe.return_policy.settle_confirm_frames + 1):
        t_to += 0.1
        r_h = pipe.step(FLOOR, t_to, clock=lambda: t_to + 0.01)
        if r_h["reason"] == "stationary_return":
            break
    assert len(anchor.check_calls) > checks_before
    assert r_h["reason"] == "stationary_return" and r_h["side"] == "left"
    assert r_h["stationary_return_handover"] is True

    # Executor accepts the handover tap and sends left key.
    ex.latest = r_h
    ex.clock.return_value = t_to + 0.01
    assert ex.apply(r_h, t_to, 70.0) == "return_left"
    assert keys.mock_calls == [call.key_down("left"), call.key_up("left")]

    # Reaching origin ends handover cleanly.
    pos[0] = 25
    t_to += 0.1
    r_done = pipe.step(FLOOR, t_to, clock=lambda: t_to + 0.01)
    assert r_done["return_status"] == "returned"
    assert pipe.return_policy.handover_active is False


def test_loot_only_timeout_handover_is_one_shot_and_blocks_new_loot(monkeypatch):
    anchors = _install_fake_anchor(monkeypatch)
    pipe, ex, keys, pos, hp, drops = _make_pipe(
        monkeypatch, stationary_return=False, stationary_loot=True, pos=(20, 584), drops=[340.0]
    )
    anchor = anchors[0]
    anchor.response = lambda _f, p, o, _v, _d: ("ok", float(p[0] - o[0]), (0, 416))
    assert ex.return_pulse is None and ex.loot_pulse is not None

    # Unflagged stationary_return stays blocked in loot-only mode.
    unflagged = _row((350, 584), action="wait", reason="stationary_return", side="left", eligible=False)
    ex.latest = unflagged
    ex.clock.return_value = 1.0
    assert ex.apply(unflagged, 1.0, 90.0) == "return_blocked"
    assert unflagged["return_reject_reason"] == "disabled"
    assert not keys.mock_calls

    # Lock origin.
    t = 1.0
    for _ in range(pipe.return_policy.origin_confirm_frames):
        pipe.step(FLOOR, t, clock=lambda: t + 0.01)
        t += 0.1

    # Idle displacement + HP drop does NOT trigger persistent return in loot-only mode.
    pos[0] = 160
    hp[0] = 75.0
    for _ in range(5):
        t += 0.1
        r_idle = pipe.step(FLOOR, t, clock=lambda: t + 0.01)
        assert r_idle["reason"] != "stationary_return"
    assert not pipe.return_policy.handover_active

    # Start loot trip from origin, then hit return_timeout at x=350 (dx=330).
    pos[0] = 20
    hp[0] = 100.0
    for _ in range(12):
        t += 0.2
        pipe.step(FLOOR, t, clock=lambda: t + 0.01)
        if pipe.loot_policy.active:
            break
    assert pipe.loot_policy.active
    pos[0] = 350
    pipe.loot_policy._enter_returning(t, "disappeared", visit_current=False)
    t_to = t
    r_to = None
    while t_to < pipe.loot_policy._return_deadline + 0.2:
        t_to += 0.15
        r_to = pipe.step(FLOOR, t_to, clock=lambda: t_to + 0.01)
        if not pipe.loot_policy.active:
            break
    assert r_to["stationary_loot"]["status"] == "return_timeout"
    assert r_to["return_status"] == "loot_timeout_handover"
    assert pipe.return_policy.handover_active is True

    # Handover takes over and blocks new loot sweeps until finished.
    drops.points = [340.0]
    r_h = None
    for _ in range(pipe.return_policy.settle_confirm_frames + 1):
        t_to += 0.1
        r_h = pipe.step(FLOOR, t_to, clock=lambda: t_to + 0.01)
        assert not pipe.loot_policy.active
        if r_h["reason"] == "stationary_return":
            break
    assert r_h["reason"] == "stationary_return" and r_h["side"] == "left"
    assert r_h["stationary_return_handover"] is True

    # Executor allows ONLY the flagged handover tap using loot_pulse.
    ex.latest = r_h
    ex.clock.return_value = t_to + 0.01
    assert ex.apply(r_h, t_to, 100.0) == "return_left"
    assert keys.mock_calls == [call.key_down("left"), call.key_up("left")]

    # After returning to origin, handover ends and subsequent displacement does NOT return.
    pos[0] = 25
    t_to += 0.1
    r_done = pipe.step(FLOOR, t_to, clock=lambda: t_to + 0.01)
    assert r_done["return_status"] == "returned"
    assert pipe.return_policy.handover_active is False

    pos[0] = 160
    hp[0] = 60.0
    for _ in range(5):
        t_to += 0.1
        r_after = pipe.step(FLOOR, t_to, clock=lambda: t_to + 0.01)
        assert r_after["reason"] != "stationary_return"


def test_executor_return_safety_and_reject_reasons(monkeypatch):
    _install_fake_anchor(monkeypatch)
    _, ex, keys, _, _, _ = _make_pipe(monkeypatch, stationary_return=True, stationary_loot=False)

    # Fresh frame gate, phase_end, expired, supply, hungry, ungrounded, focus, low HP.
    r_sup = _row((180, 584), action="wait", reason="stationary_return", side="left", supply="potion_hp", eligible=False)
    ex.latest = r_sup
    ex.clock.return_value = 2.0
    assert ex.apply(r_sup, 1.99, 90.0) == "potion_hp"
    assert keys.mock_calls == [call.key_down("shift"), call.key_up("shift")]

    keys.reset_mock()
    r_hun = _row((180, 584), action="wait", reason="stationary_return", side="left", hungry=True, eligible=False)
    ex.latest = r_hun
    ex.clock.return_value = 2.0
    assert ex.apply(r_hun, 1.99, 90.0) == "return_blocked"
    assert r_hun["return_reject_reason"] == "hungry"
    assert not keys.mock_calls

    r_exp = _row((180, 584), action="wait", reason="stationary_return", side="left", eligible=False)
    ex.latest = r_exp
    ex.clock.return_value = 3.0
    assert ex.apply(r_exp, 2.0, 90.0) == "discarded"
    assert r_exp["return_reject_reason"] == "discarded"
    assert not keys.mock_calls

    r_end = _row((180, 584), action="wait", reason="stationary_return", side="left", eligible=False, valid_until=3.0)
    ex.latest = r_end
    ex.clock.return_value = 3.0
    assert ex.apply(r_end, 2.99, 90.0) == "phase_end"
    assert r_end["return_reject_reason"] == "phase_end"
    assert not keys.mock_calls

    ex.turn_done = 3.5
    r_fresh = _row((180, 584), action="wait", reason="stationary_return", side="left", eligible=False)
    ex.latest = r_fresh
    ex.clock.return_value = 3.51
    assert ex.apply(r_fresh, 3.49, 90.0) == "await_fresh"
    assert r_fresh["return_reject_reason"] == "await_fresh"
    assert not keys.mock_calls

    r_hp = _row((180, 584), action="wait", reason="stationary_return", side="left", eligible=False)
    ex.latest = r_hp
    assert ex.apply(r_hp, 3.51, 10.0) == "health"
    keys.release_all.assert_called_once()

    keys.reset_mock()
    _, ex2, keys2, _, _, _ = _make_pipe(monkeypatch, stationary_return=True, stationary_loot=False)
    ex2.guard = lambda: "focus"
    r_foc = _row((180, 584), action="wait", reason="stationary_return", side="left", eligible=False)
    ex2.latest = r_foc
    assert ex2.apply(r_foc, 2.0, 90.0) == "focus"
    keys2.release_all.assert_called_once()

    # Flagged handover is still blocked when neither return nor loot is enabled.
    _, ex3, keys3, _, _, _ = _make_pipe(monkeypatch, stationary_return=False, stationary_loot=False)
    r_ho = _row(
        (180, 584),
        action="wait",
        reason="stationary_return",
        side="left",
        eligible=False,
        stationary_return_handover=True,
    )
    ex3.latest = r_ho
    ex3.clock.return_value = 2.0
    assert ex3.apply(r_ho, 1.99, 90.0) == "return_blocked"
    assert r_ho["return_reject_reason"] == "disabled"
    assert not keys3.mock_calls


def test_loot_return_timeout_on_capture_gap_and_clears_idle_when_returning(monkeypatch):
    _install_fake_anchor(monkeypatch)
    profile = _profile()
    ret = StationaryReturn(profile, persistent=True)
    ret.foreground = _StubForeground((0, 220))
    loot = StationaryLoot(profile, ret, drops=_StubDrops([340.0]))
    at = _init_origin(ret, FLOOR, pos=(20, 584))

    # Idle timer does not pre-accumulate while return_active=True.
    r_wait = _row((20, 584))
    assert loot.step(FLOOR, r_wait, 100.0, at, combat_idle=True, return_active=True) is None
    assert r_wait["stationary_loot"]["status"] == "return_active"
    assert loot._empty_since is None

    # Return timeout fires promptly even if a capture gap coincides with the deadline.
    loot._enter_returning(at, "disappeared", visit_current=False)
    t_gap_to = loot._return_deadline + ret.max_gap_sec + 0.2
    r_to = _row((300, 584))
    assert loot.step(FLOOR, r_to, 100.0, t_gap_to) is None
    assert not loot.active
    assert r_to["stationary_loot"]["status"] == "return_timeout"
    assert r_to["stationary_loot"]["exit_reason"] == "return_timeout"
