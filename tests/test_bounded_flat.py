"""Offline tests for bounded-flat override of false rock_span clips in PriorityTrip._follow_grade."""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from src.decision.bounded_patrol import BoundedPatrol
from src.decision.ledge_move import LedgeCandidate
from src.decision.loadout import resolve
from src.decision.patrol_bounds import MinimapReader
from src.decision.v09 import ROOT, command
from src.decision.walk_smoothing import MoveLease
from src.scene.atlas_support import AtlasSupport
from tools import trial_v14
from tests.test_v14 import make_pipe

FINAL_JPG = ROOT / "tests" / "fixtures" / "recordings_assassin" / "run_20261223_030719" / "final.jpg"
ASSASSIN_JOB = yaml.safe_load((ROOT / "config/profiles/mscw_classic/jobs/assassin.yaml").read_text())


def _sample(x=90.5, y=145.5, map_id="excavation"):
    return SimpleNamespace(crop=None, xy=(x, y), signature=map_id)


def _bounds(left=24.0, right=131.5, y=145.5, tolerance=2.0):
    return SimpleNamespace(left=left, right=right, y=y, tolerance=tolerance)


class _Reader:
    def __init__(self, sample=None, *, same_map=True):
        self.sample = sample if sample is not None else _sample()
        self.is_same_map = same_map
        self.calls = 0

    def read(self, frame):
        self.calls += 1
        return self.sample

    def same_map(self, ref, other):
        return self.is_same_map and ref.signature == other.signature


def _make_bounded_pipe(*, bounds=None, sample=None, same_map=True, with_ledge=True):
    # This recording uses Assassin's two-frame patrol confirmation. The generic
    # helper has no job and must retain the client default for unbound profiles.
    raw = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    profile = resolve(raw, "assassin", attack_key="jump+a")
    if not with_ledge:
        profile["loadout"]["job"].pop("ledge_move", None)
    pipe = make_pipe("same", profile=profile)
    assert pipe.scene.support.cfg.settle_frames == ASSASSIN_JOB["patrol_settle_frames"]
    pipe.route.home = 606
    pipe.scene.camera.metrics = {"view": "stable"}
    pipe.scene.offset = (0, 0)
    pb_cfg = dict(ASSASSIN_JOB["patrol_bounds"], pixels_per_minimap_px=16.0)
    ref_sample = sample if sample is not None else _sample()
    reader = _Reader(ref_sample, same_map=same_map)
    pipe.patrol_bounds = BoundedPatrol(reader, ref_sample, bounds or _bounds(), pb_cfg)
    return pipe, reader


def _set_bounds(pipe, spans):
    s = pipe.scene.support
    s.bounds = deque(spans, maxlen=s.cfg.history)


def _row(*, x=685, left=7, right=1357, feet=606, facing="left", **extra):
    row = dict(
        position=(x, feet + 10),
        facing=facing,
        platform=dict(left=left, right=right, x=x, feet=feet),
        camera=dict(view="stable"),
        **command("wait", "empty"),
    )
    row.update(extra)
    return row


def _blank_frame():
    return np.zeros((796, 1366, 3), dtype=np.uint8)


def test_real_final_jpg_frame_660_avoids_narrow_support_and_authorizes_lease(monkeypatch):
    if not FINAL_JPG.exists():
        pytest.skip("Local run_20261223_030719 final.jpg absent")
    frame = cv2.imread(str(FINAL_JPG))
    assert frame is not None
    pipe, _ = _make_bounded_pipe()
    reader = MinimapReader("mscw_classic")
    real_sample = reader.read(frame)
    assert real_sample is not None
    pb_cfg = dict(ASSASSIN_JOB["patrol_bounds"], pixels_per_minimap_px=16.0)
    pipe.patrol_bounds = BoundedPatrol(reader, real_sample, _bounds(), pb_cfg)
    pipe.cfg["walk_smoothing"] = dict(ASSASSIN_JOB["walk_smoothing"], search_buffer=float(pipe.search.buffer))

    sup = pipe.scene.support
    masks = (*sup.ignore, *getattr(sup, "options", {}).get("occlusions", []))
    trace = trial_v14.rock_span(frame, 670, 606, masks, pipe.cfg["rock_path"])
    assert trace is not None and trace[0] > 500 and trace[1] < 860
    flat = sup.span(frame, 670, 606)
    assert flat == (7, 1357)
    _set_bounds(pipe, [flat, flat])
    sup.trace = trace

    # First fresh observation records evidence but does not yet override rock_span.
    r1 = _row(x=670, left=7, right=1357, feet=606)
    pipe.route._follow_grade(pipe, r1, frame, 1.0)
    assert "bounded_flat" not in r1
    assert r1["grade"] == "observed"
    assert r1["rock_span"] == trace

    # Second consecutive fresh observation confirms bounded flat and removes vetoing rock_span.
    r2 = _row(x=670, left=7, right=1357, feet=606, time=1.05, frame=660, phase="combat")
    pipe.route._follow_grade(pipe, r2, frame, 1.05)
    assert r2["grade"] == "confirmed"
    assert r2["flat_span"] == (7, 1357)
    assert r2["platform"]["left"] == 7 and r2["platform"]["right"] == 1357
    assert "rock_span" not in r2
    assert "rock_confirmed" not in r2
    assert r2["bounded_flat"]["rock_span"] == list(trace)
    assert r2["bounded_flat"]["bounds_frames"] == 2
    assert r2["bounded_flat"]["unlocked_sides"] == ["left", "right"]

    pipe.search.step(r2, 1.05, pipe.scene.offset, lambda ref: [])
    assert r2["reason"] == "explore"
    assert r2["action"] in ("left", "right")

    lease = MoveLease()
    lease.publish_auth(
        r2,
        cfg=pipe.cfg["walk_smoothing"],
        grace=pipe.policy.cfg.grace,
        margin=pipe.policy.cfg.margin,
        search_buffer=pipe.search.buffer,
    )
    with lease._lock:
        assert lease._auth is not None
        assert lease._auth.span == (7, 1357)


def test_frame_660_and_frame_24_and_near_end_unlock_only_verified_sides(monkeypatch):
    monkeypatch.setattr(trial_v14, "detect_ledges", lambda *a, **kw: [])
    monkeypatch.setattr(trial_v14, "extend_grade", lambda img, x, y, span, masks, cfg: span)
    frame = _blank_frame()
    pipe, _ = _make_bounded_pipe()

    # Frame 660: both sides blocked by railing at [540, 836] on flat [7, 1357].
    _set_bounds(pipe, [(7, 1357), (7, 1357)])
    pipe.scene.support.trace = (540, 836)
    r1 = _row(x=685, left=7, right=1357)
    pipe.route._follow_grade(pipe, r1, frame, 1.0)
    assert "bounded_flat" not in r1
    r2 = _row(x=685, left=7, right=1357)
    pipe.route._follow_grade(pipe, r2, frame, 1.06)
    assert (r2["platform"]["left"], r2["platform"]["right"]) == (7, 1357)
    assert "rock_span" not in r2 and "rock_confirmed" not in r2
    assert r2["bounded_flat"]["unlocked_sides"] == ["left", "right"]

    # Frame 24: x=711, flat=[129, 1299], trace=[256, 712]; only right side is within probe_px.
    pipe2, _ = _make_bounded_pipe()
    _set_bounds(pipe2, [(129, 1299), (129, 1299)])
    pipe2.scene.support.trace = (256, 712)
    pipe2.route._follow_grade(pipe2, _row(x=711, left=129, right=1299), frame, 1.0)
    rf = _row(x=711, left=129, right=1299)
    pipe2.route._follow_grade(pipe2, rf, frame, 1.05)
    assert (rf["platform"]["left"], rf["platform"]["right"]) == (256, 1299)
    assert rf["bounded_flat"]["unlocked_sides"] == ["right"]
    assert "rock_span" not in rf

    # Near left end of flat platform: keeps real left edge guarded while unlocking right escape.
    pipe3, _ = _make_bounded_pipe()
    _set_bounds(pipe3, [(7, 1357), (7, 1357)])
    pipe3.scene.support.trace = (100, 200)
    pipe3.route._follow_grade(pipe3, _row(x=120, left=7, right=1357), frame, 1.0)
    rn = _row(x=120, left=7, right=1357)
    pipe3.route._follow_grade(pipe3, rn, frame, 1.05)
    assert (rn["platform"]["left"], rn["platform"]["right"]) == (100, 1357)
    assert rn["bounded_flat"]["unlocked_sides"] == ["right"]
    assert "rock_span" not in rn


def test_never_expands_flat_span_and_intersects_camera_shifted_bounds(monkeypatch):
    monkeypatch.setattr(trial_v14, "detect_ledges", lambda *a, **kw: [])
    monkeypatch.setattr(trial_v14, "extend_grade", lambda img, x, y, span, masks, cfg: span)
    frame = _blank_frame()
    pipe, _ = _make_bounded_pipe()

    # Frame 1: flat_span [200, 1200] narrower than support.bounds [0, 1366].
    pipe.scene.offset = (0, 0)
    _set_bounds(pipe, [(0, 1366), (0, 1366)])
    pipe.scene.support.trace = (540, 836)
    orig_ref = dict(left=200, right=1200, x=685, feet=606)
    r1 = dict(position=(685, 616), facing="left", platform=orig_ref, camera=dict(view="stable"), **command("wait", "empty"))
    pipe.route._follow_grade(pipe, r1, frame, 1.0)

    # Frame 2: camera shifts left by 10.5px and world right shrinks to 1180.4.
    pipe.scene.offset = (-10.5, 0)
    _set_bounds(pipe, [(0, 1180.4), (0, 1180.4)])
    pipe.scene.support.trace = (529, 825)
    r2 = _row(x=675, left=189, right=1189)
    pipe.route._follow_grade(pipe, r2, frame, 1.05)
    assert orig_ref == dict(left=200, right=1200, x=685, feet=606)
    assert r2["platform"]["left"] == 190   # ceil(200 - 10.5)
    assert r2["platform"]["right"] == 1169  # floor(1180.4 - 10.5)
    assert r2["platform"]["left"] >= r2["flat_span"][0]
    assert r2["platform"]["right"] <= r2["flat_span"][1]


def test_real_ledge_takes_priority_and_clips_immediately_after_override(monkeypatch):
    monkeypatch.setattr(trial_v14, "extend_grade", lambda img, x, y, span, masks, cfg: span)
    ledge = LedgeCandidate(
        side="right", kind="up", step_x=836, landing_y=570, landing_feet=580,
        dy=-26, landing_span=(836, 940), landing_width=104, distance=151,
        riser_ratio=0.9, lip_coverage=80, floor_connected=True,
    )
    ledges = [[]]
    calls = []

    def fake_detect(img, ref, ignore, rock_cfg, cfg, sides, *, bounded_rock_step):
        assert bounded_rock_step
        calls.append((ref["left"], ref["right"], tuple(sides)))
        return ledges[0]

    monkeypatch.setattr(trial_v14, "detect_ledges", fake_detect)
    frame = _blank_frame()
    pipe, _ = _make_bounded_pipe()
    _set_bounds(pipe, [(7, 1357), (7, 1357)])
    pipe.scene.support.trace = (540, 836)

    # Frame 1 & 2 clear -> bounded flat active.
    pipe.route._follow_grade(pipe, _row(), frame, 1.0)
    r2 = _row()
    pipe.route._follow_grade(pipe, r2, frame, 1.05)
    assert "bounded_flat" in r2
    assert calls[-1] == (540, 836, ("left", "right"))

    # Frame 3: real step appears -> override aborts and clips immediately using kept trace history.
    ledges[0] = [ledge]
    r3 = _row()
    pipe.route._follow_grade(pipe, r3, frame, 1.10)
    assert "bounded_flat" not in r3
    assert r3["rock_span"] == (540, 836)
    assert r3["rock_confirmed"] == (540, 836)
    assert (r3["platform"]["left"], r3["platform"]["right"]) == (540, 836)


@pytest.mark.parametrize("case", [
    "single_bound_frame",
    "stale_gap",
    "step_y_jump",
    "off_home",
    "slope_detected",
    "ramp_row",
    "support_levels",
    "support_surface",
    "contour_only",
    "short_platform",
    "barely_wider",
])
def test_rejects_insufficient_or_non_flat_evidence(monkeypatch, case):
    monkeypatch.setattr(trial_v14, "detect_ledges", lambda *a, **kw: [])
    if case == "slope_detected":
        monkeypatch.setattr(trial_v14, "extend_grade", lambda img, x, y, span, masks, cfg: (span[0], span[1] + 20))
    else:
        monkeypatch.setattr(trial_v14, "extend_grade", lambda img, x, y, span, masks, cfg: span)

    frame = _blank_frame()
    pipe, _ = _make_bounded_pipe()
    _set_bounds(pipe, [(7, 1357), (7, 1357)])
    pipe.scene.support.trace = (540, 836)

    pipe.route._follow_grade(pipe, _row(), frame, 1.0)
    t2 = 1.05
    r2 = _row()

    if case == "single_bound_frame":
        _set_bounds(pipe, [(7, 1357)])
    elif case == "stale_gap":
        t2 = 1.0 + pipe.policy.cfg.grace + 0.05
    elif case == "step_y_jump":
        r2 = _row(feet=606 + pipe.cfg["grade"]["step_y"] + 1)
    elif case == "off_home":
        pipe.route.home = 500
    elif case == "ramp_row":
        r2 = _row(ramp=True)
    elif case == "support_levels":
        pipe.scene.support.levels = (550, 606)
    elif case == "support_surface":
        pipe.scene.support.surface = (7, 1357, 500, 600, 550, 56)
    elif case == "contour_only":
        _set_bounds(pipe, [(540, 836), (540, 836)])
        r2 = _row(left=540, right=836)
    elif case == "short_platform":
        _set_bounds(pipe, [(500, 870), (500, 870)])
        r2 = _row(left=500, right=870)
    elif case == "barely_wider":
        _set_bounds(pipe, [(480, 900), (480, 900)])
        r2 = _row(left=480, right=900)

    pipe.route._follow_grade(pipe, r2, frame, t2)
    assert "bounded_flat" not in r2


@pytest.mark.parametrize("bad_sample,same_map", [
    (None, True),
    (_sample(x=90.5, y=145.5, map_id="other_map"), True),
    (_sample(x=90.5, y=145.5), False),
    (_sample(x=20.0, y=145.5), True),
    (_sample(x=135.0, y=145.5), True),
    (_sample(x=90.5, y=145.5 + ASSASSIN_JOB["patrol_bounds"]["same_layer_y_px"] + 1), True),
    (_sample(x=float("nan"), y=145.5), True),
    (_sample(x=True, y=145.5), True),
])
def test_minimap_must_verify_current_frame_in_bounds_and_layer(monkeypatch, bad_sample, same_map):
    monkeypatch.setattr(trial_v14, "detect_ledges", lambda *a, **kw: [])
    monkeypatch.setattr(trial_v14, "extend_grade", lambda img, x, y, span, masks, cfg: span)
    frame = _blank_frame()
    pipe, reader = _make_bounded_pipe()
    _set_bounds(pipe, [(7, 1357), (7, 1357)])
    pipe.scene.support.trace = (540, 836)

    pipe.route._follow_grade(pipe, _row(), frame, 1.0)
    reader.sample = bad_sample
    reader.is_same_map = same_map
    # Even a stale row['patrol_bounds'] claiming 'inside' must not authorize override.
    stale_pb = dict(xy=[90.5, 145.5], state="inside", allowed=["left", "right"])
    r2 = _row(patrol_bounds=stale_pb)
    pipe.route._follow_grade(pipe, r2, frame, 1.05)
    assert "bounded_flat" not in r2


@pytest.mark.parametrize("guard", [
    "no_patrol_bounds",
    "no_ledge_move",
    "stop_reason",
    "warning",
    "rebuilding",
    "pending_since",
    "supply",
    "head_only",
    "camera_rebuilding",
    "uncertain_view",
    "facing_back",
    "facing_none",
    "phase_switch",
    "home_return_active",
    "atlas_support",
])
def test_preserves_safety_recovery_atlas_and_no_bounds_behavior(monkeypatch, guard):
    monkeypatch.setattr(trial_v14, "detect_ledges", lambda *a, **kw: [])
    monkeypatch.setattr(trial_v14, "extend_grade", lambda img, x, y, span, masks, cfg: span)
    frame = _blank_frame()
    pipe, _ = _make_bounded_pipe(with_ledge=(guard != "no_ledge_move"))
    if guard == "no_patrol_bounds":
        pipe.patrol_bounds = None
    _set_bounds(pipe, [(7, 1357), (7, 1357)])
    pipe.scene.support.trace = (540, 836)

    pipe.route._follow_grade(pipe, _row(), frame, 1.0)
    r2 = _row()
    if guard == "stop_reason":
        pipe.stop_reason = "health"
    elif guard == "warning":
        pipe.warning = Mock(waiting=True)
    elif guard == "rebuilding":
        pipe.rebuilding = True
    elif guard == "pending_since":
        pipe.scene.pending_since = 0.9
    elif guard == "supply":
        r2["supply"] = "potion_hp"
    elif guard == "head_only":
        r2["head_only"] = True
    elif guard == "camera_rebuilding":
        r2["camera_rebuilding"] = True
    elif guard == "uncertain_view":
        pipe.scene.camera.metrics["view"] = "uncertain"
    elif guard == "facing_back":
        r2["facing"] = "back"
    elif guard == "facing_none":
        r2["facing"] = None
    elif guard == "phase_switch":
        pipe.route.phase = "switch"
    elif guard == "home_return_active":
        pipe.route.home_return = SimpleNamespace(active=True)
    elif guard == "atlas_support":
        atlas_sup = object.__new__(AtlasSupport)
        atlas_sup.ignore = ()
        atlas_sup.bounds = deque([(7, 1357), (7, 1357)], maxlen=9)
        atlas_sup.trace = (540, 836)
        pipe.scene.support = atlas_sup

    pipe.route._follow_grade(pipe, r2, frame, 1.05)
    assert "bounded_flat" not in r2
    if guard == "no_patrol_bounds":
        assert r2["rock_confirmed"] == (540, 836)
        assert (r2["platform"]["left"], r2["platform"]["right"]) == (540, 836)


def test_preserves_combat_attack_command(monkeypatch):
    monkeypatch.setattr(trial_v14, "detect_ledges", lambda *a, **kw: [])
    monkeypatch.setattr(trial_v14, "extend_grade", lambda img, x, y, span, masks, cfg: span)
    frame = _blank_frame()
    pipe, _ = _make_bounded_pipe()
    _set_bounds(pipe, [(7, 1357), (7, 1357)])
    pipe.scene.support.trace = (540, 836)

    pipe.route._follow_grade(pipe, _row(), frame, 1.0)
    cmd = dict(command("attack", "direct", "left"), eligible=True, combat_lock=True)
    attack = _row(**cmd)
    pipe.route._follow_grade(pipe, attack, frame, 1.05)
    pipe.search.step(attack, 1.05, pipe.scene.offset, lambda ref: [])
    assert (attack["action"], attack["reason"], attack["eligible"]) == ("attack", "direct", True)
    assert attack["platform"]["left"] == 7 and attack["platform"]["right"] == 1357
