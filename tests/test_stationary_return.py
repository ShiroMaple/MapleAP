"""Offline tests for optional short-range same-layer StationaryReturn."""
from copy import deepcopy

import cv2
import numpy as np
import pytest
import yaml

from src.decision.loadout import resolve
from src.decision.stationary_return import StationaryReturn
from src.decision.v09 import ROOT


def _profile(*, attack_key="jump+a"):
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    return resolve(base, "assassin", "assassin_main", attack_key=attack_key, execute=True)


def _make_base_scene(size=(1366, 796), seed=7):
    w, h = size
    rng = np.random.default_rng(seed)
    canvas = rng.integers(30, 140, size=(h, w, 3), dtype=np.uint8)
    # Add high-contrast corner blocks across the entire frame for optical flow.
    for gy in range(40, h - 40, 64):
        for gx in range(40, w - 40, 64):
            color = tuple(int(v) for v in rng.integers(150, 250, size=3))
            cv2.rectangle(canvas, (gx, gy), (gx + 14, gy + 14), color, -1)
            cv2.rectangle(canvas, (gx + 20, gy + 18), (gx + 30, gy + 28), (20, 20, 20), -1)
    return canvas


def _draw_floor(base, *, y=363, left=180, right=1100, gap=None):
    img = base.copy()
    # Flat dark upper band transitioning sharply to bright lower band at row y.
    img[y - 3 : y, left:right] = (30, 30, 30)
    img[y : y + 4, left:right] = (230, 230, 230)
    if gap is not None:
        gl, gr = gap
        img[y - 3 : y + 4, gl:gr] = base[y - 3 : y + 4, gl:gr]
    return img


def _shift_frame(img, dx, dy):
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, matrix, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)


def _row(pos=(500, 373), facing="right", **extra):
    data = {"position": pos, "facing": facing, "head_only": False, "supply": None}
    data.update(extra)
    return data


def _init_origin(ret, frame, *, pos=(500, 373), facing="right", hp=100.0, start_at=1.0, dt=0.1):
    at = start_at
    rows = []
    for _ in range(ret.origin_confirm_frames):
        row = _row(pos=pos, facing=facing)
        assert ret.step(frame, row, hp, at) is None
        rows.append(row)
        at += dt
    assert ret.origin == pos
    assert rows[-1]["return_status"] == "at_origin"
    return at


def _knockback_and_settle(ret, frame, *, target_x=620, y=373, hp_after=80.0, at=1.3, dt=0.1, facing="right"):
    row_hit = _row(pos=(ret.origin[0], y), facing=facing)
    assert ret.step(frame, row_hit, hp_after, at) is None
    at += dt

    row_move = _row(pos=(target_x, y), facing=facing)
    assert ret.step(frame, row_move, hp_after, at) is None
    assert row_move["return_status"] == "settling"
    at += dt

    for _ in range(ret.settle_confirm_frames - 1):
        row_wait = _row(pos=(target_x, y), facing=facing)
        assert ret.step(frame, row_wait, hp_after, at) is None
        assert row_wait["return_status"] == "settling"
        at += dt
    return at


BASE = _make_base_scene()
FLOOR = _draw_floor(BASE, y=363, left=180, right=1100)


def test_profile_validation_and_config_reuse():
    profile = _profile()
    snapshot = deepcopy(profile)
    ret = StationaryReturn(profile)
    assert profile == snapshot
    job = profile["loadout"]["job"]
    assert ret.max_dx_px == job["knockback"]["reach_px"]
    assert ret.arrival_px == job["knockback"]["contact_px"]
    assert ret.hit_window_sec == job["knockback"]["lookahead_sec"]
    assert ret.pulse_sec == job["knockback"]["pulse_sec"]
    assert ret.timeout_sec == job["home_return"]["timeout_sec"]
    assert ret.max_attempts == job["home_return"]["max_attempts"]
    assert ret.hp_min_drop == job["hp_animation"]["min_drop"]
    assert ret.plate_offset == profile["vision"]["detection"]["motion"]["support"]["plate_offset"]
    assert ret.origin_confirm_frames == profile["vision"]["detection"]["motion"]["support"]["settle_frames"]
    assert ret.layer_tol_px == job["walk_smoothing"]["max_dy_px"]

    # Falls back to v09 search.floor_slop when walk_smoothing is absent.
    no_smooth = deepcopy(profile)
    no_smooth["loadout"]["job"].pop("walk_smoothing")
    ret_fb = StationaryReturn(no_smooth)
    assert ret_fb.layer_tol_px == 10.0

    for mutate in (
        lambda p: p["loadout"]["job"].pop("knockback"),
        lambda p: p["loadout"]["job"].update(home_return={"enabled": False, "timeout_sec": 4.0, "max_attempts": 2}),
        lambda p: p["loadout"]["job"].pop("home_return"),
        lambda p: p["loadout"]["job"].pop("hp_animation"),
        lambda p: p["vision"]["detection"]["motion"].pop("support"),
        lambda p: p["loadout"]["character"].update(pose_region=[10, -20, 10, -5]),
    ):
        bad = deepcopy(profile)
        mutate(bad)
        with pytest.raises(ValueError):
            StationaryReturn(bad)


def test_origin_requires_stable_grounded_camera_and_never_rebases():
    ret = StationaryReturn(_profile())
    # Frame without floor cannot initialize origin.
    r0 = _row(pos=(500, 373))
    assert ret.step(BASE, r0, 100.0, 0.1) is None and r0["return_status"] == "initializing"
    assert ret.origin is None

    # Moving nameplate resets confirmation count.
    r1 = _row(pos=(500, 373))
    r2 = _row(pos=(520, 373))
    assert ret.step(FLOOR, r1, 100.0, 0.2) is None and ret.origin is None
    assert ret.step(FLOOR, r2, 100.0, 0.3) is None and ret.origin is None

    # Camera shift during init resets candidate anchor.
    shifted = _shift_frame(FLOOR, 18, 0)
    r3 = _row(pos=(520, 373))
    assert ret.step(shifted, r3, 100.0, 0.4) is None and ret.origin is None

    # head_only / back / None facing block init.
    t_init = 0.5
    for extra, expected in (({"head_only": True}, "head_only"), ({"facing": "back"}, "hanging"), ({"facing": None}, "face_unconfirmed")):
        r = _row(pos=(520, 373), **extra)
        assert ret.step(FLOOR, r, 100.0, t_init) is None
        assert r["return_status"] == expected and ret.origin is None
        t_init += 0.1

    # Valid stable frames lock the origin permanently.
    at = _init_origin(ret, FLOOR, pos=(500, 373), start_at=1.0)
    assert ret.origin == (500, 373)

    # Knockback + timeout must never rebase the origin.
    at = _knockback_and_settle(ret, FLOOR, target_x=620, at=at)
    r_go = _row(pos=(620, 373))
    assert ret.step(FLOOR, r_go, 80.0, at) == "left"
    r_to = _row(pos=(620, 373))
    assert ret.step(FLOOR, r_to, 80.0, at + ret.timeout_sec) is None
    assert r_to["return_status"] == "timeout"
    assert ret.origin == (500, 373)


@pytest.mark.parametrize("target_x,expected_side", [(620, "left"), (380, "right")])
def test_knockback_return_round_trip_both_sides(target_x, expected_side):
    ret = StationaryReturn(_profile())
    at = _init_origin(ret, FLOOR, pos=(500, 373))
    at = _knockback_and_settle(ret, FLOOR, target_x=target_x, at=at)

    step_row = _row(pos=(target_x, 373), target_box=[650.4, 320.2, 690.8, 362.9])
    assert ret.step(FLOOR, step_row, 80.0, at) == expected_side
    assert step_row["return_status"] == "returning"
    assert ret.active is True

    # Mid-return normal walking motion (< impulse_px_sec) keeps issuing direction until within contact_px.
    mid_x = target_x + (-20 if expected_side == "left" else 20)
    mid_row = _row(pos=(mid_x, 373))
    assert ret.step(FLOOR, mid_row, 80.0, at + 0.1) == expected_side
    assert mid_row["return_status"] == "returning"

    # Arrival within contact_px stops and clears active state.
    near_x = 500 + (int(ret.arrival_px) if expected_side == "left" else -int(ret.arrival_px))
    done_row = _row(pos=(near_x, 373))
    assert ret.step(FLOOR, done_row, 80.0, at + 0.2) is None
    assert done_row["return_status"] == "returned"
    assert ret.active is False

    idle_row = _row(pos=(near_x, 373))
    assert ret.step(FLOOR, idle_row, 80.0, at + 0.3) is None
    assert idle_row["return_status"] == "at_origin"

    # Successful return resets attempts; a second knockback episode also works.
    at2 = _knockback_and_settle(ret, FLOOR, target_x=target_x, hp_after=60.0, at=at + 0.4)
    again_row = _row(pos=(target_x, 373))
    assert ret.step(FLOOR, again_row, 60.0, at2) == expected_side
    assert again_row["return_status"] == "returning"


def test_hp_drop_semantics_multiframe_heal_order_and_expiry():
    ret = StationaryReturn(_profile())
    at = _init_origin(ret, FLOOR, hp=100.0)

    # Small drop below hp_animation.min_drop does not authorize return.
    assert ret.step(FLOOR, _row((500, 373)), 98.5, at) is None
    assert ret.step(FLOOR, _row((620, 373)), 98.5, at + 0.1) is None
    assert ret.step(FLOOR, _row((620, 373)), 98.5, at + 0.2) is None
    r_no = _row((620, 373))
    assert ret.step(FLOOR, r_no, 98.5, at + 0.3) is None
    assert r_no["return_status"] == "no_recent_hit"

    # Cumulative multi-frame drop >= min_drop (98.5 -> 97.0 -> 95.5) followed by healing still triggers.
    ret2 = StationaryReturn(_profile())
    at = _init_origin(ret2, FLOOR, hp=100.0)
    assert ret2.step(FLOOR, _row((500, 373)), 98.5, at) is None
    assert ret2.step(FLOOR, _row((500, 373)), 97.0, at + 0.1) is None
    # Heal to 100 right after hit while sliding to 620.
    assert ret2.step(FLOOR, _row((620, 373)), 100.0, at + 0.2) is None
    assert ret2.step(FLOOR, _row((620, 373)), 100.0, at + 0.3) is None
    r_go = _row((620, 373))
    assert ret2.step(FLOOR, r_go, 100.0, at + 0.4) == "left"
    assert r_go["return_status"] == "returning"

    # Displacement arriving 1 frame before HP drop still triggers once settled.
    ret3 = StationaryReturn(_profile())
    at = _init_origin(ret3, FLOOR, hp=100.0)
    assert ret3.step(FLOOR, _row((620, 373)), 100.0, at) is None
    assert ret3.step(FLOOR, _row((620, 373)), 80.0, at + 0.1) is None
    r_go3 = _row((620, 373))
    assert ret3.step(FLOOR, r_go3, 80.0, at + 0.2) == "left"
    assert r_go3["return_status"] == "returning"

    # Expired HP drop past lookahead_sec refuses to move.
    ret4 = StationaryReturn(_profile())
    at = _init_origin(ret4, FLOOR, hp=100.0)
    assert ret4.step(FLOOR, _row((500, 373)), 80.0, at) is None
    t_late = at + ret4.hit_window_sec + 0.05
    ret4.step(FLOOR, _row((500, 373)), 80.0, t_late - 0.3)
    assert ret4.step(FLOOR, _row((620, 373)), 80.0, t_late) is None
    assert ret4.step(FLOOR, _row((620, 373)), 80.0, t_late + 0.1) is None
    r_exp = _row((620, 373))
    assert ret4.step(FLOOR, r_exp, 80.0, t_late + 0.2) is None
    assert r_exp["return_status"] == "no_recent_hit"


def test_camera_layer_support_range_and_pose_guards():
    ret = StationaryReturn(_profile())
    at = _init_origin(ret, FLOOR, pos=(500, 373))
    at = _knockback_and_settle(ret, FLOOR, target_x=620, at=at)

    # Camera shifted from anchor frame -> refuse.
    shifted = _shift_frame(FLOOR, 24, 0)
    r_cam = _row((620, 373))
    assert ret.step(shifted, r_cam, 80.0, at) is None and r_cam["return_status"] == "camera_shift"

    # Featureless frame -> camera uncertain -> refuse.
    blank = np.full_like(FLOOR, 120)
    r_unc = _row((620, 373))
    assert ret.step(blank, r_unc, 80.0, at + 0.05) is None and r_unc["return_status"] == "camera_uncertain"

    # Vertical offset > walk_smoothing.max_dy_px (e.g., 16px adjacent step down) -> layer_changed.
    r_layer = _row((620, 373 + 16))
    assert ret.step(FLOOR, r_layer, 80.0, at + 0.10) is None and r_layer["return_status"] == "layer_changed"

    # Beyond knockback.reach_px -> too_far.
    r_far = _row((500 + int(ret.max_dx_px) + 20, 373))
    assert ret.step(FLOOR, r_far, 80.0, at + 0.15) is None and r_far["return_status"] == "too_far"

    # Supply active -> supply_active.
    r_sup = _row((620, 373), supply="potion_hp")
    assert ret.step(FLOOR, r_sup, 80.0, at + 0.20) is None and r_sup["return_status"] == "supply_active"

    # Missing floor support -> no_support.
    r_ns = _row((620, 373))
    assert ret.step(BASE, r_ns, 80.0, at + 0.25) is None and r_ns["return_status"] == "no_support"

    # Floor gap between player and origin -> origin_disconnected.
    gapped = _draw_floor(BASE, y=363, left=180, right=1100, gap=(540, 580))
    r_gap = _row((620, 373))
    assert ret.step(gapped, r_gap, 80.0, at + 0.30) is None and r_gap["return_status"] == "origin_disconnected"

    # Missing plate, head_only, hanging, face_unconfirmed, hp_unavailable.
    for frame_in, row_in, hp_in, expected in (
        (FLOOR, _row(None), 80.0, "no_plate"),
        (FLOOR, _row((620, 373), head_only=True), 80.0, "head_only"),
        (FLOOR, _row((620, 373), facing="back"), 80.0, "hanging"),
        (FLOOR, _row((620, 373), facing=None), 80.0, "face_unconfirmed"),
        (FLOOR, _row((620, 373)), None, "hp_unavailable"),
    ):
        at += 0.35
        assert ret.step(frame_in, row_in, hp_in, at) is None
        assert row_in["return_status"] == expected

    # HUD exclusion rectangle (expanded hotbar [933, 615, 1084, 730]) splits floor to origin.
    low_floor = _draw_floor(BASE, y=650, left=700, right=1250)
    ret_hud = StationaryReturn(_profile())
    t_hud = _init_origin(ret_hud, low_floor, pos=(900, 660))
    assert ret_hud.step(low_floor, _row((900, 660)), 80.0, t_hud) is None
    r_hud = _row((1100, 660))
    assert ret_hud.step(low_floor, r_hud, 80.0, t_hud + 0.1) is None
    assert r_hud["return_status"] == "origin_disconnected"


def test_timeout_abandon_max_attempts_and_mid_return_impulse():
    ret = StationaryReturn(_profile())
    at = _init_origin(ret, FLOOR, pos=(500, 373), hp=100.0)
    at = _knockback_and_settle(ret, FLOOR, target_x=620, hp_after=80.0, at=at)

    # Start attempt 1.
    r1 = _row((620, 373))
    assert ret.step(FLOOR, r1, 80.0, at) == "left"
    assert r1["return_status"] == "returning"

    # Abrupt impulse mid-return pauses with settling instead of pressing blindly.
    r_imp = _row((660, 373))
    assert ret.step(FLOOR, r_imp, 80.0, at + 0.1) is None and r_imp["return_status"] == "settling"

    # Transient camera shift does not extend timeout deadline.
    shifted = _shift_frame(FLOOR, 20, 0)
    r_sh = _row((660, 373))
    assert ret.step(shifted, r_sh, 80.0, at + 0.2) is None and r_sh["return_status"] == "camera_shift"

    # At deadline, abandons immediately without re-starting on next frame.
    r_to = _row((660, 373))
    assert ret.step(FLOOR, r_to, 80.0, at + ret.timeout_sec) is None
    assert r_to["return_status"] == "timeout"
    assert ret.active is False

    r_stay = _row((660, 373))
    assert ret.step(FLOOR, r_stay, 80.0, at + ret.timeout_sec + 0.1) is None
    assert r_stay["return_status"] == "abandoned"

    # Second distinct HP drop starts attempt 2 (max_attempts == 2) after settling.
    t2 = at + ret.timeout_sec + 0.2
    r2_hit = _row((660, 373))
    assert ret.step(FLOOR, r2_hit, 65.0, t2) is None
    assert r2_hit["return_status"] == "settling"
    r2 = _row((660, 373))
    assert ret.step(FLOOR, r2, 65.0, t2 + 0.1) == "left"
    assert r2["return_status"] == "returning"

    # Attempt 2 times out cleanly under continuous cadence -> locked at max_attempts.
    t2_cur = t2 + 0.1
    t2_end = t2_cur + ret.timeout_sec
    while t2_cur + 0.4 < t2_end:
        t2_cur += 0.4
        r_mid = _row((660, 373))
        assert ret.step(FLOOR, r_mid, 65.0, t2_cur) == "left"
        assert r_mid["return_status"] == "returning"
    r2_to = _row((660, 373))
    assert ret.step(FLOOR, r2_to, 65.0, t2_end) is None
    assert r2_to["return_status"] == "timeout"

    r3_hit = _row((660, 373))
    assert ret.step(FLOOR, r3_hit, 45.0, t2_end + 0.1) is None
    assert r3_hit["return_status"] == "max_attempts"


def test_invalid_time_frame_size_capture_gap_and_anchor_immutability():
    ret = StationaryReturn(_profile())
    frame_copy = FLOOR.copy()
    at = _init_origin(ret, frame_copy, pos=(500, 373))
    # Mutating caller's buffer must not affect stored anchor.
    frame_copy[:] = 0

    r_bad_t = _row((500, 373))
    assert ret.step(FLOOR, r_bad_t, 100.0, at - 0.1) is None and r_bad_t["return_status"] == "invalid_time"
    r_nan_t = _row((500, 373))
    assert ret.step(FLOOR, r_nan_t, 100.0, float("nan")) is None and r_nan_t["return_status"] == "invalid_time"

    r_size = _row((500, 373))
    assert ret.step(np.zeros((100, 100, 3), dtype=np.uint8), r_size, 100.0, at) is None
    assert r_size["return_status"] == "frame_size"

    # After buffer mutation and bad frames, clean anchor comparison still matches.
    r_ok = _row((500, 373))
    assert ret.step(FLOOR, r_ok, 100.0, at + 0.1) is None and r_ok["return_status"] == "at_origin"

    # Capture gap > max_gap_sec clears recent hit and reports capture_gap.
    t_gap = at + 0.1 + ret.max_gap_sec + 0.2
    r_gap = _row((620, 373))
    assert ret.step(FLOOR, r_gap, 80.0, t_gap) is None and r_gap["return_status"] == "capture_gap"
