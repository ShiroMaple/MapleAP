"""Targeted regression tests for LocalBattle local screen-space inference."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from src.decision.loadout import resolve
from src.decision.local_battle import LocalBattle
from src.decision.scene_policy import Policy
from src.decision.throw_cone import ThrowCone
from src.decision.v09 import ROOT
from src.scene.tracker import Settings


def _load_bundle():
    base = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())
    resolved = resolve(base, "assassin", "assassin_main", attack_key="jump+a")
    job = resolved["loadout"]["job"]
    tracker = Settings(**resolved["vision"]["detection"]["scene"])
    bars = yaml.safe_load((ROOT / "config/profiles/mscw_classic/v124.yaml").read_text())["bar"]
    cone = ThrowCone(job["throw_cone"])
    policy_cfg = Policy(
        cooldown=job["combat"]["attack_cooldown_sec"],
        deadzone=resolved["combat"]["facing_deadzone_px"],
        grace=resolved["navigation"]["local_target"]["max_age_sec"],
        gap=tracker.max_gap_sec,
        reach=job["combat"]["attack_reach_x"],
        margin=resolved["navigation"]["local_patrol"]["edge_margin_px"]
        * resolved["vision"]["camera"]["pixels_per_minimap_px"],
        step_px=resolved["navigation"]["local_target"]["match_distance_px"],
    )
    origin_offset = (
        resolved["navigation"]["local_target"]["feet_offset_px"]
        + resolved["vision"]["detection"]["motion"]["support"]["plate_offset"]
    )
    policy = SimpleNamespace(cfg=policy_cfg, cone=cone, origin_offset=origin_offset, bars=bars)
    return tracker, job["local_battle"], policy, job["repeat_sec"], bars


@pytest.fixture
def bundle():
    return _load_bundle()


@pytest.fixture
def battle(bundle):
    tracker, cfg, policy, repeat_sec, bars = bundle
    return LocalBattle(tracker, cfg, policy, repeat_sec, bars)


def _mob(x=860, feet=590, w=40, h=50, species="lupin", score=0.9):
    return {"box": [x - w / 2, feet - h, x + w / 2, feet], "species": species, "score": score}


def _row(**overrides):
    base = {
        "position": [700, 580],
        "facing": "right",
        "phase": "combat",
        "camera": {"view": "stable", "delta": [0, 0]},
        "platform": None,
        "combat_lock": False,
        "action": "pause",
        "reason": "await_support",
        "eligible": False,
        "side": None,
        "target_dx": None,
        "target_dy": None,
        "target_species": None,
    }
    base.update(overrides)
    return base


def _draw_bar(image, x, feet, bars, fraction, *, height_offset=85):
    w = bars["width"]
    h = bars["height"]
    left = int(round(x - w / 2))
    top = int(round(feet - height_offset))
    image[top : top + h, left : left + w] = (255, 255, 255)
    image[top + 1 : top + h - 1, left + 1 : left + w - 1] = (20, 20, 20)
    fill_w = max(0, min(w - 4, int(round((w - 4) * fraction))))
    if fill_w > 0:
        image[top + 2 : top + h - 2, left + 2 : left + 2 + fill_w] = (0, 230, 0)
    if fill_w < w - 4:
        image[top + 2 : top + h - 2, left + 2 + fill_w : left + w - 2] = (30, 30, 30)


def _assert_json(row):
    assert "inference" in row
    encoded = json.dumps(row["inference"], allow_nan=False)
    assert isinstance(encoded, str)


def test_memory_derived_from_repeat_sec_and_yaml_validation(bundle):
    tracker, cfg, policy, repeat_sec, bars = bundle
    lb = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    assert lb.memory_sec == pytest.approx(repeat_sec * cfg["memory_repeat_mult"] + cfg["memory_pad_sec"])
    assert lb.memory_sec > repeat_sec
    bad = dict(cfg)
    del bad["max_predicted_attacks"]
    with pytest.raises(ValueError):
        LocalBattle(tracker, bad, policy, repeat_sec, bars)
    with pytest.raises(ValueError):
        LocalBattle(tracker, cfg, policy, 0.0, bars)


def test_prediction_attack_once_per_dropout_and_no_self_refresh(battle):
    # Confirm track with 2 direct observations.
    r1 = _row(action="wait", reason="unconfirmed")
    battle.step(r1, None, [_mob(860)], 1.00, (0, 0))
    _assert_json(r1)
    assert r1["action"] == "wait"

    r2 = _row(action="pause", reason="await_support")
    battle.step(r2, None, [_mob(860)], 1.06, (0, 0))
    _assert_json(r2)
    assert r2["action"] == "attack"
    assert r2["reason"] == "local_attack"
    assert r2["inference"]["evidence"] == "direct"

    # Drop direct observation: pure prediction attack allowed once.
    r3 = _row(action="pause", reason="await_support")
    battle.step(r3, None, [], 1.12, (0, 0))
    _assert_json(r3)
    assert r3["action"] == "attack"
    assert r3["reason"] == "local_attack"
    assert r3["combat_lock"] is True
    assert r3["stationary"] is True
    assert r3["eligible"] is True
    assert r3["side"] == "right"
    assert r3["target_species"] == "lupin"
    assert r3["target_dx"] == pytest.approx(160.0)
    assert r3["inference"]["evidence"] == "predicted"
    assert r3["inference"]["inferred_count"] == 1
    assert r3["inference"]["direct_count"] == 0
    assert r3["inference"]["adopted"] is True

    # Confirm actual emission via sent().
    battle.sent(r3, 1.14)

    # Next frame still has no direct detection: must NOT attack again or hold combat_lock.
    r4 = _row(action="pause", reason="await_support")
    battle.step(r4, None, [], 1.20, (0, 0))
    _assert_json(r4)
    assert r4["action"] == "pause"
    assert r4["eligible"] is False
    assert r4["combat_lock"] is False
    assert r4["inference"]["adopted"] is False
    assert "predicted_limit" in r4["inference"]["invalidations"]

    # After memory_sec passes without direct detection, predicted track expires completely.
    t = 1.20
    while t < 2.25:
        t += 0.15
        rt = _row(action="pause", reason="await_support")
        battle.step(rt, None, [], t, (0, 0))
        _assert_json(rt)
        assert rt["action"] == "pause"
    assert rt["inference"]["inferred_count"] == 0


def test_camera_uncertain_preserves_tracks_and_recovery_allows_direct_or_predicted(battle):
    battle.step(_row(), None, [_mob(860)], 1.00, (0, 0))
    battle.step(_row(), None, [_mob(860)], 1.06, (0, 0))

    # Uncertain camera frames keep tracks in screen space, never attack without a confirmed player pose.
    ru = _row(position=None, facing=None, camera={"view": "uncertain"}, reason="camera_recovery")
    battle.step(ru, None, [], 1.12, (0, 0))
    _assert_json(ru)
    assert ru["action"] == "pause"
    assert ru["inference"]["inferred_count"] == 1
    assert ru["inference"]["adopted"] is False

    # Camera recovers into mid-combat observe/camera_recovery with valid position & facing.
    rr = _row(
        phase="observe",
        camera={"view": "reference"},
        camera_rebuilding=True,
        reason="camera_recovery",
    )
    battle.step(rr, None, [], 1.18, (0, 0))
    _assert_json(rr)
    assert rr["action"] == "attack"
    assert rr["reason"] == "local_attack"
    assert rr["stationary"] is True
    assert rr["phase"] == "observe"  # Never falsify row["phase"].
    assert rr["inference"]["evidence"] == "predicted"
    battle.sent(rr, 1.20)

    # Strong direct mob on camera_recovery works even on a fresh battle instance.
    fresh = LocalBattle(*_load_bundle())
    r_boot = _row(phase="observe", reason="warning_startup")
    fresh.step(r_boot, None, [_mob(860)], 1.00, (0, 0))
    assert r_boot["action"] == "pause"  # Must not attack during initial startup.

    r_combat = _row(phase="combat", reason="camera_recovery", camera={"view": "stable", "delta": [0, 0]})
    fresh.step(r_combat, None, [_mob(860, score=0.85)], 1.06, (0, 0))
    _assert_json(r_combat)
    assert r_combat["action"] == "attack"
    assert r_combat["reason"] == "local_attack"
    assert r_combat["inference"]["evidence"] == "direct"


def test_camera_shift_compensates_predicted_track_position(battle):
    battle.step(_row(), None, [_mob(900)], 1.00, (0, 0))
    battle.step(_row(), None, [_mob(900)], 1.06, (0, 0))

    # Camera shifts left by 40px -> mob screen x moves from 900 to 860 (dx from 200 to 160).
    r_shift = _row(camera={"view": "shift", "delta": [-40, 0]}, offset_hint=None)
    battle.step(r_shift, None, [], 1.12, (-40, 0))
    _assert_json(r_shift)
    assert r_shift["action"] == "attack"
    assert r_shift["target_dx"] == pytest.approx(160.0)
    assert r_shift["inference"]["camera_compensated"] is True
    assert r_shift["inference"]["camera_delta"] == [-40, 0]


def test_bar_feedback_confirms_chase_and_invalidates_on_miss_or_gone(bundle):
    tracker, cfg, policy, repeat_sec, bars = bundle
    lb = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    img_full = np.zeros((700, 1200, 3), dtype=np.uint8)
    _draw_bar(img_full, 860, 590, bars, 0.80)

    lb.step(_row(), img_full, [_mob(860)], 1.00, (0, 0))
    r2 = _row()
    lb.step(r2, img_full, [_mob(860)], 1.06, (0, 0))
    assert r2["action"] == "attack"
    lb.sent(r2, 1.08)

    # First missed detection -> predicted shot allowed once.
    r3 = _row()
    lb.step(r3, img_full, [], 1.12, (0, 0))
    assert r3["action"] == "attack"
    assert r3["inference"]["evidence"] == "predicted"
    lb.sent(r3, 1.14)

    # HP bar drops from 0.80 -> 0.50: hit confirmed, short chase allowed via bar evidence.
    img_hit = np.zeros((700, 1200, 3), dtype=np.uint8)
    _draw_bar(img_hit, 862, 590, bars, 0.50)
    r4 = _row()
    lb.step(r4, img_hit, [], 1.20, (0, 0))
    _assert_json(r4)
    assert r4["action"] == "attack"
    assert r4["inference"]["evidence"] == "bar"
    assert any(ev.startswith("hit_bar:") for ev in r4["inference"]["feedback_events"])
    lb.sent(r4, 1.22)

    # Bar stays flat past bar_feedback_sec without new drop -> invalidates cleanly (no infinite chase).
    last = None
    for t in (1.35, 1.50, 1.65, 1.80, 1.95):
        rt = _row()
        lb.step(rt, img_hit, [], t, (0, 0))
        last = rt
    assert last["action"] == "pause"
    assert last["combat_lock"] is False
    assert "feedback_miss" in last["inference"]["invalidations"] or "bar_chase_expired" in last["inference"]["invalidations"]

    # Also verify gone_after_hit invalidates immediately after bar_lost_sec.
    lb2 = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    lb2.step(_row(), img_full, [_mob(860)], 1.00, (0, 0))
    a2 = _row()
    lb2.step(a2, img_full, [_mob(860)], 1.06, (0, 0))
    lb2.sent(a2, 1.08)
    a3 = _row()
    lb2.step(a3, img_hit, [], 1.14, (0, 0))
    assert a3["inference"]["evidence"] == "bar"
    empty = np.zeros((700, 1200, 3), dtype=np.uint8)
    a4 = _row()
    lb2.step(a4, empty, [], 1.22, (0, 0))
    lb2.sent(a4, 1.23)
    a5 = _row()
    lb2.step(a5, empty, [], 1.38, (0, 0))
    a6 = _row()
    lb2.step(a6, empty, [], 1.50, (0, 0))
    assert "target_gone" in a6["inference"]["invalidations"]
    assert a6["action"] == "pause"


def test_side_distribution_holds_patrol_for_approaching_mob_and_never_walks_from_prediction(battle):
    # Mob on the right starts beyond reach (dx=460) and walks left toward player at ~167 px/s.
    times = [1.00, 1.06, 1.12, 1.18]
    xs = [1160, 1150, 1140, 1130]
    for t, x in zip(times, xs):
        r = _row(
            action="left",
            reason="explore",
            facing="left",
            platform={"left": 300, "right": 1200, "x": 700, "feet": 590},
        )
        battle.step(r, None, [_mob(x)], t, (0, 0))
        _assert_json(r)
    assert r["action"] == "wait"
    assert r["reason"] == "local_hold"
    assert r["side"] == "right"
    assert r["inference"]["hold_blocked_patrol"] is True
    assert r["inference"]["sides"]["right"]["approaching"] == 1
    assert r["inference"]["target_vel"][0] < -50

    # If mob disappears (predicted only) and player is hungry, prediction must NOT block feeding.
    rh = _row(
        action="left",
        reason="explore",
        facing="left",
        hungry=True,
        platform={"left": 300, "right": 1200, "x": 700, "feet": 590},
    )
    battle.step(rh, None, [], 1.24, (0, 0))
    _assert_json(rh)
    assert rh["action"] == "left"
    assert rh["combat_lock"] is False
    assert rh["inference"]["reject_reason"] == "hungry_no_direct"

    # Opposite side direct mob redirects cruise when current side is empty and platform has margin.
    lb2 = LocalBattle(*_load_bundle())
    for t in (1.00, 1.06):
        rp = _row(
            action="left",
            reason="explore",
            facing="left",
            platform={"left": 300, "right": 1200, "x": 700, "feet": 590},
        )
        lb2.step(rp, None, [_mob(1180)], t, (0, 0))
    assert rp["action"] == "right"
    assert rp["reason"] == "local_patrol_bias"
    assert rp["inference"]["decision_source"] == "crowd"

    # Predicted-only mob on opposite side (outside hold reach/approaching) must NOT redirect walk.
    lb3 = LocalBattle(*_load_bundle())
    for t in (1.00, 1.06):
        lb3.step(
            _row(
                action="left",
                reason="explore",
                facing="left",
                platform={"left": 300, "right": 1200, "x": 700, "feet": 590},
            ),
            None,
            [_mob(1180)],
            t,
            (0, 0),
        )
    r_pred_only = _row(
        action="left",
        reason="explore",
        facing="left",
        platform={"left": 300, "right": 1200, "x": 700, "feet": 590},
    )
    lb3.step(r_pred_only, None, [], 1.12, (0, 0))
    _assert_json(r_pred_only)
    assert r_pred_only["action"] == "left"
    assert r_pred_only["reason"] == "explore"


def test_bar_chase_shifts_with_camera_and_handles_invalid_inputs(bundle):
    tracker, cfg, policy, repeat_sec, bars = bundle
    lb = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    img1 = np.zeros((700, 1200, 3), dtype=np.uint8)
    _draw_bar(img1, 900, 590, bars, 0.80)
    lb.step(_row(), img1, [_mob(900)], 1.00, (0, 0))
    r2 = _row()
    lb.step(r2, img1, [_mob(900)], 1.06, (0, 0))
    lb.sent(r2, 1.08)

    # Shift camera left by 40px -> damaged bar appears at x=860 with dropped HP 0.45.
    img2 = np.zeros((700, 1200, 3), dtype=np.uint8)
    _draw_bar(img2, 860, 590, bars, 0.45)
    r3 = _row(camera={"view": "shift", "delta": [-40, 0]})
    lb.step(r3, img2, [], 1.14, (-40, 0))
    _assert_json(r3)
    assert r3["action"] == "attack"
    assert r3["inference"]["evidence"] == "bar"
    assert r3["target_dx"] == pytest.approx(160.0)

    # Malformed direct entry and out-of-order clock never crash and always write JSON inference.
    rb = _row()
    lb.step(rb, None, [{"box": [-5, 0, 10, 20], "score": 0.9, "species": "lupin"}], 1.20, None)
    _assert_json(rb)
    assert rb["inference"]["direct_count"] == 0

    rc = _row()
    lb.step(rc, None, [], 1.10, (0, 0))
    _assert_json(rc)
    assert rc["inference"]["reset_reason"] == "invalid_clock"
    assert rc["action"] == "pause"


def test_preserves_direct_combat_terrain_exclusion_and_safety_boundaries(battle):
    # Terrain exclusion blocks direct AND subsequent predicted flicker (mob center_y=565, origin_y=536 -> dy=+29).
    r1 = _row(excluded=[("lupin", 160.0, 29.0, "blocked")])
    battle.step(r1, None, [_mob(860)], 1.00, (0, 0))
    r2 = _row(excluded=[("lupin", 160.0, 29.0, "blocked")])
    battle.step(r2, None, [_mob(860)], 1.06, (0, 0))
    assert r2["action"] == "pause"
    assert "terrain_excluded" in r2["inference"]["invalidations"]

    r3 = _row()
    battle.step(r3, None, [], 1.12, (0, 0))
    assert r3["action"] == "pause"
    assert "terrain_excluded" in r3["inference"]["invalidations"]

    # Existing direct attack is never overridden.
    rd = _row(action="attack", reason="direct", eligible=True, combat_lock=True, target_species="stump", target_dx=-90.0)
    battle.step(rd, None, [_mob(860)], 1.18, (0, 0))
    assert rd["reason"] == "direct"
    assert rd["target_species"] == "stump"
    assert rd["inference"]["decision_source"] == "existing_direct"
    assert rd["inference"]["adopted"] is False

    # Safety pauses / supply / travel / head_only / late_scan / unknown pause are never overridden.
    t = 1.24
    for extra in (
        {"supply": "potion_hp"},
        {"travel": True},
        {"head_only": True},
        {"action": "pause", "reason": "late_scan"},
        {"action": "pause", "reason": "hanging"},
        {"action": "pause", "reason": "warning_startup"},
        {"action": "pause", "reason": "confirm_start"},
        {"action": "pause", "reason": "lie_detector"},
        {"action": "pause", "reason": "focus_lost"},
        {"action": "pause", "reason": "position_recovery"},
    ):
        rs = _row(**extra)
        battle.step(rs, None, [_mob(860)], t, (0, 0))
        _assert_json(rs)
        assert rs["action"] != "attack"
        assert rs["inference"]["adopted"] is False
        t += 0.06


def test_reset_string_and_gap_clear_state_without_acting(battle):
    battle.step(_row(), None, [_mob(860)], 1.00, (0, 0))
    battle.step(_row(), None, [_mob(860)], 1.06, (0, 0))

    rr = _row(action="pause", reason="await_support")
    battle.step(rr, None, [_mob(860)], 1.12, (0, 0), reset="floor_changed")
    _assert_json(rr)
    assert rr["action"] == "pause"
    assert rr["inference"]["reset_reason"] == "floor_changed"
    assert rr["inference"]["observed_count"] == 0
    assert rr["inference"]["inferred_count"] == 0

    # Immediately after reset, no old predicted track survives.
    r_after = _row()
    battle.step(r_after, None, [], 1.18, (0, 0))
    assert r_after["action"] == "pause"
    assert r_after["inference"]["inferred_count"] == 0

    # Capture gap > tracker.max_gap_sec clears old tracks.
    battle.step(_row(), None, [_mob(860)], 2.00, (0, 0))
    battle.step(_row(), None, [_mob(860)], 2.06, (0, 0))
    r_gap = _row()
    battle.step(r_gap, None, [], 2.50, (0, 0))
    _assert_json(r_gap)
    assert r_gap["inference"]["gap_reset"] is True
    assert r_gap["inference"]["inferred_count"] == 0
    assert r_gap["action"] == "pause"


def test_no_prediction_attack_when_wrong_facing_or_no_position(battle):
    battle.step(_row(facing="right"), None, [_mob(860)], 1.00, (0, 0))
    battle.step(_row(facing="right"), None, [_mob(860)], 1.06, (0, 0))

    # Facing left cannot fire at predicted mob on right.
    rl = _row(facing="left")
    battle.step(rl, None, [], 1.12, (0, 0))
    assert rl["action"] == "pause"
    assert rl["inference"]["recommended_side"] == "right"

    # Missing position cannot fire.
    rn = _row(position=None)
    battle.step(rn, None, [], 1.18, (0, 0))
    assert rn["action"] == "pause"
    assert rn["inference"]["reject_reason"] == "no_position"


def test_replay_target_recording_rows_schema_and_safety(battle):
    trial_path = ROOT / "tests/fixtures/recordings_assassin/record_20261222_201804/trial.json"
    if not trial_path.is_file():
        pytest.skip("target recording not present")
    data = json.loads(trial_path.read_text())
    for raw in data["rows"]:
        row = dict(raw)
        before_action = row.get("action")
        before_reason = row.get("reason")
        battle.step(row, None, [], row["time"], (0, 0))
        _assert_json(row)
        # With no direct detections supplied, safety/startup rows must remain untouched.
        if before_reason in ("warning_startup", "confirm_start", "late_scan", "position_recovery"):
            assert row.get("action") == before_action
            assert row.get("reason") == before_reason


def test_cooldown_tap_survives_missing_bar_and_uncertain_camera(battle):
    battle.step(_row(), None, [_mob()], 1.0, (0, 0))
    shot = _row(action="wait", reason="cooldown", eligible=True, side="right",
                target_dx=160, target_species="lupin")
    battle.step(shot, None, [_mob()], 1.06, (0, 0))
    assert shot["inference"]["target_track_id"] is not None
    battle.sent(shot, 1.07)
    for now in (1.2, 1.35, 1.5, 1.65, 1.8, 1.88):
        row = _row(reason="camera_recovery", camera={"view": "uncertain"})
        battle.step(row, None, [], now, (0, 0))
        info = row["inference"]
        assert info["feedback_active"] == 1
        assert "feedback_miss" not in info["invalidations"]
    assert row["action"] == "attack" and row["stationary"]
    assert info["evidence"] == "predicted"
    assert info["target_track_id"] == shot["inference"]["target_track_id"]
    battle.sent(row, 1.89)
    for now in (1.95, 2.04):
        later = _row()
        battle.step(later, None, [], now, (0, 0))
        assert later["action"] != "attack"
    assert later["inference"]["inferred_count"] == 0


def test_predicted_tap_waits_for_expiry_before_resuming_patrol(battle):
    battle.step(_row(), None, [_mob()], 1.00, (0, 0))
    battle.step(_row(), None, [_mob()], 1.06, (0, 0))
    shot = _row()
    battle.step(shot, None, [], 1.2, (0, 0))
    battle.sent(shot, 1.21)
    for now in (1.35, 1.5, 1.65, 1.8, 1.95, 2.04):
        r = _row(action="right", reason="explore", side="right")
        battle.step(r, None, [], now, (0, 0))
        if now <= 1.95:
            assert r["reason"] == "local_hold" and not r["eligible"]
    assert r["reason"] == "explore"
    assert "memory_expired" in r["inference"]["invalidations"]


def test_fresh_nearby_observation_gets_shot_over_distant_forecast(battle):
    battle.step(_row(), None, [_mob(1080)], 1.00, (0, 0))
    battle.step(_row(), None, [_mob(1080)], 1.06, (0, 0))
    row = _row()
    battle.step(row, None, [_mob(800)], 1.18, (0, 0))
    assert row["inference"]["inferred_count"] == 1
    assert row["inference"]["evidence"] == "direct"
    assert row["target_dx"] == 100


def test_one_shot_spends_only_sent_track_and_accepts_live_evidence(bundle):
    tracker, cfg, policy, repeat_sec, bars = bundle
    lb = LocalBattle(tracker, dict(cfg, one_shot=True), policy, repeat_sec, bars)
    for now in (1., 1.06):
        shot = _row()
        lb.step(shot, None, [_mob(860)], now, (0, 0))
    assert shot["action"] == "attack"
    pending = _row()
    lb.step(pending, None, [], 1.10, (0, 0))
    assert pending["inference"]["evidence"] == "predicted"
    lb.sent(shot, 1.11)
    missing = _row()
    lb.step(missing, None, [], 1.16, (0, 0))
    assert "one_shot" in missing["inference"]["invalidations"]
    assert missing["action"] != "attack"
    img = np.zeros((700, 1200, 3), dtype=np.uint8)
    _draw_bar(img, 860, 590, bars, .5)
    live = _row()
    lb.step(live, img, [], 1.21, (0, 0))
    assert live["inference"]["evidence"] == "bar"
    back = _row()
    lb.step(back, None, [_mob(860)], 1.28, (0, 0))
    assert back["action"] == "attack" and back["inference"]["evidence"] == "direct"


def test_one_shot_keeps_unattacked_prediction_of_same_species(bundle):
    tracker, cfg, policy, repeat_sec, bars = bundle
    lb = LocalBattle(tracker, dict(cfg, one_shot=True), policy, repeat_sec, bars)
    for now in (1., 1.06):
        shot = _row()
        lb.step(shot, None, [_mob(860), _mob(980)], now, (0, 0))
    lb.sent(shot, 1.08)
    next_row = _row()
    lb.step(next_row, None, [], 1.16, (0, 0))
    assert next_row["inference"]["evidence"] == "predicted"
    assert next_row["inference"]["target_track_id"] != shot["inference"]["target_track_id"]
    assert "one_shot" in next_row["inference"]["invalidations"]
