"""Offline regression tests for suppressing post-kill and drifted finishing shots."""
from __future__ import annotations

import json
import logging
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
    return tracker, dict(job["local_battle"]), policy, job["repeat_sec"], bars


def _mob(x=1139, feet=580, w=40, h=50, species="fire_boar", score=0.9):
    return {"box": [x - w / 2, feet - h, x + w / 2, feet], "species": species, "score": score}


def _row(**overrides):
    base = {
        "position": [1005, 594],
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


def _blank():
    return np.zeros((700, 1500, 3), dtype=np.uint8)


def _bar_img(bars, *entries, height_offset=85):
    image = _blank()
    w, h = bars["width"], bars["height"]
    for x, feet, fraction in entries:
        left = int(round(x - w / 2))
        top = int(round(feet - height_offset))
        image[top : top + h, left : left + w] = (255, 255, 255)
        image[top + 1 : top + h - 1, left + 1 : left + w - 1] = (20, 20, 20)
        fill_w = max(0, min(w - 4, int(round((w - 4) * fraction))))
        if fill_w > 0:
            image[top + 2 : top + h - 2, left + 2 : left + 2 + fill_w] = (0, 230, 0)
        if fill_w < w - 4:
            image[top + 2 : top + h - 2, left + 2 + fill_w : left + w - 2] = (30, 30, 30)
    return image


def _assert_json(row):
    assert isinstance(json.dumps(row["inference"], allow_nan=False), str)


def test_finishing_cfg_validation():
    tracker, cfg, policy, repeat_sec, bars = _load_bundle()
    assert 0.0 < cfg["kill_hp_max"] <= 0.25
    assert cfg["predicted_drift_age_sec"] > 0.0
    assert cfg["predicted_drift_px"] > 0.0
    for key in ("kill_hp_max", "predicted_drift_age_sec", "predicted_drift_px"):
        bad = dict(cfg)
        del bad[key]
        with pytest.raises(ValueError):
            LocalBattle(tracker, bad, policy, repeat_sec, bars)
    too_high = dict(cfg, kill_hp_max=1.5)
    with pytest.raises(ValueError):
        LocalBattle(tracker, too_high, policy, repeat_sec, bars)


def test_cooldown_shot_at_low_hp_followed_by_disappearance_blocks_extra_star(caplog):
    """Mirrors trial norecord_20261222_214843 frames 351-376 (track 2, 6.5% HP)."""
    tracker, cfg, policy, repeat_sec, bars = _load_bundle()
    lb = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    img_low = _bar_img(bars, (1139, 580, 0.065))
    empty = _blank()

    lb.step(_row(time=1.00), img_low, [_mob(1141)], 1.00, (0, 0))
    r_cd = _row(
        time=1.04, action="wait", reason="cooldown", eligible=True,
        side="right", target_species="fire_boar", target_dx=134.0,
    )
    lb.step(r_cd, img_low, [_mob(1139)], 1.04, (0, 0))
    assert r_cd["inference"]["target_hp"] == pytest.approx(0.065, abs=0.03)
    assert r_cd["inference"]["target_hp_measured"] is True
    tid = r_cd["inference"]["target_track_id"]
    # Simulate delayed async delivery of the real cooldown attack.
    with caplog.at_level(logging.INFO, logger="src.decision.local_battle"):
        for t in (1.08, 1.12, 1.16):
            rt = _row(time=t)
            lb.step(rt, empty, [], t, (0, 0))
            _assert_json(rt)
        lb.sent(r_cd, 1.04)
        for t in (1.20, 1.24, 1.28, 1.32):
            rt = _row(time=t)
            lb.step(rt, empty, [], t, (0, 0))
            _assert_json(rt)
        assert "possible_kill" in rt["inference"]["invalidations"]
        assert "possible_kill:fire_boar" in rt["inference"]["feedback_events"]
        assert rt["action"] != "attack"
        assert rt["combat_lock"] is False
        # Even at cooldown expiry (+0.86s), must NOT fire at empty air.
        for t in (1.45, 1.60, 1.75, 1.90):
            r_late = _row(time=t)
            lb.step(r_late, empty, [], t, (0, 0))
            _assert_json(r_late)
            assert r_late["action"] != "attack"
            assert r_late["inference"]["adopted"] is False
            assert not r_late["inference"]["gap_reset"]
        assert f"possible_kill track={tid}" in caplog.text


def test_ordinary_low_hp_attack_requires_actual_sent_and_clears_on_rediscovery(caplog):
    tracker, cfg, policy, repeat_sec, bars = _load_bundle()
    lb = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    img_low = _bar_img(bars, (1140, 580, 0.065))
    empty = _blank()

    # Without sent(), low HP + disappearance must NOT be treated as a kill.
    lb.step(_row(time=1.00), img_low, [_mob(1140)], 1.00, (0, 0))
    r_prop = _row(time=1.05)
    lb.step(r_prop, img_low, [_mob(1140)], 1.05, (0, 0))
    assert r_prop["action"] == "attack"
    for t in (1.15, 1.25, 1.36):
        rn = _row(time=t)
        lb.step(rn, empty, [], t, (0, 0))
        assert "possible_kill" not in rn["inference"]["invalidations"]
    assert rn["action"] == "attack"
    assert rn["inference"]["evidence"] == "predicted"

    # Now fire an actual ordinary attack and confirm possible_kill invalidates only that track.
    lb2 = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    lb2.step(_row(time=2.00), img_low, [_mob(1140)], 2.00, (0, 0))
    a2 = _row(time=2.05)
    lb2.step(a2, img_low, [_mob(1140)], 2.05, (0, 0))
    assert a2["action"] == "attack"
    lb2.sent(a2, 2.06)
    for t in (2.12, 2.20, 2.28, 2.34):
        ra = _row(time=t)
        lb2.step(ra, empty, [], t, (0, 0))
    assert "possible_kill" in ra["inference"]["invalidations"]
    assert ra["action"] != "attack"

    # Re-discovery of the same track immediately clears possible_kill and attacks normally.
    with caplog.at_level(logging.INFO, logger="src.decision.local_battle"):
        r_back = _row(time=2.40)
        lb2.step(r_back, empty, [_mob(1140)], 2.40, (0, 0))
    _assert_json(r_back)
    assert r_back["action"] == "attack"
    assert r_back["inference"]["evidence"] == "direct"
    assert "possible_kill" not in r_back["inference"]["invalidations"]
    assert "rediscovered" in caplog.text


def test_short_occlusion_and_brief_reappearance_do_not_prematurely_stop():
    tracker, cfg, policy, repeat_sec, bars = _load_bundle()
    lb = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    img_low = _bar_img(bars, (1140, 580, 0.065))
    empty = _blank()

    lb.step(_row(time=1.00), img_low, [_mob(1140)], 1.00, (0, 0))
    shot = _row(time=1.05)
    lb.step(shot, img_low, [_mob(1140)], 1.05, (0, 0))
    lb.sent(shot, 1.06)

    # Disappear for 0.18s (< bar_lost_sec=0.25s) -> must NOT stop.
    r_short = _row(time=1.24)
    lb.step(r_short, empty, [], 1.24, (0, 0))
    assert "possible_kill" not in r_short["inference"]["invalidations"]
    assert r_short["action"] == "attack"

    # Reappear for 1 frame at 1.28s, resetting the continuous absence timer.
    r_seen = _row(time=1.28)
    lb.step(r_seen, empty, [_mob(1140)], 1.28, (0, 0))
    assert r_seen["action"] == "attack"

    # Missing again for only 0.12s after 1.28s -> still NOT invalidated.
    r_short2 = _row(time=1.40)
    lb.step(r_short2, empty, [], 1.40, (0, 0))
    assert "possible_kill" not in r_short2["inference"]["invalidations"]
    assert r_short2["action"] == "attack"


def test_no_bar_unattributed_hp_and_non_low_hp_are_not_confirmed_kills():
    tracker, cfg, policy, repeat_sec, bars = _load_bundle()
    empty = _blank()

    # No bar at all (even if upstream row carries target_hp=0.065 without a measured bar).
    lb = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    lb.step(_row(time=1.00), empty, [_mob(1333)], 1.00, (0, 0))
    shot = _row(
        time=1.06, action="wait", reason="cooldown", eligible=True,
        side="right", target_species="fire_boar", target_dx=328.0, target_hp=0.065,
    )
    lb.step(shot, empty, [_mob(1333)], 1.06, (0, 0))
    assert shot["inference"]["target_hp_measured"] is False
    lb.sent(shot, 1.07)
    for t in (1.20, 1.35, 1.50, 1.65, 1.80, 1.88):
        rt = _row(time=t)
        lb.step(rt, empty, [], t, (0, 0))
        assert "possible_kill" not in rt["inference"]["invalidations"]
    # Stationary 0.8s cooldown bridge remains intact.
    assert rt["action"] == "attack"
    assert rt["inference"]["evidence"] == "predicted"

    # Missing image or uncertain camera never counts as continuous bar disappearance.
    img_low = _bar_img(bars, (1140, 580, 0.065))
    lb_blind = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    lb_blind.step(_row(time=1.00), img_low, [_mob(1140)], 1.00, (0, 0))
    s2 = _row(time=1.05)
    lb_blind.step(s2, img_low, [_mob(1140)], 1.05, (0, 0))
    lb_blind.sent(s2, 1.06)
    for t in (1.20, 1.40):
        rn = _row(time=t)
        lb_blind.step(rn, None, [], t, (0, 0))
        assert "possible_kill" not in rn["inference"]["invalidations"]
    ru = _row(time=1.55, reason="camera_recovery", camera={"view": "uncertain"})
    lb_blind.step(ru, empty, [], 1.55, (0, 0))
    assert "possible_kill" not in ru["inference"]["invalidations"]

    recovered = _row(time=1.61)
    lb_blind.step(recovered, empty, [], 1.61, (0, 0))
    assert "possible_kill" not in recovered["inference"]["invalidations"]
    assert recovered["inference"]["evidence"] == "predicted"

    # Non-low HP (0.239 > kill_hp_max=0.15) does NOT trigger possible_kill.
    img_mid = _bar_img(bars, (1140, 580, 0.239))
    lb_mid = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    lb_mid.step(_row(time=1.00), img_mid, [_mob(1140)], 1.00, (0, 0))
    s3 = _row(time=1.05)
    lb_mid.step(s3, img_mid, [_mob(1140)], 1.05, (0, 0))
    lb_mid.sent(s3, 1.06)
    for t in (1.20, 1.35, 1.50):
        rm = _row(time=t)
        lb_mid.step(rm, empty, [], t, (0, 0))
        assert "possible_kill" not in rm["inference"]["invalidations"]
    assert rm["action"] == "attack"


def test_bar_attribution_and_unrelated_neighbor_do_not_cross_contaminate():
    tracker, cfg, policy, repeat_sec, bars = _load_bundle()
    lb = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    # Mob A at x=1140 owns the 6.5% bar; nearby Mob B at x=1168 has no bar (within 38px radius!).
    img_a = _bar_img(bars, (1140, 580, 0.065))
    lb.step(_row(time=1.00), img_a, [_mob(1140), _mob(1168)], 1.00, (0, 0))
    r2 = _row(time=1.05)
    lb.step(r2, img_a, [_mob(1140), _mob(1168)], 1.05, (0, 0))
    tid_a = r2["inference"]["target_track_id"]
    assert r2["inference"]["target_hp"] == pytest.approx(0.065, abs=0.03)
    lb.sent(r2, 1.06)

    # Mob A dies and vanishes; unrelated Mob B walks to x=1160 with its own healthy 90% bar.
    # A must NOT claim B's bar, and B must stay completely attackable!
    img_b = _bar_img(bars, (1160, 580, 0.90))
    for t in (1.14, 1.24, 1.35):
        rb = _row(time=t)
        lb.step(rb, img_b, [_mob(1160)], t, (0, 0))
        assert rb["action"] == "attack"
        assert rb["inference"]["evidence"] == "direct"
        assert rb["inference"]["target_track_id"] != tid_a
        assert rb["inference"]["target_hp"] == pytest.approx(0.90, abs=0.05)
    assert "possible_kill" in rb["inference"]["invalidations"]

    # Reverse check: Mob B stands at x=1168 with its OWN 6.5% bar while Mob A (unbarred, 1140) is shot & vanishes.
    # B's low bar must NOT falsely trigger possible_kill on A; B keeps getting attacked directly.
    lb2 = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    img_b_low = _bar_img(bars, (1168, 580, 0.065))
    lb2.step(_row(time=1.00), img_b_low, [_mob(1140), _mob(1168)], 1.00, (0, 0))
    ra = _row(time=1.05)
    lb2.step(ra, img_b_low, [_mob(1140), _mob(1168)], 1.05, (0, 0))
    assert ra["inference"]["target_dx"] == pytest.approx(135.0)
    assert ra["inference"]["target_hp_measured"] is False
    lb2.sent(ra, 1.06)
    for t in (1.16, 1.28, 1.40):
        rr = _row(time=t)
        lb2.step(rr, img_b_low, [_mob(1168)], t, (0, 0))
        assert "possible_kill" not in rr["inference"]["invalidations"]
        assert rr["action"] == "attack"
        assert rr["inference"]["evidence"] == "direct"


def test_stale_frames_and_newer_healthy_bar_are_ignored():
    tracker, cfg, policy, repeat_sec, bars = _load_bundle()
    img_low = _bar_img(bars, (1140, 580, 0.065))
    img_high = _bar_img(bars, (1140, 580, 0.90))
    empty = _blank()

    # Case 1: old shot arrives after a newer shot on the same track.
    lb = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    lb.step(_row(time=1.00), img_low, [_mob(1140)], 1.00, (0, 0))
    old_shot = _row(time=1.05)
    lb.step(old_shot, img_low, [_mob(1140)], 1.05, (0, 0))
    new_shot = _row(time=1.10)
    lb.step(new_shot, img_high, [_mob(1140)], 1.10, (0, 0))
    lb.sent(new_shot, 1.11)
    lb.sent(old_shot, 1.06)  # Out-of-order stale low-HP event
    for t in (1.20, 1.32, 1.45):
        rt = _row(time=t)
        lb.step(rt, empty, [], t, (0, 0))
        assert "possible_kill" not in rt["inference"]["invalidations"]

    # Case 2: delayed old low-HP shot arrives after a newer healthy bar was observed.
    lb2 = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    lb2.step(_row(time=1.00), img_low, [_mob(1140)], 1.00, (0, 0))
    stale = _row(time=1.05)
    lb2.step(stale, img_low, [_mob(1140)], 1.05, (0, 0))
    lb2.step(_row(time=1.12), img_high, [_mob(1140)], 1.12, (0, 0))
    lb2.sent(stale, 1.06)
    for t in (1.22, 1.34, 1.46):
        rt = _row(time=t)
        lb2.step(rt, empty, [], t, (0, 0))
        assert "possible_kill" not in rt["inference"]["invalidations"]

    # Case 3: shot older than bar_timeout_sec relative to current clock is ignored for possible_kill.
    lb3 = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    lb3.step(_row(time=1.00), img_low, [_mob(1140)], 1.00, (0, 0))
    ancient = _row(time=1.05)
    lb3.step(ancient, img_low, [_mob(1140)], 1.05, (0, 0))
    lb3.step(_row(time=2.50), empty, [], 2.50, (0, 0))
    lb3.sent(ancient, 1.06)
    rt3 = _row(time=2.85)
    lb3.step(rt3, empty, [], 2.85, (0, 0))
    assert "possible_kill" not in rt3["inference"]["invalidations"]


def test_other_target_same_species_stays_attackable_after_possible_kill():
    tracker, cfg, policy, repeat_sec, bars = _load_bundle()
    lb = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    img_low = _bar_img(bars, (1140, 580, 0.065))

    lb.step(_row(time=1.00), img_low, [_mob(1140), _mob(1300)], 1.00, (0, 0))
    r2 = _row(time=1.05)
    lb.step(r2, img_low, [_mob(1140), _mob(1300)], 1.05, (0, 0))
    dead_tid = r2["inference"]["target_track_id"]
    lb.sent(r2, 1.06)

    # First fire_boar dies; second fire_boar at 1300 remains completely unaffected.
    empty = _blank()
    for t in (1.15, 1.25, 1.35):
        rt = _row(time=t)
        lb.step(rt, empty, [_mob(1300)], t, (0, 0))
        assert rt["action"] == "attack"
        assert rt["inference"]["evidence"] == "direct"
        assert rt["inference"]["target_track_id"] != dead_tid
        assert rt["target_dx"] == pytest.approx(295.0)
    assert "possible_kill" in rt["inference"]["invalidations"]


def test_drift_cap_blocks_long_far_drift_but_preserves_short_stationary_and_gentle_drift(caplog):
    tracker, cfg, policy, repeat_sec, bars = _load_bundle()
    empty = _blank()

    # Fast-moving mob (approx -100 px/s, mirrors track 2 f=352->374 displacement ~85px at 0.85s).
    lb = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    for t, x in ((1.00, 1180), (1.05, 1175), (1.10, 1170), (1.15, 1165), (1.20, 1160)):
        lb.step(_row(time=t), empty, [_mob(x)], t, (0, 0))
    # Short-term occlusion (age=0.20s <= 0.65s) remains allowed!
    r_short = _row(time=1.40)
    lb.step(r_short, empty, [], 1.40, (0, 0))
    assert r_short["action"] == "attack"
    assert r_short["inference"]["evidence"] == "predicted"
    # Step without hitting gap_reset until age=0.85s > 0.65s and disp ~85px > 64px.
    with caplog.at_level(logging.INFO, logger="src.decision.local_battle"):
        for t in (1.55, 1.70, 1.85, 2.05):
            r_far = _row(time=t)
            lb.step(r_far, empty, [], t, (0, 0))
    _assert_json(r_far)
    assert not r_far["inference"]["gap_reset"]
    assert r_far["action"] != "attack"
    assert "predicted_drift" in r_far["inference"]["invalidations"]
    assert "predicted_drift" in caplog.text

    # Slow-moving mob (mirrors track 4 f=488->508: age=0.85s, disp ~21px <= 64px) stays allowed.
    lb_slow = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    for t, x in ((1.00, 1340), (1.08, 1338), (1.16, 1336), (1.24, 1334), (1.32, 1332)):
        lb_slow.step(_row(time=t), empty, [_mob(x)], t, (0, 0))
    for t in (1.47, 1.62, 1.77, 1.92, 2.05, 2.17):
        r_slow = _row(time=t)
        lb_slow.step(r_slow, empty, [], t, (0, 0))
    assert not r_slow["inference"]["gap_reset"]
    assert r_slow["action"] == "attack"
    assert r_slow["inference"]["evidence"] == "predicted"

    # Setting predicted_drift_px=0 disables the drift cap completely.
    cfg_off = dict(cfg, predicted_drift_px=0.0)
    lb_off = LocalBattle(tracker, cfg_off, policy, repeat_sec, bars)
    for t, x in ((1.00, 1180), (1.05, 1175), (1.10, 1170), (1.15, 1165), (1.20, 1160)):
        lb_off.step(_row(time=t), empty, [_mob(x)], t, (0, 0))
    for t in (1.35, 1.50, 1.65, 1.80, 1.95, 2.05):
        r_off = _row(time=t)
        lb_off.step(r_off, empty, [], t, (0, 0))
    assert not r_off["inference"]["gap_reset"]
    assert r_off["action"] == "attack"
    assert r_off["inference"]["evidence"] == "predicted"

    # Camera shift compensation must NOT count as monster drift.
    lb_cam = LocalBattle(tracker, cfg, policy, repeat_sec, bars)
    lb_cam.step(_row(time=1.00), empty, [_mob(1160)], 1.00, (0, 0))
    lb_cam.step(_row(time=1.05), empty, [_mob(1160)], 1.05, (0, 0))
    for t in (1.25, 1.45, 1.65):
        lb_cam.step(_row(time=t), empty, [], t, (0, 0))
    lb_cam.step(_row(time=1.75, camera={"view": "shift", "delta": [-40, 0]}), empty, [], 1.75, (-40, 0))
    r_cam2 = _row(time=1.85, camera={"view": "shift", "delta": [-40, 0]})
    lb_cam.step(r_cam2, empty, [], 1.85, (-80, 0))
    assert not r_cam2["inference"]["gap_reset"]
    assert r_cam2["action"] == "attack"
    assert r_cam2["target_dx"] == pytest.approx(75.0)
    assert "predicted_drift" not in r_cam2["inference"]["invalidations"]


def test_learned_finish_only_filters_missing_track_during_next_cast():
    lb = LocalBattle(*_load_bundle())
    for drop in (.65, .60, .63):
        lb.damage.observe("fire_boar", drop)
    assert lb.damage.threshold("fire_boar") == .4
    assert lb.damage.threshold("evil_eye") == .15
    img = _bar_img(lb.bars, (1140, 580, .326))
    for now in (1., 1.05):
        shot = _row(time=now)
        lb.step(shot, img, [_mob(1140)], now, (0, 0))
    lb.sent(shot, 1.06)
    for now in (1.25, 1.46, 1.65):
        lb.step(_row(time=now), img, [_mob(1140)], now, (0, 0))
    missing = _row(time=1.78)
    lb.step(missing, _blank(), [], 1.78, (0, 0))
    assert "finishing_guard" in missing["inference"]["invalidations"]
    assert missing["action"] != "attack"
    back = _row(time=1.82)
    lb.step(back, img, [_mob(1140)], 1.82, (0, 0))
    assert back["action"] == "attack"
    assert back["inference"]["evidence"] == "direct"


def test_damage_learning_requires_cast_and_ignores_one_pixel_jitter():
    lb = LocalBattle(*_load_bundle())
    for now, hp in [(1., .8), (1.05, .68), (1.11, .66), (1.24, .25), (1.31, .11)]:
        r = _row(time=now)
        lb.step(r, _bar_img(lb.bars, (1140, 580, hp)), [_mob(1140)], now, (0, 0))
        if now == 1.05:
            lb.sent(r, 1.06)
        samples = [e for e in r["inference"]["feedback_events"] if e.startswith("damage_sample:")]
        assert len(samples) == int(now == 1.24)


def test_damage_window_robust_to_outlier_and_expires_old_samples():
    lb = LocalBattle(*_load_bundle())
    for drop in (.6, .6, float("nan"), -1):
        lb.damage.observe("a", drop)
    assert lb.damage.threshold("a") == .15
    lb.damage.observe("a", .05)
    assert lb.damage.threshold("a") == .4
    for _ in range(12):
        lb.damage.observe("a", .25)
    assert lb.damage.threshold("a") == pytest.approx(.2)


def test_approaching_overlap_preserves_prediction_after_likely_finish():
    lb = LocalBattle(*_load_bundle())
    for _ in range(3):
        lb.damage.observe("fire_boar", .65)
    for now, x in [(1., 1140), (1.05, 1135), (1.24, 1105), (1.4, 1080), (1.61, 1050), (1.68, 1040)]:
        r = _row(time=now)
        lb.step(r, _bar_img(lb.bars, (x, 580, .33)), [_mob(x)], now, (0, 0))
        if now == 1.05:
            lb.sent(r, 1.06)
    missing = _row(time=1.78)
    lb.step(missing, _blank(), [], 1.78, (0, 0))
    assert missing["inference"]["evidence"] == "predicted"
    assert 0 < missing["target_dx"] <= lb.overlap_px
    assert missing["inference"]["target_vel"][0] < 0
