"""Offline regression tests for attack_strategy, AttackRange, and LocalBattle switches."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from src.decision.attack_strategy import (
    ConeAttackRange,
    DirectStrategy,
    RectAttackRange,
    ThrowStrategy,
    create_strategy,
    validate_strategy,
)
from src.decision.loadout import resolve
from src.decision.local_battle import LocalBattle
from src.decision.occlusion_review import OcclusionReview
from src.decision.scene_policy import Policy
from src.decision.stationary import validate_stationary_profile
from src.decision.throw_cone import ThrowCone
from src.decision.throw_policy import ThrowPolicy
from src.decision.v09 import ROOT, command
from src.decision.v112 import trial_profile
from src.decision.v126 import CrowdPolicy
from src.scene.tracker import Settings
from tools import trial_v14


def _base_profile():
    return yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text())


def _load_profile(job="magician", character="shiftgolf", attack_key=None, *, local_cfg=None, reach=None):
    profile = resolve(_base_profile(), job, character, attack_key=attack_key)
    if local_cfg is not None:
        profile["loadout"]["job"]["local_battle"] = deepcopy(local_cfg)
    if reach is not None:
        profile = trial_profile(profile, reach)
    return profile


def _assassin_local_cfg(**overrides):
    cfg = deepcopy(_load_profile("assassin", "assassin_main", "jump+a")["loadout"]["job"]["local_battle"])
    cfg.update(overrides)
    return cfg


def _make_pipe(profile, **kwargs):
    pipe_cls, _, _ = trial_v14.variant()
    pipe = pipe_cls(profile, (500, 600), Mock(waiting=False), executing=False, **kwargs)
    pipe.route = pipe.route_class(pipe.cfg, pipe.v10_cfg, 0.0, 120.0)
    pipe.route.phase, pipe.route.home = "combat", 590
    return pipe


def _mob(x=680, feet=590, w=40, h=40, species="lupin", score=0.9):
    return {"box": [x - w / 2, feet - h, x + w / 2, feet], "species": species, "score": score}


def _row(**overrides):
    row = dict(
        phase="combat",
        position=(500, 600),
        facing="right",
        camera=dict(view="stable", delta=[0, 0]),
        platform=dict(left=200, right=900, x=500, feet=590),
        supply=None,
        travel=False,
        age_ms=10.0,
        process_ms=10.0,
        **command("wait", "empty"),
    )
    row.update(overrides)
    return row


def _draw_bar(image, x, feet, bars, fraction, *, height_offset=85):
    w, h = bars["width"], bars["height"]
    left, top = int(round(x - w / 2)), int(round(feet - height_offset))
    image[top : top + h, left : left + w] = (255, 255, 255)
    image[top + 1 : top + h - 1, left + 1 : left + w - 1] = (20, 20, 20)
    fill_w = max(0, min(w - 4, int(round((w - 4) * fraction))))
    if fill_w > 0:
        image[top + 2 : top + h - 2, left + 2 : left + 2 + fill_w] = (0, 230, 0)
    if fill_w < w - 4:
        image[top + 2 : top + h - 2, left + 2 + fill_w : left + w - 2] = (30, 30, 30)


def test_validate_strategy_compatibility_and_stationary_capability():
    mag = _load_profile("magician", "shiftgolf", None)
    assert validate_strategy(mag) == "direct"
    assert isinstance(create_strategy(mag), DirectStrategy)

    # Legacy jobless profile defaults to direct.
    assert validate_strategy(_base_profile()) == "direct"

    # Throw jobs work across basic, jump_basic, and jump_throw modes.
    for key in ("ctrl", "jump+ctrl", "jump+a"):
        prof = _load_profile("assassin", "assassin_main", key)
        assert validate_strategy(prof) == "throw"
        assert isinstance(create_strategy(prof), ThrowStrategy)

    # Stationary checks throw capability rather than job name string.
    custom_throw = _load_profile("assassin", "assassin_main", "jump+a")
    custom_throw["loadout"]["job"]["job"] = "custom_thrower"
    custom_throw["loadout"]["job"]["attack_strategy"] = "throw"
    assert validate_strategy(custom_throw) == "throw"
    assert validate_stationary_profile(custom_throw)["max_rise_px"] == 220

    # Explicit unknown or incompatible configs are rejected.
    bad_name = deepcopy(mag)
    bad_name["loadout"]["job"]["attack_strategy"] = "melee"
    with pytest.raises(ValueError, match="Unknown attack_strategy"):
        validate_strategy(bad_name)

    direct_with_cone = deepcopy(mag)
    direct_with_cone["loadout"]["job"]["attack_strategy"] = "direct"
    direct_with_cone["loadout"]["job"]["throw_cone"] = custom_throw["loadout"]["job"]["throw_cone"]
    with pytest.raises(ValueError, match="throw_cone"):
        validate_strategy(direct_with_cone)

    for bad_mode in ("jump_basic", "jump_throw"):
        direct_jump = deepcopy(mag)
        direct_jump["loadout"]["attack_mode"] = bad_mode
        with pytest.raises(ValueError, match=bad_mode):
            validate_strategy(direct_jump)

    direct_close = deepcopy(mag)
    direct_close["loadout"]["job"]["close_throw"] = {
        "enabled": True, "max_dx_px": 90, "floor_tolerance_px": 22,
        "min_edge_margin_px": 64, "min_frame_margin_sec": 0.08,
    }
    with pytest.raises(ValueError, match="close_throw"):
        validate_strategy(direct_close)

    direct_review = deepcopy(mag)
    direct_review["loadout"]["job"]["occlusion_review"] = {"enabled": True}
    with pytest.raises(ValueError, match="occlusion_review"):
        validate_strategy(direct_review)

    direct_raw_lb = deepcopy(mag)
    direct_raw_lb["loadout"]["job"]["local_battle"] = {"enabled": True, "horizon_sec": 0.4}
    with pytest.raises(ValueError, match="ThrowPolicy"):
        validate_strategy(direct_raw_lb)

    direct_partial_lb = deepcopy(mag)
    direct_partial_lb["loadout"]["job"]["local_battle"] = _assassin_local_cfg(
        enabled=True, allow_prediction=False, prediction_only=True,
    )
    with pytest.raises(ValueError, match="ThrowPolicy"):
        validate_strategy(direct_partial_lb)

    throw_no_cone = deepcopy(mag)
    throw_no_cone["loadout"]["job"]["attack_strategy"] = "throw"
    with pytest.raises(ValueError, match="throw_cone"):
        validate_strategy(throw_no_cone)

    for bad_flag in (1, 0, "true", None):
        for key in ("allow_prediction", "prediction_only"):
            bad_lb = _load_profile(
                "assassin", "assassin_main", "jump+a",
                local_cfg=_assassin_local_cfg(**{key: bad_flag}),
            )
            with pytest.raises(ValueError, match=key):
                validate_strategy(bad_lb)


def test_real_factory_separates_direct_and_throw_and_drives_range_override():
    mag_pipe = _make_pipe(_load_profile("magician", "shiftgolf", None, reach=220))
    assert type(mag_pipe.policy) is CrowdPolicy
    assert mag_pipe.policy.step.__func__ is CrowdPolicy.step
    assert isinstance(mag_pipe.policy.attack_range, RectAttackRange)
    assert mag_pipe.policy.attack_range.reach == 220.0
    assert mag_pipe.policy.attack_range.deadzone == mag_pipe.policy.cfg.deadzone
    assert mag_pipe.policy.attack_range.max_dx == pytest.approx(220.0 - mag_pipe.policy.cfg.deadzone)
    assert mag_pipe.close_throw is None
    assert mag_pipe.local_battle is None
    assert mag_pipe.occlusion_review is None
    assert "trajectory" not in mag_pipe.cfg
    assert mag_pipe.vertical_padding == 0

    # RectAttackRange genuinely drives direct selection (height_ok) without widening ref bounds.
    mag_pipe.policy.image = np.zeros((796, 1366, 3), dtype=np.uint8)
    in_rect = {"x": 650.0, "feet": 590.0, "center_y": 540.0, "observed": True, "confirmed": True, "height_ok": False, "vx": 0.0}
    too_high = {"x": 600.0, "feet": 590.0, "center_y": 440.0, "observed": True, "confirmed": True, "height_ok": True, "vx": 0.0}
    off_span = {"x": 950.0, "feet": 590.0, "center_y": 560.0, "observed": True, "confirmed": True, "height_ok": False, "vx": 0.0}
    frame = {
        "seq": 1, "captured": 1.0, "registered": True, "view": "stable", "offset": (0, 0),
        "player": {"screen": (500, 600), "state": "still", "velocity": (0, 0)},
        "reference": {"left": 200, "right": 900, "x": 500, "feet": 590},
        "streams": {"s": {"direct": [], "tracks": [], "density": {"platform": {}, "projections": [in_rect, too_high, off_span]}}},
    }
    choice = mag_pipe.policy.step(frame, "s")
    assert choice["eligible"] is True and choice["target_dx"] == pytest.approx(150.0)
    assert in_rect["height_ok"] is False and too_high["height_ok"] is True and off_span["height_ok"] is False

    # visible_side follows RectAttackRange.
    mag_pipe.direct = [_mob(650, 590, h=40, species="good"), _mob(780, 590, h=40, species="far")]
    mag_pipe.policy.confirmed = {(650, 590), (780, 590)}
    row = _row(eligible=True, facing="right", action="attack", reason="direct", side="right")
    mag_pipe.attack_strategy.prioritize(row, 1.0, policy=mag_pipe.policy, direct=mag_pipe.direct, ref=row["platform"])
    assert row["visible_side"] == ["good"]

    # DirectStrategy never runs throw fallback, apex, or close_throw promotion.
    assert mag_pipe.attack_strategy.obstructed_fallback(mag_pipe.policy, row, (0, 0), 1.0) is False
    mag_pipe.attack_strategy.local_apex(mag_pipe.policy, row, mag_pipe.direct, (0, 0))
    assert "throw_mode" not in row
    mag_pipe._promote_close_throw(row, 1.0, lambda: 1.01)
    assert not row.get("close_throw")

    # Throw factory keeps ThrowPolicy, ConeAttackRange (220 rise cap + jump lift), and reach override.
    asn_pipe = _make_pipe(_load_profile("assassin", "assassin_main", "jump+a", reach=260), floor_strategy="same")
    assert isinstance(asn_pipe.policy, ThrowPolicy)
    assert ThrowPolicy.__mro__[:2] == (ThrowPolicy, CrowdPolicy)
    assert isinstance(asn_pipe.policy.attack_range, ConeAttackRange)
    assert not hasattr(asn_pipe.policy.attack_range, "allows_point")
    assert asn_pipe.policy.attack_range.reach == 260.0
    assert asn_pipe.policy.attack_range.max_rise_px == 220.0
    assert asn_pipe.policy.attack_range.jump_lift_px == 12.0
    assert asn_pipe.close_throw is not None
    assert asn_pipe.local_battle is not None
    assert asn_pipe.vertical_padding > 0
    # ThrowPolicy -> CrowdPolicy MRO skips rect height_ok hook and keeps cone targets intact.
    asn_pipe.policy.image = np.zeros((796, 1366, 3), dtype=np.uint8)
    t_mob = _mob(650, 590, w=40, h=40, species="orange_mushroom")
    t_proj = {"x": 650.0, "feet": 590.0, "center_y": 570.0, "observed": True, "confirmed": True, "height_ok": False, "vx": 0.0}
    t_frame = {
        "seq": 1, "captured": 1.0, "registered": True, "view": "stable", "offset": (0, 0),
        "player": {"screen": (500, 600), "state": "still", "velocity": (0, 0)},
        "reference": {"left": 200, "right": 900, "x": 500, "feet": 590},
        "streams": {"s": {"direct": [t_mob], "tracks": [], "density": {"platform": {}, "projections": [t_proj]}}},
    }
    t_choice = asn_pipe.policy.step(t_frame, "s")
    assert t_choice["eligible"] is True and t_choice["target_dx"] == pytest.approx(150.0)
    assert t_proj["height_ok"] is False


def test_direct_prediction_only_via_real_factory(monkeypatch):
    local_cfg = _assassin_local_cfg(enabled=True, allow_prediction=True, prediction_only=True)
    pipe = _make_pipe(_load_profile("magician", "shiftgolf", None, local_cfg=local_cfg))
    assert isinstance(pipe.local_battle, LocalBattle)
    assert pipe.local_battle.prediction_only is True
    assert pipe.occlusion_review is None

    lb = pipe.local_battle
    # Two direct observations build a confirmed track without overriding direct combat.
    r1 = _row()
    lb.step(r1, None, [_mob(680, 590)], 1.00, (0, 0))
    assert r1["action"] == "wait" and r1["reason"] == "empty"
    r2 = _row(action="attack", reason="direct", eligible=True, side="right", target_dx=180.0, target_species="lupin")
    lb.step(r2, None, [_mob(680, 590)], 1.06, (0, 0))
    assert r2["reason"] == "direct" and r2["inference"]["decision_source"] == "existing_direct"

    # Flicker on same confirmed platform with confirmed pose/facing -> stationary prediction shot.
    r3 = _row(action="right", reason="explore", side="right")
    lb.step(r3, None, [], 1.12, (0, 0))
    assert r3["action"] == "attack" and r3["reason"] == "local_attack"
    assert r3["stationary"] is True and r3["inference"]["evidence"] == "predicted"
    lb.sent(r3, 1.14)

    # Once predicted shot budget is spent, never hold or redirect patrol.
    r4 = _row(action="right", reason="explore", side="right")
    lb.step(r4, None, [], 1.20, (0, 0))
    assert r4["action"] == "right" and r4["reason"] == "explore"
    assert "predicted_limit" in r4["inference"]["invalidations"]

    # Never turn, fire cross-floor, off-platform, without platform/position, or on uncertain camera.
    lb._reset_state()
    for t in (2.00, 2.06):
        lb.step(_row(), None, [_mob(680, 590)], t, (0, 0))
    for idx, (bad, expected_reason) in enumerate((
        (dict(facing="left"), "prediction_only"),
        (dict(platform=None), "no_platform"),
        (dict(position=None), "no_position"),
        (dict(camera=dict(view="uncertain")), "camera_uncertain"),
        (dict(platform=dict(left=200, right=620, x=500, feet=590)), "prediction_only"),
        (dict(supply="potion_hp"), "supply_priority"),
        (dict(travel=True), "travel_active"),
    )):
        rb = _row(action="right", reason="explore", side="right", **bad)
        lb.step(rb, None, [], 2.12 + idx * 0.02, (0, 0))
        assert rb["action"] == "right" and rb["reason"] == "explore"
        assert rb["inference"]["reject_reason"] == expected_reason
        assert rb["inference"]["reset_reason"] is None

    # Cross-floor track is rejected even with ThrowStrategy when prediction_only=True.
    t_cfg = _assassin_local_cfg(enabled=True, allow_prediction=True, prediction_only=True)
    asn_pipe = _make_pipe(_load_profile("assassin", "assassin_main", "jump+a", local_cfg=t_cfg))
    for t in (3.00, 3.06):
        asn_pipe.local_battle.step(_row(), None, [_mob(820, 490)], t, (0, 0))
    r_upper = _row(action="wait", reason="empty")
    asn_pipe.local_battle.step(r_upper, None, [], 3.12, (0, 0))
    assert r_upper["action"] == "wait" and r_upper["reason"] == "empty"

    # DirectStrategy never reacquires nameplate on camera_recovery.
    locate_spy = Mock(side_effect=AssertionError("locate must not run for direct prediction_only"))
    monkeypatch.setattr(trial_v14, "locate", locate_spy)
    pipe.direct = []
    pipe.scene.pending_since = 4.0
    unc = _row(position=None, facing=None, platform=None, camera=dict(view="uncertain"),
               **command("pause", "camera_recovery"))
    pipe._step_local_battle(np.zeros((796, 1366, 3), dtype=np.uint8), unc, 4.0, lambda: 4.01)
    locate_spy.assert_not_called()
    assert unc["local_reacquired"] is False and unc["action"] == "pause"


def test_allow_prediction_false_keeps_direct_and_bar_and_legacy_cone_stub():
    local_cfg = _assassin_local_cfg(enabled=True, allow_prediction=False, prediction_only=False)
    pipe = _make_pipe(_load_profile("assassin", "assassin_main", "jump+a", local_cfg=local_cfg))
    lb = pipe.local_battle
    bars = pipe.policy.bars
    img_full = np.zeros((700, 1200, 3), dtype=np.uint8)
    _draw_bar(img_full, 680, 590, bars, 0.80)

    lb.step(_row(platform=None, action="pause", reason="await_support"), img_full, [_mob(680, 590)], 1.00, (0, 0))
    r2 = _row(platform=None, action="pause", reason="await_support")
    lb.step(r2, img_full, [_mob(680, 590)], 1.06, (0, 0))
    assert r2["action"] == "attack" and r2["inference"]["evidence"] == "direct"
    lb.sent(r2, 1.08)

    # Pure dropout without bar drop -> prediction_disabled, no attack.
    r3 = _row(platform=None, action="pause", reason="await_support")
    lb.step(r3, img_full, [], 1.12, (0, 0))
    assert r3["action"] == "pause" and "prediction_disabled" in r3["inference"]["invalidations"]

    # Measured bar drop still authorizes chase.
    img_hit = np.zeros((700, 1200, 3), dtype=np.uint8)
    _draw_bar(img_hit, 682, 590, bars, 0.50)
    r4 = _row(platform=None, action="pause", reason="await_support")
    lb.step(r4, img_hit, [], 1.18, (0, 0))
    assert r4["action"] == "attack" and r4["inference"]["evidence"] == "bar"

    # Legacy SimpleNamespace stub with only policy.cone stays supported.
    prof = _load_profile("assassin", "assassin_main", "jump+a")
    tracker = Settings(**prof["vision"]["detection"]["scene"])
    cfg = Policy(0.7, 3.0, 0.24, tracker.max_gap_sec, 400.0, 64.0, 42.0)
    stub = SimpleNamespace(cfg=cfg, cone=ThrowCone(prof["loadout"]["job"]["throw_cone"]), origin_offset=44.0, bars=bars)
    stub_lb = LocalBattle(tracker, _assassin_local_cfg(), stub, 0.8, bars)
    assert isinstance(stub_lb._attack_range(), ConeAttackRange)


def test_occlusion_review_enforces_deadzone_margin_via_attack_range():
    prof = _load_profile("assassin", "assassin_main", "jump+a")
    pipe = _make_pipe(prof)
    review_cfg = dict(candidate_limit=2, budget_ms=14, pad_px=60, match_px=58, max_gap_sec=0.28, clear_sec=1.25)
    probe = Mock()
    review = OcclusionReview(review_cfg, probe, pipe.policy, 22.0)

    # dx = 399 is inside raw reach (400) but outside reach - deadzone (397) -> must NOT confirm.
    probe.match_occluded.return_value = [dict(species="fire_boar", raw_score=0.98, box=[879, 550, 919, 590])]
    for at in (1.0, 1.1):
        row = _row(time=at, inference={})
        review.step(row, np.zeros((796, 1366, 3), dtype=np.uint8), at, (0, 0), lambda: at + 0.01)
        assert row["action"] != "attack"

    # dx = 360 is inside reach - deadzone -> confirms on second frame.
    review.last = None
    probe.match_occluded.return_value = [dict(species="fire_boar", raw_score=0.98, box=[840, 550, 880, 590])]
    for at in (2.0, 2.1):
        row = _row(time=at, inference={})
        review.step(row, np.zeros((796, 1366, 3), dtype=np.uint8), at, (0, 0), lambda: at + 0.01)
    assert row["action"] == "attack" and row["inference"]["evidence"] == "occluded"
