"""Narrow wire types shared by the worker, local reader and offline replay.

Do not serialize raw journal rows, configuration, exceptions or arbitrary strings.
When a producer adds a new code it is displayed as unknown until reviewed here.
"""
from __future__ import annotations

import math
import re
from typing import Any

from src.decision.player_evidence import EVIDENCE_CODES
from src.decision.position_fusion import STATES as POSITION_STATES, SOURCES, LOCATED
from src.decision.session_recovery import TRANSIENT
from .metrics import STAGES

SCHEMA = 1
RUN_ID = re.compile(r"[a-f0-9]{32}")
VERSION = re.compile(r"[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}")
PROFILES = frozenset(("mscw", "mscw_classic", "mscw_modern", "classic_cn"))
MODES = frozenset(("patrol", "stationary", "classic", "manual"))
BACKENDS = frozenset(("MSS", "PrintWindow", "ScreenCaptureKit", "Quartz", "mss", "sck"))
STATES = frozenset(("starting", "await_focus", "bounds", "warmup", "running", "waiting", "stopping", "stopped"))
EVENTS = STATES | frozenset("""
    late_scan scan_recovered supply_discarded supply_cooldown potion_hp potion_mp discarded settings_applied
    await_fresh position_lost position_recovered manual macro_feedback assist observation_gap resumed
    warning frame_rejected health health_unreadable health_low health_recovered supply_requested
    health_falling supply_blocked supply_no_rise supply_stock_used supply_stock_unchanged
""".split())
TOKENS = EVENTS | TRANSIENT | frozenset("""
    identity_mismatch atlas_conflict unknown left right up down back front idle hold_left hold_right hold_up hold_down
    attack jump jump_only jump_attack jump_throw jump_basic high low basic direct predicted predicted_melee
    jump_left jump_right grab face_left face_right turn_left turn_right dry_face_left dry_face_right
    dry_attack dry_left dry_right dry_potion_hp dry_potion_mp dry_wait wait move stop pause
    manual auto stationary patrol combat explore observe reset depart switch drop return ledge
    warning_startup confirm_start unconfirmed approach explore aligned grace cooldown
    position_recovery face_unconfirmed camera_recovery minimap_recovery await_support terrain_uncertain
    await_apex_target confirm_crowd_side confirm_direction local_attack local_hold
    recheck_target await_spawn edge_guard edge paired_confirm paired_supply head_only
    macro_normal macro_high buff_haste buff_booster buff_recovery buff_wait_attack
    buff_wait_ready buff_wait buff_holy_symbol pet_food pet_food_recovery loot loot_pick
    stationary_loot_pick await_landing waiting blocked out_of_bounds bounds_required
    stale_frame stale_result stale_capture stale_window stalled expired interlock error
    cancelled global_stop hotkey focus health lie_detector appearance_alert human_required
    deadline completed closed finished manual paused worker_error decision_error
    pipeline_error startup_error startup_failed capture_gap decision_gap capture
    clock stuck lost map_review map_changed hold_expired frame_too_old failed
    attack_cooldown potion_hp_cooldown potion_mp_cooldown potion_hp_unconfigured
    potion_mp_unconfigured wait_ocr superseded no_target no_player no_window
    invalid_action unsupported unreachable path_blocked target_changed reposition
    consumed depleted stock_empty potion_depleted no_potions hp_empty mp_empty
    macro_disabled trigger_released physical_key armed_reset pressed ready rejected safety
    focus_lost active inactive armed assisted grab_rope low_hp low_mp near_edge
    same paired stable shift falling climbing climbing_rope on_rope recovery lost_player
    nameplate appearance minimap tracked confirmed missing conflict stationary_wait
    lost_position invalid_frame cooldown_wait safety_stop warning_alert
    patrol_disabled invalid_time time_went_backwards bounds_missing bounds_invalid
    marker_missing marker_ambiguous canvas_missing sample_invalid title_missing height_mismatch outside_left outside_right
    return_inner_left return_inner_right patrol_left patrol_right bound_left bound_right
    route_invalid position_invalid outside_inner_left outside_inner_right target_face
    target_attack restore_hp restore_mp player_missing timed_attack tap_busy guard_error
    input_error window_identity actuator_error config read_only macro_flag_missing
    macro_unsupported enabled fired ok buff_lockout not_armed unfocused frame_stale
    window_not_unique verifying_frame capture_none warning_ocr_pending
    hp_potion_depleted mp_potion_depleted stale_intent unconfirmed_map invalid_position
    plate_lost position_timeout minimap_lost camera_lost hang_timeout focus_changed
    low_health input_failure inactive_window map_identity_failed bounds_return buff_wait_ground
    stationary_return stationary_return_settling return_left return_right bounds_return_wait
    exploration_stalled patrol_bounds_map_mismatch patrol_bounds_lost home_return_too_far
    plate_pending occluded partial inferred none turn attack_idle support buff
    climb descend rope_jump dry_climb dry_descend dry_rope_jump rope_jump_cooldown
    transfer_timeout transfer_off_rope transfer_align transfer_settle transfer_mount
    transfer_down transfer_up transfer_landing transfer_arrived transfer_reversed
    dry_pet_food dry_loot buff_1 buff_2 dry_buff_1 dry_buff_2 timed_buff pet_hungry visible_drop
    predicted_attack manual_jump_attack manual_jump_delay manual_jump jump_low jump_high macro_expired
    stationary_confirm stationary_origin_outside stationary_drift stationary_settle stationary_return_timeout
""".split())
RETURN_CODES = frozenset("""
    initializing confirming first_sample camera_unstable player_unstable at_origin attack_priority
    returning returned settling supply_active feed_active loot_active loot_timeout_handover
    invalid_time timeout capture_gap frame_size no_plate head_only hanging face_unconfirmed
    camera_uncertain camera_shift terrain_uncertain anchor_mismatch anchor_invalid anchor_invalid_dx
    layer_changed minimap_lost map_changed no_support origin_disconnected span_edge too_far
    no_progress max_attempts abandoned no_recent_hit cooldown hp_unavailable occlusion_timeout
""".split())
TERRAIN_CODES = frozenset("""
    ok minimap_lost terrain_title terrain_disagreement terrain_texture terrain_ambiguous
    map_changed map_mismatch invalid_viewport viewport_changed outside_canvas invalid_sample
    low_confidence insufficient_overlap ambiguous low_texture inconsistent_terrain
    ambiguous_translation insufficient_texture
""".split())
PATROL_STATES = frozenset("""
    inside outside_left outside_right exceeded_left exceeded_right off_layer lost
    map_mismatch map_review terrain_uncertain deadline
""".split())
TIMING_KEYS = STAGES | frozenset("""
    limit_ms capture_gap_ms decision_gap_ms startup_ms warmup_ms first_frame_ms skipped load_level
""".split())
DETAIL_TIMES = frozenset("""
    capture_ms wait_ms handoff_ms decision_work_ms check_age_ms decision_age_ms dispatch_ms
    return_ms return_ground_ms
    apply_ms detect_ms support_ms capture_gap_ms decision_gap_ms limit_ms supply_ms load_level
    supply_check_age_ms stock_ms supply_to_decision_ms supply_dispatch_age_ms supply_press_age_ms
    supply_yield_ms publish_ms settings_notify_ms
""".split())
ROW_NUMBERS = frozenset("""
    frame hp mp mobs decision_ms post_scan_ms age_ms queue_ms frame_age_ms
    process_ms warning_ms detect_ms stock_hp stock_mp hp_pct mp_pct hp_before mp_before
    return_priority_px return_attempts
""".split())
ROW_TIMES = frozenset("""
    time decided execute_at execute_done press_time jump_press_time attack_press_time supply_press_time
""".split())
ROW_CODES = frozenset(("action", "reason", "phase", "side", "sent", "supply", "facing",
                       "status", "throw_mode", "source", "target_evidence"))
ROW_FLAGS = frozenset(("eligible", "focused", "stationary", "travel", "has_target", "has_position",
                       "attack_pressed", "jump_pressed", "one_shot", "skip_aligned_turn"))
POINTS = frozenset(("position", "minimap"))


def number(value: Any, *, low: float = 0, high: float = 1e15):
    if type(value) in (float, int) and low <= value <= high and math.isfinite(value):
        return value
    return None


def code(value, allowed=TOKENS):
    return value if type(value) is str and value in allowed else "unknown"


def clean_timing(values, *, detail=False):
    if not isinstance(values, dict):
        return {}
    allowed = DETAIL_TIMES if detail else TIMING_KEYS
    timing = {k: v for k, v in values.items() if k in allowed and number(v) is not None}
    if "backend" in values:
        timing["backend"] = code(values["backend"], BACKENDS)
    return timing


def _player_evidence(value):
    """No raw glyphs, names, map text or image crops are part of this projection."""
    result = {k: code(value[k], allowed) for k, allowed in EVIDENCE_CODES.items() if k in value}
    for key in ("fresh_plate", "recovery_blocked"):
        if type(value.get(key)) is bool:
            result[key] = value[key]
    for key, high in (("prior_plate_ms", 1e15), ("plate_score", 1)):
        if number(value.get(key), high=high) is not None:
            result[key] = value[key]
    count = value.get("confirmations")
    if type(count) is int and 0 < count < 2**31:
        result["confirmations"] = count
    return result


def _localization(value):
    result = dict(state=code(value.get("state"), POSITION_STATES), source=code(value.get("source"), SOURCES))
    for key in ("measured_map", "measured_screen"):
        if type(value.get(key)) is bool:
            result[key] = value[key]
    if number(value.get("anchor_ms")) is not None:
        result["anchor_ms"] = value["anchor_ms"]
    for key in ("screen", "minimap"):
        xy = value.get(key)
        if (isinstance(xy, (tuple, list)) and len(xy) == 2
                and all(number(x, low=-1e6, high=1e6) is not None for x in xy)):
            result[key] = list(xy)
    return result


def _terrain(value):
    # Omit map IDs, title images, map names and any raw matching inputs.
    result = {}
    if "reason" in value:
        result["reason"] = code(value["reason"], TERRAIN_CODES)
    if number(value.get("shift_x"), low=-1e6, high=1e6) is not None:
        result["shift_x"] = value["shift_x"]
    if value.get("detail_retry") in ("pending", "confirmed"):
        result["detail_retry"] = value["detail_retry"]
    if value.get("deadline_source") in ("patrol_bounds", "position_fusion", "bounds_recovery"):
        result["deadline_source"] = value["deadline_source"]
    if value.get("review_reject") == "local_support":
        result["review_reject"] = "local_support"
    for key in ("confidence", "detail_confidence", "overlap", "separation", "detail_separation",
                "timeout_sec", "retry_remaining_sec"):
        limit = 3600 if key.endswith("_sec") else (2 if key.endswith("separation") else 1)
        if number(value.get(key), high=limit) is not None:
            result[key] = value[key]
    return result


_CASTS = frozenset(("ground", "low", "high"))
_CHOICE_CODES = {
    "mode": ("shadow", "adaptive"), "baseline": _CASTS,
    "proposed": _CASTS | {"skip"}, "selected": _CASTS | {"skip"},
    "pressed": ("none", "attack", "jump_only", "jump_attack"),
    "reason": frozenset(("terrain_high", "knockback", "unconfirmed", "boundary", "no_floor", "no_track",
                         "incomplete", "predicted_melee", "prediction", "melee_risk", "keep_cast",
                         "support", "ground_path", "clear_lane")),
}


def _throw_choice(value):
    data = {k: code(value[k], allowed) for k, allowed in _CHOICE_CODES.items() if k in value}
    for k in ("horizon_ms", "actual_ms", "melee_gap_px", "nearest_id", "dx_px", "width_px",
              "closing_px_s", "expected_dx_px", "expected_gap_px"):
        if number(value.get(k), low=-1e6, high=1e9) is not None:
            data[k] = value[k]
    for key in ("calibrated", "observed"):
        if type(value.get(key)) is bool:
            data[key] = value[key]
    return data


def clean_row(row, *, internal=False, detail=False):
    """Project scalars only. Cross-process timestamps stay in the publisher."""
    if not isinstance(row, dict):
        return {}
    result = {}
    for key, value in row.items():
        if value is None:
            continue
        if key in ROW_NUMBERS or (internal and key in ROW_TIMES):
            if number(value, high=100 if key in ("hp", "mp") else 1e15) is not None:
                result[key] = value
        elif key in ROW_FLAGS and type(value) is bool:
            result[key] = value
        elif internal and key == "supply_pressed" and value in ("potion_hp", "potion_mp"):
            result[key] = value
        elif key in ROW_CODES:
            result[key] = code(value)
        elif key in POINTS and isinstance(value, (tuple, list)) and len(value) == 2:
            if all(number(p, low=-1e6, high=1e6) is not None for p in value):
                result[key] = list(value)
        elif key == "timing":
            result[key] = clean_timing(value, detail=detail)
        elif key == "player_evidence" and isinstance(value, dict):
            result[key] = _player_evidence(value)
        elif key == "throw_choice" and isinstance(value, dict):
            result[key] = _throw_choice(value)
        elif key == "marked_check" and isinstance(value, dict):
            result[key] = {k: value[k] for k in ("remaining_ms", "required_ms")
                           if number(value.get(k), low=-1e6, high=1e6) is not None}
            result[key]["result"] = code(value.get("result"), ("frame_margin", "authorized", "not_authorized"))
        elif key == "cast_mode":
            result[key] = code(value, _CASTS)
        elif key == "ground_path":
            result[key] = code(value, ("unknown", "blocked", "cone", "clear"))
        elif key == "localization" and isinstance(value, dict):
            result[key] = _localization(value)
        elif key in ("target_dx", "target_dy", "return_dx") and number(value, low=-1e6, high=1e6) is not None:
            result[key] = value
        elif key in ("return_status", "return_cause"):
            result[key] = code(value, RETURN_CODES)
        elif key == "minimap_terrain" and isinstance(value, dict):
            result[key] = _terrain(value)
        elif key == "patrol_state":
            result[key] = code(value, PATROL_STATES)
        elif key == "inference" and isinstance(value, dict) and "evidence" in value:
            result["target_evidence"] = code(value["evidence"])
        elif key == "patrol_bounds" and isinstance(value, dict):
            if "state" in value:
                result["patrol_state"] = code(value["state"], PATROL_STATES)
            point = value.get("xy")
            if ("minimap" not in row and isinstance(point, (list, tuple)) and len(point) == 2
                    and all(number(p, low=-1e6, high=1e6) is not None for p in point)):
                result["minimap"] = list(point)
        elif key == "backend":
            result[key] = code(value, BACKENDS)
        elif key == "target_species":
            result["has_target"] = bool(value)
        elif key == "stock" and isinstance(value, dict):
            for resource in ("hp", "mp"):
                if number(value.get(resource)) is not None:
                    result["stock_" + resource] = value[resource]
    if "localization" in result:
        result["has_position"] = result["localization"]["state"] in LOCATED
    if internal:
        for what in ("jump", "attack"):
            if what + "_press_time" in result:
                result[what + "_pressed"] = True
    return result
