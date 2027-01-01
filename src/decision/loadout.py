"""Per-run job and avatar calibration for patrol trials, independent of global config."""
from copy import deepcopy
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re
import random

from src.core.paths import asset_path
from src.core.player_samples import local_id, read_portrait
import cv2
import yaml

from src.core.image_io import read_image
from src.core.game_profiles import layout_avatar
from src.decision.attack_strategy import strategy_name
from src.decision.patrol_options import battle_settings
from src.decision.throw_cone import ThrowCone

ROOT = Path(__file__).resolve().parents[2]
EXIT_STRATEGIES = frozenset(("release", "dark_sight"))
_LEGACY_BINDING_KEYS = ("exit_hide", "jump_combo", "timed_buffs", "pet_food")
_INPUT_TIMING_KEYS = ("turn_sec", "attack_hold_sec", "move_sec")
_JUMP_MODES = frozenset(("jump_throw", "jump_basic"))


def _id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
        raise ValueError(f"Invalid loadout ID: {value!r}")
    return value


def _read(path, name):
    if not path.is_file():
        raise ValueError(f"Missing loadout: {path}")
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or data.get("profile") != name:
        raise ValueError(f"Wrong profile in {path}")
    return data


def profile_templates(name):
    return asset_path("assets/templates/profiles", project_root=ROOT) / _id(name)


def avatar_dir(name, character):
    if local_id(character):
        return read_portrait(_id(name), character).directory
    return profile_templates(name) / "characters" / _id(character)


def with_identity_job(profile, identity_job):
    """Keep an explicit, per-run HUD job separate from the requested skill preset."""
    if identity_job is None:
        return profile
    allowed = profile["vision"]["player_identity"].get("local_calibration", {}).get("jobs", ())
    if _id(identity_job) not in allowed:
        raise ValueError("Unknown character job for this profile")
    return dict(profile, _identity_job=identity_job)


def _local_preset(defaults, job):
    return job in defaults.get("direct_preset", {}).get("jobs", ())


def _skill_avatar(base, name, defaults, job):
    preset = _id(defaults["default_characters"].get(job))
    if _local_preset(defaults, job):
        shared = defaults["direct_preset"]
        return dict(profile=name, character=preset, job=job, status="provisional",
                    keybindings=deepcopy(shared["keybindings"]), supply=dict(shared["supply"]), casts={})
    data = _read(base / "characters" / f"{preset}.yaml", name)
    if data.get("character") != preset or data.get("job") != job:
        raise ValueError("Wrong character preset")
    return data


def _personal_avatar(profile, character, job, defaults, base):
    # Only the static, profile-authorized job preset can provide skill and
    # binding data. Local manifests provide measured identity/pose pixels only.
    name = profile["profile_name"]
    portrait = read_portrait(name, character)
    actual = portrait.album.job
    calibration = profile.get("vision", {}).get("player_identity", {}).get("local_calibration", {})
    if actual not in calibration.get("jobs", ()) or profile.get("_identity_job", job or actual) != actual:
        raise ValueError("Local character/job mismatch")
    data = _skill_avatar(base, name, defaults, job or actual)
    if (job and job != actual) or _local_preset(defaults, job or actual):
        data.update(job=actual, cast_region=calibration["search_box"])
        back = calibration["pose_boxes"]["back"]
        data["back_visible_rows"] = back[3] - back[1]
    data.update(character=character, pose_region=calibration["search_box"],
                poses_ready=portrait.complete, sample_revision=portrait.directory.name)
    # Never use an old avatar's partial head, face or pose to authorize an action.
    for key in ("head_recovery", "face_crop", "pose_front_fraction", "plate_side"):
        data.pop(key, None)
    head = calibration.get("head_anchor", {})
    if portrait.complete and actual in head.get("jobs", ()):
        # The personal crops and the preset have different origins. Derive
        # this one from the recorded pose boxes in the same calibration.
        boxes = calibration["pose_boxes"]
        x, y, right, bottom = boxes["left"]
        l, t, r, b = head["crop"]
        if (boxes["left"] != boxes["right"] or not (0 <= l < r <= right-x and 0 <= t < b <= bottom-y)
                or not (0 < head["score"] <= 1 and 0 < head["margin"] <= 1)):
            raise ValueError("Invalid personal head search area")
        data["head_recovery"] = dict(crop=head["crop"], origin=[x+l, y+t], score=head["score"],
                                     margin=head["margin"], anchor_only=True)
    if data.get("pet_food"):
        shared = profile["vision"].get("pet_food", {}).get("template")
        if shared:
            data["pet_food"]["template"] = shared
        else:
            data.pop("pet_food")
    return data, portrait


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def sample_jump_delay_ms(combo):
    """Draw once per jump, favoring the configured center over the extremes."""
    center = combo["delay_ms"]
    jitter = combo.get("delay_jitter_ms", 0)
    return random.triangular(center - jitter, center + jitter, center) if jitter else center


def select_attack(bindings, avatar, skill, attack_key=None):
    """Resolve a logical trigger for this run without emitting the trigger itself."""
    raw = avatar["keybindings"]
    modes = {bindings["attack"]: "skill"}
    for field, mode in (("basic_attack", "basic"), ("jump_throw_trigger", "jump_throw")):
        if field not in raw:
            continue
        value = raw[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing binding: {field}")
        key = value.strip().lower()
        if key in modes or key in [bindings[k] for k in ("left", "right", "up", "down", "jump", "potion_hp", "potion_mp")]:
            raise ValueError(f"Conflicting binding: {field}")
        modes[key] = mode
    bindings.pop("jump_combo", None)
    trigger = attack_key if attack_key is not None else avatar.get("attack_key", bindings["attack"])
    trigger = trigger.strip().lower() if isinstance(trigger, str) else ""
    jump = trigger.startswith("jump+")
    trigger = trigger.removeprefix("jump+")
    if trigger not in modes:
        raise ValueError(f"Unsupported attack key: {trigger}")
    mode = modes[trigger]
    if mode == "basic":
        bindings["attack"] = trigger
    if jump or mode == "jump_throw":
        mode = "jump_basic" if mode == "basic" else "jump_throw"
        combo = skill.get("jump_combo")
        if not isinstance(combo, dict) or not all(
            _number(combo.get(k)) and 0 < combo[k] <= 200 for k in ("delay_ms", "hold_ms")
        ):
            raise ValueError("Invalid jump combo timing")
        jitter = combo.get("delay_jitter_ms", 0)
        if (not _number(jitter) or not 0 <= jitter < combo["delay_ms"]
                or combo["delay_ms"] + jitter > 200):
            raise ValueError("Invalid jump delay jitter")
        bindings["jump_combo"] = dict(combo)
    return mode


def timed_buffs(skill, avatar, reserved):
    plan = skill.get("timed_buffs")
    if plan is None:
        return None
    keys = avatar.get("buff_keys")
    if not isinstance(plan, dict) or not isinstance(keys, dict):
        raise ValueError("Missing timed buff settings or keys")
    intervals = plan.get("intervals_sec")
    if not isinstance(intervals, dict) or not intervals or intervals.keys() != keys.keys():
        raise ValueError("Timed buffs must each have a binding")
    locks = [plan.get(k) for k in ("after_attack_sec", "after_buff_sec")]
    if not all(_number(v) and v > 0 for v in [*locks, *intervals.values()]):
        raise ValueError("Invalid buff timing")
    if min(intervals.values()) <= len(intervals) * locks[1]:
        raise ValueError("Buff cycle leaves no time for attacks")
    used = set(reserved)
    bound = {}
    for name, key in keys.items():
        if not isinstance(key, str) or not key.strip() or key.strip().lower() in used:
            raise ValueError(f"Invalid or conflicting buff key: {name}")
        bound[name] = key.strip().lower()
        used.add(bound[name])
    return dict(plan, keys=bound)


def exit_hide(avatar, reserved):
    plan = avatar.get("exit_hide")
    if plan is None:
        return None
    if not isinstance(plan, dict):
        raise ValueError("Invalid exit_hide settings")
    raw_key = plan.get("key")
    key = raw_key.strip().lower() if isinstance(raw_key, str) else ""
    if not key or key in reserved:
        raise ValueError("Invalid or conflicting exit_hide key")
    bounds = {
        "after_attack_sec": (0, 3.0, True),
        "settle_sec": (0, 1.0, True),
        "poll_sec": (0, 0.25, False),
        "press_sec": (0, 0.3, False),
        "max_frame_age_sec": (0, 1.0, False),
    }
    parsed = {"key": key}
    for name, (low, high, allow_zero) in bounds.items():
        value = plan.get(name)
        valid = _number(value) and (low <= value <= high if allow_zero else low < value <= high)
        if not valid:
            raise ValueError(f"Invalid exit_hide setting: {name}")
        parsed[name] = float(value)
    if parsed["settle_sec"] > parsed["after_attack_sec"]:
        raise ValueError("Invalid exit_hide setting: settle_sec exceeds after_attack_sec")
    return parsed


def _manual_trigger_key(raw, field, reserved):
    value = raw.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing binding: {field}")
    key = value.strip().lower()
    if key in reserved:
        raise ValueError(f"Conflicting binding: {field}")
    return key


def _max_age_sec(profile):
    nav = profile.get("navigation") if isinstance(profile, dict) else None
    local = nav.get("local_target") if isinstance(nav, dict) else None
    value = local.get("max_age_sec") if isinstance(local, dict) else None
    if not _number(value) or value <= 0:
        raise ValueError("Invalid navigation.local_target.max_age_sec")
    return float(value)


def _validate_input_timing(timing, max_age_sec):
    if not isinstance(timing, dict) or set(timing) != set(_INPUT_TIMING_KEYS):
        raise ValueError("Invalid input_timing settings")
    parsed = {}
    for field in _INPUT_TIMING_KEYS:
        value = timing.get(field)
        if not _number(value) or value <= 0:
            raise ValueError(f"Invalid input_timing setting: {field}")
        parsed[field] = float(value)
    if not (parsed["turn_sec"] <= parsed["attack_hold_sec"] <= parsed["move_sec"]):
        raise ValueError("Invalid input_timing order")
    if parsed["move_sec"] >= max_age_sec:
        raise ValueError("Invalid input_timing: move_sec must be strictly less than navigation.local_target.max_age_sec")
    return parsed


def input_timing(profile, base):
    """Return an independent humanizer dict with per-job pulse overrides if configured."""
    if not isinstance(base, dict):
        raise ValueError("Invalid humanizer timing base")
    timing = deepcopy(base)
    loadout = profile.get("loadout") if isinstance(profile, dict) else None
    job = loadout.get("job") if isinstance(loadout, dict) else None
    if not isinstance(job, dict) or "input_timing" not in job:
        return timing
    parsed = _validate_input_timing(job["input_timing"], _max_age_sec(profile))
    timing["down_time_min"] = parsed["turn_sec"]
    timing["down_time_mean"] = parsed["attack_hold_sec"]
    timing["down_time_max"] = parsed["move_sec"]
    return timing


def _strategies(skill):
    attack = strategy_name(skill)
    if "exit_strategy" in skill:
        exit_kind = skill["exit_strategy"]
        if not isinstance(exit_kind, str) or exit_kind not in EXIT_STRATEGIES:
            raise ValueError(f"Invalid exit_strategy: {exit_kind!r}")
    else:
        exit_kind = "release"
    return attack, exit_kind


def _validate_exit_hide_icon(profile, name):
    vision = profile.get("vision")
    icon = vision.get("exit_hide_icon") if isinstance(vision, dict) else None
    if not isinstance(icon, dict):
        raise ValueError("Missing vision.exit_hide_icon calibration")
    raw_tpl = icon.get("template")
    if not isinstance(raw_tpl, str) or not raw_tpl or raw_tpl != raw_tpl.strip():
        raise ValueError("Invalid exit_hide_icon template path")
    rel = Path(raw_tpl)
    if rel.is_absolute():
        raise ValueError("exit_hide_icon template must be profile-relative")
    profile_assets = (asset_path("assets/templates/profiles", project_root=ROOT) / name).resolve()
    path = asset_path(rel, project_root=ROOT).resolve()
    if not path.is_relative_to(profile_assets):
        raise ValueError(f"exit_hide_icon template does not belong to profile {name}")
    frame_size = icon.get("frame_size")
    if (not isinstance(frame_size, (list, tuple)) or len(frame_size) != 2
            or not all(type(v) is int and v > 0 for v in frame_size)):
        raise ValueError("Invalid exit_hide_icon frame_size")
    detection = vision.get("detection") if isinstance(vision, dict) else None
    appearance = detection.get("mob_appearance") if isinstance(detection, dict) else None
    expected_size = appearance.get("frame_size") if isinstance(appearance, dict) else None
    if isinstance(expected_size, (list, tuple)) and list(frame_size) != list(expected_size):
        raise ValueError("exit_hide_icon frame_size mismatches profile capture size")
    for field, low in (("top", 0), ("right", 0), ("stride", 1), ("slots", 1)):
        val = icon.get(field)
        if type(val) is not int or val < low:
            raise ValueError(f"Invalid exit_hide_icon setting: {field}")
    score, uncertain = icon.get("score"), icon.get("uncertain")
    if not (_number(score) and _number(uncertain) and 0 < uncertain < score <= 1):
        raise ValueError("Invalid exit_hide_icon score thresholds")
    for field in ("verify_sec", "potion_wait_sec"):
        val = icon.get(field)
        if not _number(val) or val <= 0:
            raise ValueError(f"Invalid exit_hide_icon setting: {field}")
    if not path.is_file():
        raise ValueError(f"Missing exit_hide_icon template: {path}")
    tpl_img = read_image(path)
    if tpl_img is None or not tpl_img.std():
        raise ValueError(f"Invalid exit_hide_icon template: {path}")
    th, tw = tpl_img.shape[:2]
    fw, fh = frame_size
    last_start = fw - icon["right"] - (icon["slots"] - 1) * icon["stride"] - tw
    if tw <= 0 or th <= 0 or icon["top"] + th > fh or last_start < 0:
        raise ValueError("exit_hide_icon template does not fit calibrated slots")
    return icon


def _exit_reserved(bindings, avatar):
    raw_keys = avatar.get("keybindings")
    if not isinstance(raw_keys, dict):
        return None
    reserved = set()
    for field in ("left", "right", "up", "down", "jump", "attack", "potion_hp", "potion_mp"):
        value = bindings.get(field)
        if not isinstance(value, str) or not value.strip():
            return None
        reserved.add(value.strip().lower())
    for value in raw_keys.values():
        if isinstance(value, str) and value.strip():
            reserved.add(value.strip().lower())
    for mapping in (bindings.get("timed_buffs", {}).get("keys")
                    if isinstance(bindings.get("timed_buffs"), dict) else None,
                    avatar.get("buff_keys")):
        if isinstance(mapping, dict):
            for value in mapping.values():
                if isinstance(value, str) and value.strip():
                    reserved.add(value.strip().lower())
    pet = bindings.get("pet_food")
    if isinstance(pet, str) and pet.strip():
        reserved.add(pet.strip().lower())
    avatar_pet = avatar.get("pet_food")
    if isinstance(avatar_pet, dict) and isinstance(avatar_pet.get("key"), str) and avatar_pet["key"].strip():
        reserved.add(avatar_pet["key"].strip().lower())
    return reserved


def exit_plan(profile):
    """Return a validated exit_hide binding copy only for an authorized resolved loadout."""
    if not isinstance(profile, dict):
        return None
    try:
        name = _id(profile.get("profile_name"))
    except ValueError:
        return None
    loadout = profile.get("loadout")
    bindings = profile.get("keybindings")
    if not isinstance(loadout, dict) or not isinstance(bindings, dict):
        return None
    job, avatar = loadout.get("job"), loadout.get("character")
    if not isinstance(job, dict) or not isinstance(avatar, dict):
        return None
    if job.get("profile") != name or avatar.get("profile") != name:
        return None
    if not job.get("job") or job["job"] != avatar.get("job"):
        return None
    if job.get("status") != "verified" or avatar.get("status") != "verified":
        return None
    if job.get("exit_strategy") != "dark_sight":
        return None
    if loadout.get("exit_strategy") != "dark_sight":
        return None
    bound = bindings.get("exit_hide")
    if not isinstance(bound, dict) or not isinstance(avatar.get("exit_hide"), dict):
        return None
    reserved = _exit_reserved(bindings, avatar)
    if reserved is None:
        return None
    try:
        parsed_avatar = exit_hide(avatar, reserved)
        parsed_bound = exit_hide({"exit_hide": bound}, reserved)
        if parsed_avatar is None or parsed_avatar != parsed_bound:
            return None
        _validate_exit_hide_icon(profile, name)
    except ValueError:
        return None
    return dict(parsed_bound)


def describe(profile, job, character, *, attack_key=None):
    """Describe bindings in the editor before a user-owned nameplate is attached."""
    return _resolve(profile, job, character, attack_key=attack_key, editor=True)


def resolve(profile, job=None, character=None, *, execute=False, attack_key=None, manual_trigger=False):
    """Explicit character selects its job. Explicit job alone selects its own default."""
    return _resolve(profile, job, character, execute=execute, attack_key=attack_key,
                    manual_trigger=manual_trigger)


def _resolve(profile, job, character, *, execute=False, attack_key=None, manual_trigger=False,
             editor=False):
    name = _id(profile["profile_name"])
    base = ROOT / "config/profiles" / name
    defaults = _read(base / "loadouts.yaml", name)
    if character is None:
        job = _id(job if job is not None else defaults["default_job"])
        character = defaults["default_characters"].get(job)
        if not character:
            raise ValueError(f"No default character for job {job}")
    expected = profile.get("_identity_job")
    if expected and (not job or expected == job):
        raise ValueError("A separate identity job requires a different skill preset")
    portrait = None
    unbound = _local_preset(defaults, job) and character == defaults["default_characters"].get(job)
    if unbound and (not editor or expected):
        raise ValueError("请先采集并核对当前角色的名牌。")
    if local_id(character):
        data, portrait = _personal_avatar(profile, character, job, defaults, base)
    elif unbound:
        data = _skill_avatar(base, name, defaults, job)
    else:
        data = _read(base / "characters" / f"{_id(character)}.yaml", name)
        if expected:
            # Keep all visual fields from the verified avatar. Only borrow the
            # requested preset's bindings, timers and attack configuration.
            donor = _skill_avatar(base, name, defaults, job)
            if donor.get("status") != "verified" and not _local_preset(defaults, job):
                raise ValueError("Unverified skill preset")
            for field in ("keybindings", "attack_key", "buff_keys", "supply", "casts", "pet_food"):
                data.pop(field, None)
                if field in donor:
                    data[field] = donor[field]
    avatar = layout_avatar(profile, data)
    job = _id(job if job is not None else avatar.get("job"))
    direct = _local_preset(defaults, job)
    if direct:
        preset = defaults["direct_preset"]
        skill = {k: deepcopy(v) for k, v in preset.items() if k not in ("jobs", "keybindings", "supply")}
        skill.update(profile=name, job=job, status="provisional", combat=dict(profile["combat"]))
        if skill["attack_strategy"] != "direct" or skill["exit_strategy"] != "release":
            raise ValueError("Invalid direct action preset")
    else:
        skill = _read(base / "jobs" / f"{job}.yaml", name)
    if skill.get("attack_strategy") == "direct" and defaults.get("movement_source"):
        source = _id(defaults["movement_source"])
        movement = _read(base / "jobs" / f"{source}.yaml", name)
        if movement.get("job") != source:
            raise ValueError("Invalid profile movement source")
        for field in ("patrol_bounds", "home_return", "ledge_move", "walk_smoothing", "knockback",
                      "stationary_loot", "stationary_anchor", "stationary_foreground"):
            if field in movement:
                skill.setdefault(field, movement[field])
    if avatar.get("character") != character or avatar.get("job") != (expected or job) or skill.get("job") != job:
        raise ValueError(f"Character/job mismatch: {character} / {job}")
    if expected:
        # A borrowed action set does not confer a calibrated invisibility exit.
        avatar.pop("exit_hide", None)
        skill["exit_strategy"] = "release"
    root = portrait.directory if portrait else avatar_dir(name, character)
    if any(item.get("status") not in ("verified", "provisional") for item in (avatar, skill)):
        raise ValueError(f"{job}/{character} 尚未校准，请填写 {base}/jobs/{job}.yaml、"
                         f"{base}/characters/{character}.yaml 及 {root} 中的名牌和朝向模板")
    if execute and not direct and any(item["status"] != "verified" for item in (avatar, skill)):
        raise ValueError("Provisional calibration permits read-only trials only")
    if execute and direct and not (portrait or (expected and avatar["status"] == "verified")):
        raise ValueError("A direct preset requires a verified character")

    result = deepcopy(profile)
    if not isinstance(result.get("keybindings"), dict):
        raise ValueError("Invalid profile keybindings")
    result.pop("loadout", None)
    result.pop("_identity_job", None)
    bindings = result["keybindings"]
    for key in _LEGACY_BINDING_KEYS:
        bindings.pop(key, None)
    for data, field in ((skill, "combat"), (avatar, "keybindings"), (avatar, "supply"), (avatar, "casts")):
        if not isinstance(data.get(field), dict):
            raise ValueError(f"Invalid {job}/{character} section: {field}")
    attack_strategy, exit_strategy = _strategies(skill)
    skill.update(attack_strategy=attack_strategy, exit_strategy=exit_strategy)
    combat = skill["combat"]
    for key in ("attack_reach_x", "attack_reach_up", "attack_reach_down", "attack_cooldown_sec"):
        if not _number(combat.get(key)) or combat[key] <= 0:
            raise ValueError(f"Invalid {job} combat setting: {key}")
        result["combat"][key] = combat[key]
    if "settle_sec" in skill:
        if not _number(skill["settle_sec"]) or skill["settle_sec"] <= 0:
            raise ValueError("Invalid motion settling time")
        result["vision"]["detection"]["motion"]["settle_sec"] = skill["settle_sec"]
    if "patrol_settle_frames" in skill:
        count = skill["patrol_settle_frames"]
        history = result["vision"]["detection"]["motion"]["support"]["history"]
        if type(count) is not int or not 1 <= count <= history:
            raise ValueError("Invalid patrol_settle_frames")
    if "input_timing" in skill:
        _validate_input_timing(skill["input_timing"], _max_age_sec(result))
    cooldown = combat["attack_cooldown_sec"]
    if (not skill.get("skill") or not _number(skill.get("repeat_sec"))
            or not _number(skill.get("followup_sec")) or skill["repeat_sec"] < cooldown
            or not cooldown <= skill["followup_sec"] < 4 * cooldown):
        raise ValueError(f"Invalid skill timing for {job}")
    raw_keys = avatar["keybindings"]
    trigger_fields = ("jump_throw_trigger", "jump_throw_high_trigger")
    cone = skill.get("throw_cone")
    if attack_strategy == "throw":
        ThrowCone(cone)
        trajectory = cone.get("trajectory")
    else:
        if (cone is not None or skill.get("jump_combo") is not None
                or any(field in raw_keys for field in trigger_fields) or manual_trigger):
            raise ValueError("Attack strategy 'direct' does not support jump-throw configuration")
        trajectory = None
    if trajectory is not None:
        high = trajectory.get("high_jump") if isinstance(trajectory, dict) else None
        if (not isinstance(high, dict) or not all(_number(high.get(k)) for k in
                ("delay_ms", "delay_jitter_ms", "timeout_ms"))
                or not 0 <= high["delay_jitter_ms"] < high["delay_ms"]
                or not high["delay_ms"] + high["delay_jitter_ms"] < high["timeout_ms"] < cooldown*1000):
            raise ValueError("Invalid high jump timing")
    for key in ("attack", "jump", "potion_hp", "potion_mp"):
        value = raw_keys.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing binding: {key}")
        bindings[key] = value.strip().lower()
    keys = [bindings[k] for k in ("left", "right", "up", "down", "jump", "attack", "potion_hp", "potion_mp")]
    if len(set(keys)) != len(keys):
        raise ValueError("Conflicting trial keys")
    if manual_trigger:
        attack_key = raw_keys.get("jump_throw_trigger")
        if not attack_key:
            raise ValueError("Missing jump throw trigger")
    buffs = timed_buffs(skill, avatar, keys + [
        str(v).strip().lower() for v in raw_keys.values()])
    if buffs:
        bindings["timed_buffs"] = buffs
    reserved = set(keys + [str(v).strip().lower() for v in raw_keys.values()])
    if buffs:
        reserved.update(buffs["keys"].values())
    if pet := avatar.get("pet_food"):
        key = pet.get("key") if isinstance(pet, dict) else None
        key = key.strip().lower() if isinstance(key, str) else None
        if not key or key in reserved:
            raise ValueError("Invalid pet food key")
        bindings["pet_food"] = key
        reserved.add(key.strip().lower())
    hide = None
    if exit_strategy == "release":
        if avatar.get("exit_hide") is not None:
            raise ValueError("Exit strategy 'release' does not allow exit_hide")
    else:
        hide = exit_hide(avatar, reserved)
        if hide is None:
            if avatar["status"] == "verified":
                raise ValueError("Exit strategy 'dark_sight' requires exit_hide configuration")
        else:
            if skill["status"] == "verified" and avatar["status"] == "verified":
                bindings["exit_hide"] = hide
            reserved.add(hide["key"])
    other_reserved = set(keys)
    for field, value in raw_keys.items():
        if field not in trigger_fields and isinstance(value, str) and value.strip():
            other_reserved.add(value.strip().lower())
    if buffs:
        other_reserved.update(buffs["keys"].values())
    if "pet_food" in bindings:
        other_reserved.add(bindings["pet_food"].strip().lower())
    if hide is not None:
        other_reserved.add(hide["key"])
    if manual_trigger or "jump_throw_trigger" in raw_keys:
        low_trigger = _manual_trigger_key(raw_keys, "jump_throw_trigger", other_reserved)
        other_reserved.add(low_trigger)
    if manual_trigger or "jump_throw_high_trigger" in raw_keys:
        _manual_trigger_key(raw_keys, "jump_throw_high_trigger", other_reserved)
        if manual_trigger and (not isinstance(trajectory, dict) or not isinstance(trajectory.get("high_jump"), dict)):
            raise ValueError("Invalid high jump timing")
    mode = select_attack(bindings, avatar, skill, attack_key)
    if attack_strategy == "direct" and mode in _JUMP_MODES:
        raise ValueError("Attack strategy 'direct' does not support jump-throw modes")
    names = skill.get("mode_skills", {})
    if not isinstance(names, dict) or not all(isinstance(v, str) and v.strip() for v in names.values()):
        raise ValueError("Invalid attack mode skill names")
    skill["skill"] = names.get(mode, skill["skill"])
    verified = skill.get("verified_modes", [mode])
    mode_status = "trial" if direct else "verified"
    if not isinstance(verified, list) or mode not in verified:
        trials = skill.get("trial_modes", [])
        explicit_trial = (isinstance(verified, list) and isinstance(trials, list)
                          and attack_key is not None and not manual_trigger and mode in trials)
        mode_status = "trial" if explicit_trial else "blocked"
        if execute and not explicit_trial:
            raise ValueError(f"Unverified attack mode: {mode}")
    for key in ("hp_heal_pct", "mp_heal_pct"):
        value = avatar["supply"].get(key)
        if not _number(value) or not 0 <= value <= 100:
            raise ValueError(f"Invalid {key}")
    if any(type(v) is not int or v < 1 for v in avatar["casts"].values()):
        raise ValueError("Invalid cast counts")

    if hide is not None:
        _validate_exit_hide_icon(result, name)
    hashes = {}
    roles = ("plate", "left", "right", "back") if not portrait or portrait.complete else ("plate",)
    if unbound:
        roles = ()
    for role in roles:
        path = portrait.path(role) if portrait else root / f"{role}.png"
        img = read_image(path, cv2.IMREAD_GRAYSCALE) if path.is_file() else None
        if img is None or not img.std():
            raise ValueError(f"Missing or invalid character template: {path}")
        hashes[role] = sha256(path.read_bytes()).hexdigest()
        h, w = img.shape
        if role == "plate":
            result["vision"]["detection"]["motion"]["plate_size"] = [w, h]
            continue
        for key in ("pose_region", "cast_region"):
            rect = avatar.get(key)
            if (not isinstance(rect, list) or len(rect) != 4 or not all(type(x) is int for x in rect)
                    or rect[2]-rect[0] < w or rect[3]-rect[1] < h):
                raise ValueError(f"Invalid {key} for {role}")
        if portrait and role in ("left", "right") and "head_recovery" in avatar:
            l, t, r, b = avatar["head_recovery"]["crop"]
            if not img[t:b, l:r].std():
                # A uniform cap gives no useful cue. Keep nameplate tracking.
                avatar.pop("head_recovery")
        if role == "back" and (type(avatar.get("back_visible_rows")) is not int
                               or not 0 < avatar["back_visible_rows"] <= h):
            raise ValueError("Invalid back_visible_rows")
    for section in ("local_battle", "prediction"):
        if section in skill:
            skill[section] = battle_settings(result, defaults, skill[section])
    result["loadout"] = dict(job=skill, character=avatar, templates=hashes, attack_mode=mode,
                             mode_status=mode_status, attack_strategy=attack_strategy,
                             exit_strategy=exit_strategy)
    if direct and not unbound:
        # A user-owned plate verifies identity only. Skill timing remains a trial.
        result["loadout"]["direct_preset"] = True
        if portrait:
            avatar["status"] = "verified"
    if expected:
        result["loadout"]["identity_job"] = expected
    return result
