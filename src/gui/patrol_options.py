"""Pure-Python V0.15 patrol option adapter delegating rules to loadout/CLI helpers."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import floor, isfinite
from pathlib import Path
import re
from typing import Any

import yaml

from src.core.config import config
from src.core.game_profiles import calibration_id, layout_avatar
from src.decision import loadout
from src.decision.attack_strategy import strategy_name, validate_close_throw_cfg
from src.decision.patrol_options import apply_support_options, configure_run
from src.decision.runtime_bindings import BINDING_CLI_FLAGS, BINDING_FIELDS, apply_runtime_bindings, configured_pet, pet_template_source
from src.decision.stationary import return_priority_limits, validate_stationary_profile
from src.decision.v112 import trial_profile
from src.decision.v132 import passage_settings
from src.scene.platform_atlas import PlatformAtlas
from tools.manual_jump import manual_jump_config
from tools.patrol_assist import load_macro_config
from tools.patrol_setup import settings as patrol_settings

ENV_MODES: tuple[str, ...] = ("stationary", "same", "paired", "auto")
RECORD_MODES: tuple[str, ...] = ("full", "final_tail", "final_only", "strikes")
_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_LOOT_RESERVED = ("left", "right", "up", "down", "jump", "attack", "potion_hp", "potion_mp", "pet_food")

def _is_num(value: Any) -> bool:
    return type(value) in (int, float) and isfinite(float(value))

def _fmt_num(value: float) -> str:
    num = float(value)
    return str(int(num)) if num.is_integer() and abs(num) < 1e9 else f"{num:g}"

def _valid_id(value: Any) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise ValueError(f"Invalid ID: {value!r}")
    return value

def _mapping(data: Any, key: str) -> dict[str, Any]:
    val = data.get(key) if isinstance(data, dict) else None
    return val if isinstance(val, dict) else {}

def _try_value(fn: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except ValueError:
        return None

def _read_profile_yaml(path: Path, expected_profile: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"Missing configuration: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or (data.get("profile") or data.get("profile_name")) != expected_profile:
        raise ValueError(f"Invalid or mismatched profile YAML: {path}")
    return data

def _load_base_profile(profile_name: str) -> dict[str, Any]:
    name = _valid_id(profile_name)
    if name not in config.list_profiles():
        raise ValueError(f"Unknown profile: {name}")
    data = config.profile_data(name)
    if data.get("profile_name") != calibration_id(name):
        raise ValueError(f"Invalid or mismatched profile YAML: {name}")
    return data


def _loot_key_state(profile: dict[str, Any]) -> tuple[str | None, str | None]:
    kb = profile.get("keybindings")
    if not isinstance(kb, dict):
        return None, "Missing keybindings"
    loot = kb["loot"].strip().lower() if isinstance(kb.get("loot"), str) else ""
    if not loot:
        return None, "Missing keybindings.loot"
    vals: list[Any] = [kb.get(f) for f in _LOOT_RESERVED]
    vals.extend(_mapping(_mapping(kb, "timed_buffs"), "keys").values())
    vals.append(_mapping(kb, "exit_hide").get("key"))
    reserved = {v.strip().lower() for v in vals if isinstance(v, str) and v.strip()}
    return (loot, f"Conflicting loot key: {loot}") if loot in reserved else (loot, None)

@dataclass(frozen=True)
class AttackKeyOption:
    key: str
    mode: str
    status: str  # "verified" | "trial" | "blocked"
    is_alias: bool
    alias_of: str | None
    skill_name: str

@dataclass(frozen=True)
class TimedBuffOption:
    name: str
    key: str
    interval_sec: float


@dataclass(frozen=True, kw_only=True)
class JobCapabilities:
    supports_stationary: bool = False
    supports_same: bool = False
    supports_paired: bool = False
    supports_auto: bool = False
    supports_edit_bounds: bool = False
    supports_platform_atlas: bool = False
    supports_predict_attacks: bool = False
    has_high_jump: bool = False
    has_stationary_loot: bool = False
    return_priority: tuple[int, int, int] | None = None
    close_throw_min_reach: float | None = None
    attack_strategy: str = ""
    exit_strategy: str = ""
    exit_hide_key: str | None = None
    loot_key: str | None = None
    loot_key_error: str | None = None
    timed_buffs: tuple[TimedBuffOption, ...] = ()
    pet_food_key: str | None = None
    shared_pet: bool = False
    pet_source: str = "none"
    hp_key: str | None = None
    mp_key: str | None = None
    jump_key: str | None = None
    jump_macro_triggers: tuple[str, ...] = ()

    @property
    def has_timed_buffs(self) -> bool:
        return bool(self.timed_buffs)

    @property
    def has_pet_food(self) -> bool:
        return bool(self.pet_food_key)

    @property
    def has_jump_macros(self) -> bool:
        return len(self.jump_macro_triggers) == 2

    @property
    def buff_names(self) -> tuple[str, ...]:
        return tuple(buff.name for buff in self.timed_buffs)


    def supports_mode(self, mode: str) -> bool:
        return bool(getattr(self, f"supports_{mode}", False)) if mode in ENV_MODES else False

@dataclass(frozen=True, kw_only=True)
class JobSpec:
    job: str
    character: str
    job_status: str = "pending"
    character_status: str = "pending"
    attack_keys: tuple[AttackKeyOption, ...] = ()
    default_attack_key: str = ""
    default_reach_x: float = 0
    min_reach_x: float = 0
    max_reach_x: float = 0
    default_hp_pct: float = 0
    default_mp_pct: float = 0
    hp_stop_pct: float = 0
    capabilities: JobCapabilities = JobCapabilities()
    error: str | None = None
    identity_job: str | None = None
    local_preset: bool = False

    @property
    def calibration_status(self) -> str:
        if self.local_preset:
            return "pending"
        statuses = (self.job_status, self.character_status)
        if all(s == "verified" for s in statuses):
            return "verified"
        return "provisional" if all(s in ("verified", "provisional") for s in statuses) else "pending"

    def find_attack(self, key: str) -> AttackKeyOption | None:
        norm = key.strip().lower() if isinstance(key, str) else ""
        return next((opt for opt in self.attack_keys if opt.key == norm), None)

@dataclass(frozen=True)
class ProfilePatrolSpec:
    profile: str
    default_job: str | None
    default_include_candidates: bool
    jobs: tuple[JobSpec, ...]
    error: str | None = None
    default_seconds: int = 0

    def find_job(self, job_id: str) -> JobSpec | None:
        return next((item for item in self.jobs if item.job == job_id), None)

@dataclass(frozen=True)
class PatrolSelection:
    profile: str
    job: str
    character: str
    attack_key: str
    mode: str
    seconds: int
    hp_pct: float
    mp_pct: float
    attack_reach: float
    record_mode: str = "full"
    include_candidates: bool = False
    execute: bool = False
    predict_attacks: bool = False
    one_shot: bool = False
    edit_bounds: bool = False
    platform_atlas: str = ""
    stationary_loot: bool = False
    stationary_return: bool = False
    stationary_return_priority_px: int | None = field(default=None, kw_only=True)
    skip_aligned_turn: bool = False
    disabled_buffs: tuple[str, ...] = ()
    no_pet_food: bool = False
    timer_enabled: bool = True
    jump_macros: bool = False
    hp_stop_pct: int | None = field(default=None, kw_only=True)
    hp_stop_action: str = field(default="stop", kw_only=True)
    town_key: str | None = field(default=None, kw_only=True)
    attack_binding: str = ""
    pet_food_key: str = ""
    low_trigger: str = ""
    high_trigger: str = ""
    hp_key: str = ""
    mp_key: str = ""

def _resolve_attack_options(base_profile: dict[str, Any], job_id: str, character_id: str,
                            skill: dict[str, Any], avatar: dict[str, Any]):
    raw_keys = _mapping(avatar, "keybindings")
    raw_attack = raw_keys.get("attack")
    if not isinstance(raw_attack, str) or not raw_attack.strip():
        return (), "", {}, f"No valid attack keybindings for {job_id}/{character_id}"
    try:
        is_throw = strategy_name(skill) == "throw"
    except ValueError as exc:
        return (), "", {}, str(exc)
    sk, js = raw_attack.strip().lower(), f"jump+{raw_attack.strip().lower()}"
    candidates: dict[str, str | None] = {js: None, sk: None} if is_throw else {sk: None}
    basic = raw_keys.get("basic_attack")
    if isinstance(basic, str) and basic.strip():
        bk = basic.strip().lower()
        if is_throw:
            candidates.setdefault(f"jump+{bk}", None)
        candidates.setdefault(bk, None)
    trig = raw_keys.get("jump_throw_trigger")
    if is_throw and isinstance(trig, str) and trig.strip():
        candidates.setdefault(trig.strip().lower(), js)
    rmap: dict[str, dict[str, Any]] = {}
    options: list[AttackKeyOption] = []
    first_error: str | None = None
    for key, alias_of in candidates.items():
        try:
            res = loadout.resolve(base_profile, job_id, character_id, execute=False, attack_key=key)
        except ValueError as exc:
            first_error = first_error or str(exc)
            continue
        ld, mode = res["loadout"], str(res["loadout"]["attack_mode"])
        is_alias = bool(alias_of in rmap and rmap[alias_of]["loadout"]["attack_mode"] == mode)
        rmap[key] = res
        options.append(AttackKeyOption(key, mode, str(ld["mode_status"]), is_alias, alias_of if is_alias else None, str(ld["job"]["skill"])))
    if not options:
        return (), "", {}, first_error or f"No valid attack keybindings for {job_id}/{character_id}"
    ranks = {("verified", False): 0, ("trial", False): 1, ("trial", True): 1, ("verified", True): 2}
    ordered = tuple(sorted(options, key=lambda o: ranks.get((o.status, o.is_alias), 3)))
    norm_default = avatar["attack_key"].strip().lower() if isinstance(avatar.get("attack_key"), str) else ""
    preferred = next((o for o in ordered if o.key == norm_default and o.status == "verified"), None)
    return ordered, (preferred or ordered[0]).key, rmap, None

def _build_job_spec(profile_name: str, base_profile: dict[str, Any], job_id: str, character_id: Any) -> JobSpec:
    """Unknown or incomplete calibrations stay visible as unavailable tabs."""
    char_text = character_id if isinstance(character_id, str) else ""
    try:
        return _calibrated_job(profile_name, base_profile, _valid_id(job_id), _valid_id(char_text))
    except (ValueError, TypeError, IndexError, KeyError, OSError, yaml.YAMLError) as exc:
        return JobSpec(job=job_id, character=char_text, error=str(exc))


def _calibrated_job(profile_name, base_profile, job_id, char_text, *, local_preset=False):
    profile_name = calibration_id(profile_name)
    pdir = loadout.ROOT / "config" / "profiles" / profile_name
    if local_preset:
        # No sample of another player is used to show editable bindings.
        info = loadout.describe(base_profile, job_id, char_text)
        default_key = info["keybindings"]["attack"]
        options = (AttackKeyOption(default_key, "skill", "trial", False, None,
                                   info["loadout"]["job"]["skill"]),)
        rmap = {default_key: info}
    else:
        skill = _read_profile_yaml(pdir / "jobs" / f"{job_id}.yaml", profile_name)
        avatar = layout_avatar(base_profile, _read_profile_yaml(pdir / "characters" / f"{char_text}.yaml", profile_name))
        options, default_key, rmap, err = _resolve_attack_options(base_profile, job_id, char_text, skill, avatar)
    if not options:
        raise ValueError(err or f"No valid attack keybindings for {job_id}/{char_text}")
    resolved = trial_profile(rmap[default_key])
    max_reach = float(resolved["vision"]["detection"]["mob_appearance"]["frame_size"][0])
    min_reach = floor(resolved["combat"]["facing_deadzone_px"]) + 1
    # Both V15 platforms override V10's guard with the passage calibration.
    hp_stop = float(passage_settings(resolved)["supply"]["hp_stop_pct"])
    if not 0 < hp_stop < 100:
        raise ValueError("Invalid trial health stop threshold")
    ld = resolved["loadout"]

    res_job, res_char, res_kb = ld["job"], ld["character"], resolved["keybindings"]
    patrol_cfg = _try_value(patrol_settings, resolved, "same")
    jt_res = next((rmap[o.key] for o in options if o.mode == "jump_throw" and o.status != "blocked"), None)
    stationary_profile = resolved if ld["attack_strategy"] == "direct" else jt_res
    supports_stationary = stationary_profile is not None and _try_value(validate_stationary_profile, stationary_profile) is not None
    manual_cfg = _try_value(manual_jump_config, jt_res) if jt_res is not None else None
    jump_macro_triggers = (
        (str(manual_cfg["triggers"]["normal"]), str(manual_cfg["triggers"]["high"]))
        if manual_cfg is not None
        else ()
    )
    supports_predict = _try_value(configure_run, resolved, predict_attacks=True, stationary=False) is not None
    close_cfg = _try_value(validate_close_throw_cfg, res_job.get("close_throw")) if ld["attack_strategy"] == "throw" else None
    buff_cfg = _mapping(res_kb, "timed_buffs")
    buff_keys = _mapping(buff_cfg, "keys")
    buff_intervals = _mapping(buff_cfg, "intervals_sec")
    timed_buffs = tuple(
        TimedBuffOption(str(name), str(key).strip().lower(), float(buff_intervals[name]))
        for name, key in buff_keys.items()
    )
    pet_food_raw = configured_pet(resolved).get("key")
    pet_food_key = pet_food_raw.strip().lower() if isinstance(pet_food_raw, str) and pet_food_raw.strip() else None
    hide_cfg = _mapping(res_kb, "exit_hide") or (_mapping(res_char, "exit_hide") if ld["exit_strategy"] == "dark_sight" else {})
    hide_key = str(hide_cfg["key"]) if hide_cfg.get("key") else None
    loot_key, loot_err = _loot_key_state(resolved)
    caps = JobCapabilities(
        supports_stationary=supports_stationary, supports_same=True, supports_auto=True,
        supports_paired=bool(patrol_cfg and "paired_knot_score" in patrol_cfg),
        supports_edit_bounds=bool(patrol_cfg),
        supports_platform_atlas=bool(_mapping(res_job, "ledge_move").get("enabled")),
        supports_predict_attacks=supports_predict,
        has_high_jump=isinstance(_mapping(_mapping(res_job, "throw_cone"), "trajectory").get("high_jump"), dict),
        has_stationary_loot=supports_stationary and isinstance(res_job.get("stationary_loot"), dict),
        return_priority=_try_value(return_priority_limits, res_job) if supports_stationary else None,
        close_throw_min_reach=float(close_cfg["max_dx_px"]) if close_cfg else None,
        attack_strategy=ld["attack_strategy"], exit_strategy=ld["exit_strategy"], exit_hide_key=hide_key,
        loot_key=loot_key, loot_key_error=loot_err, timed_buffs=timed_buffs,
        pet_source=pet_template_source(resolved) if pet_food_key else "none",
        pet_food_key=pet_food_key, shared_pet=bool(pet_food_key and not res_kb.get("pet_food")),
        hp_key=res_kb.get("potion_hp"), mp_key=res_kb.get("potion_mp"),
        jump_key=res_kb.get("jump"),
        jump_macro_triggers=jump_macro_triggers,
    )
    return JobSpec(
        job=job_id, character=char_text, job_status=res_job["status"], character_status=res_char["status"],
        attack_keys=options, default_attack_key=default_key,
        default_reach_x=float(resolved["combat"]["attack_reach_x"]), min_reach_x=min_reach, max_reach_x=max_reach,
        default_hp_pct=float(res_char["supply"]["hp_heal_pct"]), default_mp_pct=float(res_char["supply"]["mp_heal_pct"]),
        hp_stop_pct=hp_stop, capabilities=caps, local_preset=local_preset,
    )


def load_profile_spec(profile_name: str) -> ProfilePatrolSpec:
    """List jobs and default characters strictly from profile loadouts.yaml (read-only)."""
    try:
        name = _valid_id(profile_name)
        base_profile = _load_base_profile(name)
        key = calibration_id(name)
        defaults = _read_profile_yaml(loadout.ROOT / "config" / "profiles" / key / "loadouts.yaml", key)
        if key == "classic_cn":
            from src.gui.classic_spec import desktop_spec
            try:
                return desktop_spec(name, base_profile, defaults)
            except (TypeError, KeyError, AttributeError) as exc:
                raise ValueError(f"Invalid desktop configuration: {exc}") from exc
        seconds = defaults.get("desktop_seconds")
        if type(seconds) is not int or not 0 < seconds <= 2_147_483_647:
            raise ValueError(f"Invalid desktop_seconds in {name}/loadouts.yaml")
    except (ValueError, OSError, yaml.YAMLError) as exc:
        return ProfilePatrolSpec(str(profile_name), None, False, (), error=str(exc))
    initial = defaults.get("desktop_job", defaults.get("default_job"))
    default_job = initial if isinstance(initial, str) else None
    default_chars = defaults.get("default_characters")
    if not isinstance(default_chars, dict) or not default_chars or not all(isinstance(k, str) for k in default_chars):
        return ProfilePatrolSpec(name, default_job, False, (), error=f"Invalid default_characters in {name}/loadouts.yaml")
    include_candidates = bool(_mapping(_mapping(base_profile, "navigation"), "single_platform").get("include_candidates", False))
    local = defaults.get("direct_preset", {}).get("jobs", ())
    # Resolve the common binding and movement defaults once per layout.
    shared = None
    jobs = []
    for j in sorted(default_chars, key=lambda j: (0 if j == default_job else 2 if j in local else 1, j)):
        if j not in local:
            jobs.append(_build_job_spec(name, base_profile, j, default_chars[j]))
            continue
        try:
            char = _valid_id(default_chars[j])
            if not shared:
                shared = _calibrated_job(name, base_profile, _valid_id(j), char, local_preset=True)
            jobs.append(replace(shared, job=_valid_id(j), character=char))
        except (ValueError, TypeError, IndexError, KeyError, OSError, yaml.YAMLError) as exc:
            jobs.append(JobSpec(job=j, character=default_chars[j], error=str(exc)))
    specs = tuple(jobs)
    return ProfilePatrolSpec(name, default_job if any(s.job == default_job for s in specs) else specs[0].job,
                             include_candidates, specs, default_seconds=seconds)

def build_arguments(spec: ProfilePatrolSpec, sel: PatrolSelection) -> list[str]:
    """Validate a selection using trial_v15 helpers and return CLI arguments."""
    if spec.error or sel.profile != spec.profile:
        raise ValueError(spec.error or f"Profile mismatch: {sel.profile!r} != {spec.profile!r}")
    job_spec = spec.find_job(sel.job)
    if job_spec is None or job_spec.error or sel.character != job_spec.character:
        raise ValueError(job_spec.error if job_spec and job_spec.error else f"Invalid job/character: {sel.job!r} / {sel.character!r}")
    if (sel.mode not in ENV_MODES or sel.record_mode not in RECORD_MODES
            or type(sel.seconds) is not int or sel.seconds <= 0
            or not all(_is_num(v) and 0 <= float(v) <= 100 for v in (sel.hp_pct, sel.mp_pct))
            or not _is_num(sel.attack_reach) or not isinstance(sel.platform_atlas, str)
            or not isinstance(sel.disabled_buffs, tuple)
            or not all(isinstance(b, str) and b.strip() for b in sel.disabled_buffs)
            or (sel.record_mode == "strikes" and not sel.execute)
            or not all(type(v) is bool for v in (sel.execute, sel.include_candidates, sel.skip_aligned_turn,
                                                 sel.no_pet_food, sel.predict_attacks, sel.one_shot,
                                                 sel.edit_bounds, sel.stationary_loot, sel.stationary_return,
                                                 sel.timer_enabled, sel.jump_macros))
            or not all(isinstance(getattr(sel, field), str) for field in BINDING_FIELDS)):
        raise ValueError("Invalid patrol selection parameters")
    attack_opt = job_spec.find_attack(sel.attack_key)
    if attack_opt is None:
        raise ValueError(f"Unsupported attack key: {sel.attack_key!r}")
    base_profile = loadout.with_identity_job(_load_base_profile(spec.profile), job_spec.identity_job)
    resolved = loadout.resolve(base_profile, sel.job, sel.character, execute=sel.execute, attack_key=attack_opt.key)
    if resolved["loadout"]["mode_status"] == "blocked":
        raise ValueError(f"Unverified attack mode: {resolved['loadout']['attack_mode']} ({attack_opt.key})")
    overrides = {field: (None if getattr(sel, field) == "" else getattr(sel, field)) for field in BINDING_FIELDS}
    resolved = apply_runtime_bindings(resolved, **overrides)
    stationary, atlas_text = sel.mode == "stationary", sel.platform_atlas.strip()
    prepared = configure_run(trial_profile(resolved, float(sel.attack_reach)),
                             predict_attacks=sel.predict_attacks, one_shot=sel.one_shot, stationary=stationary)
    prepared = apply_support_options(prepared, disabled_buffs=sel.disabled_buffs, no_pet_food=sel.no_pet_food)

    if prepared.get("keybindings", {}).get("exit_hide") and loadout.exit_plan(prepared) is None:
        raise ValueError("收尾隐身配置失效，请检查职业、角色及图标校准")
    if sel.stationary_return_priority_px is not None:
        if not sel.stationary_return:
            raise ValueError("--stationary-return-priority-px requires --stationary-return")
        return_priority_limits(prepared["loadout"]["job"], sel.stationary_return_priority_px)
    if stationary:
        if sel.edit_bounds or atlas_text:
            raise ValueError("--stationary 不能与 --edit-bounds 或 --platform-atlas 同时使用")
        if (job_spec.capabilities.attack_strategy == "throw" and job_spec.capabilities.supports_stationary
                and resolved["loadout"]["attack_mode"] != "jump_throw"):
            raise ValueError("--stationary requires a configured jump_throw attack key")
        validate_stationary_profile(prepared)
        if sel.stationary_loot:
            if not isinstance(prepared["loadout"]["job"].get("stationary_loot"), dict):
                raise ValueError("--stationary-loot is not configured for this job")
            if loot_err := _loot_key_state(prepared)[1]:
                raise ValueError(loot_err)
    else:
        if sel.stationary_return or sel.stationary_loot:
            raise ValueError("--stationary-return/--stationary-loot require --stationary")
        patrol_cfg = patrol_settings(prepared, "same" if sel.mode == "paired" else sel.mode)
        if sel.mode == "paired" and (not patrol_cfg or "paired_knot_score" not in patrol_cfg):
            raise ValueError("paired mode requires calibrated patrol_bounds")
        if sel.edit_bounds and not patrol_cfg:
            raise ValueError("--edit-bounds requires calibrated same or paired mode")
        if atlas_text:
            if sel.mode != "same" or not _mapping(prepared["loadout"]["job"], "ledge_move").get("enabled"):
                raise ValueError("--platform-atlas requires same mode and enabled ledge_move")
            if not (atlas_path := Path(atlas_text)).is_file():
                raise ValueError(f"Platform atlas file not found: {atlas_text}")
            try:
                PlatformAtlas.load(atlas_path, calibration_id(spec.profile), tuple(prepared["vision"]["detection"]["mob_appearance"]["frame_size"]))
            except (OSError, yaml.YAMLError) as exc:
                raise ValueError(f"Invalid platform atlas: {exc}") from exc
    if sel.jump_macros:
        if not sel.execute:
            raise ValueError("--jump-macros requires --execute")
        jt_opt = next((o for o in job_spec.attack_keys if o.mode == "jump_throw" and o.status != "blocked"), None)
        if jt_opt is None:
            raise ValueError("--jump-macros requires calibrated low/high jump-throw triggers")
        load_macro_config(base_profile, sel.job, sel.character, resolved_profile=resolved)
    runtime_bindings = resolved["loadout"].get("runtime_bindings", {})
    binding_args = [
        arg
        for flag, field in BINDING_CLI_FLAGS
        if field in runtime_bindings
        for arg in (flag, runtime_bindings[field])
    ]
    mode_args = (
        ["--stationary", *(["--stationary-loot"] if sel.stationary_loot else []), *(["--stationary-return"] if sel.stationary_return else [])]
        if stationary else
        ["--floor-strategy", sel.mode, *(["--edit-bounds"] if sel.edit_bounds else []),
         *(["--platform-atlas", atlas_text] if atlas_text else []),
         *(["--predict-attacks", *(["--one-shot"] if sel.one_shot else [])] if sel.predict_attacks else [])]
    )
    support_args = [arg for name in sel.disabled_buffs for arg in ("--disable-buff", name)]
    if sel.stationary_return_priority_px is not None:
        mode_args.extend(["--stationary-return-priority-px", str(sel.stationary_return_priority_px)])
    if sel.no_pet_food:
        support_args.append("--no-pet-food")

    from src.safety.health_pause import pause_arguments, validate_mscw_exit
    validate_mscw_exit(prepared, sel)
    timing_args = ["--seconds", str(sel.seconds)] if sel.timer_enabled else ["--unlimited"]
    return [
        "--profile", sel.profile, "--job", sel.job, "--character", sel.character, "--attack-key", attack_opt.key, *binding_args, *mode_args,
        *(["--identity-job", job_spec.identity_job] if job_spec.identity_job else []),
        *pause_arguments(sel.hp_stop_pct, sel.hp_stop_action, sel.town_key),
        "--attack-reach", _fmt_num(float(sel.attack_reach)), "--hp-pct", _fmt_num(float(sel.hp_pct)),
        "--mp-pct", _fmt_num(float(sel.mp_pct)), *timing_args,
        *(["--final-only"] if sel.record_mode != "full" else []),
        *(["--no-tail"] if sel.record_mode == "final_only" else []),
        *(["--strike-samples"] if sel.record_mode == "strikes" else []),
        *(["--skip-aligned-turn"] if sel.skip_aligned_turn else []),
        *support_args,
        *(["--include-candidates"] if sel.include_candidates else []),
        *(["--jump-macros"] if sel.jump_macros else []),
        "--execute" if sel.execute else "--read-only",
    ]
