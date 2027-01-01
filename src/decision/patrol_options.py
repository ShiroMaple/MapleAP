"""Run-local combat evidence and permissions for the shared patrol runner."""
from copy import deepcopy


DEFAULT_SECONDS = 180


def battle_settings(profile, defaults, overrides):
    """Share scene measurements, never another job's attack geometry or cadence."""
    if not isinstance(overrides, dict):
        raise ValueError("Invalid battle settings")
    vision = profile["vision"]["detection"]
    target = profile["navigation"]["local_target"]
    combat = profile["combat"]
    return {
        **defaults.get("battle_evidence", {}),
        **vision["density"],
        **overrides,
        "feet_offset_px": target["feet_offset_px"],
        "floor_tolerance_px": target["floor_tolerance_px"],
        "plate_offset_px": vision["motion"]["support"]["plate_offset"],
        "up_px": combat["attack_reach_up"],
        "down_px": combat["attack_reach_down"],
    }


def configure_run(profile, *, predict_attacks=False, one_shot=False, stationary=False):
    """Authorize blind attempts for this run only. Tracking is independent of permission."""
    from src.decision.attack_strategy import validate_strategy, validate_close_throw_cfg
    from src.decision.local_battle import validate_battle_settings

    if not all(type(v) is bool for v in (predict_attacks, one_shot, stationary)):
        raise ValueError("Expected boolean patrol options")
    if not profile.get("loadout"):
        raise ValueError("V0.15 requires a resolved loadout")
    if stationary and (predict_attacks or one_shot):
        raise ValueError("--stationary 只使用当帧目标，不能启用 --predict-attacks 或 --one-shot")
    if one_shot and not predict_attacks:
        raise ValueError("--one-shot 只限制预测补攻，请同时指定 --predict-attacks 或省略 --one-shot")

    result = deepcopy(profile)
    loadout = result["loadout"]
    if not loadout.get("character", {}).get("poses_ready", True):
        predict_attacks = one_shot = False
    mode = loadout.get("combat_mode", "target")
    if mode not in ("target", "walk", "timed") or (stationary and mode == "timed"):
        raise ValueError("Invalid combat mode for this patrol")
    if mode != "target" and (predict_attacks or one_shot):
        raise ValueError("Prediction requires target search")
    job = loadout["job"]
    loadout.update(predict_attacks=predict_attacks, one_shot=one_shot)
    local = job.get("local_battle")
    if local is not None and not isinstance(local, dict):
        raise ValueError("Invalid local_battle settings")
    if local and local.get("prediction_only") is True:
        # A second configuration pass may revoke a previous run's opt-in.
        job.pop("local_battle")
        local = None
    if predict_attacks and local is None and job.get("prediction"):
        local = dict(job["prediction"], prediction_only=True)
    if predict_attacks and (not local or not local.get("enabled", True)):
        raise ValueError("当前职业未配置预测攻击")
    if local:
        job["local_battle"] = dict(local, allow_prediction=predict_attacks, one_shot=one_shot)
        if local.get("enabled", True):
            validate_battle_settings(job["local_battle"])
    strategy = validate_strategy(result)
    if loadout.get("attack_strategy") != strategy:
        raise ValueError("Inconsistent attack strategy")
    if not stationary and strategy == "throw" and "jump_combo" in result["keybindings"]:
        close = validate_close_throw_cfg(job.get("close_throw"))
        if close and close["max_dx_px"] > result["combat"]["attack_reach_x"]:
            raise ValueError("--attack-reach 小于已校准的近身攻击距离")
    return result


def apply_support_options(profile, *, disabled_buffs=(), no_pet_food=False):
    """Validate and attach run-local buff/pet-food disable options without stripping bindings."""
    if not isinstance(profile, dict) or not isinstance(profile.get("loadout"), dict):
        raise ValueError("V0.15 requires a resolved loadout")
    if not isinstance(profile.get("keybindings"), dict):
        raise ValueError("Invalid profile keybindings")
    if type(no_pet_food) is not bool:
        raise ValueError("Expected boolean no_pet_food option")
    if not isinstance(disabled_buffs, (list, tuple)):
        raise ValueError("Expected a sequence of buff IDs for disabled_buffs")

    disabled = []
    seen = set()
    for name in disabled_buffs:
        if not isinstance(name, str) or not name or name != name.strip():
            raise ValueError(f"Invalid disabled buff ID: {name!r}")
        if name in seen:
            raise ValueError(f"Duplicate disabled buff: {name}")
        seen.add(name)
        disabled.append(name)

    bindings = profile["keybindings"]
    if disabled:
        buffs = bindings.get("timed_buffs")
        keys = buffs.get("keys") if isinstance(buffs, dict) else None
        intervals = buffs.get("intervals_sec") if isinstance(buffs, dict) else None
        if (not isinstance(keys, dict) or not isinstance(intervals, dict)
                or not keys or keys.keys() != intervals.keys()):
            raise ValueError("--disable-buff 当前配置未绑定定时增益")
        unknown = [name for name in disabled if name not in keys]
        if unknown:
            raise ValueError(f"未知的定时增益: {', '.join(unknown)}")

    character = profile["loadout"].get("character")
    if no_pet_food and not (
        isinstance(bindings.get("pet_food"), str)
        and bindings["pet_food"].strip()
        and isinstance(character, dict)
        and isinstance(character.get("pet_food"), dict)
        and character["pet_food"]
    ):
        raise ValueError("--no-pet-food 当前配置未绑定自动喂宠")

    result = deepcopy(profile)
    result["loadout"].update(disabled_buffs=disabled, no_pet_food=no_pet_food)
    return result


def executor_bindings(profile):
    """Return an independent keybindings copy with run-disabled support entries removed."""
    loadout = profile.get("loadout") if isinstance(profile, dict) else None
    opts = loadout if isinstance(loadout, dict) else {}
    validated = apply_support_options(
        profile,
        disabled_buffs=opts.get("disabled_buffs", ()),
        no_pet_food=opts.get("no_pet_food", False),
    )
    bindings = validated["keybindings"]
    disabled = validated["loadout"]["disabled_buffs"]
    if disabled:
        buffs = bindings["timed_buffs"]
        for name in disabled:
            buffs["keys"].pop(name, None)
            buffs["intervals_sec"].pop(name, None)
        if not buffs["keys"]:
            bindings.pop("timed_buffs", None)
    if validated["loadout"]["no_pet_food"]:
        bindings.pop("pet_food", None)
    return bindings
