"""Build the shared desktop model from the active client's own patrol calibration."""
from __future__ import annotations

from src.core.template_library import TemplateLibrary
from src.gui.patrol_form import PatrolDefaults
from src.gui.patrol_options import (
    AttackKeyOption, JobCapabilities, JobSpec, ProfilePatrolSpec, TimedBuffOption,
)


def pet_source(profile):
    try:
        return "local" if TemplateLibrary().active_pet_hunger(profile) else "none"
    except (KeyError, TypeError, ValueError, OSError):
        return "none"


def desktop_spec(name, profile, manifest):
    defaults = PatrolDefaults.read(name)
    kb = profile["keybindings"]
    attack = kb["attack"]
    buffs = kb["timed_buffs"]
    timed = tuple(TimedBuffOption(buff, key, buffs["intervals_sec"][buff])
                  for buff, key in buffs["keys"].items())
    triggers = (kb["jump_throw_trigger"], kb["jump_throw_high_trigger"])
    combat = profile["classic_combat"]
    stationary = profile["classic_patrol"]["stationary"]
    source = pet_source(name)
    jobs = []
    labels = profile["vision"]["player_identity"]["job_labels"]
    for job, character in manifest["default_characters"].items():
        if job not in labels or not character:
            raise ValueError(f"Missing desktop job / character for {job}")
        macros = job in manifest["jump_macro_jobs"]
        direct = AttackKeyOption(attack, "skill", "trial", False, None, "")
        attacks = ((AttackKeyOption(f"jump+{attack}", "jump_throw", "trial", False, None, ""), direct)
                   if macros else (direct,))
        capabilities = JobCapabilities(
            supports_stationary=True, supports_same=True, supports_paired=True, supports_auto=True,
            supports_edit_bounds=True, supports_platform_atlas=True, supports_predict_attacks=True, has_stationary_loot=True,
            return_priority=(stationary["arrival_px"], stationary["max_drift_px"],
                             stationary["return_priority_px"]),
            attack_strategy="throw" if macros else "direct", exit_strategy="release", loot_key=kb["loot"],
            timed_buffs=timed if job in manifest["timed_buff_jobs"] else (),
            pet_food_key=kb["pet_food"], shared_pet=True, pet_source=source,
            hp_key=kb["potion_hp"], mp_key=kb["potion_mp"], jump_key=kb["jump"],
            has_high_jump=macros, jump_macro_triggers=triggers if macros else (),
        )
        # A suggested key is not a verified character. The worker independently
        # verifies the window and the name/job fingerprint before any output.
        jobs.append(JobSpec(
            job=job, character=character, job_status="pending", character_status="pending",
            default_attack_key=attacks[0].key, attack_keys=attacks,
            default_reach_x=combat["job_ranges_px"].get(job, combat["default_range_px"]),
            min_reach_x=1, max_reach_x=combat["max_range_px"],
            default_hp_pct=defaults.supply[0], default_mp_pct=defaults.supply[1],
            hp_stop_pct=defaults.health.cutoff, capabilities=capabilities,
        ))
    return ProfilePatrolSpec(name, manifest["desktop_job"], defaults.include_candidates,
                             tuple(jobs), default_seconds=manifest["desktop_seconds"])
