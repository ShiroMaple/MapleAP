"""Apply a validated, non-authorizing settings message at a CN frame boundary."""
from src.decision.live_settings import LiveSettings


def apply_frame_settings(policy, observer, monitor, row):
    take = getattr(observer, "take_settings", None)
    if not callable(take) or policy.manual:
        return
    update = take()
    if update is None:
        return
    if not isinstance(update, LiveSettings):
        raise ValueError("Invalid live settings")
    controls = policy.profile["classic_controls"]
    health = controls["health"]
    next_thresholds = dict(hp=update.hp_pct, mp=update.mp_pct)
    for bar, pct in next_thresholds.items():
        floor = health.get(bar + "_stop_pct") or 0
        if bar == "hp" and health.get("hp_stop_enabled") is False:
            floor = 0
        if pct and (pct <= floor or not controls["keybindings"].get("potion_" + bar)):
            raise ValueError("Invalid live potion threshold or missing validated key")
    if update.one_shot and policy.prediction is None:
        raise ValueError("One-shot requires active prediction")
    if update.skip_aligned_turn and policy.combat is None:
        raise ValueError("Aligned turn skipping requires target combat")
    priority = update.stationary_return_priority_px
    if priority is not None and (policy.home is None or priority > policy.home.maximum):
        raise ValueError("Invalid live return priority")
    # Commit together. The original home, movement guards and key clocks stay intact.
    policy.thresholds.update(next_thresholds)
    policy.skip_turn = update.skip_aligned_turn
    if policy.skip_turn and policy.facing is None:
        policy.facing = policy.partial_facing
    if policy.prediction is not None:
        policy.prediction.one_shot = update.one_shot
    if priority is not None:
        policy.home.priority = priority
    row["settings_applied"] = settings = update.to_dict()
    observer.settings_applied(row["frame"], settings)
    if monitor is not None:
        monitor.event("settings_applied", frame=row["frame"], **settings)
