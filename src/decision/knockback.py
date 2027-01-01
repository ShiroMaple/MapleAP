"""Use existing screen-space observations at cast time, never wait for a landing."""
from math import isfinite


def settings(job, grace):
    cfg = job.get("knockback")
    if cfg is None:
        return None
    if not isinstance(cfg, dict) or any(
        type(cfg.get(k)) not in (float, int) or not isfinite(cfg[k]) or cfg[k] <= 0
        for k in ("reach_px", "contact_px", "lookahead_sec", "approach_ratio", "pulse_sec")
    ) or cfg["approach_ratio"] > 1 or cfg["pulse_sec"] >= grace or cfg["contact_px"] >= cfg["reach_px"]:
        raise ValueError("Invalid knockback settings")
    return cfg


def inward_side(row, bounds, cfg, tolerance):
    """Only a threat on the inside can push us over the nearer edge."""
    # The patrol has already rejected a return on this frame (e.g. camera
    # registration still pending). A local monster cannot authorize a pulse.
    if (row.get("patrol_bounds") or {}).get("reason") == "buffer_ground_attack":
        return None
    x = row["position"][0]
    left, right, feet = bounds
    if not left < x < right:
        return None
    room = min(x-left, right-x)
    if room > cfg["reach_px"] or max(x-left, right-x) <= cfg["reach_px"]:
        return None
    inward = "left" if right-x < x-left else "right"
    sign = -1 if inward == "left" else 1
    for mob in (row.get("inference") or {}).get("tracks", ()):
        if (not mob["observed"] or mob.get("excluded") or not mob.get("same_band")
                or abs(mob["feet"]-feet) > tolerance):
            continue
        distance = sign * mob["dx"]
        if distance < 0:
            continue
        closing = max(0., -sign * mob["vel"][0])
        # A late collision near landing has less time to carry the player away.
        # Bound the forecast even if the tracker briefly overestimates velocity.
        approach = min(closing * cfg["lookahead_sec"], (cfg["reach_px"] - room) * cfg["approach_ratio"])
        if distance <= cfg["contact_px"] + approach:
            return inward
    return None
