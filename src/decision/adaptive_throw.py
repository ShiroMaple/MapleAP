"""Compare ground and jump releases on an attack already approved by the executor."""
from dataclasses import dataclass
from math import isfinite


def _number(value):
    return type(value) in (int, float) and isfinite(value)


@dataclass(frozen=True)
class ThrowSelection:
    mode: str
    melee_gap_px: float | None
    shadow_gap_px: float
    uncertainty_px: float
    press_lead_ms: float

    @classmethod
    def from_job(cls, job, profile):
        cfg = job.get("adaptive_throw")
        if (not cfg or not profile or not job.get("profile") or job["profile"] != profile.get("profile_name")
                or not profile.get("keybindings", {}).get("jump_combo")):
            return None
        if not isinstance(cfg, dict) or cfg.get("mode") not in ("off", "shadow", "adaptive"):
            raise ValueError("Invalid adaptive_throw.mode")
        if cfg["mode"] == "off":
            return None
        for key in ("melee_gap_px", "shadow_gap_px", "uncertainty_px", "press_lead_ms"):
            if key == "melee_gap_px" and cfg.get(key) is None:
                continue
            if not _number(cfg.get(key)) or cfg[key] <= 0:
                raise ValueError("Invalid adaptive_throw." + key)
        return cls(cfg["mode"], cfg.get("melee_gap_px"), cfg["shadow_gap_px"],
                   cfg["uncertainty_px"], cfg["press_lead_ms"])

    def choose(self, row, baseline, age, close):
        """Use capture-to-dispatch age only. Never read receipts or grant takeoff."""
        active = self.mode == "adaptive" and self.melee_gap_px is not None
        horizon = age + self.press_lead_ms / 1000
        limit = self.melee_gap_px or self.shadow_gap_px
        info = row["throw_choice"] = dict(
            mode="adaptive" if active else "shadow", calibrated=self.melee_gap_px is not None,
            baseline=baseline, horizon_ms=round(horizon * 1000, 2), melee_gap_px=limit)

        def finish(reason, proposal=baseline):
            selected = proposal if active else baseline
            info.update(reason=reason, proposed=proposal, selected=selected)
            return selected

        high = baseline == "high" or row.get("throw_mode") == "high"
        if row.get("knockback_inward"):
            return finish("knockback")
        if (age < 0 or row.get("phase") != "combat" or not row.get("eligible")
                or row.get("side") not in ("left", "right") or row.get("side") != row.get("facing")
                or any(row.get(k) for k in ("travel", "supply", "head_only", "local_reacquired",
                                             "camera_rebuilding", "paired_airborne", "stationary_mode"))
                or (row.get("camera") or {}).get("view") not in ("stable", "shift")
                or (row.get("localization") or {}).get("state") not in (None, "confirmed")):
            return finish("unconfirmed")
        if (row.get("patrol_bounds") or {}).get("state") not in (None, "inside"):
            return finish("boundary")
        inf = row.get("inference") or {}
        ref = row.get("platform") or {}
        dx, dy = row.get("target_dx"), row.get("target_dy")
        sign = 1 if row["side"] == "right" else -1
        if not _number(dx) or not _number(dy) or sign * dx <= 0:
            return finish("unconfirmed")
        tolerance = close["floor_tolerance_px"]
        floor = ref.get("feet", row.get("throw_feet"))
        if not _number(floor):
            return finish("no_floor")
        player_vx = inf.get("player_vx")
        complete = (_number(player_vx) and inf.get("camera_compensated") is True
                    and not inf.get("gap_reset") and not inf.get("reset_reason"))
        target = nearest = None
        observed = 0
        for track in inf.get("tracks", ()):
            measured = track.get("observed") is True
            observed += int(measured)
            feet, distance = track.get("feet"), track.get("dx")
            if not _number(feet) or not _number(distance):
                complete = False
                continue
            if abs(feet - floor) > tolerance:
                continue
            width, velocity = track.get("width_px"), track.get("vel")
            if (not _number(width) or width <= 0 or not isinstance(velocity, (tuple, list))
                    or not velocity or not _number(velocity[0])):
                complete = False
                continue
            if (track.get("id") is not None and track["id"] == inf.get("target_track_id")
                    and track.get("species") == row.get("target_species")
                    and distance == dx and track.get("dy") == dy):
                target = track
            # Even a tentative front monster can intercept the throw. A
            # prediction may veto a downgrade, never justify one by itself.
            front = sign * distance
            closing = sign * ((player_vx if _number(player_vx) else 0.) - velocity[0])
            if max(front, front - closing * horizon) < -width / 2:
                continue
            closing = max(0., closing)
            projected = max(0., front - closing * horizon)
            gap = projected - width / 2
            if nearest is None or gap < nearest[0]:
                nearest = gap, projected, closing, track
        if nearest is not None:
            gap, projected, closing, threat = nearest
            info.update(nearest_id=threat.get("id"), dx_px=threat["dx"], width_px=threat["width_px"],
                        observed=threat.get("observed"), closing_px_s=round(closing, 2),
                        expected_dx_px=round(projected, 2), expected_gap_px=round(gap, 2))
        if high:
            return finish("terrain_high")
        if nearest is None:
            return finish("no_track")
        if (not complete or not target or not _number(inf.get("direct_count")) or observed < inf["direct_count"]
                or observed != inf.get("observed_count")):
            return finish("incomplete")
        risk = gap <= limit + self.uncertainty_px
        if inf.get("evidence") == "predicted":
            # A marked jump has already passed the independent takeoff gate.
            # Never turn an unmarked blind throw into a jump. A calibrated
            # overlap can discard just this speculative cast, without a timer.
            if (baseline == "ground" and risk and inf.get("adopted")
                    and row.get("reason") == "local_attack" and not target.get("observed")):
                return finish("predicted_melee", "skip")
            return finish("prediction")
        if risk or projected <= close["max_dx_px"] or row.get("close_throw"):
            return finish("melee_risk")
        if (baseline != "low" or row.get("throw_mode") != "normal"
                or inf.get("evidence") != "direct" or not target.get("observed")
                or target.get("excluded") or target.get("state") != "visible"
                or row.get("marked_low")):
            return finish("keep_cast")
        if (not ref or not row.get("position") or not _number(row.get("throw_feet"))
                or abs(row["throw_feet"] - floor) > tolerance
                or min(ref["x"] - ref["left"], ref["right"] - ref["x"]) <= close["min_edge_margin_px"]):
            return finish("support")
        if row.get("ground_path") != "clear":
            return finish("ground_path")
        return finish("clear_lane", "ground")
