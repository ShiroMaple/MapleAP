"""Version-independent attack ranges and job combat strategies."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
import math
from typing import Any

from src.decision.throw_cone import ThrowCone
from src.decision.adaptive_throw import ThrowSelection

STRATEGY_DIRECT = "direct"
STRATEGY_THROW = "throw"
_BOOL_LOCAL_KEYS = ("allow_prediction", "prediction_only")
_INCOMPATIBLE_DIRECT_MODES = ("jump_basic", "jump_throw")


def _num(value: Any) -> float | None:
    if isinstance(value, (bool, str, bytes)):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def validate_close_throw_cfg(cfg: Any) -> dict[str, float] | None:
    """Validate optional job-level close_throw settings; returns None when disabled."""
    if cfg is None:
        return None
    if not isinstance(cfg, Mapping):
        raise ValueError("close_throw cfg must be a mapping")
    enabled = cfg.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("close_throw.enabled must be a bool")
    if not enabled:
        return None
    bounds = (
        ("max_dx_px", True), ("floor_tolerance_px", True),
        ("min_edge_margin_px", False), ("min_frame_margin_sec", True),
    )
    out: dict[str, float] = {}
    for key, positive in bounds:
        val = _num(cfg.get(key)) if key in cfg else None
        if val is None or (val <= 0.0 if positive else val < 0.0):
            raise ValueError(f"Missing or invalid close_throw setting: {key}")
        out[key] = val
    return out


def _validate_local_battle_flags(cfg: Any) -> Mapping[str, Any] | None:
    if not isinstance(cfg, Mapping):
        if cfg is None:
            return None
        raise ValueError("local_battle cfg must be a mapping")
    if not cfg:
        return None
    if "enabled" in cfg:
        if type(cfg["enabled"]) is not bool:
            raise ValueError("local_battle.enabled must be a bool")
        if not cfg["enabled"]:
            return None
    for key in _BOOL_LOCAL_KEYS:
        if key in cfg and type(cfg[key]) is not bool:
            raise ValueError(f"Invalid local_battle bool setting: {key}")
    return cfg


def _validate_horizontal(reach: float, deadzone: float) -> tuple[float, float]:
    r, d = _num(reach), _num(deadzone)
    if r is None or r <= 0.0:
        raise ValueError("reach must be a positive finite number")
    if d is None or not 0.0 <= d < r:
        raise ValueError("deadzone must satisfy 0 <= deadzone < reach")
    return r, d


class AttackRange(ABC):
    """Shared horizontal and offset helpers for immutable attack range definitions."""

    kind: str
    reach: float
    deadzone: float
    feet_offset: float
    plate_offset: float

    def _init_common(self) -> None:
        reach, deadzone = _validate_horizontal(self.reach, self.deadzone)
        feet_off, plate_off = _num(self.feet_offset), _num(self.plate_offset)
        if feet_off is None or plate_off is None:
            raise ValueError(f"{type(self).__name__} offsets must be finite numbers")
        object.__setattr__(self, "reach", reach)
        object.__setattr__(self, "deadzone", deadzone)
        object.__setattr__(self, "feet_offset", feet_off)
        object.__setattr__(self, "plate_offset", plate_off)

    @property
    def max_dx(self) -> float:
        return self.reach - self.deadzone

    @property
    def origin_offset(self) -> float:
        return self.feet_offset + self.plate_offset

    def with_reach(self, reach: float) -> AttackRange:
        return replace(self, reach=reach)

    def in_horizontal(self, dx: float, *, pad: float = 0.0) -> bool:
        dx_val, pad_val = _num(dx), _num(pad)
        if dx_val is None or pad_val is None or pad_val < 0.0:
            return False
        limit = self.max_dx + pad_val if pad_val else self.max_dx
        return self.deadzone < abs(dx_val) <= limit

    @abstractmethod
    def allows_floor(self, player_feet: float, target_feet: float) -> bool:
        """Limit the floor difference independently of the release height."""

    @abstractmethod
    def contains(self, dx: float, dy: float, jumping: bool = False) -> bool:
        """Evaluate the vertical envelope at a given horizontal displacement."""

    def in_range(
        self, dx: float, dy: float, player_feet: float | None = None,
        target_feet: float | None = None, *, jumping: bool = False,
    ) -> bool:
        if not self.in_horizontal(dx):
            return False
        if (player_feet is None) != (target_feet is None):
            return False
        if player_feet is not None and not self.allows_floor(player_feet, target_feet):
            return False
        return self.contains(dx, dy, jumping)


@dataclass(frozen=True)
class RectAttackRange(AttackRange):
    """Rectangular attack envelope driven by density up/down and floor tolerance."""

    reach: float
    deadzone: float
    up: float
    down: float
    floor_tolerance: float
    feet_offset: float = 0.0
    plate_offset: float = 0.0
    vertical_padding: int = 0
    kind: str = "rect"

    def __post_init__(self) -> None:
        self._init_common()
        up, down, tol = _num(self.up), _num(self.down), _num(self.floor_tolerance)
        if up is None or up < 0.0 or down is None or down < 0.0 or tol is None or tol < 0.0:
            raise ValueError("RectAttackRange vertical bounds must be non-negative finite numbers")
        object.__setattr__(self, "up", up)
        object.__setattr__(self, "down", down)
        object.__setattr__(self, "floor_tolerance", tol)

    def allows_floor(self, player_feet: float, target_feet: float) -> bool:
        pf, tf = _num(player_feet), _num(target_feet)
        return pf is not None and tf is not None and abs(tf - pf) <= self.floor_tolerance

    def contains(self, dx: float, dy: float, jumping: bool = False) -> bool:
        dy_val = _num(dy)
        return _num(dx) is not None and dy_val is not None and -self.up <= dy_val <= self.down

    def allows_point(self, point: Mapping[str, Any], ref_feet: float) -> bool:
        if not isinstance(point, Mapping):
            return False
        cy, feet, base = _num(point.get("center_y")), _num(point.get("feet")), _num(ref_feet)
        if cy is None or feet is None or base is None:
            return False
        return self.allows_floor(base, feet) and self.contains(0, cy - (base - self.feet_offset))


@dataclass(frozen=True)
class ConeAttackRange(AttackRange):
    """ThrowCone-backed range preserving max_rise_px, jump lift, and apex lift."""

    cone: Any
    reach: float
    deadzone: float
    plate_offset: float = 0.0
    feet_offset: float = 0.0
    apex_lift_px: float = 0.0
    vertical_padding: int = 0
    kind: str = "cone"

    def __post_init__(self) -> None:
        if self.cone is None:
            raise ValueError("ConeAttackRange requires a cone")
        self._init_common()
        apex = _num(self.apex_lift_px)
        if apex is None or apex < 0.0:
            raise ValueError("apex_lift_px must be a non-negative finite number")
        object.__setattr__(self, "apex_lift_px", apex)

    @property
    def max_rise_px(self) -> float:
        return float(getattr(self.cone, "max_rise_px", math.inf))

    @property
    def jump_lift_px(self) -> float:
        return float(getattr(self.cone, "jump_lift_px", 0.0))

    def allows_floor(self, player_feet: float, target_feet: float) -> bool:
        pf, tf = _num(player_feet), _num(target_feet)
        return pf is not None and tf is not None and bool(self.cone.allows_floor(pf, tf))

    def contains(self, dx: float, dy: float, jumping: bool = False) -> bool:
        return bool(self.cone.contains(dx, dy, jumping))

    def contains_apex(self, dx: float, dy: float, apex_lift_px: float | None = None) -> bool:
        lift = self.apex_lift_px if apex_lift_px is None else _num(apex_lift_px)
        dy_val = _num(dy)
        if lift is None or lift < 0.0 or dy_val is None:
            return False
        return bool(self.cone.contains(dx, dy_val + lift, False))

    def targets(
        self, points: Iterable[Mapping[str, Any]], x: float, origin_y: float, *, jumping: bool = False,
    ) -> list[Mapping[str, Any]]:
        return self.cone.targets(points, x, origin_y, self.deadzone, self.reach, jumping)


def resolve_attack_range(
    policy: Any, *, reach: float | None = None, plate_offset: float = 0.0, feet_offset: float = 0.0,
) -> AttackRange:
    """Resolve the active AttackRange from a policy, supporting legacy policy.cone stubs."""
    cfg = policy.cfg
    want_reach = float(reach if reach is not None else cfg.reach)
    want_deadzone = float(cfg.deadzone)
    rng = getattr(policy, "attack_range", None)
    cone = getattr(policy, "cone", None)
    if rng is not None:
        if getattr(rng, "kind", None) == "cone" and cone is not None and rng.cone is not cone:
            return replace(rng, cone=cone, reach=want_reach, deadzone=want_deadzone)
        if rng.reach != want_reach or rng.deadzone != want_deadzone:
            return replace(rng, reach=want_reach, deadzone=want_deadzone)
        return rng
    if cone is not None:
        terrain = getattr(policy, "terrain", None) or {}
        apex = _num(terrain.get("apex_lift_px")) if isinstance(terrain, Mapping) else None
        return ConeAttackRange(
            cone, reach=want_reach, deadzone=want_deadzone,
            plate_offset=float(getattr(policy, "plate_offset", plate_offset)),
            feet_offset=float(feet_offset),
            apex_lift_px=apex if apex is not None and apex >= 0.0 else 0.0,
        )
    raise ValueError("Policy is missing attack_range")


class AttackStrategy(ABC):
    """Base combat strategy with safe defaults for direct and throw implementations."""

    name: str = ""
    supports_stationary = False
    supports_occlusion_review = False
    supports_camera_reacquire = False

    @abstractmethod
    def validate(self, loadout: Mapping[str, Any], job: Mapping[str, Any]) -> None:
        raise NotImplementedError

    def validate_local_battle(self, local_cfg: Any) -> None:
        _validate_local_battle_flags(local_cfg)

    def configure(self, pipe: Any, job: Mapping[str, Any], profile: Mapping[str, Any] | None = None) -> None:
        pipe.vertical_padding = 0

    @staticmethod
    def _apply_reach(previous: Any, reach: float | None) -> None:
        if reach is not None:
            r, _ = _validate_horizontal(reach, previous.cfg.deadzone)
            previous.cfg = replace(previous.cfg, reach=r)

    @abstractmethod
    def bind_policy(
        self, previous: Any, job: Mapping[str, Any], density: Any, plate_offset: float,
        jumping: bool, shot_events: Any = None, *, support: Any = None, reach: float | None = None,
    ) -> Any:
        raise NotImplementedError

    @abstractmethod
    def prioritize(self, row, at, *, policy, direct=(), ref=None) -> None:
        """Attach the current combat choice without extending walk permissions."""

    def close_throw_cfg(self, job: Mapping[str, Any], policy: Any) -> dict[str, float] | None:
        if validate_close_throw_cfg(job.get("close_throw")) is not None:
            raise ValueError(f"{self.name} strategy is incompatible with close_throw")
        return None

    def obstructed_fallback(
        self, policy: Any, row: Mapping[str, Any], offset: tuple[float, float], now: float,
    ) -> bool:
        return False

    def local_apex(
        self, policy: Any, row: dict[str, Any],
        direct: Iterable[Mapping[str, Any]] = (), offset: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        return None

    def promote_close_throw(
        self, row: dict[str, Any], captured: float, clock: Any, *, policy: Any,
        direct: Iterable[Mapping[str, Any]], close_throw: Mapping[str, float] | None,
        offset: tuple[float, float], blocked: bool = False,
    ) -> None:
        return None

    def reset(self, policy: Any, support: Any) -> None:
        policy.support = support


class DirectStrategy(AttackStrategy):
    """Direct rectangular attack strategy (no jump-basic/jump-throw, close-throw, apex, or occlusion)."""

    name = STRATEGY_DIRECT
    supports_stationary = True

    def validate(self, loadout: Mapping[str, Any], job: Mapping[str, Any]) -> None:
        if job.get("throw_cone") is not None:
            raise ValueError("direct strategy is incompatible with throw_cone")
        mode = loadout.get("attack_mode")
        if mode in _INCOMPATIBLE_DIRECT_MODES:
            raise ValueError(f"direct strategy is incompatible with {mode} mode")
        if validate_close_throw_cfg(job.get("close_throw")) is not None:
            raise ValueError("direct strategy is incompatible with close_throw")
        review = job.get("occlusion_review")
        if review is not None and (not isinstance(review, Mapping) or review.get("enabled", True)):
            raise ValueError("direct strategy is incompatible with occlusion_review")
        self.validate_local_battle(job.get("local_battle"))

    def validate_local_battle(self, local_cfg: Any) -> None:
        cfg = _validate_local_battle_flags(local_cfg)
        if cfg is not None and (cfg.get("allow_prediction") is not True or cfg.get("prediction_only") is not True):
            raise ValueError(
                "local_battle requires ThrowPolicy unless allow_prediction=True and prediction_only=True"
            )

    def bind_policy(
        self, previous: Any, job: Mapping[str, Any], density: Any, plate_offset: float,
        jumping: bool, shot_events: Any = None, *, support: Any = None, reach: float | None = None,
    ) -> Any:
        self._apply_reach(previous, reach)
        attack_range = RectAttackRange(
            reach=float(previous.cfg.reach), deadzone=float(previous.cfg.deadzone),
            up=float(density.up), down=float(density.down),
            floor_tolerance=float(density.floor_tolerance),
            feet_offset=float(density.feet_offset), plate_offset=float(plate_offset),
        )
        previous.attack_range = attack_range
        previous.plate_offset = float(plate_offset)
        previous.origin_offset = attack_range.origin_offset
        return previous

    def prioritize(
        self, row: dict[str, Any], at: float, *, policy: Any,
        direct: Iterable[Mapping[str, Any]] = (), ref: Mapping[str, Any] | None = None,
    ) -> None:
        if not ref or not row.get("eligible") or row.get("facing") not in ("left", "right"):
            return
        rng = resolve_attack_range(policy)
        ref_x, ref_feet = ref["x"], ref["feet"]
        origin_y = ref_feet - rng.feet_offset
        face_left = row["facing"] == "left"
        row["visible_side"] = sorted({
            h["species"] for h in direct for a, b, c, d in (h["box"],)
            if ((a + c) / 2, d) in policy.confirmed
            and ((a + c) / 2 < ref_x) == face_left
            and rng.in_range((a + c) / 2 - ref_x, (b + d) / 2 - origin_y, ref_feet, d)
        })


class ThrowStrategy(AttackStrategy):
    """Throw-cone strategy wrapping ThrowPolicy, trajectory, close-throw, and apex logic."""

    name = STRATEGY_THROW
    supports_stationary = True
    supports_occlusion_review = True
    supports_camera_reacquire = True

    def validate(self, loadout: Mapping[str, Any], job: Mapping[str, Any]) -> None:
        cone = job.get("throw_cone")
        if not isinstance(cone, Mapping):
            raise ValueError("throw strategy requires throw_cone settings")
        ThrowCone(cone)
        validate_close_throw_cfg(job.get("close_throw"))
        self.validate_local_battle(job.get("local_battle"))

    def configure(self, pipe: Any, job: Mapping[str, Any], profile: Mapping[str, Any] | None = None) -> None:
        cone = job["throw_cone"]
        pipe.cfg["trajectory"] = cone.get("trajectory")
        selection = ThrowSelection.from_job(job, profile)
        if selection is not None:
            pipe.cfg["adaptive_throw"] = asdict(selection)
        pipe.vertical_padding = cone["search_padding_px"]

    def bind_policy(
        self, previous: Any, job: Mapping[str, Any], density: Any, plate_offset: float,
        jumping: bool, shot_events: Any = None, *, support: Any = None, reach: float | None = None,
    ) -> Any:
        from src.decision.throw_policy import ThrowPolicy

        self._apply_reach(previous, reach)
        policy = ThrowPolicy(previous, job["throw_cone"], density, plate_offset, jumping, shot_events)
        if support is not None:
            policy.support = support
        return policy

    def close_throw_cfg(self, job: Mapping[str, Any], policy: Any) -> dict[str, float] | None:
        return resolve_close_throw_cfg(job, policy)

    def prioritize(
        self, row: dict[str, Any], at: float, *, policy: Any,
        direct: Iterable[Mapping[str, Any]] = (), ref: Mapping[str, Any] | None = None,
    ) -> None:
        policy.prioritize(row, at)

    def obstructed_fallback(
        self, policy: Any, row: Mapping[str, Any], offset: tuple[float, float], now: float,
    ) -> bool:
        return bool(policy.obstructed_fallback(row, offset, now))

    def local_apex(
        self, policy: Any, row: dict[str, Any],
        direct: Iterable[Mapping[str, Any]] = (), offset: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        policy.local_apex(row, direct, offset)

    def promote_close_throw(
        self, row: dict[str, Any], captured: float, clock: Any, *, policy: Any,
        direct: Iterable[Mapping[str, Any]], close_throw: Mapping[str, float] | None,
        offset: tuple[float, float], blocked: bool = False,
    ) -> None:
        ct = close_throw
        if (ct is None or blocked or not getattr(policy, "jumping", False) or not hasattr(policy, "cone")
                or row.get("phase") != "combat" or row.get("travel") or row.get("supply")
                or row.get("head_only") or row.get("camera_rebuilding") or row.get("local_reacquired")
                or row.get("camera", {}).get("view") not in ("stable", "shift")
                or row.get("reason") not in ("direct", "cooldown", "local_attack")
                or row.get("action") not in ("attack", "wait") or row.get("eligible") is not True
                or row.get("throw_mode") == "high"):
            return
        if row["reason"] == "local_attack" and (row.get("inference") or {}).get("evidence") != "direct":
            return
        pos, side, ref = row.get("position"), row.get("side"), row.get("platform")
        if (not pos or len(pos) != 2 or side not in ("left", "right") or row.get("facing") != side
                or not ref or not ref["left"] < ref["x"] < ref["right"]):
            return
        room = ref["x"] - ref["left"] if side == "left" else ref["right"] - ref["x"]
        if room <= max(policy.cfg.margin, ct["min_edge_margin_px"]):
            return
        age_sec = max(float(row.get("age_ms", 0.0)), (clock() - captured) * 1000.0) / 1000.0
        if age_sec < 0.0 or policy.cfg.grace - age_sec < ct["min_frame_margin_sec"]:
            return
        rng = resolve_attack_range(policy)
        origin, feet_ref = pos[1] - policy.origin_offset, pos[1] - policy.plate_offset
        max_dx = min(ct["max_dx_px"], rng.max_dx)
        require_exact = row["reason"] == "local_attack"
        orig_sp, orig_dx, orig_dy = row.get("target_species"), row.get("target_dx"), row.get("target_dy")

        def same_xy(a_dx: float | None, a_dy: float | None, b_dx: float, b_dy: float) -> bool:
            return a_dx is not None and a_dy is not None and abs(a_dx - b_dx) <= 1e-6 and abs(a_dy - b_dy) <= 1e-6

        matches = []
        for hit in direct:
            box, species = hit.get("box"), hit.get("species")
            if not box or len(box) != 4 or not species:
                continue
            l, top, r, bottom = box
            if not (l < r and top < bottom):
                continue
            tx, ty, feet = (l + r) / 2.0, (top + bottom) / 2.0, float(bottom)
            dx, dy = tx - pos[0], ty - origin
            if ((dx < 0.0) != (side == "left") or not (rng.deadzone < abs(dx) <= max_dx)
                    or not (ref["left"] <= tx <= ref["right"] and abs(feet - ref["feet"]) <= ct["floor_tolerance_px"])
                    or not rng.contains(dx, dy, False)
                    or policy.upper_step(dict(x=tx, center_y=ty, feet=feet), origin, feet_ref)):
                continue
            if require_exact and (species != orig_sp or not same_xy(orig_dx, orig_dy, dx, dy)):
                continue
            if any(sp == species and same_xy(rdx, rdy, dx, dy) for sp, rdx, rdy, _ in policy.rejected):
                continue
            matched_mode = next(
                (info for (mx, my), info in policy.modes.items() if info[1][0] == species and same_xy(mx, my, dx, dy)),
                None,
            )
            if matched_mode is not None and matched_mode[0] != "normal":
                continue
            if policy.terrain:
                wx, wy = tx - offset[0], ty - offset[1]
                if policy.surface and policy.surface.classify(
                        wx - dx, wy - dy, wx, wy, policy.terrain["clearance_px"], 0) != "normal":
                    continue
                attempt = policy.feedback.near(species, wx, feet - offset[1])
                if attempt and (attempt.mode == "high" or attempt.misses >= policy.terrain["misses"]):
                    continue
            matches.append((abs(dx), abs(dy), dx, dy, species, tx, feet, matched_mode))
        if not matches:
            return
        _, _, dx, dy, species, _, _, matched_mode = min(matches)
        same_target = orig_sp == species and same_xy(orig_dx, orig_dy, dx, dy)
        if not same_target:
            row.update(target_species=species, target_dx=dx, target_dy=dy)
            if isinstance(row.get("inference"), dict):
                row["inference"] = dict(row["inference"], target_track_id=None, target_species=species,
                                        target_dx=dx, target_dy=dy, evidence="direct")
            if matched_mode is None:
                row.pop("aim", None)
                row.pop("target_hp", None)
        if matched_mode is not None and (not same_target or "aim" not in row):
            _, aim, mx, mfeet = matched_mode
            row.update(aim=aim, target_hp=policy.feedback.health(policy.image, mx, mfeet))
        row.update(stationary=False, throw_mode="normal", close_throw=True, combat_lock=True)

    def reset(self, policy: Any, support: Any) -> None:
        super().reset(policy, support)
        policy.surface = None
        policy.feedback.attempts.clear()
        policy.upper_sightings.clear()


_STRATEGIES: dict[str, type[AttackStrategy]] = {
    STRATEGY_DIRECT: DirectStrategy,
    STRATEGY_THROW: ThrowStrategy,
}


def resolve_close_throw_cfg(job: Mapping[str, Any], policy: Any) -> dict[str, float] | None:
    """Validate close_throw against a ThrowPolicy (kept for _close_throw_cfg callers)."""
    from src.decision.throw_policy import ThrowPolicy

    cfg = validate_close_throw_cfg(job.get("close_throw"))
    if cfg is None or not isinstance(policy, ThrowPolicy) or not policy.jumping:
        return None
    if not policy.cfg.deadzone < cfg["max_dx_px"] <= policy.cfg.reach:
        raise ValueError("Invalid close_throw.max_dx_px bounds")
    if cfg["min_frame_margin_sec"] >= policy.cfg.grace:
        raise ValueError("Invalid close_throw.min_frame_margin_sec bounds")
    return cfg


def _extract_loadout_job(profile: Mapping[str, Any]) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]:
    if not isinstance(profile, Mapping):
        raise ValueError("profile must be a mapping")
    loadout = profile.get("loadout")
    if loadout is None:
        return None, None
    if not isinstance(loadout, Mapping):
        raise ValueError("profile.loadout must be a mapping")
    job = loadout.get("job")
    if job is None:
        return loadout, None
    if not isinstance(job, Mapping):
        raise ValueError("profile.loadout.job must be a mapping")
    return loadout, job


def strategy_name(job: Mapping[str, Any]) -> str:
    """Resolve old configurations and explicit jobs against one strategy registry."""
    default = STRATEGY_THROW if job.get("throw_cone") is not None else STRATEGY_DIRECT
    name = job.get("attack_strategy", default)
    if not isinstance(name, str) or name not in _STRATEGIES:
        raise ValueError(f"Unknown attack_strategy: {name!r}")
    return name


def validate_strategy(profile: Mapping[str, Any]) -> str:
    """Validate profile combat strategy and return its identifier ('direct' or 'throw')."""
    loadout, job = _extract_loadout_job(profile)
    if job is None:
        return STRATEGY_DIRECT
    name = strategy_name(job)
    _STRATEGIES[name]().validate(loadout or {}, job)
    return name


def create_strategy(profile: Mapping[str, Any]) -> AttackStrategy:
    """Validate profile and construct the matching combat strategy instance."""
    return _STRATEGIES[validate_strategy(profile)]()
