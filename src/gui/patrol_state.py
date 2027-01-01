"""Pure desktop projection of a v15 run. No authority to emit game input."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from src.core.game_profiles import calibration_id

from src.core.config import config
from src.core.paths import get_runtime_root
from src.decision.loadout import resolve, with_identity_job
from src.decision.runtime_bindings import BINDING_CLI_FLAGS, apply_runtime_bindings


def _flag_value(arguments: tuple[str, ...] | list[str], key: str) -> str:
    try:
        idx = arguments.index(key)
    except ValueError as exc:
        raise ValueError(f"Missing {key}") from exc
    if idx + 1 >= len(arguments):
        raise ValueError(f"Missing value for {key}")
    val = arguments[idx + 1]
    if not isinstance(val, str) or not val.strip() or val.startswith("--"):
        raise ValueError(f"Invalid value for {key}")
    return val


def _flag_values(arguments: tuple[str, ...] | list[str], key: str) -> tuple[str, ...]:
    values: list[str] = []
    idx = 0
    while idx < len(arguments):
        if arguments[idx] == key:
            if idx + 1 >= len(arguments):
                raise ValueError(f"Missing value for {key}")
            val = arguments[idx + 1]
            if not isinstance(val, str) or not val.strip() or val.startswith("-"):
                raise ValueError(f"Invalid value for {key}")
            values.append(val)
            idx += 2
            continue
        idx += 1
    return tuple(values)


def _optional_flag_value(arguments: tuple[str, ...] | list[str], key: str) -> str | None:
    indices = [idx for idx, token in enumerate(arguments) if token == key]
    if not indices:
        return None
    if len(indices) > 1:
        raise ValueError(f"Duplicate {key}")
    idx = indices[0]
    if idx + 1 >= len(arguments):
        raise ValueError(f"Missing value for {key}")
    val = arguments[idx + 1]
    if not isinstance(val, str) or not val.strip() or val.startswith("--"):
        raise ValueError(f"Invalid value for {key}")
    return val


def _strip_flag_pair(args: list[str], key: str) -> list[str]:
    out: list[str] = []
    idx = 0
    while idx < len(args):
        if args[idx] == key:
            idx += 2 if idx + 1 < len(args) else 1
            continue
        out.append(args[idx])
        idx += 1
    return out


@dataclass(frozen=True)
class Round:
    """Validated snapshot for a single session, replaced atomically on live edits."""
    arguments: tuple[str, ...]
    character: str
    attack: str
    trigger: str
    hide_key: str
    duration: int | None
    execute: bool
    stationary: bool
    profile: str = ""
    job: str = ""
    disabled_buffs: tuple[str, ...] = ()
    jump_macros: bool = False
    attack_binding: str = ""
    pet_food_key: str = ""
    low_trigger: str = ""
    high_trigger: str = ""
    hp_key: str = ""
    mp_key: str = ""

    @classmethod
    def from_arguments(cls, profile, arguments):
        """Alias for prepare() constructing a validated round from CLI arguments."""
        return cls.prepare(profile, arguments)

    @classmethod
    def prepare(cls, profile, arguments):
        arg_list = list(arguments)
        active = "--execute" in arg_list
        read_only = "--read-only" in arg_list
        if (profile not in config.list_profiles() or _flag_value(arg_list, "--profile") != profile
                or active == read_only):
            raise ValueError("Invalid patrol configuration")
        unlimited = "--unlimited" in arg_list
        has_seconds = "--seconds" in arg_list
        if unlimited == has_seconds:
            raise ValueError("Specify exactly one of --unlimited or --seconds")
        if unlimited:
            duration = None
        else:
            duration = int(_flag_value(arg_list, "--seconds"))
            if duration <= 0:
                raise ValueError("Invalid patrol duration")
        jump_macros = "--jump-macros" in arg_list
        if jump_macros and not active:
            raise ValueError("--jump-macros requires --execute")
        raw = with_identity_job(config.profile_data(profile), _optional_flag_value(arg_list, "--identity-job"))
        job = _flag_value(arg_list, "--job")
        character = _flag_value(arg_list, "--character")
        attack_key = _flag_value(arg_list, "--attack-key")
        overrides = {field: _optional_flag_value(arg_list, flag) for flag, field in BINDING_CLI_FLAGS}
        resolved = resolve(raw, job, character, execute=active, attack_key=attack_key)
        resolved = apply_runtime_bindings(resolved, **overrides)
        if jump_macros:
            from tools.patrol_assist import load_macro_config
            load_macro_config(raw, job, character, resolved_profile=resolved)
        bindings = resolved["keybindings"]
        runtime_bindings = resolved["loadout"].get("runtime_bindings", {})
        return cls(
            tuple(arg_list),
            character,
            resolved["loadout"]["attack_mode"],
            attack_key,
            bindings.get("exit_hide", {}).get("key", ""),
            duration,
            active,
            "--stationary" in arg_list,
            profile=profile,
            job=job,
            disabled_buffs=_flag_values(arg_list, "--disable-buff"),
            jump_macros=jump_macros,
            attack_binding=runtime_bindings.get("attack_binding", ""),
            pet_food_key=runtime_bindings.get("pet_food_key", ""),
            low_trigger=runtime_bindings.get("low_trigger", ""),
            high_trigger=runtime_bindings.get("high_trigger", ""),
            hp_key=runtime_bindings.get("hp_key", ""),
            mp_key=runtime_bindings.get("mp_key", ""),
        )

    def segment(self, seconds, *, resume=False):
        args = list(self.arguments)
        if self.duration is None:
            if seconds is not None:
                raise ValueError("Invalid patrol duration")
            args = _strip_flag_pair(args, "--seconds")
            if "--unlimited" not in args:
                args.append("--unlimited")
        else:
            if seconds is None or type(seconds) is bool or not 0 < seconds <= self.duration:
                raise ValueError("Invalid patrol duration")
            args = [tok for tok in args if tok != "--unlimited"]
            if "--seconds" in args:
                args[args.index("--seconds") + 1] = str(seconds)
            else:
                args.extend(["--seconds", str(seconds)])
        if resume and "--edit-bounds" in args:
            args.remove("--edit-bounds")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        prefix = "norecord" if "--final-only" in args else "record"
        output = Path(get_runtime_root()) / "build" / "v015" / "gui" / self.character / f"{prefix}_{stamp}"
        return [*args, "--scene", "desktop", "--output", str(output)], output

    @property
    def record_mode(self) -> str:
        """Decode the recording choice from the validated automatic segment flags."""
        if "--strike-samples" in self.arguments:
            return "strikes"
        if "--no-tail" in self.arguments:
            return "final_only"
        return "final_tail" if "--final-only" in self.arguments else "full"

    def manual_segment(self) -> tuple[list[str], Path]:
        """Allocate a fresh recording identity only at launch, never during a settings diff."""
        args = self.manual_arguments()
        record_id = datetime.now().strftime("manual_%Y%m%d_%H%M%S_%f")
        output = Path(get_runtime_root()) / "build" / "v015" / "gui" / self.character / record_id
        args.extend(["--record-mode", self.record_mode, "--record-id", record_id])
        return args, output

    def manual_arguments(self) -> list[str]:
        """Build the strict manual-assist allowlist without recording or combat flags."""
        if not (self.profile and self.job and self.character):
            raise ValueError("Missing manual assist identity")
        args = [
            "--manual-assist",
            "--profile", self.profile,
            "--job", self.job,
            "--character", self.character,
            "--execute" if self.execute else "--read-only",
        ]
        if "--identity-job" in self.arguments:
            args.extend(["--identity-job", _flag_value(self.arguments, "--identity-job")])
        if "--no-hp-stop" in self.arguments:
            args.append("--no-hp-stop")
        else:
            for field in ("--hp-stop-pct", "--hp-stop-action", "--town-key"):
                if field in self.arguments:
                    args.extend([field, _flag_value(self.arguments, field)])
        for buff_id in self.disabled_buffs:
            if not isinstance(buff_id, str) or not buff_id.strip() or buff_id.startswith("-"):
                raise ValueError("Invalid disabled buff ID")
            args.extend(["--disable-buff", buff_id])
        if self.execute and self.jump_macros:
            args.append("--jump-macros")
        if self.attack in ("basic", "jump_basic") and (self.attack_binding or self.jump_macros):
            args.append("--basic-binding")
        for flag, field in BINDING_CLI_FLAGS:
            value = getattr(self, field)
            if value:
                args.extend([flag, value])
        return args

    def live_settings(self):
        from src.decision.live_settings import LiveSettings
        priority = _optional_flag_value(self.arguments, "--stationary-return-priority-px")
        return LiveSettings(
            float(_flag_value(self.arguments, "--hp-pct")),
            float(_flag_value(self.arguments, "--mp-pct")),
            "--skip-aligned-turn" in self.arguments,
            "--one-shot" in self.arguments,
            stationary_return_priority_px=int(priority) if priority is not None else None,
        )

    def requires_reload(self, other: "Round") -> bool:
        def fixed_args(plan):
            args = _strip_flag_pair(list(plan.arguments), "--hp-pct")
            args = _strip_flag_pair(args, "--mp-pct")
            if "--stationary-return-priority-px" in other.arguments:
                args = _strip_flag_pair(args, "--stationary-return-priority-px")
            return [v for v in args if v not in ("--one-shot", "--skip-aligned-turn")]
        return fixed_args(self) != fixed_args(other)

    def without_edit_bounds(self) -> "Round":
        if "--edit-bounds" not in self.arguments:
            return self
        return replace(self, arguments=tuple(tok for tok in self.arguments if tok != "--edit-bounds"))

    @property
    def atlas_path(self) -> str:
        return _flag_value(self.arguments, "--platform-atlas") if "--platform-atlas" in self.arguments else ""

    def with_atlas(self, atlas_path: str) -> "Round":
        """Validate and update or clear ``--platform-atlas`` on this round."""
        if not isinstance(atlas_path, str):
            raise ValueError("Invalid platform atlas path")
        if self.stationary or "--floor-strategy" not in self.arguments:
            raise ValueError("Platform atlas requires same floor mode")
        if _flag_value(self.arguments, "--floor-strategy") != "same":
            raise ValueError("Platform atlas requires same floor mode")
        text = atlas_path.strip()
        if text:
            if not (self.profile and self.job and self.character):
                raise ValueError("Missing round identity")
            raw = with_identity_job(config.profile_data(self.profile), _optional_flag_value(self.arguments, "--identity-job"))
            resolved = resolve(raw, self.job, self.character, execute=self.execute, attack_key=self.trigger)
            resolved = apply_runtime_bindings(
                resolved,
                attack_binding=self.attack_binding or None,
                pet_food_key=self.pet_food_key or None,
                low_trigger=self.low_trigger or None,
                high_trigger=self.high_trigger or None,
                hp_key=self.hp_key or None,
                mp_key=self.mp_key or None,
            )
            ledge_cfg = resolved["loadout"]["job"].get("ledge_move")
            if not isinstance(ledge_cfg, dict) or not ledge_cfg.get("enabled"):
                raise ValueError("--platform-atlas requires enabled ledge_move")
            path = Path(text)
            if not path.is_file():
                raise ValueError(f"Platform atlas file not found: {text}")
            from src.scene.platform_atlas import PlatformAtlas
            frame_size = tuple(resolved["vision"]["detection"]["mob_appearance"]["frame_size"])
            PlatformAtlas.load(path, calibration_id(self.profile), frame_size)
        args = _strip_flag_pair(list(self.arguments), "--platform-atlas")
        if text:
            insert_at = args.index("--floor-strategy") + 2
            args[insert_at:insert_at] = ["--platform-atlas", text]
        return replace(self, arguments=tuple(args))


def attack_kind(row, mode, *, actual=False):
    jumped = (row.get("jump_press_time") is not None if actual
              else mode in ("jump_throw", "jump_basic") and not row.get("stationary"))
    if jumped:
        if actual and row.get("attack_press_time") is None:
            return "jump_only"
        if mode == "jump_basic":
            return "jump_basic"
        return "high" if row.get("throw_mode") == "high" else "low"
    return "basic" if mode in ("basic", "jump_basic") else "skill"


def decision_kind(row, plan):
    """Classify only the planner's intent. A per-frame pause does not stop the round."""
    action, reason, phase = row.get("action") or "", row.get("reason") or "", row.get("phase")
    if row.get("supply") in ("potion_hp", "potion_mp"):
        return row["supply"]
    if action == "attack":
        return attack_kind(row, plan.attack)
    if reason in ("warning_startup", "confirm_start") or phase == "observe":
        return "checking"
    changing_floor = phase in ("depart", "switch", "drop", "return", "reset") or row.get("paired_travel")
    if reason in ("position_recovery", "camera_recovery", "head_only", "face_unconfirmed"):
        return "transfer_locating" if changing_floor else "locating"
    if reason.startswith("hang_"):
        return "recover_rope"
    if changing_floor:
        return "transfer"
    if phase == "ledge" or reason.startswith("ledge_"):
        return "step"
    if reason in ("cooldown", "local_hold", "recheck_target", "await_apex_target"):
        return "cooldown"
    if reason in ("approach", "confirm_direction", "confirm_crowd_side"):
        return "approach"
    if reason == "await_spawn":
        return "spawn"
    if plan.stationary:
        loot = row.get("stationary_loot") or {}
        stage = loot.get("stage") if isinstance(loot, dict) else loot
        if (stage in ("approach", "recheck", "pick") or action.startswith("loot")
                or reason.startswith("stationary_loot") and stage != "returning"):
            return "loot"
        if (stage == "returning" or action in ("left", "right") or reason.startswith("return_")
                or reason in ("stationary_return", "stationary_return_settling")):
            return "return_home"
        return "stationary"
    if action in ("up", "down", "grab") or reason.startswith("paired_confirm"):
        return "transfer"
    if action in ("left", "right") or reason in ("explore", "edge_guard"):
        return "patrol"
    return "scanning"


def execution_kind(row, plan):
    sent = row.get("sent")
    if sent in ("macro_normal", "macro_high"):
        return sent
    if row.get("jump_press_time") is not None or sent == "attack":
        return attack_kind(row, plan.attack, actual=True)
    if sent in ("left", "hold_left", "right", "hold_right"):
        side = sent.removeprefix("hold_")
        return f"turn_{side}" if row.get("action") == "attack" else side
    return sent or "idle"
