"""
Dynamic CommandBook loader for custom job abilities and skill combinations.
"""

from __future__ import annotations
from dataclasses import dataclass
import glob
import importlib.util
import inspect
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

from src.combat.base import BaseJobDefinition, Buff, BuffSpec, Command, JobFeatureSpec
from src.core.config import config
from src.core.context import context
from src.core.paths import resolve_resource_dirs, resolve_resource_path
from src.input.base import BaseInput

logger = logging.getLogger("MSAP.Combat.Loader")


@dataclass(frozen=True)
class JobEntryMeta:
    """Lightweight metadata describing an available CommandBook in the advancement tree."""

    job_id: str
    file_path: str
    branch: str = ""
    tier: int = 0
    sort_order: int = 999
    is_placeholder: bool = False
    display_i18n: str = ""


class CommandBook:
    """Encapsulates job abilities, keybindings, metadata schema, and buff rotations."""

    def __init__(self, name: str, input_controller: Optional[BaseInput] = None) -> None:
        self.name = name
        self.input_ctrl = input_controller
        self.commands: Dict[str, Type[Command]] = {}
        self.buffs: Optional[Buff] = None
        self.keybindings: Dict[str, str] = {}
        self.keybinding_paths: Dict[str, tuple[str, str]] = {}
        self.job_def: Optional[Type[BaseJobDefinition]] = None
        self.display_i18n: str = ""
        self.job_branch: str = ""
        self.job_tier: int = 0
        self.sort_order: int = 999
        self.is_placeholder: bool = False
        self.job_features: List[JobFeatureSpec] = []
        self.buff_specs: List[BuffSpec] = []
        self.default_attack_reach: Dict[str, float] = {
            "attack_reach_x": 135.0,
            "attack_reach_up": 90.0,
            "attack_reach_down": 55.0,
        }

    def get_feature_states(self) -> Dict[str, bool]:
        """Resolve effective per-job feature toggles merging config overrides with spec defaults."""
        states: Dict[str, bool] = {}
        for spec in self.job_features:
            val = config.get(f"combat.jobs.{self.name}.features.{spec.key}", None)
            states[spec.key] = spec.default_enabled if val is None else bool(val)
        return states

    def get_active_stat_bonuses(
        self,
        now: Optional[float] = None,
        manual_overrides: Optional[Dict[str, bool]] = None,
    ) -> Tuple[float, float, List[str]]:
        """Return `(speed_bonus, jump_bonus, active_buff_keys)` for this job's currently active buffs."""
        if self.buffs is None:
            return 0.0, 0.0, []
        return self.buffs.get_active_stat_bonuses(now=now, manual_overrides=manual_overrides)

    def resolve_attack_action(self) -> str:
        """Delegate attack action selection to the job's inheritable strategy definition."""
        if self.job_def is not None:
            action = self.job_def.resolve_attack_action(self.get_feature_states())
            if action and self.get_action(action) is not None:
                return action
        return "attack"

    def get_action(self, action_name: str, args: Optional[list] = None) -> Optional[Callable[[], None]]:
        """Return a callable execution lambda for action_name."""
        norm_name = action_name.lower().strip().replace("_", "")
        if norm_name in self.commands:
            cmd_cls = self.commands[norm_name]
            instance = cmd_cls(self.input_ctrl)
            return instance.execute

        # Dynamic config lookup when Key declares CONFIG_MAP
        raw_name = action_name.lower().strip()
        for candidate in (raw_name, norm_name):
            if candidate in self.keybinding_paths and self.input_ctrl:
                cfg_path, fallback = self.keybinding_paths[candidate]
                return lambda p=cfg_path, d=fallback: self.input_ctrl.press(str(config.get(p, d)))

        # Fallback to direct static key press if matches a mapped action
        if norm_name in self.keybindings and self.input_ctrl:
            key = self.keybindings[norm_name]
            return lambda k=key: self.input_ctrl.press(k)

        return None

    def execute(self, action_name: str) -> bool:
        """Execute action by name safely."""
        action = self.get_action(action_name)
        if action:
            action()
            return True
        logger.warning(f"Action '{action_name}' not found in CommandBook '{self.name}'")
        return False


class CommandBookLoader:
    """Loads and compiles job action modules from disk."""

    @staticmethod
    def _extract_job_def(module: Any) -> Optional[Type[BaseJobDefinition]]:
        """Resolve the most specific `BaseJobDefinition` declared inside a CommandBook module."""
        job_def: Optional[Type[BaseJobDefinition]] = getattr(module, "Job", None)
        if inspect.isclass(job_def) and issubclass(job_def, BaseJobDefinition) and job_def is not BaseJobDefinition:
            return job_def

        local_defs = [
            cls
            for _, cls in inspect.getmembers(module, inspect.isclass)
            if issubclass(cls, BaseJobDefinition) and cls is not BaseJobDefinition and cls.__module__ == module.__name__
        ]
        if local_defs:
            return local_defs[0]

        any_defs = [
            cls
            for _, cls in inspect.getmembers(module, inspect.isclass)
            if issubclass(cls, BaseJobDefinition) and cls is not BaseJobDefinition
        ]
        return any_defs[0] if any_defs else None

    @staticmethod
    def load(file_path: str, input_controller: Optional[BaseInput] = None) -> Optional[CommandBook]:
        resolved_path = resolve_resource_path(file_path)
        if not os.path.exists(resolved_path):
            logger.error(f"CommandBook file does not exist: {resolved_path}")
            return None

        job_name = os.path.splitext(os.path.basename(resolved_path))[0]
        try:
            spec = importlib.util.spec_from_file_location(f"command_books.{job_name}", resolved_path)
            if not spec or not spec.loader:
                return None

            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            cb = CommandBook(job_name, input_controller)

            # Discover explicit BaseJobDefinition inheritance chain if defined
            job_def = CommandBookLoader._extract_job_def(module)
            if job_def is not None:
                cb.job_def = job_def
                cb.display_i18n = getattr(job_def, "DISPLAY_I18N", "") or ""
                cb.job_branch = str(getattr(job_def, "JOB_BRANCH", "") or "")
                cb.job_tier = int(getattr(job_def, "JOB_TIER", 0))
                cb.sort_order = int(getattr(job_def, "SORT_ORDER", 999))
                cb.is_placeholder = job_def.is_placeholder()
                cb.job_features = job_def.collect_features()
                cb.buff_specs = job_def.collect_buff_specs()
                cb.default_attack_reach.update(job_def.collect_default_attack_reach())
                for k, (cfg_path, fallback) in job_def.collect_key_map().items():
                    cb.keybinding_paths[k.lower()] = (cfg_path, str(fallback))
                    cb.keybinding_paths[k.lower().replace("_", "")] = (cfg_path, str(fallback))
                cb.commands.update(job_def.collect_commands())

            # Discover Key class (prefer dynamic CONFIG_MAP, keep static fallback)
            if hasattr(module, "Key"):
                config_map = getattr(module.Key, "CONFIG_MAP", None)
                if isinstance(config_map, dict):
                    for k, (cfg_path, fallback) in config_map.items():
                        cb.keybinding_paths[k.lower()] = (cfg_path, str(fallback))
                        cb.keybinding_paths[k.lower().replace("_", "")] = (cfg_path, str(fallback))
                for k, v in module.Key.__dict__.items():
                    if k.startswith("__") or k == "CONFIG_MAP" or isinstance(v, (classmethod, staticmethod)) or callable(v):
                        continue
                    cb.keybindings[k.lower()] = str(v)

            # Discover Command classes (local module overrides inherited commands)
            for name, cls in inspect.getmembers(module, inspect.isclass):
                if issubclass(cls, Command) and cls is not Command and not issubclass(cls, Buff):
                    if cls.__module__ == module.__name__ or name.lower() not in cb.commands:
                        cb.commands[name.lower()] = cls

            # Discover Buff subclass (prefer module-local definition) and attach merged BuffSpecs
            buff_classes = [
                cls
                for _, cls in inspect.getmembers(module, inspect.isclass)
                if issubclass(cls, Buff) and cls is not Buff
            ]
            local_buffs = [cls for cls in buff_classes if cls.__module__ == module.__name__]
            chosen_buff = local_buffs[0] if local_buffs else (buff_classes[0] if buff_classes else None)
            if chosen_buff is not None:
                buff_inst = chosen_buff(input_controller=input_controller)
                if cb.buff_specs:
                    merged_specs: Dict[str, BuffSpec] = {s.key: s for s in cb.buff_specs}
                    for s in getattr(buff_inst, "buff_specs", []):
                        merged_specs.setdefault(s.key, s)
                    buff_inst.buff_specs = list(merged_specs.values())
                cb.buffs = buff_inst
            elif cb.buff_specs:
                cb.buffs = Buff(input_controller=input_controller, buff_specs=cb.buff_specs)

            logger.info(
                f"Loaded CommandBook '{job_name}' with {len(cb.commands)} commands, "
                f"{len(cb.job_features)} features, {len(cb.buff_specs)} buffs."
            )
            return cb
        except Exception as e:
            logger.error(f"Failed to load CommandBook from {file_path}: {e}", exc_info=True)
            return None

    @staticmethod
    def inspect_job_entry(file_path: str, job_id: Optional[str] = None) -> JobEntryMeta:
        """Inspect lightweight advancement-tree metadata for a single CommandBook module."""
        resolved_path = resolve_resource_path(file_path)
        resolved_id = job_id or os.path.splitext(os.path.basename(resolved_path))[0]
        try:
            spec = importlib.util.spec_from_file_location(f"command_books.{resolved_id}", resolved_path)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                job_def = CommandBookLoader._extract_job_def(module)
                if job_def is not None:
                    return JobEntryMeta(
                        job_id=resolved_id,
                        file_path=resolved_path,
                        branch=str(getattr(job_def, "JOB_BRANCH", "") or ""),
                        tier=int(getattr(job_def, "JOB_TIER", 0)),
                        sort_order=int(getattr(job_def, "SORT_ORDER", 999)),
                        is_placeholder=job_def.is_placeholder(),
                        display_i18n=str(getattr(job_def, "DISPLAY_I18N", "") or ""),
                    )
        except Exception as exc:
            logger.warning(f"Failed inspecting metadata for CommandBook '{resolved_id}': {exc}")
        return JobEntryMeta(job_id=resolved_id, file_path=resolved_path, sort_order=900)

    @staticmethod
    def list_job_entries(directory: str = "resources/command_books") -> List[JobEntryMeta]:
        """Return all valid CommandBooks sorted by advancement tree order (`SORT_ORDER`, then `job_id`)."""
        search_dirs = resolve_resource_dirs(directory)
        if not search_dirs:
            search_dirs = [directory]
        entries: List[JobEntryMeta] = []
        seen_ids = set()
        for book_dir in search_dirs:
            for path in sorted(glob.glob(os.path.join(book_dir, "*.py"))):
                name = os.path.splitext(os.path.basename(path))[0]
                if name.startswith("_") or name == "__init__" or name in seen_ids:
                    continue
                seen_ids.add(name)
                entries.append(CommandBookLoader.inspect_job_entry(path, name))
        entries.sort(key=lambda e: (e.sort_order, e.job_id))
        return entries

    @staticmethod
    def list_available_jobs(directory: str = "resources/command_books") -> List[Tuple[str, str]]:
        """Return tree-ordered `(job_id, file_path)` pairs excluding helper modules prefixed with `_`."""
        return [(e.job_id, e.file_path) for e in CommandBookLoader.list_job_entries(directory)]


def get_job_attack_reach(job_name: str, default_reach: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Resolve persisted or job-default attack reach `(attack_reach_x, attack_reach_up, attack_reach_down)`."""
    defaults = default_reach or {}
    x_def = float(defaults.get("attack_reach_x", config.get("combat.attack_reach_x", 135.0)))
    up_def = float(defaults.get("attack_reach_up", config.get("combat.attack_reach_up", 90.0)))
    dn_def = float(defaults.get("attack_reach_down", config.get("combat.attack_reach_down", 55.0)))
    return {
        "attack_reach_x": float(config.get(f"combat.jobs.{job_name}.attack_reach_x", x_def)),
        "attack_reach_up": float(config.get(f"combat.jobs.{job_name}.attack_reach_up", up_def)),
        "attack_reach_down": float(config.get(f"combat.jobs.{job_name}.attack_reach_down", dn_def)),
    }


def save_job_attack_reach(
    job_name: str,
    reach_x: float,
    reach_up: float,
    reach_down: float,
    persist: bool = True,
) -> Dict[str, float]:
    """Update active combat reach and persist per-job values atomically."""
    vals = {
        "attack_reach_x": round(max(10.0, float(reach_x)), 1),
        "attack_reach_up": round(max(10.0, float(reach_up)), 1),
        "attack_reach_down": round(max(10.0, float(reach_down)), 1),
    }
    updates: Dict[str, Any] = {
        "combat.attack_reach_x": vals["attack_reach_x"],
        "combat.attack_reach_up": vals["attack_reach_up"],
        "combat.attack_reach_down": vals["attack_reach_down"],
    }
    if job_name:
        updates[f"combat.jobs.{job_name}.attack_reach_x"] = vals["attack_reach_x"]
        updates[f"combat.jobs.{job_name}.attack_reach_up"] = vals["attack_reach_up"]
        updates[f"combat.jobs.{job_name}.attack_reach_down"] = vals["attack_reach_down"]

    if persist:
        config.save_user_overrides(updates)
    else:
        for kp, v in updates.items():
            config.set(kp, v)
    return vals


def apply_job_to_runtime(cb: CommandBook) -> Dict[str, float]:
    """Apply loaded CommandBook defaults/overrides into runtime config and context."""
    context.active_job = cb.name
    context.clear_manual_buffs()
    reach = get_job_attack_reach(cb.name, cb.default_attack_reach)
    config.set("combat.active_job", cb.name)
    config.set("combat.attack_reach_x", reach["attack_reach_x"])
    config.set("combat.attack_reach_up", reach["attack_reach_up"])
    config.set("combat.attack_reach_down", reach["attack_reach_down"])
    speed_b, jump_b, names = cb.get_active_stat_bonuses(manual_overrides=context.manual_buff_overrides)
    context.set_active_buff_bonuses(speed_b, jump_b, names)
    return reach


def save_job_feature(job_name: str, feature_key: str, enabled: bool, persist: bool = True) -> None:
    """Persist a job-specific feature toggle under `combat.jobs.<job>.features.<key>`."""
    kp = f"combat.jobs.{job_name}.features.{feature_key}"
    if persist:
        config.save_user_override(kp, bool(enabled))
    else:
        config.set(kp, bool(enabled))
