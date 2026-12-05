"""
Combat package containing job ability abstractions, CommandBook loading, and DualMode navigation strategy.
Uses lazy attribute resolution so lightweight consumers (such as standalone buff timer) do not pull
computer-vision / numpy dependencies from `hunting_strategy`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from src.combat.base import (
        Adjust,
        BaseJobDefinition,
        Buff,
        BuffSpec,
        Command,
        JobFeatureSpec,
        Move,
    )
    from src.combat.buff_scheduler import (
        TimedBuffEntry,
        TimedBuffScheduler,
        effective_recast_interval,
    )
    from src.combat.hunting_strategy import DualModeNavigator
    from src.combat.loader import (
        CommandBook,
        CommandBookLoader,
        apply_job_to_runtime,
        get_job_attack_reach,
        save_job_attack_reach,
        save_job_feature,
    )

_EXPORTS = {
    "Adjust": ("src.combat.base", "Adjust"),
    "BaseJobDefinition": ("src.combat.base", "BaseJobDefinition"),
    "Buff": ("src.combat.base", "Buff"),
    "BuffSpec": ("src.combat.base", "BuffSpec"),
    "Command": ("src.combat.base", "Command"),
    "JobFeatureSpec": ("src.combat.base", "JobFeatureSpec"),
    "Move": ("src.combat.base", "Move"),
    "TimedBuffEntry": ("src.combat.buff_scheduler", "TimedBuffEntry"),
    "TimedBuffScheduler": ("src.combat.buff_scheduler", "TimedBuffScheduler"),
    "effective_recast_interval": ("src.combat.buff_scheduler", "effective_recast_interval"),
    "CommandBook": ("src.combat.loader", "CommandBook"),
    "CommandBookLoader": ("src.combat.loader", "CommandBookLoader"),
    "apply_job_to_runtime": ("src.combat.loader", "apply_job_to_runtime"),
    "get_job_attack_reach": ("src.combat.loader", "get_job_attack_reach"),
    "save_job_attack_reach": ("src.combat.loader", "save_job_attack_reach"),
    "save_job_feature": ("src.combat.loader", "save_job_feature"),
    "DualModeNavigator": ("src.combat.hunting_strategy", "DualModeNavigator"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'src.combat' has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val


__all__ = list(_EXPORTS.keys())
