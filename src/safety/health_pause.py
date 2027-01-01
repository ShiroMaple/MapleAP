"""Low-HP pause is a user setting. Missing, invalid and zero HP always stop input."""
from dataclasses import dataclass

from src.core.keys import normalize_binding_key, _conflict_key


def _positive(text):
    value = int(text)
    if not 1 <= value <= 99:
        raise ValueError("Expected 1–99")
    return value


def add_health_options(parser):
    from src.decision.runtime_bindings import UniqueStringAction
    parser.add_argument("--hp-stop-action", choices=("stop", "hide", "town"), default="stop")
    parser.add_argument("--town-key", action=UniqueStringAction, metavar="KEY")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--hp-stop-pct", type=_positive, help="Pause at or below this HP percentage (1–99)")
    group.add_argument("--no-hp-stop", dest="hp_stop_pct", action="store_const", const=0,
                       help="Disable only the low-HP pause. Invalid or zero HP still stops input.")


def validate_mscw_exit(profile, args):
    """Refuse ambiguous inputs, even if a saved layout was edited after calibration."""
    from src.decision.loadout import exit_plan
    from src.decision.runtime_bindings import _collect_fixed_reserved, configured_pet
    action = getattr(args, "hp_stop_action", "stop")
    key = getattr(args, "town_key", None)
    if action == "stop" and key is None:
        return
    if getattr(args, "hp_stop_pct", None) == 0:
        raise ValueError("请先启用低血量保护。")
    if action == "hide" and key is None:
        if not exit_plan(profile):
            raise ValueError("当前角色未完成隐身校准。")
        return
    if action != "town" or not key:
        raise ValueError("请选择收尾动作并核对回城卷轴按键。")
    canonical = normalize_binding_key(key, "town_key")
    ld, bindings = profile["loadout"], profile["keybindings"]
    avatar = ld["character"]
    reserved = set(_collect_fixed_reserved(profile, bindings, avatar, ld["attack_mode"]))
    extra = [*avatar["keybindings"].values(), *bindings.values(), configured_pet(profile).get("key")]
    reserved.update(_conflict_key(value) for value in extra if isinstance(value, str) and value)
    if _conflict_key(canonical) in reserved:
        raise ValueError("回城卷轴按键与现有操作或安全快捷键冲突。")
    if not isinstance(profile.get("health_exit_town"), dict):
        raise ValueError("当前客户端缺少回城收尾配置。")


def pause_arguments(value, action="stop", town_key=None):
    if value is None:
        return []
    if type(value) is not int or not 0 <= value <= 99:
        raise ValueError("Invalid HP pause threshold")
    if not value:
        return ["--no-hp-stop"]
    flags = ["--hp-stop-pct", str(value)]
    if action != "stop":
        flags.extend(["--hp-stop-action", action])
    if action == "town":
        flags.extend(["--town-key", normalize_binding_key(town_key, "town_key")])
    return flags


@dataclass(frozen=True)
class HealthPause:
    enabled: bool
    percent: int
    action: str = "stop"
    town_key: str = ""

    def __post_init__(self):
        if type(self.enabled) is not bool or type(self.percent) is not int or not 1 <= self.percent <= 99:
            raise ValueError("Invalid HP pause preference")
        if self.action not in ("stop", "town", "hide") or not isinstance(self.town_key, str):
            raise ValueError("Invalid HP action")
        if self.action == "town" or self.town_key:
            object.__setattr__(self, "town_key", normalize_binding_key(self.town_key, "town_key"))

    @classmethod
    def read(cls, prefs):
        # Never interpret missing or corrupt data as consent to turn off protection.
        try:
            return cls(prefs["hp_stop_enabled"], prefs["hp_stop_pct"],
                       prefs.get("hp_stop_action", "stop"), prefs.get("town_key", ""))
        except (KeyError, ValueError):
            return None

    @property
    def cutoff(self):
        return self.percent if self.enabled else 0

    def fields(self):
        return {"hp_stop_enabled": self.enabled, "hp_stop_pct": self.percent,
                "hp_stop_action": self.action, "town_key": self.town_key}

    def arguments(self):
        return pause_arguments(self.cutoff, self.action, self.town_key)
