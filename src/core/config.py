"""
Configuration manager supporting hierarchical YAML configs, dot-notation access, and thread safety.
"""

from __future__ import annotations
import copy
import logging
import os
import threading
from typing import Any, Dict, List, Optional
import yaml

from src.core.game_profiles import apply_layout, game_version, selection_id
from src.core.paths import (
    resolve_resource_dirs,
    resolve_resource_path,
    resolve_writable_path,
)

logger = logging.getLogger("MSAP.Config")


class ConfigManager:
    """Manages application settings loaded from YAML files with dot-separated path queries."""

    DEFAULT_CONFIG_PATH = "config/config_default.yaml"
    USER_CONFIG_PATH = "config/config_user.yaml"

    PROFILES_DIR = "config/profiles"

    def __init__(self, default_path: str = DEFAULT_CONFIG_PATH, user_path: str = USER_CONFIG_PATH) -> None:
        self.default_path = default_path
        self.user_path = user_path
        self._lock = threading.RLock()
        self._config: Dict[str, Any] = {}
        self.reload()

    @staticmethod
    def _is_global_key(key_path: str) -> bool:
        return key_path == "active_profile" or key_path.startswith("system.")

    def _merge_profile_scoped_overrides(
        self,
        base_config: Dict[str, Any],
        user_config: Dict[str, Any],
        active_profile: str,
        profile_config: Dict[str, Any],
    ) -> None:
        """
        Layer config cleanly:
        `default` -> legacy root `user_config` -> `profile_config` -> per-profile `profile_overrides[active_profile]`.
        """
        legacy_user = copy.deepcopy(user_config) if isinstance(user_config, dict) else {}
        profile_overrides = legacy_user.pop("profile_overrides", None)
        if legacy_user:
            self._deep_update(base_config, legacy_user)

        if active_profile:
            base_config["active_profile"] = active_profile
        if profile_config:
            self._deep_update(base_config, profile_config)

        if (
            active_profile
            and isinstance(profile_overrides, dict)
            and isinstance(profile_overrides.get(active_profile), dict)
        ):
            self._deep_update(base_config, profile_overrides[active_profile])

    def _resolved_default_path(self) -> str:
        return resolve_resource_path(self.default_path)

    def _resolved_user_path(self, dest_path: Optional[str] = None) -> str:
        return resolve_writable_path(dest_path or self.user_path)

    def _profile_dirs(self) -> List[str]:
        candidates: List[str] = []
        if os.path.normpath(self.default_path) != os.path.normpath(self.DEFAULT_CONFIG_PATH):
            custom_dir = os.path.join(os.path.dirname(self.default_path), "profiles")
            candidates.extend(resolve_resource_dirs(custom_dir))
        candidates.extend(resolve_resource_dirs(self.PROFILES_DIR))

        seen = set()
        unique_dirs: List[str] = []
        for d in candidates:
            norm = os.path.normcase(os.path.abspath(d))
            if norm not in seen and os.path.isdir(d):
                seen.add(norm)
                unique_dirs.append(d)
        return unique_dirs

    def _find_profile_path(self, profile_name: str) -> str:
        if not profile_name:
            return ""
        profile_name = game_version(profile_name)
        for pdir in self._profile_dirs():
            candidate = os.path.join(pdir, f"{profile_name}.yaml")
            if os.path.exists(candidate):
                return candidate
        return os.path.join(os.path.dirname(self._resolved_default_path()), "profiles", f"{profile_name}.yaml")

    def profile_data(self, name: str) -> dict:
        """Pure load of calibration and chosen layout without inherited desktop state."""
        if name not in self.list_profiles():
            raise ValueError(f"Unknown profile: {name}")
        path = self._find_profile_path(name)
        raw = self._load_file(path)
        if not raw:
            raise ValueError(f"Missing configuration: {name}")
        profile = apply_layout(raw, name, path)
        if profile.get("game_version") and profile.get("vision", {}).get("detection", {}).get("template_benchmark", {}).get("folders"):
            profile["vision"]["detection"]["library_profile"] = profile["game_version"]
        return profile

    def reload(self) -> None:
        """Reload configuration from disk, merging default, user settings, active profile, and scoped overrides."""
        with self._lock:
            def_path = self._resolved_default_path()
            base_config = self._load_file(def_path)
            if not base_config:
                logger.warning(f"Default config at {def_path} is empty or missing.")
                base_config = {}

            usr_path = self._resolved_user_path()
            user_config: Dict[str, Any] = {}
            if os.path.exists(usr_path):
                user_config = self._load_file(usr_path)
                if user_config:
                    logger.info(f"Merged user config from {usr_path}")

            active_profile = selection_id(str(user_config.get("active_profile") or base_config.get("active_profile") or ""))
            profile_config: Dict[str, Any] = {}
            if active_profile:
                profile_path = self._find_profile_path(active_profile)
                if os.path.exists(profile_path):
                    try:
                        profile_config = self.profile_data(active_profile)
                    except (OSError, ValueError, yaml.YAMLError) as exc:
                        logger.error("Cannot load selected layout: %s", exc)
                        profile_config = {}
                    if profile_config:
                        logger.info(f"Loaded target profile '{active_profile}' from {profile_path}")
                else:
                    logger.debug(f"Target profile file not found at {profile_path}")

            self._merge_profile_scoped_overrides(base_config, user_config, active_profile, profile_config)
            self._config = base_config

    def switch_profile(self, profile_name: str, persist: bool = False) -> bool:
        """Switch active target profile dynamically and reload configuration."""
        profile_name = selection_id(profile_name)
        if profile_name not in self.list_profiles():
            logger.error(f"Profile '{profile_name}' does not exist")
            return False

        with self._lock:
            base_config = self._load_file(self._resolved_default_path())
            usr_path = self._resolved_user_path()
            user_config = self._load_file(usr_path) if os.path.exists(usr_path) else {}
            try:
                profile_config = self.profile_data(profile_name)
            except (ValueError, OSError, yaml.YAMLError) as exc:
                logger.error("Unable to resolve %s: %s", profile_name, exc)
                return False
            self._merge_profile_scoped_overrides(base_config, user_config, profile_name, profile_config)
            self._config = base_config

            if persist:
                user_cfg = self._load_file(usr_path) if os.path.exists(usr_path) else {}
                user_cfg["active_profile"] = profile_name
                if profile_name in ("mscw_classic", "mscw_modern"):
                    user_cfg["last_mscw_layout"] = profile_name
                    self._config["last_mscw_layout"] = profile_name
                try:
                    os.makedirs(os.path.dirname(os.path.abspath(usr_path)), exist_ok=True)
                    with open(usr_path, "w", encoding="utf-8") as f:
                        yaml.dump(user_cfg, f, allow_unicode=True, default_flow_style=False)
                except Exception as e:
                    logger.error(f"Failed to persist active profile: {e}")

        logger.info(f"Switched active profile to '{profile_name}'")
        return True

    def list_profiles(self) -> list[str]:
        """List all available profiles across external and bundled config/profiles directories."""
        seen = set()
        profiles: List[str] = []
        for profiles_dir in self._profile_dirs():
            for fname in sorted(os.listdir(profiles_dir)):
                if fname.endswith(".yaml") or fname.endswith(".yml"):
                    pid = os.path.splitext(fname)[0]
                    if pid not in seen:
                        seen.add(pid)
                        profiles.append(pid)
        # Keep the command-line and recorded selection IDs, without extra profile files.
        if "mscw" in seen:
            profiles.extend(k for k in ("mscw_classic", "mscw_modern") if k not in seen)
        return profiles

    def _load_file(self, file_path: str) -> Dict[str, Any]:
        if not os.path.exists(file_path):
            return {}
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = yaml.safe_load(f)
                return content if isinstance(content, dict) else {}
        except Exception as e:
            logger.error(f"Failed to parse YAML from {file_path}: {e}")
            return {}

    def _deep_update(self, target: Dict[str, Any], source: Dict[str, Any]) -> None:
        for k, v in source.items():
            if isinstance(v, dict) and k in target and isinstance(target[k], dict):
                self._deep_update(target[k], v)
            else:
                target[k] = copy.deepcopy(v)

    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get value using dot-notation path, e.g. 'safety.health_monitor.hp_threshold'.
        """
        with self._lock:
            parts = key_path.split(".")
            curr = self._config
            for part in parts:
                if not isinstance(curr, dict) or part not in curr:
                    return default
                curr = curr[part]
            return copy.deepcopy(curr)

    @staticmethod
    def _set_nested(target: Dict[str, Any], key_path: str, value: Any) -> None:
        parts = key_path.split(".")
        curr = target
        for part in parts[:-1]:
            if part not in curr or not isinstance(curr[part], dict):
                curr[part] = {}
            curr = curr[part]
        curr[parts[-1]] = copy.deepcopy(value)

    @staticmethod
    def _delete_nested(target: Dict[str, Any], key_path: str) -> None:
        parts = key_path.split(".")
        curr = target
        for part in parts[:-1]:
            if not isinstance(curr, dict) or part not in curr:
                return
            curr = curr[part]
        if isinstance(curr, dict):
            curr.pop(parts[-1], None)

    def set(self, key_path: str, value: Any) -> None:
        """
        Set value using dot-notation path, creating intermediate dictionaries if needed.
        """
        with self._lock:
            self._set_nested(self._config, key_path, value)

    def _persist_override_target(self, user_cfg: Dict[str, Any], key_path: str, value: Any) -> None:
        active_profile = str(self._config.get("active_profile") or user_cfg.get("active_profile") or "")
        if not active_profile or self._is_global_key(key_path):
            self._set_nested(user_cfg, key_path, value)
        else:
            self._set_nested(user_cfg, f"profile_overrides.{active_profile}.{key_path}", value)

    def save_user_override(self, key_path: str, value: Any, dest_path: Optional[str] = None) -> bool:
        """Update live config and persist targeted override scoped cleanly per active profile."""
        target_path = self._resolved_user_path(dest_path)
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
        with self._lock:
            self._set_nested(self._config, key_path, value)
            user_cfg = self._load_file(target_path) if os.path.exists(target_path) else {}
            self._persist_override_target(user_cfg, key_path, value)
            try:
                with open(target_path, "w", encoding="utf-8") as f:
                    yaml.dump(user_cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
                return True
            except Exception as e:
                logger.error(f"Failed to persist override '{key_path}' to {target_path}: {e}")
                return False

    def reset_overrides_to_defaults(self, key_paths: list[str], dest_path: Optional[str] = None) -> Dict[str, Any]:
        """Remove persisted overrides for `key_paths` and restore active default+profile values."""
        target_path = self._resolved_user_path(dest_path)
        with self._lock:
            def_path = self._resolved_default_path()
            user_cfg = self._load_file(target_path) if os.path.exists(target_path) else {}
            active_profile = str(
                self._config.get("active_profile")
                or user_cfg.get("active_profile")
                or self._load_file(def_path).get("active_profile")
                or ""
            )
            for kp in key_paths:
                self._delete_nested(user_cfg, kp)
                if active_profile:
                    self._delete_nested(user_cfg, f"profile_overrides.{active_profile}.{kp}")
            if os.path.exists(target_path):
                try:
                    os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
                    with open(target_path, "w", encoding="utf-8") as f:
                        yaml.dump(user_cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
                except Exception as e:
                    logger.error(f"Failed to update {target_path} on reset: {e}")

            baseline = self._load_file(def_path)
            if active_profile:
                profile_path = self._find_profile_path(active_profile)
                if os.path.exists(profile_path):
                    self._deep_update(baseline, self.profile_data(active_profile))

            restored: Dict[str, Any] = {}
            for kp in key_paths:
                curr: Any = baseline
                found = True
                for part in kp.split("."):
                    if not isinstance(curr, dict) or part not in curr:
                        found = False
                        break
                    curr = curr[part]
                if found:
                    self._set_nested(self._config, kp, curr)
                    restored[kp] = copy.deepcopy(curr)
            return restored

    def save_user_config(self, dest_path: Optional[str] = None) -> bool:
        """Persist current configuration into user config file."""
        target_path = self._resolved_user_path(dest_path)
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
        with self._lock:
            try:
                with open(target_path, "w", encoding="utf-8") as f:
                    yaml.dump(self._config, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
                logger.info(f"Saved configuration to {target_path}")
                return True
            except Exception as e:
                logger.error(f"Failed to save configuration to {target_path}: {e}")
                return False

    def save_user_overrides(self, overrides: Dict[str, Any], dest_path: Optional[str] = None) -> bool:
        """Persist a batch of targeted `key_path -> value` overrides without polluting other profiles."""
        target_path = self._resolved_user_path(dest_path)
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
        with self._lock:
            user_cfg = self._load_file(target_path) if os.path.exists(target_path) else {}
            for kp, val in overrides.items():
                self._set_nested(self._config, kp, val)
                self._persist_override_target(user_cfg, kp, val)
            try:
                with open(target_path, "w", encoding="utf-8") as f:
                    yaml.dump(user_cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
                logger.info(f"Saved {len(overrides)} setting override(s) to {target_path}")
                return True
            except Exception as e:
                logger.error(f"Failed to save overrides to {target_path}: {e}")
                return False

    def get_profile_label(self, profile_id: str) -> str:
        """Return a formatted display label for a profile ID."""
        p_path = self._find_profile_path(profile_id)
        if p_path and os.path.exists(p_path):
            try:
                data = self._load_file(p_path)
                desc = data.get("description")
                if isinstance(desc, str) and desc.strip():
                    return f"{profile_id} ({desc.split('(')[0].strip()})"
            except Exception:
                pass
        return profile_id

    @property
    def raw(self) -> Dict[str, Any]:
        """Return a copy of the entire configuration tree."""
        with self._lock:
            return copy.deepcopy(self._config)


# Global singleton
config = ConfigManager()
