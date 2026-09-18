"""
Configuration manager supporting hierarchical YAML configs, dot-notation access, and thread safety.
"""

from __future__ import annotations
import copy
import logging
import os
import threading
from typing import Any, Dict, Optional
import yaml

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

    def reload(self) -> None:
        """Reload configuration from disk, merging default, user settings, and active profile."""
        with self._lock:
            base_config = self._load_file(self.default_path)
            if not base_config:
                logger.warning(f"Default config at {self.default_path} is empty or missing.")
                base_config = {}

            # 1. Merge user custom configuration if exists
            if os.path.exists(self.user_path):
                user_config = self._load_file(self.user_path)
                if user_config:
                    self._deep_update(base_config, user_config)
                    logger.info(f"Merged user config from {self.user_path}")

            # 2. Merge active target profile (profile takes precedence over stale user keys)
            active_profile = base_config.get("active_profile", "")
            if active_profile:
                profile_path = os.path.join(os.path.dirname(self.default_path), "profiles", f"{active_profile}.yaml")
                if os.path.exists(profile_path):
                    profile_config = self._load_file(profile_path)
                    if profile_config:
                        self._deep_update(base_config, profile_config)
                        logger.info(f"Loaded target profile '{active_profile}' from {profile_path}")
                else:
                    logger.debug(f"Target profile file not found at {profile_path}")

            self._config = base_config

    def switch_profile(self, profile_name: str, persist: bool = False) -> bool:
        """Switch active target profile dynamically and reload configuration."""
        profile_path = os.path.join(os.path.dirname(self.default_path), "profiles", f"{profile_name}.yaml")
        if not os.path.exists(profile_path):
            logger.error(f"Profile '{profile_name}' does not exist at {profile_path}")
            return False

        with self._lock:
            base_config = self._load_file(self.default_path)

            if os.path.exists(self.user_path):
                user_config = self._load_file(self.user_path)
                if user_config:
                    self._deep_update(base_config, user_config)

            base_config["active_profile"] = profile_name
            profile_config = self._load_file(profile_path)
            if profile_config:
                self._deep_update(base_config, profile_config)

            self._config = base_config

            if persist:
                user_cfg = self._load_file(self.user_path) if os.path.exists(self.user_path) else {}
                user_cfg["active_profile"] = profile_name
                try:
                    with open(self.user_path, "w", encoding="utf-8") as f:
                        yaml.dump(user_cfg, f, allow_unicode=True, default_flow_style=False)
                except Exception as e:
                    logger.error(f"Failed to persist active profile: {e}")

        logger.info(f"Switched active profile to '{profile_name}'")
        return True

    def list_profiles(self) -> list[str]:
        """List all available profiles in config/profiles/ directory."""
        profiles_dir = os.path.join(os.path.dirname(self.default_path), "profiles")
        if not os.path.exists(profiles_dir):
            return []
        files = os.listdir(profiles_dir)
        return [os.path.splitext(f)[0] for f in files if f.endswith(".yaml") or f.endswith(".yml")]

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

    def set(self, key_path: str, value: Any) -> None:
        """
        Set value using dot-notation path, creating intermediate dictionaries if needed.
        """
        with self._lock:
            parts = key_path.split(".")
            curr = self._config
            for part in parts[:-1]:
                if part not in curr or not isinstance(curr[part], dict):
                    curr[part] = {}
                curr = curr[part]
            curr[parts[-1]] = copy.deepcopy(value)

    def save_user_config(self, dest_path: Optional[str] = None) -> bool:
        """Persist current configuration into user config file."""
        target_path = dest_path or self.user_path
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

    @property
    def raw(self) -> Dict[str, Any]:
        """Return a copy of the entire configuration tree."""
        with self._lock:
            return copy.deepcopy(self._config)


# Global singleton
config = ConfigManager()
