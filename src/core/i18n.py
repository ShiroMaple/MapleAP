"""
Multi-language localization (i18n) manager supporting OS locale auto-detection,
dynamic hot-switching, template asset linkage, and safe fallback.
"""

from __future__ import annotations
import ctypes
import glob
import locale
import logging
import os
import sys
from typing import Any, Dict, List, Optional
import yaml

from src.core.config import config
from src.core.event_bus import Event, event_bus
from src.core.paths import resolve_resource_dirs

logger = logging.getLogger("MSAP.I18n")


class LanguageChangedEvent(Event):
    """Fired whenever the active interface language changes."""
    def __init__(self, language_code: str) -> None:
        super().__init__()
        self.language_code = language_code


class I18nManager:
    """Manages application translation strings and game template linkage."""

    SUPPORTED_LANGUAGES = {
        "zh_CN": "简体中文",
        "zh_TW": "繁體中文",
        "en_US": "English",
    }

    I18N_DIR = "resources/i18n"

    def __init__(self) -> None:
        self._translations: Dict[str, Dict[str, Any]] = {}
        self.current_language: str = "en_US"
        self._load_all_dictionaries()
        self.init_language()

    def _load_all_dictionaries(self) -> None:
        """Load all YAML translation files across bundled and external resources/i18n directories."""
        search_dirs = resolve_resource_dirs(self.I18N_DIR)
        if not search_dirs:
            search_dirs = [self.I18N_DIR]
        # Load bundled fallback first so external overrides beside the executable win cleanly
        for i18n_dir in reversed(search_dirs):
            pattern = os.path.join(i18n_dir, "*.yaml")
            for file_path in glob.glob(pattern):
                code = os.path.splitext(os.path.basename(file_path))[0]
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        data = yaml.safe_load(f)
                        if isinstance(data, dict):
                            self._translations[code] = data
                            logger.debug(f"Loaded i18n dictionary for '{code}'")
                except Exception as e:
                    logger.error(f"Failed to load i18n dictionary from {file_path}: {e}")

    def detect_system_language(self) -> str:
        """Detect OS locale language code (zh_CN, zh_TW, or en_US)."""
        if sys.platform == "win32":
            try:
                # Windows UI language ID
                lcid = ctypes.windll.kernel32.GetUserDefaultUILanguage()
                # 0x0804 (2052): Chinese (Simplified, PRC)
                if lcid == 0x0804:
                    return "zh_CN"
                # 0x0404 (1028): Chinese (Traditional, Taiwan)
                # 0x0C04 (3076): Chinese (Traditional, Hong Kong)
                elif lcid in (0x0404, 0x0C04):
                    return "zh_TW"
            except Exception as e:
                logger.debug(f"Windows API locale detection error: {e}")

        # Fallback to standard Python locale
        try:
            loc = locale.getlocale()[0] or locale.getdefaultlocale()[0]
            if loc:
                loc_lower = loc.lower()
                if "tw" in loc_lower or "hk" in loc_lower or "hant" in loc_lower:
                    return "zh_TW"
                elif "zh" in loc_lower or "cn" in loc_lower or "hans" in loc_lower:
                    return "zh_CN"
        except Exception:
            pass

        return "en_US"

    def init_language(self) -> None:
        """Initialize active language based on configuration or OS auto-detection."""
        configured = config.get("system.language", "auto")
        if configured == "auto" or configured not in self.SUPPORTED_LANGUAGES:
            target = self.detect_system_language()
            logger.info(f"Auto-detected system language: {target} ({self.SUPPORTED_LANGUAGES.get(target, target)})")
        else:
            target = configured

        self.current_language = target

    def set_language(self, lang_code: str) -> bool:
        """Change current active language and broadcast LanguageChangedEvent."""
        if lang_code not in self.SUPPORTED_LANGUAGES:
            logger.warning(f"Unsupported language code: '{lang_code}'")
            return False

        if self.current_language == lang_code:
            return True

        self.current_language = lang_code
        logger.info(f"Switched interface language to: {lang_code} ({self.SUPPORTED_LANGUAGES[lang_code]})")

        # Update config
        config.set("system.language", lang_code)
        config.save_user_config()

        # Publish event
        event_bus.publish(LanguageChangedEvent(lang_code))
        return True

    def tr(self, key_path: str, **kwargs) -> Any:
        """
        Translate a dot-separated key, with fallback to en_US and then key itself.
        Preserves list/dict structures (e.g. table headers) instead of stringifying them.
        """
        # 1. Try current language
        res = self._lookup(self.current_language, key_path)

        # 2. Fallback to en_US
        if res is None and self.current_language != "en_US":
            res = self._lookup("en_US", key_path)

        # 3. Fallback to zh_CN
        if res is None and self.current_language != "zh_CN":
            res = self._lookup("zh_CN", key_path)

        if res is None:
            return key_path

        if isinstance(res, str) and kwargs:
            try:
                return res.format(**kwargs)
            except Exception:
                return res
        if isinstance(res, (list, dict)):
            return res
        return str(res)

    def _lookup(self, lang: str, key_path: str) -> Optional[Any]:
        dict_data = self._translations.get(lang)
        if not dict_data:
            return None

        curr = dict_data
        for part in key_path.split("."):
            if isinstance(curr, dict) and part in curr:
                curr = curr[part]
            else:
                return None
        return curr

    def get_game_asset_suffix(self) -> str:
        """Return visual template language suffix ('cn' or 'eng')."""
        if self.current_language in ("zh_CN", "zh_TW"):
            return "cn"
        return "eng"


# Global singleton
i18n = I18nManager()
tr = i18n.tr
