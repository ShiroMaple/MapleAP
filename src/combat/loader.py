"""
Dynamic CommandBook loader for custom job abilities and skill combinations.
"""

from __future__ import annotations
import importlib.util
import inspect
import logging
import os
from typing import Any, Callable, Dict, Optional, Type

from src.combat.base import Buff, Command
from src.input.base import BaseInput

logger = logging.getLogger("MSAP.Combat.Loader")


class CommandBook:
    """Encapsulates job abilities, keybindings, and buff rotations loaded from a module."""

    def __init__(self, name: str, input_controller: Optional[BaseInput] = None) -> None:
        self.name = name
        self.input_ctrl = input_controller
        self.commands: Dict[str, Type[Command]] = {}
        self.buffs: Optional[Buff] = None
        self.keybindings: Dict[str, str] = {}

    def get_action(self, action_name: str, args: Optional[list] = None) -> Optional[Callable[[], None]]:
        """Return a callable execution lambda for action_name."""
        norm_name = action_name.lower().strip()
        if norm_name in self.commands:
            cmd_cls = self.commands[norm_name]
            instance = cmd_cls(self.input_ctrl)
            return instance.execute

        # Fallback to direct key press if matches a mapped action
        if norm_name in self.keybindings and self.input_ctrl:
            key = self.keybindings[norm_name]
            return lambda: self.input_ctrl.press(key)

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
    def load(file_path: str, input_controller: Optional[BaseInput] = None) -> Optional[CommandBook]:
        if not os.path.exists(file_path):
            logger.error(f"CommandBook file does not exist: {file_path}")
            return None

        job_name = os.path.splitext(os.path.basename(file_path))[0]
        try:
            spec = importlib.util.spec_from_file_location(f"command_books.{job_name}", file_path)
            if not spec or not spec.loader:
                return None

            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            cb = CommandBook(job_name, input_controller)

            # Discover Key class
            if hasattr(module, "Key"):
                for k, v in module.Key.__dict__.items():
                    if not k.startswith("__"):
                        cb.keybindings[k.lower()] = str(v)

            # Discover Command classes
            for name, cls in inspect.getmembers(module, inspect.isclass):
                if issubclass(cls, Command) and cls is not Command:
                    cb.commands[name.lower()] = cls

            # Discover Buff
            for name, cls in inspect.getmembers(module, inspect.isclass):
                if issubclass(cls, Buff) and cls is not Buff:
                    cb.buffs = cls(input_controller=input_controller)
                    break

            logger.info(f"Loaded CommandBook '{job_name}' with {len(cb.commands)} commands.")
            return cb
        except Exception as e:
            logger.error(f"Failed to load CommandBook from {file_path}: {e}", exc_info=True)
            return None
