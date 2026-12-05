"""
Shared executable bootstrap helpers for MSAP and MASP_Buffer.

Handles frozen sys.path setup, console-safe rotating file logging, native fatal
error dialogs, unhandled exception capture, and Windows Administrator elevation.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
import sys
import traceback
from typing import List, Optional

from src.core.elevation import ensure_windows_admin
from src.core.paths import get_bundle_root, get_runtime_root, is_frozen


def bootstrap_sys_paths() -> str:
    """Ensure portable runtime root (and bundle root when frozen) are on sys.path."""
    runtime_root = get_runtime_root()
    bundle_root = get_bundle_root()
    for p in (runtime_root, bundle_root):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    return runtime_root


def configure_app_logging(log_filename: str) -> str:
    """Configure rotating file logging beside the executable with console-less safety."""
    log_dir = os.path.join(get_runtime_root(), "logs")
    log_path = os.path.join(log_dir, log_filename)
    handlers: List[logging.Handler] = []
    try:
        os.makedirs(log_dir, exist_ok=True)
        handlers.append(
            RotatingFileHandler(
                log_path,
                maxBytes=2 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
        )
    except Exception:
        pass

    if sys.stdout is not None:
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
        handlers.append(logging.StreamHandler(sys.stdout))

    if not handlers:
        handlers.append(logging.NullHandler())

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    return log_path


def show_fatal_dialog(title: str, message: str) -> None:
    """Display a native Windows error dialog on fatal/unattended GUI startup errors."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, str(message), str(title), 0x00000010)
            return
        except Exception:
            pass
    if sys.stderr is not None:
        try:
            print(f"[{title}] {message}", file=sys.stderr)
        except Exception:
            pass


def require_windows_admin_or_exit(
    app_name: str,
    denied_message: str,
    logger: logging.Logger,
    allow_dialog: bool = True,
) -> Optional[int]:
    """
    Enforce Windows Administrator elevation unless bypassed or non-Windows.

    Returns:
    - None: Process already elevated; caller may proceed normally.
    - 0: Elevated relaunch triggered cleanly; caller should exit with code 0.
    - 1: Elevation declined or failed; caller should abort startup with code 1.
    """
    status = ensure_windows_admin()
    if status == "relaunched":
        return 0
    if status == "denied_or_failed":
        logger.error(f"[{app_name}] Startup aborted because Administrator elevation was declined or failed.")
        if allow_dialog:
            show_fatal_dialog(f"{app_name} - 需要管理员权限", denied_message)
        return 1
    return None


def install_gui_excepthook(app_name: str, log_path: str, logger: logging.Logger) -> None:
    """Install a global sys.excepthook recording crash traces and alerting the user cleanly."""

    def _excepthook(exc_type, exc_value, exc_tb) -> None:
        formatted = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.critical(f"Unhandled exception in {app_name}:\n{formatted}")
        show_fatal_dialog(
            f"{app_name} 启动/运行异常",
            f"程序运行遇到未预期错误，详细信息已写入：\n{log_path}\n\n{exc_type.__name__}: {exc_value}",
        )

    sys.excepthook = _excepthook


__all__ = [
    "bootstrap_sys_paths",
    "configure_app_logging",
    "show_fatal_dialog",
    "require_windows_admin_or_exit",
    "install_gui_excepthook",
    "is_frozen",
]
