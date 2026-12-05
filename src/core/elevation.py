"""
Windows UAC administrator privilege detection and elevation fallback helper.

Primary elevation on standalone Windows EXEs comes from embedding the UAC
`requireAdministrator` manifest (`uac_admin=True` in PyInstaller). This helper
provides a clean runtime safety net in case the process is started without admin rights
(e.g. direct Python launch or manifest-bypassed parent launch) so DirectInput
`SendInput` can reliably control elevated MapleStory Worlds game clients.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
from typing import Callable, Mapping, Optional, Sequence

from src.core.paths import get_runtime_root, is_frozen

logger = logging.getLogger("MSAP.Elevation")


def is_user_admin() -> bool:
    """Return True if the current process owns Windows Administrator privileges (or non-Win32)."""
    if sys.platform != "win32":
        return True
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def _default_shell_execute(exe: str, params: str, work_dir: str) -> int:
    ret = ctypes.windll.shell32.ShellExecuteW(None, "runas", exe, params, work_dir, 1)
    return int(ret or 0)


def ensure_windows_admin(
    argv: Optional[Sequence[str]] = None,
    is_admin_fn: Optional[Callable[[], bool]] = None,
    shell_execute_fn: Optional[Callable[[str, str, str], int]] = None,
    env: Optional[Mapping[str, str]] = None,
    platform: Optional[str] = None,
    frozen_override: Optional[bool] = None,
    executable_override: Optional[str] = None,
) -> str:
    """
    Verify Windows Administrator privileges and attempt UAC relaunch via `runas` if missing.

    Returns one of:
    - `"already_admin"`: Already elevated, non-Windows, or skipped via `MSAP_SKIP_ELEVATION=1`.
    - `"relaunched"`: Elevated child process launched (`ShellExecuteW` returned > 32); caller should exit.
    - `"denied_or_failed"`: UAC prompt canceled by user or elevation call failed (`<= 32`).
    """
    eff_platform = platform if platform is not None else sys.platform
    if eff_platform != "win32":
        return "already_admin"

    eff_env = env if env is not None else os.environ
    if str(eff_env.get("MSAP_SKIP_ELEVATION", "")).strip() == "1":
        return "already_admin"

    check_admin = is_admin_fn or is_user_admin
    if check_admin():
        return "already_admin"

    eff_frozen = is_frozen() if frozen_override is None else bool(frozen_override)
    exe = executable_override or sys.executable
    args = list(sys.argv if argv is None else argv)

    if eff_frozen:
        cmd_args = args[1:]
        work_dir = os.path.dirname(os.path.abspath(exe)) if executable_override else get_runtime_root()
    else:
        cmd_args = args
        work_dir = os.getcwd()

    params = subprocess.list2cmdline(cmd_args) if cmd_args else ""
    exec_fn = shell_execute_fn or _default_shell_execute
    try:
        ret = int(exec_fn(exe, params, work_dir))
    except Exception as exc:
        logger.error(f"UAC elevation trigger failed: {exc}")
        return "denied_or_failed"

    if ret > 32:
        logger.info("Triggered Windows UAC elevation relaunch cleanly.")
        return "relaunched"

    logger.warning(f"Windows UAC elevation declined or failed (ShellExecuteW code={ret}).")
    return "denied_or_failed"
