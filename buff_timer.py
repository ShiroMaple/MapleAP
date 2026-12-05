"""
Standalone Timed Buff Assistant Entry Point (`MASP_Buffer`).

Provides:
- Portable runtime & bundle path setup (`sys.frozen` / source compatible)
- Automatic Windows Administrator elevation safeguard (coupled with UAC manifest)
- Windowed-safe file logging to `<runtime_root>/logs/buff_timer.log`
"""

from __future__ import annotations

import logging
import os
import sys
import traceback

if getattr(sys, "frozen", False):
    _RUNTIME_ROOT = os.path.dirname(os.path.abspath(sys.executable))
    _BUNDLE_ROOT = os.path.abspath(getattr(sys, "_MEIPASS", _RUNTIME_ROOT))
    for _p in (_RUNTIME_ROOT, _BUNDLE_ROOT):
        if _p not in sys.path:
            sys.path.insert(0, _p)
else:
    _RUNTIME_ROOT = os.path.dirname(os.path.abspath(__file__))
    if _RUNTIME_ROOT not in sys.path:
        sys.path.insert(0, _RUNTIME_ROOT)

from src.core.app_bootstrap import (
    configure_app_logging,
    install_gui_excepthook,
    require_windows_admin_or_exit,
    show_fatal_dialog,
)


def main() -> int:
    log_path = configure_app_logging("buff_timer.log")
    logger = logging.getLogger("MSAP.BuffTimerEntry")

    denied_msg = (
        "MASP_Buffer 需要以管理员权限运行，以便向游戏窗口安全发送定时 BUFF 按键。\n"
        "请在系统 UAC 提示中选择「是」，或右键程序选择「以管理员身份运行」。"
    )
    elev_code = require_windows_admin_or_exit("MASP_Buffer", denied_msg, logger)
    if elev_code is not None:
        return elev_code

    install_gui_excepthook("MASP_Buffer", log_path, logger)

    try:
        from src.buff_app import launch_buff_app
        return int(launch_buff_app())
    except Exception as exc:
        formatted = traceback.format_exc()
        logger.critical(f"Fatal error in MASP_Buffer main():\n{formatted}")
        show_fatal_dialog(
            "MASP_Buffer 启动失败",
            f"启动失败，日志路径：\n{log_path}\n\n{type(exc).__name__}: {exc}",
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
