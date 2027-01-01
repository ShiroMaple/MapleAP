"""Publish failed desktop starts that never reached a worker observation.

Only known codes leave the GUI. Disk access runs after a failed attempt on a
daemon thread, never on the heartbeat, capture or input path.
"""
from __future__ import annotations

import os
from threading import BoundedSemaphore, Thread
from time import monotonic, time
from uuid import uuid4

from . import storage
from .model import RunModel
from .schema import MODES, PROFILES, RUN_ID

CN_MINIMAP = frozenset((
    "capture_none", "invalid_frame", "canvas_missing", "marker_missing", "marker_ambiguous", "title_missing",
))

SIGNALS = {
    **{code: (f"[cn_minimap/{code}]",) for code in sorted(CN_MINIMAP) if code != "marker_missing"},
    "identity_unmatched": ("未能核对角色", "無法確認角色", "Move the pointer away from the job"),
    "identity_missing": ("未读到左下角角色信息", "未读到国服职业或角色名", "未讀到左下角", "需要可识别的角色名牌", "职业或角色已变化"),
    "window_not_unique": ("未找到唯一", "没有找到游戏窗口", "沒有找到遊戲視窗", "Game window not found", "唯一的游戏窗口"),
    "window_changed": ("目标窗口已变化", "游戏窗口或进程已变化", "未能读取目标窗口", "缺少窗口交接", "Missing window details"),
    "window_size": ("窗口尺寸为", "视窗尺寸为", "視窗尺寸為"),
    "job_mismatch": ("所选职业与", "所選職業與"),
    "bounds_missing": ("没有唯一匹配的边界", "没有唯一匹配", "请先绘制", "请先标注", "请重新绘制"),
    "marker_missing": ("[cn_minimap/marker_missing]", "没有读到唯一", "找不到黄点", "请检查小地图", "未找到黄点"),
    "template_error": ("无法加载国服怪物模板", "缺少模板", "素材包不", "找不到模板", "缺少素材", "素材与当前游戏版本不匹配"),
    "interlock": ("未收到父进程心跳", "启动前已收到停止指令", "输入被锁定", "有其他操作，请先解除占用", "其他控制任务或人工接管"),
    "worker_start": ("巡航子进程启动失败", "启动巡航子进程异常", "缺少有效的标准输入", "子进程异常退出"),
    "potion_config": ("补血阈值必须", "补蓝阈值必须", "补给须配置", "请先设置补血", "请先设置补蓝"),
    "focus_failed": ("无法激活", "激活失败", "游戏失去焦点", "焦点已切换到其他应用", "目标窗口未取得焦点"),
    "arguments": ("unrecognized arguments:", "invalid choice:", "the following arguments are required:"),
    "dll_load": ("DLL load failed", "动态链接库", "onnxruntime_pybind11_state"),
    "access_denied": ("PermissionError:", "WinError 5]", "拒绝访问", "需要以管理员权限"),
    "runtime_failure": ("运行未完成", "启动失败", "巡航已停机", "Unhandled exception", "Traceback (most recent call last)"),
}

# phase and status are existing wire tokens, understood by older observers.
_CODES = {
    "identity_unmatched": ("nameplate", "unconfirmed"),
    "identity_missing": ("nameplate", "player_missing"),
    "window_not_unique": ("capture", "window_not_unique"),
    "window_changed": ("capture", "window_identity"),
    "window_size": ("capture", "invalid_frame"),
    "job_mismatch": ("nameplate", "conflict"),
    "bounds_missing": ("bounds", "bounds_missing"),
    **{code: ("capture" if code in ("capture_none", "invalid_frame") else "minimap", code)
       for code in CN_MINIMAP},
    "template_error": ("config", "missing"),
    "interlock": ("starting", "interlock"),
    "worker_start": ("starting", "worker_error"),
    "potion_config": ("config", "rejected"),
    "focus_failed": ("focus", "inactive_window"),
    "arguments": ("config", "invalid_action"),
    "dll_load": ("starting", "unsupported"),
    "access_denied": ("starting", "blocked"),
}
_SLOTS = BoundedSemaphore(2)


def signals(message):
    if not isinstance(message, str):
        return []
    text = message[:4096]
    return [key for key, phrases in SIGNALS.items() if any(p in text for p in phrases)]


def classify(message, fallback):
    return next((_CODES[key] for key in signals(message) if key in _CODES), fallback)


def _write(folder, model, wall, worker_since):
    try:
        if worker_since is not None:
            # stdout and the observation writer are separate channels. A real
            # worker snapshot, even a disconnected one, always takes priority.
            for stamp, uid in storage.recent(folder, wall):
                # Allow for coarse file times. Older runs are unrelated and
                # can include hours of data on a frequent handoff console.
                if stamp < worker_since - 2:
                    break
                other = storage.read(folder, uid)
                if (other and other.get("console_id") == model.identity["console_id"]
                        and other.get("segment_id") == model.identity["segment_id"]):
                    return
        storage.prepare(folder)
        storage.write(folder, model.snapshot(model.started, wall))
    except Exception:
        pass  # Failure diagnostics cannot change the original error.
    finally:
        _SLOTS.release()


def publish(*, console, segment, profile, mode, execute, evidence, worker_since=None):
    """Emit a terminal-only attempt with no vitals, action or execution data."""
    if os.environ.get("MAPLEAP_TELEMETRY") == "0":
        return
    if profile not in PROFILES or mode not in MODES or not RUN_ID.fullmatch(console):
        return
    if not _SLOTS.acquire(blocking=False):
        return
    try:
        folder = storage.observation_dir()
        at, wall = monotonic(), time()
        model = RunModel(run_id=uuid4().hex, console_id=console, segment_id=segment, profile=profile,
                         mode=mode, execute=execute, started=at)
        model.stop("startup_failed", at, dict(phase=evidence[0], status=evidence[1]))
        worker = Thread(target=_write, args=(folder, model, wall, worker_since),
                        daemon=True, name="MapleAP-StartupReport")
        worker.start()
        return worker
    except Exception:
        _SLOTS.release()
