"""Standalone read-only minimap annotation entry for patrol worker subprocesses.

Captures a single raw window frame without activating the window or acquiring
input permissions, reuses ``PatrolSetup`` / ``PairedSetup`` with ``redraw=True``
so existing bounds pre-fill and save to the original store, and reports only
``annotating`` / ``annotation_saved`` (errors propagate to ``patrol_worker``).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.core.config import config
from src.core.context import context
from tools.trial_context import observer_stop, trial_settings

_REQUIRED_FLAGS = ("--profile", "--job", "--character", "--floor-strategy")
_STRATEGIES = frozenset(("same", "paired"))


@dataclass(frozen=True)
class AnnotationArgs:
    profile: str
    job: str
    character: str
    floor_strategy: str
    identity_job: str | None = None


def parse_args(argv: Sequence[str]) -> AnnotationArgs:
    """Accept the four target fields and an optional verified identity job."""
    tokens = list(argv)
    if len(tokens) not in (8, 10) or any(not isinstance(t, str) for t in tokens):
        raise ValueError(
            "参数错误，只接受 --profile <p> --job <j> --character <c> --floor-strategy <same|paired> [--identity-job <j>]"
        )
    parsed: dict[str, str] = {}
    for idx in range(0, len(tokens), 2):
        flag, value = tokens[idx], tokens[idx + 1]
        if flag not in _REQUIRED_FLAGS and flag != "--identity-job":
            raise ValueError(f"不允许的标注参数: {flag}")
        if flag in parsed:
            raise ValueError(f"重复的标注参数: {flag}")
        if not value or value != value.strip() or value.startswith("-"):
            raise ValueError(f"标注参数 {flag} 的值无效: {value!r}")
        parsed[flag] = value
    if not set(_REQUIRED_FLAGS).issubset(parsed):
        raise ValueError("缺少标注目标参数")
    strategy = parsed["--floor-strategy"]
    if strategy not in _STRATEGIES:
        raise ValueError(f"--floor-strategy 仅支持 same 或 paired，收到: {strategy!r}")
    return AnnotationArgs(
        profile=parsed["--profile"],
        job=parsed["--job"],
        character=parsed["--character"],
        floor_strategy=strategy,
        identity_job=parsed.get("--identity-job"),
    )


def _check_cancel(observer: Any, stage: str) -> None:
    stop = observer_stop(observer)
    if stop:
        raise RuntimeError(f"{stage} ({stop})")


def _load_annotation_config(args: AnnotationArgs) -> tuple[dict[str, Any], dict[str, Any], tuple[int, int]]:
    if args.profile not in config.list_profiles() or not config.switch_profile(args.profile, persist=False):
        raise ValueError(f"Unknown profile: {args.profile}")
    profile = config.profile_data(args.profile)
    if not isinstance(profile, dict):
        raise ValueError(f"Invalid profile configuration: {args.profile}")

    from src.decision.loadout import resolve, with_identity_job
    profile = resolve(with_identity_job(profile, args.identity_job), args.job, args.character, execute=False)
    loadout = profile["loadout"]

    from tools.patrol_setup import route_settings
    patrol_cfg = route_settings(profile, args.floor_strategy)
    if not patrol_cfg:
        raise ValueError(f"职业 {loadout['job']['job']} 未开放巡航范围标注")

    expected = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    if (
        not isinstance(expected, (list, tuple))
        or len(expected) != 2
        or not all(type(v) is int and v > 0 for v in expected)
    ):
        raise ValueError("配置缺少有效的窗口尺寸 frame_size")
    return profile, patrol_cfg, (expected[0], expected[1])


def _capture_once(
    expected_size: tuple[int, int],
    observer: Any,
    *,
    profile: dict[str, Any] | None = None,
):
    _check_cancel(observer, "标注已中止")
    from tools import patrol_platform

    patrol_platform.require_capture_access("请为应用开启屏幕录制权限")
    if context.is_running or context.is_paused or context.lie_detector_active:
        raise RuntimeError("已有运行中的控制器，无法启动只读标注")

    if patrol_platform.is_windows():
        if profile is None:
            raise ValueError("Windows 标注需要 profile 配置")
        cap = patrol_platform.create_capturer(profile, allow_focus=False)
    else:
        cap = patrol_platform.create_capturer({}, allow_focus=False)
    window = cap.find_window()
    if not window:
        raise RuntimeError("未找到唯一可见的游戏窗口，请确认游戏窗口已打开且未最小化")
    pid = patrol_platform.window_pid(window) if patrol_platform.is_windows() else None
    if patrol_platform.is_windows() and pid is None:
        raise RuntimeError("未找到唯一可见的游戏窗口，请确认游戏窗口已打开且未最小化")
    previous = getattr(observer, "resume_support", None)
    if previous is not None:
        current_pid = pid if patrol_platform.is_windows() else patrol_platform.window_pid(window)
        if (
            current_pid is None
            or type(previous.get("window")) is not int
            or type(previous.get("pid")) is not int
            or (window, current_pid) != (previous["window"], previous["pid"])
        ):
            raise RuntimeError("游戏窗口已变化，请结束本轮后重新标注")
    if patrol_platform.is_windows():
        patrol_platform.pin_window(cap, window, pid)

    _check_cancel(observer, "标注已中止")
    image = cap.grab_frame()
    if image is None:
        raise RuntimeError("游戏画面采集失败，请检查窗口和录屏权限")
    if cap.hwnd != window:
        raise RuntimeError("采集窗口已变化，标注已中止")
    if getattr(image, "ndim", None) != 3 or image.shape[2] != 3 or image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("采集到的窗口截图格式无效")
    h, w = int(image.shape[0]), int(image.shape[1])
    if (w, h) != expected_size:
        raise ValueError(f"窗口尺寸为 {w}×{h}，需要 {expected_size[0]}×{expected_size[1]}（含标题栏）")
    return image


def annotate(argv: Sequence[str], *, observer: Any = None) -> dict[str, Any]:
    """Run one read-only same-floor or paired annotation session and emit GUI events."""
    args = parse_args(argv)
    _check_cancel(observer, "标注已中止")

    with trial_settings():
        profile, patrol_cfg, expected_size = _load_annotation_config(args)
        image = _capture_once(expected_size, observer, profile=profile)
        _check_cancel(observer, "标注已中止")

        character = profile["loadout"]["character"]["character"]
        paired = args.floor_strategy == "paired"
        if paired:
            from src.decision.v09 import NameplateUnavailable, locate
            try:
                plate = locate(image, profile)
            except NameplateUnavailable as exc:
                raise ValueError("无法唯一定位角色名牌，请让角色名牌完整露出后重试") from exc
            from tools.paired_setup import PairedSetup
            patrol = PairedSetup(profile.get("profile_name", args.profile), character, patrol_cfg, plate)
        else:
            from tools.patrol_setup import PatrolSetup
            patrol = PatrolSetup(profile.get("profile_name", args.profile), character, patrol_cfg)

        _check_cancel(observer, "打开编辑器前已中止")
        meta = patrol.select(
            image, redraw=True, cancelled=lambda: observer_stop(observer),
            on_edit=(lambda: observer.event("annotating")) if observer is not None else None,
        )

        if observer is not None:
            if paired:
                observer.event("annotation_saved", mode="paired", pair=meta["pair"])
            else:
                observer.event("annotation_saved", mode="same", bounds=meta["bounds"])
        return meta
