"""Shared attended trial runner. Default duration is two minutes."""
from benchmarks.mobs.v11.protocol import SECONDS
from hashlib import sha256
import argparse
import json
import os
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, wait
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from threading import Thread
from time import monotonic, perf_counter

import cv2
import yaml

from src.core.config import config
from src.core.context import context
from src.core.frame_work import elapsed
from src.core.patrol_images import TrialImages
from src.vision.hide_buff import HideBuff
from src.decision.exit_hide import run_exit_hide
from src.decision.health_exit import automatic_trigger, run_health_exit
from src.decision.scene_loop import SceneLoop
from src.decision.v09 import NameplateUnavailable, locate
from src.decision.v10 import v10_settings
from src.safety.focus_guard import FocusGuard
from src.safety.appearance import AppearanceWatch
from src.safety.notifier import announce_appearance, announce_stop
from src.safety.lie_detector import LieDetectorGuard, ProfileWarningStrategy
from tools.patrol_journal import PatrolJournal, ROWS_STORAGE_FORMAT, UNBOUNDED_SECONDS
from tools.realtime_scene import summary
from tools.trial_context import observer_stop as _observer_stop, trial_settings as _trial_settings
from tools.trial_v09 import is_window_active_front
from tools.trial_v11 import SinglePlatform, TrialExecutor
from src.decision.v111 import Explore, settings as exploration_settings


class ExploratoryPlatform(SinglePlatform):
    search_class = Explore

    def __init__(self, profile, *args, executing=False, **kwargs):
        super().__init__(profile, *args, **kwargs)
        self.search = self.search_class(self.cfg, profile, self.policy.cfg, exploration_settings(profile),
                                        executing=executing)

    def step(self, frame, captured, clock=monotonic):
        row = super().step(frame, captured, clock)
        if self.search.fault:
            self.stop(self.search.fault)
        return row


def seed_first_frame(rt, image, profile):
    # The character may have been knocked back while the probe was warming up.
    if rt.scene.last is not None:
        raise RuntimeError("Cannot reseed a running tracker")
    rt.center = locate(image, profile)
    rt.scene.seed = replace(rt.scene.seed, plate=rt.center)
    return rt.center


def pump_events(seconds):
    from tools.patrol_platform import pump_events as _pump_events
    _pump_events(seconds)


def combo_counts(rows):
    """Count actual combo key events separately from plans and hit feedback."""
    result = Counter()
    for row in rows:
        if row.get("jump_press_time") is None:
            continue
        mode = "high" if row.get("throw_mode") == "high" else "normal"
        result[mode + "_jump"] += 1
        if row.get("attack_press_time") is not None:
            result[mode + "_attack"] += 1
        else:
            result["cancel_" + (row.get("combo_cancel_reason") or "unknown")] += 1
    return dict(result)


def _prepare_warning_model(prepare, guard, deadline):
    """Finish model loading before seeding, while polling the startup guards.

    This worker never sees an image. Only normal warning.poll() can check a
    frame, consume a result or change the first-scan input interlock.
    """
    ready = Future()

    def load():
        try:
            prepare()
        except Exception as exc:
            ready.set_exception(exc)
        else:
            ready.set_result(None)

    thread = Thread(target=load, name="WarningLoad", daemon=True)
    while True:
        reason = guard()
        if reason:
            raise RuntimeError(f"预热被安全守卫中止 ({reason})")
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise RuntimeError("文字识别模型预热超时，未发送按键")
        if thread.ident is None:
            thread.start()
        if wait((ready,), timeout=min(.02, remaining)).done:
            return ready.result()


def timed_capture(cap, clock=monotonic):
    """Retain the complete screenshot latency, excluding window lookup only."""
    from tools.patrol_platform import CaptureUnavailable
    started = clock()
    try:
        image = cap.grab_frame()
    except CaptureUnavailable:
        return started, None
    requested = getattr(cap, "request_started_at", None)
    if image is not None and type(requested) is float and started <= requested <= clock():
        return requested, image
    return started, image


def initial_capture(cap, window, guard, activate, timeout, pump=pump_events, clock=monotonic):
    """Allow asynchronous AppKit activation only during startup, before any inputs."""
    if activate:
        reason = guard()
        if reason == "focus":
            cap.focus_window(window)
            deadline = clock() + timeout
            while True:
                reason = guard()
                if reason != "focus":
                    break
                remaining = deadline - clock()
                if remaining <= 0:
                    raise RuntimeError("游戏窗口未置前，请取消最小化、关闭遮挡窗口后重试")
                pump(min(0.05, remaining))
        if reason:
            raise RuntimeError(f"启动被安全守卫中止 ({reason})")
    image = cap.grab_frame()
    if image is None:
        raise RuntimeError("游戏画面采集失败，请检查窗口和录屏权限")
    if cap.hwnd != window:
        raise RuntimeError("采集窗口已变化，启动中止")
    reason = guard()
    if reason:
        raise RuntimeError(f"首帧采集后安全检查未通过 ({reason})")
    return image


class StartupPlateError(RuntimeError):
    pass


class StartupAppearanceAlert(StartupPlateError):
    """The operator must inspect the game, even before the scene loop starts."""


def wait_for_plate(cap, window, guard, profile, appearance, timeout, *,
                   activate=False, rt=None, output=None, clock=monotonic, pump=pump_events):
    """Retry only transient nameplate misses before any actuator thread starts."""
    expected = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    deadline = None
    attempts = 0
    while True:
        should_activate = activate and attempts == 0
        if not should_activate:
            reason = guard()
            if reason:
                raise StartupPlateError(f"名牌定位已中止 ({reason})")
        at = clock()
        image = initial_capture(cap, window, guard, should_activate,
                                timeout, pump=pump, clock=clock)
        now = clock()
        if deadline is None:
            deadline = now + timeout
        attempts += 1
        if appearance.poll(image, now):
            announce_appearance(appearance.hit)
            raise StartupAppearanceAlert("检测到已标记角色外观，未启动，请人工确认")
        h, w = image.shape[:2]
        details = dict(stage="initial" if rt is None else "after_warmup",
                       attempts=attempts, frame_size=[w, h], expected_size=expected)
        if [w, h] != list(expected):
            message = f"窗口尺寸为 {w}×{h}，需要 {expected[0]}×{expected[1]}（含标题栏）"
            break
        try:
            plate = locate(image, profile) if rt is None else seed_first_frame(rt, image, profile)
            return at, image, plate
        except NameplateUnavailable as exc:
            details.update(exc.details)
        remaining = deadline - clock()
        if remaining <= 0:
            why = "名牌匹配分数不足" if details["score"] < details["min_score"] else "存在多个相似名牌"
            message = f"{why}，已检查 {attempts} 帧。请让当前角色名牌完整露出，避开快捷栏和其他角色"
            break
        if attempts == 1:
            print(f"暂时无法唯一定位角色，正在重试（最多 {timeout:g} 秒），未发送按键", flush=True)
        pump(min(0.1, remaining))

    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        (output / "startup.json").write_text(json.dumps(details, indent=2), encoding="utf8")
        if cv2.imwrite(str(output / "startup.jpg"), image):
            message += f"。诊断截图已保存到 {output / 'startup.jpg'}"
        else:
            message += "。诊断截图写入失败"
    raise StartupPlateError(f"启动中止，未发送按键。{message}")


def loot_counts(rows):
    """Summarize stationary loot stage exits, actual key taps, and rejections."""
    sent = Counter()
    rejects = Counter()
    exits = Counter()
    triggers = Counter()
    prev_active = False
    for row in rows:
        info = row.get("stationary_loot")
        if isinstance(info, dict):
            stage = info.get("stage")
            active = stage in ("approach", "recheck", "returning")
            if active and not prev_active and info.get("trigger"):
                triggers[info["trigger"]] += 1
            if not active and prev_active and info.get("exit_reason"):
                exits[info["exit_reason"]] += 1
            prev_active = active
        action_sent = row.get("sent")
        if isinstance(action_sent, str) and action_sent.startswith(("loot_approach_", "loot_return_", "loot_pick")):
            sent[action_sent] += 1
        if row.get("loot_reject_reason"):
            rejects[str(row["loot_reject_reason"])] += 1
    return dict(sent=dict(sent), rejects=dict(rejects), triggers=dict(triggers), exits=dict(exits))


def _emit_observer_event(observer, kind, *, strict=False, **payload):
    if observer is None:
        return
    if strict:
        observer.event(kind, **payload)
        return
    try:
        observer.event(kind, **payload)
    except Exception:
        return


def run(args, *, variant=None, stationary_variant=None, integrated=False, observer=None):
    from src.telemetry.runtime import observe_run
    enabled = integrated and not any(getattr(args, flag, False) for flag in
                                     ("check_loadout", "check_startup", "edit_bounds", "annotate_only"))
    with observe_run(profile=getattr(args, "profile", None), execute=getattr(args, "execute", False),
                     mode="stationary" if getattr(args, "stationary", False) else "patrol",
                     enabled=enabled) as monitor:
        if observer is not None and enabled:
            monitor.notice = getattr(observer, "event", None)
        try:
            return _run_session(args, variant=variant, stationary_variant=stationary_variant,
                                integrated=integrated, observer=observer, monitor=monitor)
        except Exception as exc:
            reason = "appearance_alert" if isinstance(exc, StartupAppearanceAlert) else "error"
            monitor.finish(getattr(exc, "reason", reason))
            raise


def _run_session(args, *, variant, stationary_variant, integrated, observer, monitor):
    desktop = None

    def _check_observer_cancel(stage):
        stop = _observer_stop(observer)
        if stop:
            monitor.finish(stop)
            if desktop:
                desktop.check(stop)
            raise RuntimeError(f"{stage} ({stop})")
    stationary = getattr(args, "stationary", False)
    return_enabled = getattr(args, "stationary_return", False)
    return_priority = getattr(args, "stationary_return_priority_px", None)
    loot_enabled = getattr(args, "stationary_loot", False)
    if return_priority is not None and not return_enabled:
        raise ValueError("--stationary-return-priority-px requires --stationary-return")
    if return_enabled and not stationary:
        raise ValueError("--stationary-return requires --stationary")
    if loot_enabled and not stationary:
        raise ValueError("--stationary-loot requires --stationary")
    if stationary and stationary_variant is None:
        raise ValueError("--stationary 不适用于当前入口")
    unlimited = bool(getattr(args, "unlimited", False))
    if unlimited and not integrated:
        raise ValueError("--unlimited 仅适用于 V0.15 集成入口")
    name = args.profile
    if name not in config.list_profiles() or not config.switch_profile(name, persist=False):
        raise ValueError("Unknown profile")
    from src.core.asset_pack import check_installation
    check_installation()
    from src.decision.runtime_bindings import BINDING_FIELDS, apply_runtime_bindings
    binding_overrides = {field: getattr(args, field, None) for field in BINDING_FIELDS}
    if not integrated and any(value is not None for value in binding_overrides.values()):
        raise ValueError("自定义键位仅适用于 V0.15 集成入口")
    from src.decision.loadout import with_identity_job
    profile = with_identity_job(config.profile_data(name), getattr(args, "identity_job", None))
    raw_profile = deepcopy(profile)
    macro_config = None
    if integrated and getattr(args, "jump_macros", False) and not (args.execute or args.check_loadout):
        raise ValueError("--jump-macros 需要执行权限，不能与只读模式共用")
    if hasattr(args, "job"):
        from src.decision.loadout import resolve
        profile = resolve(profile, args.job, args.character, execute=args.execute,
                          attack_key=getattr(args, "attack_key", None))
        loadout = profile["loadout"]
        if not loadout["character"].get("poses_ready", True):
            print("名牌已核对，缺少人物朝向。暂停依赖朝向的同向免转身与预测出手。", flush=True)
            args.skip_aligned_turn = False
            args.predict_attacks = args.one_shot = False
        if integrated:
            if not (args.check_loadout and loadout.get("mode_status") == "blocked"):
                profile = apply_runtime_bindings(profile, **binding_overrides)
                loadout = profile["loadout"]
            if variant:
                from src.decision.v112 import trial_profile
                profile = trial_profile(profile, getattr(args, "attack_reach", None))
                print(f"本轮水平攻击距离 {profile['combat']['attack_reach_x']:g} px", flush=True)
            from src.decision.patrol_options import apply_support_options, configure_run, executor_bindings
            loadout["combat_mode"] = getattr(args, "combat", "target")
            profile = configure_run(
                profile,
                predict_attacks=bool(args.predict_attacks),
                one_shot=bool(getattr(args, "one_shot", False)),
                stationary=stationary,
            )
            profile = apply_support_options(
                profile,
                disabled_buffs=getattr(args, "disable_buff", ()),
                no_pet_food=getattr(args, "no_pet_food", False),
            )
            from src.safety.health_pause import validate_mscw_exit
            validate_mscw_exit(profile, args)
            loadout = profile["loadout"]
        elif getattr(args, "one_shot", False):
            local = loadout["job"].get("local_battle")
            if stationary or not local or not local.get("enabled", True):
                raise ValueError("--one-shot 仅适用于启用局部战斗推理的巡航模式")
            loadout["job"]["local_battle"] = dict(local, one_shot=True)
            print("秒杀模式已开启，同一目标出手后仅凭当前怪物或血条补攻。", flush=True)
        if return_enabled:
            from src.decision.stationary import return_priority_limits
            return_priority = return_priority_limits(loadout["job"], return_priority)[2]
            print(f"原地复位优先阈值 {return_priority} px", flush=True)
        print(f"职业 {loadout['job']['job']} / 角色 {loadout['character']['character']} / "
              f"技能 {loadout['job']['skill']} / 攻击方式 {loadout['attack_mode']}", flush=True)
        if loadout.get("mode_status") == "trial":
            print("当前攻击方式为显式试跑，尚未完成实机验证。", flush=True)
        elif loadout.get("mode_status") == "blocked":
            if integrated and args.check_loadout:
                raise ValueError(f"Unverified attack mode: {loadout['attack_mode']}")
            print("该攻击方式未获验证，执行模式将拒绝启动。", flush=True)
        if integrated and getattr(args, "jump_macros", False):
            from tools.patrol_assist import load_macro_config
            macro_config = load_macro_config(raw_profile, args.job, args.character, resolved_profile=profile)
        if integrated:
            job = loadout["job"]
            print(f"策略 {job['attack_strategy']} / "
                  f"预测权限 {'开启' if loadout['predict_attacks'] else '关闭'} / "
                  f"退出方式 {job['exit_strategy']}", flush=True)
            if loadout["one_shot"]:
                print("秒杀模式已开启，同一目标出手后仅凭当前怪物或血条补攻。", flush=True)
            if macro_config:
                keys = macro_config["triggers"]
                print(f"已启用跳镖宏 {keys['normal'].upper()} 矮跳 / {keys['high'].upper()} 高跳", flush=True)
            if loadout["disabled_buffs"] or loadout["no_pet_food"]:
                parts = []
                if loadout["disabled_buffs"]:
                    parts.append(f"禁用增益 {', '.join(loadout['disabled_buffs'])}")
                if loadout["no_pet_food"]:
                    parts.append("禁用喂宠")
                print("本轮支持开关：" + " / ".join(parts), flush=True)
    if stationary:
        from src.decision.stationary import validate_stationary_profile
        validate_stationary_profile(profile)
        profile = dict(profile, stationary_edge_plate=True)
    if variant and not integrated:
        from src.decision.v112 import trial_profile
        profile = trial_profile(profile, args.attack_reach)
        print(f"本轮水平攻击距离 {profile['combat']['attack_reach_x']:g} px", flush=True)
    v10_cfg = v10_settings(profile)
    if "loadout" in profile:
        slots = profile["vision"]["potion_stock"]["slots"]
        if any(key not in slots for key in v10_cfg["keybindings"].values()):
            print("部分补给键未校准库存识别，请人工检查对应药量。")
    atlas = None
    if getattr(args, "platform_atlas", None):
        if stationary:
            raise ValueError("--stationary 不能与 --platform-atlas 同时使用")
        if args.floor_strategy != "same" or not loadout["job"].get("ledge_move", {}).get("enabled"):
            raise ValueError("标注地图需要 same 模式和已启用的台阶策略")
        from src.scene.platform_atlas import PlatformAtlas
        size = tuple(profile["vision"]["detection"]["mob_appearance"]["frame_size"])
        atlas = PlatformAtlas.load(Path(args.platform_atlas), profile["profile_name"], size)
        atlas_digest = sha256(Path(args.platform_atlas).read_bytes()).hexdigest()
        print(f"标注地图已载入，平台 {len(atlas.platforms)}，连接 {len(atlas.links)}")
    from tools.patrol_setup import PatrolSetup, route_settings
    strategy = getattr(args, "floor_strategy", None)
    paired = strategy == "paired"
    patrol_cfg = route_settings(profile, strategy, stationary=stationary)
    redraw = getattr(args, "edit_bounds", False)
    if redraw and stationary:
        raise ValueError("--stationary 不能与 --edit-bounds 同时使用")
    if redraw and (not patrol_cfg or args.check_startup or getattr(args, "check_loadout", False)):
        raise ValueError("--edit-bounds 需要启用巡航范围的 same 或 paired 模式，不能用于只检查配置")
    from src.decision.loadout import exit_plan, input_timing
    timing = input_timing(profile, config.get("input.humanizer"))
    hide_plan = exit_plan(profile)
    if profile.get("keybindings", {}).get("exit_hide") and hide_plan is None:
        raise ValueError("收尾隐身配置失效，请检查职业、角色及图标校准")
    if getattr(args, "check_loadout", False):
        print(f"校准状态 {loadout['job']['status']} / {loadout['character']['status']}")
        print("离线配置检查通过，未采集游戏画面或发送按键")
        if integrated and observer is not None:
            from src.version import __version__
            _emit_observer_event(observer, "loadout_checked", strict=True,
                                 version=__version__, profile=name, job=loadout["job"]["job"],
                                 character=loadout["character"]["character"])
        return
    if args.execute and hide_plan is not None:
        print(f"请确认开跑前已隐身。结束时请目视确认，若未隐身请在游戏内按主键盘 {hide_plan['key']}。", flush=True)
    _check_observer_cancel("启动已中止")
    from tools import patrol_platform

    needs_focus = args.execute or args.check_startup
    patrol_platform.require_capture_access("请为启动脚本的终端应用开启屏幕录制权限")
    if needs_focus:
        patrol_platform.require_input_access("Input permission required", exc_type=ValueError)
    if not args.scene.strip():
        raise ValueError("Expected a scene label for reporting")
    settings = [profile, v10_cfg, timing]
    seconds = None if unlimited else getattr(args, "seconds", SECONDS)
    runtime_seconds = UNBOUNDED_SECONDS if unlimited else seconds
    trial_options = {}
    if hasattr(args, "include_candidates"):
        trial_options = dict(seconds=seconds, include_candidates=args.include_candidates,
                             hp_pct=args.hp_pct, mp_pct=args.mp_pct)
        if hasattr(args, "floor_strategy"):
            trial_options["floor_strategy"] = args.floor_strategy
        settings.append(trial_options)
    if stationary:
        trial_options["stationary_return"] = return_enabled
        if return_enabled:
            trial_options["stationary_return_priority_px"] = return_priority
        trial_options["stationary_loot"] = loot_enabled
        settings.append({"stationary": True})

    warning = ProfileWarningStrategy(profile["safety"]["lie_detector"])
    appearance = AppearanceWatch(profile)
    cap = patrol_platform.create_capturer(profile, allow_focus=needs_focus)
    window = cap.find_window()
    if not window or context.is_running:
        raise RuntimeError("Need a unique game window and no other controller")
    pid = patrol_platform.window_pid(window)
    if pid is None:
        raise RuntimeError("游戏窗口已关闭")
    patrol_platform.pin_window(cap, window, pid)
    if integrated and getattr(observer, "supports_handoff", False) is True:
        from tools.patrol_handoff import AutomaticSession
        desktop = AutomaticSession(observer, name, loadout, window, pid)
    focus = FocusGuard(window)
    stops = [
        focus._resolve_hotkey_vk("safety.focus_guard." + k, "", 0)
        for k in ("pause_hotkey", "terminate_hotkey")
    ]
    global_stop = None
    if desktop and getattr(observer, "desktop_shortcuts", False) is True:
        global_stop = focus._resolve_hotkey_vk("desktop_hotkeys.stop", "", 0)
        stops.append(global_stop)
    if not all(stops):
        raise RuntimeError("Emergency hotkeys unavailable")
    if macro_config:
        from tools.patrol_assist import macro_reader
        read_macro = macro_reader(macro_config, stops)

    if args.execute:
        keys = patrol_platform.create_input()
    else:
        from unittest.mock import Mock
        keys = Mock()

    if patrol_platform.is_windows():
        def is_front():
            return patrol_platform.is_win32_window_active_front(window, pid)
    else:
        from src.capture.macos_window import is_window_focused, visible_windows

        def is_front():
            return is_window_active_front(window, pid, is_window_focused, visible_windows)

    def guard():
        if global_stop and focus._is_key_pressed(global_stop):
            return "global_stop"
        if any(focus._is_key_pressed(v) for v in stops if v != global_stop):
            return "hotkey"
        if context.is_running or context.lie_detector_active or context.is_paused:
            return "interlock"
        stop = _observer_stop(observer)
        if not stop and (needs_focus or desktop) and not is_front():
            stop = "focus"
        return desktop.check(stop) if desktop else stop

    exit_block = None

    def exit_guard():
        # The normal watchdog has already stopped. Latch cancellation, even
        # if focus returns or the operator lets go of the emergency key.
        nonlocal exit_block
        if not exit_block:
            exit_block = guard()
            if not exit_block:
                # Window checks can be slow. Recheck cancellation after them.
                if global_stop and focus._is_key_pressed(global_stop):
                    exit_block = "global_stop"
                else:
                    exit_block = _observer_stop(observer)
        return exit_block

    timeout = float(v10_cfg["warmup"]["max_sec"])
    if desktop and not needs_focus:
        monitor.event("await_focus")
        desktop.wait_read_only(guard, pump_events)
    diagnostics = None if args.check_startup else args.output
    _, preview, plate = wait_for_plate(cap, window, guard, profile, appearance, timeout,
                                 activate=needs_focus and not (desktop and desktop.focused_once),
                                 output=diagnostics)
    patrol = patrol_meta = None
    if patrol_cfg:
        if paired:
            from tools.paired_setup import PairedSetup
            patrol = PairedSetup(profile["profile_name"], loadout["character"]["character"], patrol_cfg, plate)
        else:
            patrol = PatrolSetup(profile["profile_name"], loadout["character"]["character"], patrol_cfg)
        _check_observer_cancel("巡航边界选择前已中止")
        _emit_observer_event(observer, "bounds", strict=True)
        monitor.event("bounds")
        if observer is None:
            patrol_meta = patrol.select(preview, redraw=redraw, check_only=args.check_startup)
        else:
            patrol_meta = patrol.select(
                preview,
                redraw=redraw,
                check_only=args.check_startup,
                cancelled=lambda: _observer_stop(observer),
            )
        _check_observer_cancel("标注后已中止")
        if not paired and args.output and not args.check_startup and patrol.bounds.patrol_left is not None:
            patrol_meta["terrain_reference"] = patrol.load_reference(args.output.parent)
        settings.append(patrol_meta)
        if patrol.edited:
            if desktop:
                # The editor owns focus. Saving metadata cannot grant a new
                # authorization to play, even if the dialog closes instantly.
                desktop.handoff("focus")
            # Reacquire the same window and fresh plate after the editor yields focus.
            _, _, plate = wait_for_plate(cap, window, guard, profile, appearance, timeout,
                                         activate=needs_focus, output=diagnostics)
    active_variant = stationary_variant if stationary else variant
    stable = active_variant is not None
    actor = TrialExecutor
    if stable:
        StablePlatform, actor, TailImages = active_variant
        rt_options = dict(trial_options, seconds=runtime_seconds) if trial_options else trial_options
        rt = StablePlatform(profile, plate, warning, window_id=window, executing=args.execute,
                            **rt_options)
        if trial_options:
            supply = rt.supply_guard
            cutoff = getattr(args, "hp_stop_pct", None)
            if integrated and cutoff is not None:
                supply.set_health_pause(cutoff)
            trial_options.update(hp_pct=supply.hp_heal_pct, mp_pct=supply.mp_heal_pct)
            v10_cfg["supply"] = rt.v10_cfg["supply"]
            duration_label = "不限时长" if unlimited else f"{seconds} 秒"
            print(f"测试 {duration_label}，怪物 {len(rt.probe.poses_by_species)} 类，"
                  f"{len(rt.probe.poses)} 个姿态", flush=True)
            pause = f"HP ≤ {supply.hp_stop_pct:g}% 停机" if supply.hp_stop_pct else "低血量暂停已关闭"
            print(f"补给 HP < {supply.hp_heal_pct:g}% / MP < {supply.mp_heal_pct:g}%，{pause}", flush=True)
            if 0 < supply.hp_heal_pct <= supply.hp_stop_pct:
                print("注意：回血阈值未高于停机线，低血量保护会先停机，无法自动回血。", flush=True)
    elif args.baseline:
        rt = SinglePlatform(profile, plate, warning, window_id=window)
    else:
        rt = ExploratoryPlatform(profile, plate, warning, window_id=window, executing=args.execute)
    if atlas is not None:
        rt.use_atlas(atlas)
        settings.append({"atlas_sha256": atlas_digest})
    settings.extend([rt.cfg, rt.probe.identity])
    if integrated:
        run_meta = {
            "version": getattr(rt, "version", None),
            "predict_attacks": bool(loadout["predict_attacks"]),
            "mode": "stationary" if stationary else args.floor_strategy,
            "hp_stop_pct": rt.supply_guard.hp_stop_pct,
            "hp_stop_action": getattr(args, "hp_stop_action", "stop"),
            "town_key": getattr(args, "town_key", None),
            "disabled_buffs": list(loadout["disabled_buffs"]),
            "no_pet_food": bool(loadout["no_pet_food"]),
        }
        if unlimited:
            run_meta["unlimited"] = True
        if macro_config:
            run_meta["jump_macros"] = True
        if loadout.get("runtime_bindings"):
            run_meta["runtime_bindings"] = dict(loadout["runtime_bindings"])
        settings.append(run_meta)
    control_digest = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    if not args.baseline:
        settings.append(rt.search.options)
    if stable:
        settings.append(rt.stability)
        if args.skip_aligned_turn:
            settings.append({"skip_aligned_turn": True})
    fingerprint = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()

    # Read-only warmup before starting timers and stalled watchdog.
    _check_observer_cancel("预热前已中止")
    _emit_observer_event(observer, "warmup", strict=True)
    monitor.event("warmup")
    # Read optional assets before capturing the seed. A cold disk read
    # must not use up the lifetime of the first decision frame.
    icon_cfg = profile.get("vision", {}).get("exit_hide_icon")
    buff = HideBuff(icon_cfg) if not args.check_startup and icon_cfg and hide_plan is not None else None
    warmup_n = int(v10_cfg["warmup"]["frames"])
    warmup_deadline = monotonic() + float(v10_cfg["warmup"]["max_sec"])
    startup_timing = {}
    warmup_start = perf_counter()
    if integrated and patrol_platform.is_windows():
        prepare = getattr(warning, "prepare_ocr", None)
        if callable(prepare):
            _prepare_warning_model(prepare, guard, warmup_deadline)
            startup_timing["ocr_load_ms"] = elapsed(warmup_start)
    warmed = 0
    while warmed < warmup_n and monotonic() < warmup_deadline:
        reason = guard()
        if reason:
            monitor.finish(reason)
            raise RuntimeError(f"预热被安全守卫中止 ({reason})")
        wf = cap.grab_frame()
        if wf is not None and cap.hwnd == window:
            if appearance.poll(wf, monotonic()):
                announce_appearance(appearance.hit)
                raise StartupAppearanceAlert("检测到已标记角色外观，预热中止，请人工确认")
            rt.warmup_frame(wf)
            warmed += 1

    reason = guard()
    if reason:
        monitor.finish(reason)
        raise RuntimeError(f"预热后安全检查未通过 ({reason})")
    if warmed < warmup_n:
        raise RuntimeError("画面采集预热未完成")
    # The first decision must use the exact frame that produced the final seed.
    reader = None
    if integrated and not args.check_startup:
        from src.core.patrol_performance import preset
        performance = preset(os.environ.get("MAPLEAP_PERFORMANCE"))
        reader = monitor.prepare_accounting(profile, requested=getattr(args, "efficiency", False))
        if observer is not None or getattr(args, "incident_clips", False):
            from src.replay.run_review import RunReview
    startup_timing["warmup_ms"] = elapsed(warmup_start)
    seed_start = perf_counter()
    first_at, first_image, plate = wait_for_plate(cap, window, guard, profile, appearance,
                                                 timeout, rt=rt, output=diagnostics)
    startup_timing["first_frame_ms"] = elapsed(seed_start)
    if patrol is not None:
        bind_start = perf_counter()
        patrol.bind(rt, first_image)
        startup_timing["bounds_bind_ms"] = elapsed(bind_start)
    if atlas is not None:
        support = rt.scene.support
        loc = atlas.locate(first_image)
        if loc["status"] != "ok" or not support._floor(
                plate[0], plate[1]-support.cfg.plate_offset, loc["offset"]):
            raise RuntimeError("地图或角色未定位到已标注平台，启动中止，未发送按键")
    _check_observer_cancel("启动已中止")
    if args.check_startup:
        print(f"启动检查通过，窗口 {window} 已置前，完成 {warmed} 帧预热，未发送按键")
        return
    supply_keys = v10_cfg["keybindings"]
    all_keys = [
        *(profile["keybindings"][k] for k in ("left", "right", "attack")),
        supply_keys["potion_hp"],
        supply_keys["potion_mp"],
    ]
    if not all(all_keys) or len(set(all_keys)) != len(all_keys):
        raise ValueError("Invalid or colliding V0.10 keybindings")
    if loot_enabled:
        loot_key = profile["keybindings"].get("loot")
        loot_key = loot_key.strip().lower() if isinstance(loot_key, str) else ""
        reserved = {str(k).strip().lower() for k in all_keys if isinstance(k, str) and k.strip()}
        for k in ("up", "down", "jump", "pet_food"):
            val = profile["keybindings"].get(k)
            if isinstance(val, str) and val.strip():
                reserved.add(val.strip().lower())
        buffs = profile["keybindings"].get("timed_buffs")
        if isinstance(buffs, dict):
            for val in buffs.get("keys", {}).values():
                if isinstance(val, str) and val.strip():
                    reserved.add(val.strip().lower())
        if isinstance(hide_plan, dict) and isinstance(hide_plan.get("key"), str) and hide_plan["key"].strip():
            reserved.add(hide_plan["key"].strip().lower())
        if not loot_key or loot_key in reserved:
            raise ValueError("Invalid or colliding loot keybinding")

    _check_observer_cancel("启动已中止")
    output_start = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    startup_timing["output_ms"] = elapsed(output_start)
    setup_start = perf_counter()
    start = monotonic()
    deadline = UNBOUNDED_SECONDS if unlimited else start + seconds
    def make_actor(factory, pipe):
        return factory(
            keys,
            executor_bindings(profile) if integrated else profile["keybindings"],
            timing,
            replace(pipe.policy.cfg, gap=float(v10_cfg["runtime"]["max_gap_sec"])),
            guard,
            deadline,
            pipe.supply_guard.hp_stop_pct,
            cfg=pipe.cfg,
            supply_keys=supply_keys,
            supply_guard=pipe.supply_guard,
            supply_pulse=v10_cfg["supply"]["pulse_sec"],
        )

    executor = make_actor(actor, rt)
    if desktop:
        desktop.bind(executor)
    if macro_config:
        executor.enable_macros(macro_config, read_macro)

    if stable:
        image_cfg = dict(rt.stability, tail_frames=0) if getattr(args, "no_tail", False) else rt.stability
        images = TailImages(args.output, args.final_only, image_cfg)
        executor.skip_aligned_turn = args.skip_aligned_turn
        if args.strike_samples:
            executor.strike_samples = images.strikes
    else:
        images = TrialImages(args.output, args.final_only)

    index = 0

    def frames():
        nonlocal index
        seed = True
        pace = cap.wait_frame_slot if integrated and isinstance(cap, patrol_platform.WindowsPatrolCapturer) else None
        while not executor.stopped.is_set():
            if seed:
                if index == 0:
                    startup_timing["worker_start_ms"] = elapsed(worker_start)
                seed = False
                at, image = first_at, first_image
            else:
                if pace is not None and pace(executor.stopped):
                    return
                at, image = timed_capture(cap)
            index += 1
            valid = image if cap.hwnd == window else None
            if desktop and valid is None:
                # Minimization can interrupt screen capture before the focus
                # monitor's next tick. An actual capture fault stays a fault.
                reason = guard()
                if reason:
                    executor.halt(reason)
                    return
            if stable:
                images.capture(index, valid, at)
            else:
                images.capture(index, valid)
            capture = getattr(cap, "capture_timing", None)
            if isinstance(capture, dict):
                yield index, at, valid, capture.copy()
            else:
                yield index, at, valid

    loop_kwargs = dict(appearance=appearance, discovery=rt.discovery)
    if observer is not None:
        loop_kwargs["observer"] = observer
    loop = SceneLoop(executor, rt, lambda frame: rt.read_vitals(frame)[0], images.record, **loop_kwargs)
    if monitor.enabled:
        loop.telemetry = monitor
    stop = _observer_stop(observer)
    if stop:
        executor.halt(stop)
        monitor.finish(stop)
        raise RuntimeError(f"启动已中止 ({stop})")
    try:
        _emit_observer_event(observer, "running", strict=True, start=start, seconds=seconds)
        supply = getattr(rt, "supply_guard", None)
        initial_vitals = dict(hp_pct=getattr(supply, "hp_heal_pct", None),
                              mp_pct=getattr(supply, "mp_heal_pct", None))
        monitor.event("running", timing=startup_timing, **initial_vitals)
    except Exception:
        executor.halt("interlock")
        raise
    journal = None
    if unlimited:
        def _on_journal_error(exc):
            loop.errors.append(f"journal_error:{exc!r}")
            executor.halt("worker_error")
        journal = PatrolJournal(
            args.output,
            executor=executor,
            strike_samples=images.strikes if (stable and args.strike_samples) else None,
            include_jump_combo=bool(macro_config or profile["keybindings"].get("jump_combo")),
            include_loot=bool(loot_enabled),
            on_error=_on_journal_error,
        )
        loop.rows = journal
        journal.start()
    hide_result = health_result = None
    announce_reason = None
    loop_ended = start
    journal_meta = None
    review = None
    if integrated and (observer is not None or getattr(args, "incident_clips", False)):
        review = RunReview(args, profile, executor, observer, quality=performance.incident_quality)
        loop.review, loop.clips = review, review.clips
    if integrated:
        monitor.start_accounting(profile, observer, started=start, reader=reader,
                                 requested=getattr(args, "efficiency", False))
        if monitor.accounting is not None:
            loop.telemetry, loop.accounting = monitor, monitor.accounting
    startup_timing["session_setup_ms"] = elapsed(setup_start)
    worker_start = perf_counter()
    recovery = None

    def rebuild(plate):
        from tools import trial_v15
        from tools.patrol_recovery import carry_actor, carry_pipeline
        platform_cls, executor_cls, _ = (trial_v15.stationary_variant if stationary else trial_v15.variant)()
        fresh = platform_cls(profile, plate, warning, window_id=window, executing=args.execute, **rt_options)
        if atlas is not None:
            fresh.use_atlas(atlas)
        carry_pipeline(rt, fresh)
        replacement = make_actor(executor_cls, fresh)
        carry_actor(executor, replacement)
        if macro_config:
            read_macro.reset()
            replacement.enable_macros(macro_config, read_macro)
        return fresh, replacement

    try:
        if integrated and stable and (observer is None or getattr(observer, "recover_transient", False) is True):
            from src.decision.session_recovery import suspension
            from tools.patrol_recovery import PatrolRecovery, fresh_loop
            recovery = PatrolRecovery(observer, monitor, profile, first_image, window, pid, patrol, paired, atlas,
                                      log=args.output / "recovery.jsonl")
        while True:
            if integrated and patrol_platform.is_windows():
                # Release keys and retire every frame worker before replacing the planner.
                with ThreadPoolExecutor(max_workers=performance.vision_workers, thread_name_prefix="FramePixels") as pool:
                    loop.vision_pool = pool
                    loop.run(frames())
            else:
                loop.run(frames())
            if not recovery or not (reason := suspension(loop)):
                break
            resumed = recovery.wait(reason, loop, cap, timed_capture, guard, rebuild, index + 1)
            if resumed is None:
                break
            rt, executor, first_at, first_image = resumed
            loop = fresh_loop(loop, executor, rt)
            loop.prior_index = index
            if journal is not None:
                journal.rebind(executor)
            recovery.resume()
    finally:
        try:
            loop_ended = monotonic()
            monitor.event("stopping", reason=executor.reason, frame=loop.stop_timing.get("frame"),
                          hp=loop.stop_timing.get("hp"), mp=loop.stop_timing.get("mp"),
                          status=loop.stop_timing.get("status"),
                          player_evidence=loop.stop_timing.get("player_evidence"),
                          localization=loop.stop_timing.get("localization"),
                          timing=loop.stop_timing.get("timing", loop.stop_timing))
            if observer is not None:
                if not executor.stopped.is_set():
                    executor.halt("interlock")
                try:
                    observer.event("stopping", reason=executor.reason)
                except Exception as exc:
                    loop.errors.append(f"observer_event:stopping:{exc!r}")
            if executor.reason == "human_required":
                LieDetectorGuard(keys).trigger_alarm("V111")
                print("测谎提示，已停止并释放按键，请人工接管", flush=True)
            if integrated and executor.reason == "health":
                # This branch owns all HP stops, including unreadable or zero HP.
                # Do not fall through to a separate end-of-patrol stealth action.
                health_result = run_health_exit(
                    profile=profile, args=args, executor=executor, keys=keys, guard=exit_guard,
                    cap=cap, window=window, warning=warning, read_hp=lambda frame: rt.read_vitals(frame)[0],
                    trigger_hp=automatic_trigger(loop), rows=loop.rows, errors=loop.errors,
                    appearance=appearance, buff=buff,
                )
                print(f"低血量收尾 {health_result['action']} · {health_result['reason']}", flush=True)
                if health_result["reason"] == "lie_detector":
                    LieDetectorGuard(keys).trigger_alarm("V111_health_exit", health_result.get("warning_score", 1.0))
            elif hide_plan is not None and not (recovery and recovery.reason):
                hide_result = run_exit_hide(
                    hide_plan,
                    execute=args.execute,
                    executor=executor,
                    keys=keys,
                    guard=exit_guard,
                    cap=cap,
                    integrated=integrated,
                    window=window,
                    warning=warning,
                    read_hp=lambda frame: rt.read_vitals(frame)[0],
                    rows=loop.rows,
                    errors=loop.errors,
                    buff=buff,
                    appearance=appearance,
                )
                if hide_result["reason"] == "lie_detector":
                    LieDetectorGuard(keys).trigger_alarm("V111_exit_hide", hide_result.get("warning_score", 1.0))
                    print("收尾复查检测到测谎提示，未按隐身，请人工接管", flush=True)
                elif hide_result["reason"] == "already_hidden" or hide_result.get("confirmed"):
                    print(f"收尾隐身：已确认隐身图标（{hide_result['reason']}）", flush=True)
                elif hide_result["reason"] == "sent":
                    print(f"收尾隐身：未确认图标，请人工检查，已尝试单按 {hide_result['key']}（stop={hide_result['stop_reason']}, "
                          f"waited_ms={hide_result['waited_ms']}, hp={hide_result['hp']}）", flush=True)
                else:
                    print(f"收尾隐身：请人工确认隐身，已跳过（reason={hide_result['reason']}, "
                          f"stop={hide_result['stop_reason']}）", flush=True)
            outcome = health_result or hide_result
            if outcome is not None and exit_block:
                outcome["interlock"] = exit_block
            if args.execute:
                cause = exit_block or (outcome or {}).get("reason", "").rsplit(":", 1)[-1]
                announce_reason = executor.reason or "error"
                if cause in ("lie_detector", "human_required"):
                    announce_reason = "human_required"
                elif cause in ("appearance_alert", "global_stop"):
                    announce_reason = cause
                if not desktop or announce_reason not in ("focus", "paused", "global_stop"):
                    announce_stop("巡航", announce_reason)
            final_frame = None
            try:
                final_frame = images.finish()
            except (OSError, cv2.error) as exc:
                loop.errors.append(repr(exc))
                print(f"结束截图保存失败: {exc}", flush=True)
            from src.telemetry.combat_review import journal_limits
            extra = {"combat_review": journal_limits(profile), "keyboard_layout": profile.get("keyboard_layout")}
            if recovery:
                extra["wait_reasons"] = dict(recovery.counts)
            if integrated:
                extra["performance_preset"] = performance.name
            report = monitor.end_accounting(loop_ended)
            if report is not None:
                extra["efficiency"] = report
            if review is not None:
                clip_info = review.finish(executor.reason, loop.stop_timing)
                if clip_info is not None:
                    extra["incidents"] = clip_info
            for kind, (details, image) in getattr(loop, "incidents", {}).items():
                extra[kind] = details
                try:
                    if cv2.imwrite(str(args.output / f"{kind}.png"), image):
                        details["image"] = f"{kind}.png"
                except (OSError, cv2.error) as exc:
                    print(f"停机证据保存失败 {exc}", flush=True)
            if patrol_meta is not None:
                extra["patrol_bounds"] = dict(patrol_meta, edited=patrol.edited)
            if atlas is not None:
                extra["atlas_sha256"] = atlas_digest
            if hide_result is not None:
                extra["exit_hide"] = hide_result
            if health_result is not None:
                extra["health_exit"] = health_result
            if integrated:
                extra["hp_stop_action"] = getattr(args, "hp_stop_action", "stop")
            if trial_options:
                if integrated and getattr(args, "hp_stop_pct", None) is not None:
                    extra["hp_stop_override"] = args.hp_stop_pct
                extra.update(include_candidates=args.include_candidates, no_tail=args.no_tail,
                             hp_pct=rt.supply_guard.hp_heal_pct, mp_pct=rt.supply_guard.mp_heal_pct,
                             hp_stop_pct=rt.supply_guard.hp_stop_pct,
                             species_count=len(rt.probe.poses_by_species), pose_count=len(rt.probe.poses))
                if hasattr(args, "floor_strategy"):
                    extra["floor_strategy"] = "stationary" if stationary else args.floor_strategy
                    if stationary:
                        extra["stationary"] = True
                        extra["stationary_return"] = return_enabled
                        if return_enabled:
                            extra["stationary_return_priority_px"] = return_priority
                        extra["stationary_loot"] = loot_enabled
                    extra.update(job=loadout["job"]["job"], character=loadout["character"]["character"],
                                 attack_mode=loadout["attack_mode"],
                                 one_shot=getattr(args, "one_shot", False),
                                 skill=loadout["job"]["skill"], repeat_sec=rt.cfg["repeat"]["repeat_sec"])
            if integrated:
                job = loadout["job"]
                cone = job.get("throw_cone")
                vertical_reach = (
                    dict(mode="cone", up_deg=cone["up_deg"], down_deg=cone["down_deg"],
                         max_rise_px=cone.get("max_rise_px"))
                    if isinstance(cone, dict) and cone
                    else dict(mode="rect", up=profile["combat"]["attack_reach_up"],
                              down=profile["combat"]["attack_reach_down"])
                )
                extra.update(
                    potion_keys={k: supply_keys[k] for k in ("potion_hp", "potion_mp")},
                    initial_settings={
                        **initial_vitals,
                        "skip_aligned_turn": bool(args.skip_aligned_turn),
                        "one_shot": bool(getattr(args, "one_shot", False)),
                    },
                    one_shot=bool(getattr(getattr(rt, "local_battle", None), "one_shot", False)),
                    predict_attacks=bool(loadout["predict_attacks"]),
                    combat_mode=loadout.get("combat_mode", "target"),
                    disabled_buffs=list(loadout["disabled_buffs"]),
                    no_pet_food=bool(loadout["no_pet_food"]),
                    jump_macros=bool(macro_config),
                    attack_strategy=job["attack_strategy"],
                    exit_strategy=job["exit_strategy"],
                    input_timing={k: timing[k] for k in ("down_time_min", "down_time_mean", "down_time_max")},
                    settle_sec=profile["vision"]["detection"]["motion"]["settle_sec"],
                    support_settle_frames=rt.scene.support.cfg.settle_frames if not stationary else None,
                    attack_cooldown_sec=profile["combat"]["attack_cooldown_sec"],
                    followup_sec=job["followup_sec"],
                    vertical_reach=vertical_reach,
                )
                if loadout.get("runtime_bindings"):
                    extra["runtime_bindings"] = dict(loadout["runtime_bindings"])
            if appearance.hit:
                print("检测到已标记角色外观，已停止并释放按键，请人工确认", flush=True)
                extra["appearance_alert"] = appearance.hit
                announce_appearance(appearance.hit)
            if stable:
                extra["attack_reach_px"] = rt.policy.cfg.reach
                extra.update(skip_aligned_turn=executor.skip_aligned_turn, strike_samples=args.strike_samples)
                extra.update(recoveries=rt.scene.recoveries, last_camera=rt.scene.camera.metrics)
                try:
                    extra["tail"] = images.dump(executor.reason)
                    if args.strike_samples:
                        extra["samples"] = images.sample_index(final_frame, extra["tail"])
                except (OSError, cv2.error) as exc:
                    loop.errors.append(repr(exc))
                    print(f"异常截图保存失败: {exc}", flush=True)
            if journal is not None:
                if loop.rows is not journal:
                    for item in loop.rows:
                        journal.append(item)
                journal_meta = journal.finish()
                for err in journal_meta["errors"]:
                    if err not in loop.errors:
                        loop.errors.append(err)
                if journal_meta["errors"]:
                    print(f"日志分片写入失败: {journal_meta['errors']}", flush=True)
                stats = journal.stats
                sent_counts = journal.sent
            else:
                stats = summary(loop.rows)
                if macro_config or profile["keybindings"].get("jump_combo"):
                    stats["jump_combo"] = combo_counts(loop.rows)
                if loot_enabled:
                    stats["stationary_loot"] = loot_counts(loop.rows)
                sent_counts = dict(Counter(r["sent"] for r in loop.rows))
            if loop.stop_timing:
                stats["stop_timing"] = loop.stop_timing
            if getattr(loop, "recent_timings", None):
                stats["timing"] = loop.timing_summary()
            if integrated:
                stats["startup_timing"] = startup_timing
                if monitor.run_id:
                    stats["run_id"] = monitor.run_id
            stats.update(
                mode="execute" if args.execute else "read_only",
                stop=executor.reason,
                captured=loop.captured,
                final_only=args.final_only, final_frame=final_frame,
                unsaved=loop.unsaved,
                warmed_frames=warmed,
                probe=rt.probe.stats(),
                supply=rt.supply_guard.stats(),
                sent=sent_counts,
            )
            record = dict(
                stats=stats,
                **extra,
                version=getattr(rt, "version", "0.11.2") if stable else "0.11" if args.baseline else "0.11.1", first_frame_seed=True, seconds=seconds, scene=args.scene, profile=name,
                base_sha256=control_digest, settings_sha256=fingerprint, gap_sec=executor.cfg.gap,
                cooldown_sec=executor.cfg.cooldown, scan_interval=rt.cfg["search"]["interval"],
                plate=plate,
                start=start,
                rows=[] if journal is not None else loop.rows,
                errors=loop.errors,
            )
            if journal is not None:
                record.update(
                    unlimited=True,
                    rows_storage=ROWS_STORAGE_FORMAT,
                    row_count=journal_meta["persisted_rows"],
                    row_shards=journal.shards,
                    journal=journal_meta,
                )
            (args.output / "trial.json").write_text(json.dumps(record, allow_nan=False))
            _emit_observer_event(
                observer,
                "final",
                reason=announce_reason or executor.reason,
                **({"support": desktop.receipt(executor, loop.rows)} if desktop else {}),
                hide=hide_result,
                **({"health_exit": health_result} if health_result is not None else {}),
                elapsed=max(0.0, loop_ended - start),
            )
            print(stats)
        finally:
            monitor.finish(announce_reason or executor.reason or "error", stop_timing=loop.stop_timing)
            if journal is not None and not journal.closed:
                journal.finish()


def percentage(value):
    result = float(value)
    if not 0 <= result <= 100:
        raise argparse.ArgumentTypeError("请输入 0 到 100 之间的百分比")
    return result


def main(*, variant=None, stationary_variant=None, description=__doc__, custom_trial=False,
         floor_strategy=False, default_seconds=SECONDS, integrated=False, observer=None):
    if floor_strategy and not custom_trial:
        raise ValueError("floor_strategy requires custom_trial=True")
    if integrated and not floor_strategy:
        raise ValueError("integrated requires floor_strategy=True")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--final-only", action="store_true",
                        help=("Save final.jpg and trial.json plus a short image sequence on abnormal stops"
                              if variant else "Save only the last valid game frame as final.jpg and keep trial.json"))
    parser.set_defaults(baseline=False, no_tail=False)
    if custom_trial:
        if integrated:
            from src.safety.health_pause import add_health_options
            add_health_options(parser)
            parser.add_argument("--incident-clips", action="store_true",
                                help="Save bounded local incident clips unless --no-tail is set")
            parser.add_argument("--efficiency", action="store_true",
                                help="Track session efficiency locally from sampled HUD crops")
            parser.add_argument("--show-evidence", action="store_true",
                                help="Attach same-frame diagnostics to desktop previews")
            duration = parser.add_mutually_exclusive_group()
            duration.add_argument("--seconds", type=int, default=default_seconds,
                                  help="Trial duration in seconds (default %(default)s)")
            duration.add_argument("--unlimited", action="store_true",
                                  help="Run without a duration limit until stopped")
        else:
            parser.add_argument("--seconds", type=int, default=default_seconds,
                                help="Trial duration in seconds (default %(default)s)")
        parser.add_argument("--hp-pct", type=percentage, help="Heal below HP %% (0–100, character default, 0 disables). Low HP stop takes priority.")
        parser.add_argument("--mp-pct", type=percentage, help="Restore below MP %% (0–100, default 50, 0 disables)")
        parser.add_argument("--include-candidates", action="store_true", help="Enable unverified monster templates")
        parser.add_argument("--no-tail", action="store_true", help="With --final-only, omit even abnormal-stop frames")
        if floor_strategy:
            parser.add_argument("--job", help="Job ID in the selected profile")
            parser.add_argument("--one-shot", action="store_true",
                                help="Skip blind repeat attacks on previously attacked patrol targets")
            if integrated:
                parser.add_argument("--combat", choices=("target", "walk", "timed"), default="target",
                                    help="Select target search, patrol only, or periodic ground attacks")
                parser.add_argument("--identity-job", help="Verified HUD job if borrowing a different skill preset")
                parser.add_argument("--predict-attacks", action=argparse.BooleanOptionalAction,
                                    default=False,
                                    help="允许仅凭预测出手。怪物短暂消失时可朝当前方向攻击，预测本身不授权移动或起跳")
                parser.add_argument("--disable-buff", action="append", default=[], metavar="ID",
                                    help="本轮禁用一个已校准的定时增益（可重复）")
                parser.add_argument("--no-pet-food", action="store_true",
                                    help="本轮禁用自动喂宠")
                parser.add_argument("--jump-macros", action="store_true", default=False,
                                    help="Enable jump macros")
                from src.decision.runtime_bindings import add_binding_arguments
                add_binding_arguments(parser)
            parser.add_argument("--attack-key", help="Configured key or jump+key for this run")
            parser.add_argument("--character", help="Character ID in the selected profile")
            parser.add_argument("--edit-bounds", action="store_true",
                                help="Redraw platform and patrol limits and set height tolerance before a same or paired run")
            parser.add_argument("--platform-atlas", type=Path,
                                help="Optional annotated platform map for same-floor patrol")
            parser.add_argument("--floor-strategy", choices=("auto", "same", "paired"), default="auto",
                                help="auto: explore other floors after clearing (default), same: patrol this floor only, paired: two marked floors and a rope")
            parser.add_argument("--stationary-return", action="store_true",
                                help="Attempt short same-floor returns after knockback in --stationary mode")
            parser.add_argument("--stationary-return-priority-px", type=int, metavar="PX",
                                help="Favor a verified return over combat beyond this horizontal distance")
            parser.add_argument("--stationary-loot", action="store_true",
                                help="Periodic same-layer drop sweep and return to origin in --stationary mode")
            parser.add_argument("--stationary", action="store_true",
                                help="Assassin stationary jump-throw mode bypassing terrain, patrol and pickup")
    if variant is None:
        parser.add_argument("--baseline", action="store_true", help="Frozen V0.11 policy with shared first-frame alignment")
    if variant:
        parser.add_argument("--attack-reach", type=float, metavar="PX",
                            help="Override the selected attack range in pixels for this run")
        parser.add_argument("--skip-aligned-turn", action="store_true",
                            help="Skip redundant direction taps when already facing the target")
        parser.add_argument("--strike-samples", action="store_true",
                            help="Also save attack evidence and follow-up images in final-only mode")
    parser.add_argument("--scene", default="manual_test", help="Report label only")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    if floor_strategy:
        mode.add_argument("--check-loadout", action="store_true", help="Validate job and avatar offline")
    mode.add_argument("--check-startup", action="store_true",
                      help="Check permissions, focus and warmup without sending keys or saving files")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--read-only", action="store_true")
    with _trial_settings():
        args = parser.parse_args()
        if custom_trial and not getattr(args, "unlimited", False) and args.seconds <= 0:
            parser.error("--seconds must be a positive integer")
        if args.no_tail and (not args.final_only or args.strike_samples):
            parser.error("--no-tail requires --final-only without --strike-samples")
        if not (args.check_startup or getattr(args, "check_loadout", False)) and args.output is None:
            parser.error("--output is required for trials")
        if variant and args.strike_samples and not (args.execute and args.final_only):
            parser.error("--strike-samples requires --execute --final-only")
        try:
            extra = {} if observer is None else {"observer": observer}
            run(args, variant=variant, stationary_variant=stationary_variant, integrated=integrated, **extra)
        except (StartupPlateError, ValueError) as exc:
            if isinstance(exc, StartupAppearanceAlert):
                _emit_observer_event(observer, "stopping", reason="appearance_alert")
            parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
