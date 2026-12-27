"""Shared attended trial runner. Default duration is two minutes."""
from benchmarks.mobs.v11.protocol import SECONDS
from hashlib import sha256
import argparse
import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import monotonic

import cv2
import yaml

from src.core.config import config
from src.core.context import context
from src.vision.hide_buff import HideBuff
from src.decision.exit_hide import run_exit_hide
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


class TrialImages:
    def __init__(self, output, final_only):
        self.output = output
        self.final_only = final_only
        self.latest = None

    def capture(self, index, image):
        if self.final_only and image is not None:
            self.latest = (index, image)

    def record(self, index, image):
        if not self.final_only:
            self.write(f"{index}.jpg", image)

    def write(self, name, image):
        if not cv2.imwrite(str(self.output / name), image):
            raise OSError(f"Evidence write failed: {name}")

    def finish(self):
        if self.latest is not None:
            index, image = self.latest
            self.write("final.jpg", image)
            return index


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


def timed_capture(cap, clock=monotonic):
    """Retain the complete screenshot latency, excluding window lookup only."""
    started = clock()
    image = cap.grab_frame()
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
    desktop = None

    def _check_observer_cancel(stage):
        stop = _observer_stop(observer)
        if stop:
            if desktop:
                desktop.check(stop)
            raise RuntimeError(f"{stage} ({stop})")
    stationary = getattr(args, "stationary", False)
    return_enabled = getattr(args, "stationary_return", False)
    loot_enabled = getattr(args, "stationary_loot", False)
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
    profile = config.profile_data(name)
    raw_profile = deepcopy(profile)
    from src.decision.runtime_bindings import BINDING_FIELDS, apply_runtime_bindings
    binding_overrides = {field: getattr(args, field, None) for field in BINDING_FIELDS}
    if not integrated and any(value is not None for value in binding_overrides.values()):
        raise ValueError("自定义键位仅适用于 V0.15 集成入口")
    macro_config = None
    if integrated and getattr(args, "jump_macros", False) and not (args.execute or args.check_loadout):
        raise ValueError("--jump-macros 需要执行权限，不能与只读模式共用")
    if hasattr(args, "job"):
        from src.decision.loadout import resolve
        profile = resolve(profile, args.job, args.character, execute=args.execute,
                          attack_key=getattr(args, "attack_key", None))
        loadout = profile["loadout"]
        if not loadout["character"].get("poses_ready", True):
            raise ValueError("自动巡航缺少人物朝向，请在控制台的「采集人物形象」中补齐左、右和背面。")
        if integrated:
            if not (args.check_loadout and loadout.get("mode_status") == "blocked"):
                profile = apply_runtime_bindings(profile, **binding_overrides)
                loadout = profile["loadout"]
            if variant:
                from src.decision.v112 import trial_profile
                profile = trial_profile(profile, getattr(args, "attack_reach", None))
                print(f"本轮水平攻击距离 {profile['combat']['attack_reach_x']:g} px", flush=True)
            from src.decision.patrol_options import apply_support_options, configure_run, executor_bindings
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
            loadout = profile["loadout"]
        elif getattr(args, "one_shot", False):
            local = loadout["job"].get("local_battle")
            if stationary or not local or not local.get("enabled", True):
                raise ValueError("--one-shot 仅适用于启用局部战斗推理的巡航模式")
            loadout["job"]["local_battle"] = dict(local, one_shot=True)
            print("秒杀模式已开启，同一目标出手后仅凭当前怪物或血条补攻。", flush=True)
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

    timeout = float(v10_cfg["warmup"]["max_sec"])
    if desktop and not needs_focus:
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
                # authorization to play, even if the browser closes instantly.
                desktop.handoff("focus")
            # Reacquire the same window and fresh plate after the browser yields focus.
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
            trial_options.update(hp_pct=supply.hp_heal_pct, mp_pct=supply.mp_heal_pct)
            v10_cfg["supply"] = rt.v10_cfg["supply"]
            duration_label = "不限时长" if unlimited else f"{seconds} 秒"
            print(f"测试 {duration_label}，怪物 {len(rt.probe.poses_by_species)} 类，"
                  f"{len(rt.probe.poses)} 个姿态", flush=True)
            print(f"补给 HP < {supply.hp_heal_pct:g}% / MP < {supply.mp_heal_pct:g}%，"
                  f"HP ≤ {supply.hp_stop_pct:g}% 停机", flush=True)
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
    warmup_n = int(v10_cfg["warmup"]["frames"])
    warmup_deadline = monotonic() + float(v10_cfg["warmup"]["max_sec"])
    warmed = 0
    while warmed < warmup_n and monotonic() < warmup_deadline:
        reason = guard()
        if reason:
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
        raise RuntimeError(f"预热后安全检查未通过 ({reason})")
    if warmed < warmup_n:
        raise RuntimeError("画面采集预热未完成")
    # The first decision must use the exact frame that produced the final seed.
    first_at, first_image, plate = wait_for_plate(cap, window, guard, profile, appearance,
                                                 timeout, rt=rt, output=diagnostics)
    if patrol is not None:
        patrol.bind(rt, first_image)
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
    args.output.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    deadline = UNBOUNDED_SECONDS if unlimited else start + seconds
    executor = actor(
        keys,
        executor_bindings(profile) if integrated else profile["keybindings"],
        timing,
        replace(rt.policy.cfg, gap=float(v10_cfg["runtime"]["max_gap_sec"])),
        guard,
        deadline,
        rt.supply_guard.hp_stop_pct,
        cfg=rt.cfg,
        supply_keys=supply_keys,
        supply_guard=rt.supply_guard,
        supply_pulse=v10_cfg["supply"]["pulse_sec"],
    )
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

    def frames():
        index = 0
        while not executor.stopped.is_set():
            if index == 0:
                at, image = first_at, first_image
            else:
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
            yield index, at, valid

    icon_cfg = profile.get("vision", {}).get("exit_hide_icon")
    buff = HideBuff(icon_cfg) if icon_cfg and hide_plan is not None else None
    loop_kwargs = dict(appearance=appearance, discovery=rt.discovery)
    if observer is not None:
        loop_kwargs["observer"] = observer
    loop = SceneLoop(executor, rt, lambda frame: rt.read_vitals(frame)[0], images.record, **loop_kwargs)
    stop = _observer_stop(observer)
    if stop:
        executor.halt(stop)
        raise RuntimeError(f"启动已中止 ({stop})")
    try:
        _emit_observer_event(observer, "running", strict=True, start=start, seconds=seconds)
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
    hide_result = None
    announce_reason = None
    loop_ended = start
    journal_meta = None
    try:
        loop.run(frames())
    finally:
        try:
            loop_ended = monotonic()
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
            if hide_plan is not None:
                hide_result = run_exit_hide(
                    hide_plan,
                    execute=args.execute,
                    executor=executor,
                    keys=keys,
                    guard=guard,
                    cap=cap,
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
            if args.execute:
                announce_reason = ("human_required"
                                   if hide_result is not None and hide_result["reason"] == "lie_detector"
                                   else (executor.reason or "error"))
                if not desktop or announce_reason not in ("focus", "paused"):
                    announce_stop("巡航", announce_reason)
            final_frame = None
            try:
                final_frame = images.finish()
            except (OSError, cv2.error) as exc:
                loop.errors.append(repr(exc))
                print(f"结束截图保存失败: {exc}", flush=True)
            extra = {}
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
            if trial_options:
                extra.update(include_candidates=args.include_candidates, no_tail=args.no_tail,
                             hp_pct=rt.supply_guard.hp_heal_pct, mp_pct=rt.supply_guard.mp_heal_pct,
                             hp_stop_pct=rt.supply_guard.hp_stop_pct,
                             species_count=len(rt.probe.poses_by_species), pose_count=len(rt.probe.poses))
                if hasattr(args, "floor_strategy"):
                    extra["floor_strategy"] = "stationary" if stationary else args.floor_strategy
                    if stationary:
                        extra["stationary"] = True
                        extra["stationary_return"] = return_enabled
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
                    predict_attacks=bool(loadout["predict_attacks"]),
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
                extra.update(skip_aligned_turn=args.skip_aligned_turn, strike_samples=args.strike_samples)
                extra.update(recoveries=rt.scene.recoveries, last_camera=rt.scene.camera.metrics)
                try:
                    extra["tail"] = images.dump(executor.reason)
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
                elapsed=max(0.0, loop_ended - start),
            )
            print(stats)
        finally:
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
