"""CN patrol, stationary and manual-assist worker. Offline images only open the editor."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import json
import math
import re
from pathlib import Path
import time

import cv2
import numpy as np

from src.core.config import config
from src.core.keys import normalize_binding_key
from src.core.paths import get_runtime_root
from src.decision.classic_patrol import ClassicRoute
from src.decision.patrol_bounds import has_map_bounds, load_bounds, resolve_bounds, validate_bounds
from src.decision.classic_combat import ClassicCombat
from src.decision.classic_throw import ClassicThrows
from src.decision.classic_prediction import ClassicPrediction
from src.decision.position_fusion import PositionFusion
from src.decision.classic_stationary import ClassicReturn, FixedPosition
from src.vision import classic_hud
from src.vision.classic_facing import ClassicFacing
from src.vision.classic_player import ClassicPlayerLocator, PlayerPosition
from src.vision.position_observation import PositionVision
from src.vision.classic_scene import ClassicScene
from src.vision.classic_support import ClassicLoot, ClassicPet
from src.vision.mob_templates import TemplateProbe
from src.vision.player_identity import identify_player
from src.version import __version__
from tools.classic_actuator import ClassicActuator, _load_classic_config
from tools.patrol_bounds_editor import edit_bounds, EditorCancelled


def identity_key(who):
    if not who or not who.job or not who.name:
        raise ValueError("未读到国服职业或角色名，请检查左下角状态栏。")
    fields = {"version": "classic_cn", "name": who.name, "job": who.job}
    return sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


_MAX_CLOCKS = 32  # PatrolObserver's bounded JSON container.


def _resume_times(args):
    """Only cooldowns may cross an explicit, same-window mode change."""
    if args.classic_resume is None:
        return {}
    if not args.execute or len(args.classic_resume.encode("utf8")) > 4096:
        raise ValueError("国服切换参数过长或不是执行模式。")

    def unique(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("国服切换参数中存在重复字段。")
        return values

    try:
        state = json.loads(args.classic_resume, object_pairs_hook=unique)
    except (ValueError, RecursionError) as exc:
        raise ValueError("国服切换参数无效。") from exc
    if (not isinstance(state, dict) or state.keys() != {"window", "pid", "identity", "times"}
            or any(type(state[key]) is not int or state[key] != getattr(args, key) for key in ("window", "pid"))
            or state["identity"] != args.identity):
        raise ValueError("切换前后的国服游戏窗口或角色不一致，请重新启动。")
    times, now = state["times"], time.monotonic()
    if (not isinstance(times, dict) or len(times) > _MAX_CLOCKS
            or any(not re.fullmatch("[0-9a-f]{64}", key) or type(stamp) not in (int, float)
                   or not 0 <= stamp <= now for key, stamp in times.items())):
        raise ValueError("国服切换冷却记录无效。")
    return times


def _args(argv):
    parser = _Parser(allow_abbrev=False, add_help=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("edit", "read-only", "execute"):
        mode.add_argument("--" + name, action="store_true")
    from src.safety.health_pause import add_health_options
    add_health_options(parser)
    parser.add_argument("--image")
    parser.add_argument("--window", type=int)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--identity")
    parser.add_argument("--skill-job")
    parser.add_argument("--hide-job")
    parser.add_argument("--hide-key")
    parser.add_argument("--combat", choices=("target", "walk", "timed"))
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--floor-strategy", choices=("same", "paired", "auto"))
    route.add_argument("--stationary", action="store_true")
    route.add_argument("--manual", action="store_true")
    parser.add_argument("--stationary-return", action="store_true")
    parser.add_argument("--stationary-return-priority-px", type=int)
    parser.add_argument("--stationary-loot", action="store_true")
    parser.add_argument("--loot-key")
    parser.add_argument("--predict-attacks", action="store_true")
    parser.add_argument("--one-shot", action="store_true")
    parser.add_argument("--skip-aligned-turn", action="store_true")
    parser.add_argument("--pet-food-key")
    parser.add_argument("--buff-key", action="append", default=[])
    parser.add_argument("--buff-interval-sec", action="append", type=float, default=[])
    parser.add_argument("--jump-key")
    parser.add_argument("--jump-throw", action="store_true")
    parser.add_argument("--low-trigger")
    parser.add_argument("--high-trigger")
    parser.add_argument("--show-evidence", action="store_true")
    parser.add_argument("--incident-clips", action="store_true")
    parser.add_argument("--classic-resume")
    parser.add_argument("--platform-atlas")
    parser.add_argument("--keyboard-layout", choices=("classic", "modern"))
    parser.add_argument("--attack")
    parser.add_argument("--range-px", type=int, default=0)
    parser.add_argument("--include-candidates", action="store_true")
    for bar in ("hp", "mp"):
        parser.add_argument(f"--{bar}-key")
        parser.add_argument(f"--{bar}-pct", type=int)
        parser.add_argument(f"--standby-{bar}-key")
    parser.add_argument("--seconds", type=int)
    recording = parser.add_mutually_exclusive_group()
    recording.add_argument("--record", action="store_true")
    recording.add_argument("--record-mode", choices=("final_tail", "final_only", "strikes"))
    args = parser.parse_args(argv)
    if args.image is not None:
        if not args.image or not args.edit or args.window or args.pid:
            raise ValueError("截图仅供标注，不能用于启动。")
    elif not (args.window and args.pid and args.identity):
        raise ValueError("请先确认当前游戏窗口和角色。")
    if (args.manual or args.edit) and (args.standby_hp_key is not None or args.standby_mp_key is not None):
        raise ValueError("仅自动模式可预留补给键。")
    if args.record_mode == "strikes" and not args.execute:
        raise ValueError("攻击样本仅限执行模式。")
    if args.incident_clips and args.record_mode == "final_only":
        raise ValueError("仅保留结束画面时不能另存异常片段。")
    if args.hp_stop_action == "hide":
        if not args.hide_job or not args.hide_key or args.hp_stop_pct == 0 or args.skill_job:
            raise ValueError("国服隐身需要当前职业的图标校准、按键及低血量保护。")
    elif args.hide_job is not None or args.hide_key is not None:
        raise ValueError("仅隐身收尾可绑定隐身键。")
    if args.hp_stop_action == "town":
        if not args.town_key or args.hp_stop_pct == 0:
            raise ValueError("使用回城卷轴须启用低血量保护并绑定快捷键。")
    elif args.town_key is not None:
        raise ValueError("仅回城收尾允许配置卷轴键。")
    if args.edit and (args.skill_job is not None or args.manual or args.stationary or args.floor_strategy == "auto"
                      or args.show_evidence or args.incident_clips or args.platform_atlas is not None
                      or args.keyboard_layout is not None
                      or args.stationary_return or args.stationary_return_priority_px is not None
                      or args.stationary_loot or args.loot_key is not None
                      or args.predict_attacks or args.one_shot or args.skip_aligned_turn
                      or args.pet_food_key is not None or args.buff_key or args.buff_interval_sec
                      or args.jump_throw or args.jump_key is not None or args.low_trigger is not None or args.high_trigger is not None
                      or args.hp_stop_pct is not None or args.hp_stop_action != "stop"
                      or args.attack is not None or args.record or args.record_mode or args.seconds is not None or
                      args.combat or args.include_candidates or args.range_px or
                      any(v is not None for v in (args.hp_key, args.hp_pct, args.mp_key, args.mp_pct))):
        raise ValueError("标注不接受运行参数。")
    if not (args.stationary or args.manual):
        args.floor_strategy = args.floor_strategy or "same"
    args.keyboard_layout = args.keyboard_layout or "classic"
    return args


def validate_options(argv, profile):
    """The desktop preflight and the isolated worker share this validator."""
    args = _args(argv)
    args.resume_times = _resume_times(args)
    if args.skill_job is not None and args.skill_job not in profile["vision"]["player_identity"]["job_labels"]:
        raise ValueError("当前客户端没有此职业配置。")
    profile = deepcopy(profile)
    if args.keyboard_layout == "modern":
        from src.core.game_profiles import apply_classic_layout
        profile = apply_classic_layout(profile, args.keyboard_layout)
    if args.edit:
        return args, profile
    if args.record_mode in ("final_tail", "strikes"):
        cfg = profile["classic_patrol"]
        limit, span = cfg.get("tail_frames"), cfg.get("tail_sec")
        if (type(limit) is not int or not 1 <= limit <= 128 or type(span) not in (float, int)
                or not 0 < span <= 10):
            raise ValueError("无效的录像缓存设置。")
    cap = profile["classic_patrol"]["max_duration_sec"]
    if args.seconds is None or not 0 <= args.seconds <= cap:
        raise ValueError(f"巡航时长应为 0 至 {cap} 秒，0 表示不限时。")
    # Preserve the V0.18 worker's explicit timed and walk-only invocations.
    args.combat = args.combat or ("timed" if args.attack and not args.manual else "walk")
    if args.manual and args.combat != "walk":
        raise ValueError("手动辅助不接受自动攻击模式。")
    if args.manual and (args.seconds or args.pet_food_key is not None
                        or any(v is not None for v in (args.hp_key, args.hp_pct, args.mp_key, args.mp_pct))):
        raise ValueError("手动辅助仅保留安全保护、定时增益和跳攻，不自动补给、喂宠或计时。")
    if not args.manual and (args.combat == "walk") != (args.attack is None):
        raise ValueError("仅巡航不使用攻击键，索敌和定时攻击须选择攻击键。")
    if args.combat != "target" and (args.range_px or args.include_candidates
                                    or args.predict_attacks or args.skip_aligned_turn):
        raise ValueError("只有同层索敌才使用攻击距离、候选模板、预测或同向免转身。")
    if args.one_shot and not args.predict_attacks:
        raise ValueError("秒杀模式需要同时开启预测攻击。")
    if args.stationary and (args.predict_attacks or args.combat == "timed"):
        raise ValueError("原地模式仅使用当帧可见目标。")
    if (args.stationary_return or args.stationary_loot) and not args.stationary:
        raise ValueError("仅原地模式可使用驻点复位与拾取。")
    if args.stationary_return_priority_px is not None and not args.stationary_return:
        raise ValueError("复位优先距离需要先启用驻点复位。")
    if args.loot_key is not None and not args.stationary_loot:
        raise ValueError("请先开启原地拾取。")
    if args.stationary_return:
        ClassicReturn(profile, args.stationary_return_priority_px)
    if args.platform_atlas is not None:
        if args.floor_strategy != "same" or not args.platform_atlas.strip():
            raise ValueError("国服平台图仅可用于单平台巡航。")
        from tools.classic_atlas import load
        args.atlas = load(args.platform_atlas, profile)
    maximum = profile["classic_combat"]["max_range_px"]
    if not 0 <= args.range_px <= maximum:
        raise ValueError(f"攻击距离应在 0 至 {maximum} 像素之间。")
    controls = profile["classic_controls"]
    if args.hp_stop_pct is not None:
        health = controls["health"]
        # Keep the client calibration intact when only the pause is disabled.
        if args.hp_stop_pct:
            health["hp_stop_pct"] = args.hp_stop_pct
        health["hp_stop_enabled"] = bool(args.hp_stop_pct)
    bindings = controls["keybindings"]
    bindings.pop("town", None)
    bindings.pop("hide", None)
    if args.hp_stop_action == "hide":
        from src.vision.classic_hide import ClassicHide
        args.hide_detector = ClassicHide.load(profile, args.hide_job)
        if args.hide_detector.key != args.hide_key:
            raise ValueError("隐身按键已变化，请重新核对。")
        bindings["hide"] = args.hide_key
    if args.hp_stop_action == "town":
        bindings["town"] = args.town_key
    if args.attack is not None:
        bindings["attack"] = args.attack
    for bar in ("hp", "mp"):
        key, pct = getattr(args, bar + "_key"), getattr(args, bar + "_pct")
        bindings.pop("potion_" + bar, None)
        standby = getattr(args, "standby_" + bar + "_key")
        if standby is not None:
            if not standby or key is not None or pct is not None:
                raise ValueError("预留的补给键只能在该项关闭时配置。")
            bindings["potion_" + bar] = standby
        if key is None and pct is None:
            continue
        floor = controls["health"].get(bar + "_stop_pct") or 0
        if bar == "hp" and controls["health"].get("hp_stop_enabled") is False:
            floor = 0
        if not key or pct is None or not floor < pct <= 100:
            raise ValueError(f"{bar.upper()} 补给须配置按键和高于 {floor:g}% 的有效阈值。")
        bindings["potion_" + bar] = key
    _support_options(args, profile)
    _load_classic_config(profile)
    # Validate assets before capture. A worker holds this exact revision for its entire run.
    args.pet = ClassicPet(profile) if args.pet_food_key is not None else None
    args.loot = ClassicLoot(profile) if args.stationary_loot else None
    return args, profile


def _support_options(args, profile):
    controls, defaults = profile["classic_controls"], profile["keybindings"]
    controls["manual"] = args.manual
    controls["jump_throw"] = args.jump_throw
    bindings = controls["keybindings"]
    settings = profile["classic_patrol"]
    for key in ("up", "down", "jump", "low_trigger", "high_trigger"):
        bindings.pop(key, None)
    transfer = args.floor_strategy in ("paired", "auto")
    if transfer:
        for key in ("up", "down"):
            bindings[key] = defaults.get(key)
    macros = args.low_trigger is not None or args.high_trigger is not None
    if args.jump_throw and args.combat != "target":
        raise ValueError("自动跳攻仅用于同层索敌。")
    if macros and not (args.execute and (args.manual or args.combat in ("target", "timed"))):
        raise ValueError("跳攻触发键仅用于执行模式的手动辅助或战斗。")
    for key in ("low_trigger", "high_trigger"):
        if getattr(args, key) is not None:
            bindings[key] = getattr(args, key)
    if macros or args.jump_throw or transfer:
        bindings["jump"] = defaults.get("jump") if args.jump_key is None else args.jump_key
        if not bindings["jump"] or (transfer and not all(bindings[k] for k in ("up", "down"))):
            raise ValueError("请先配置国服跳跃及转层方向键。")
    elif args.jump_key is not None:
        raise ValueError("跳跃按键仅用于转层或跳攻。")
    controls["support_cooldowns"] = intervals = {}
    if args.pet_food_key is not None:
        bindings["pet_food"] = args.pet_food_key
        intervals["pet_food"] = settings["pet_food"]["cooldown_sec"]
    if args.stationary_loot:
        bindings["loot"] = defaults.get("loot") if args.loot_key is None else args.loot_key
        intervals["loot"] = settings["stationary"]["loot_interval_sec"]
    if len(args.buff_key) != len(args.buff_interval_sec):
        raise ValueError("每个定时增益均须配置对应的按键和间隔。")
    for index, (key, seconds) in enumerate(zip(args.buff_key, args.buff_interval_sec), 1):
        if not math.isfinite(seconds) or seconds < 1:
            raise ValueError("定时增益间隔不能小于 1 秒。")
        bindings[f"buff_{index}"] = key
        intervals[f"buff_{index}"] = seconds


def classic_probe(profile, *, candidates=False):
    """Load only profiles explicitly approved or opted in through the CN library."""
    from src.core.asset_pack import check_installation
    check_installation()
    detection = profile["vision"]["detection"]
    if detection.get("library_profile") != profile["profile_name"]:
        raise ValueError("怪物素材与当前游戏版本不匹配。")
    try:
        return TemplateProbe.from_library(detection, include_candidates=candidates)
    except (ValueError, OSError) as exc:
        raise ValueError(f"无法加载国服怪物模板，请检查素材包版本和模板管理中的启用状态。{exc}") from exc


def check_platform():
    """An offline package diagnostic, intentionally independent of window and input backends."""
    profile = config.profile_data("classic_cn")
    if not ClassicRoute(profile).options["enabled"]:
        raise ValueError("国服单平台巡航未启用。")
    _load_classic_config(profile)
    jobs = profile["vision"]["player_identity"]["job_labels"]
    ranges = {key: ClassicCombat(profile, key).range_px for key in jobs}
    probe = classic_probe(profile)
    return dict(jobs=len(ranges), poses=len(probe.poses), species=sorted({p[0] for p in probe.poses}))


def _capture(cap):
    from tools import patrol_platform
    try:
        return cap.grab_frame()
    except patrol_platform.CaptureUnavailable:
        return None


def _open_source(args, profile):
    from tools import patrol_platform
    if args.image:
        frame = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
        return None, frame
    if not patrol_platform.is_windows():
        raise RuntimeError("国服仅校准了 Windows 客户端。")
    cap = patrol_platform.create_capturer(profile, allow_focus=False)
    if (cap.find_window() != args.window or patrol_platform.window_pid(args.window) != args.pid):
        raise RuntimeError("目标窗口已变化。")
    patrol_platform.pin_window(cap, args.window, args.pid)
    return cap, _capture(cap)


class _RunPolicy:
    """Arbitrate supplies, travel, assistance and combat on one guarded input path."""

    def __init__(self, args, profile, job, frame, probe, *, who=None):
        self.profile = profile
        self.identity_ink = _identity_ink(frame, profile)
        self.thresholds = {k: getattr(args, k + "_pct") for k in ("hp", "mp")}
        self.due = {}
        controls = profile["classic_controls"]
        self.timing = controls["timing"]
        self.cooldown = self.timing["potion_cooldown_sec"]
        self.intervals = controls.get("support_cooldowns", {})
        self.buffs = [k for k in self.intervals if k.startswith("buff_")]
        self.buff_due = self.jump_due = float("-inf")
        self.macro_deadline = None
        self.stationary = getattr(args, "stationary", False)
        self.manual = getattr(args, "manual", False)
        self.throws = ClassicThrows(profile, manual=self.manual, stationary=self.stationary)
        self.position_fusion = PositionFusion(profile["classic_patrol"]["pixels_per_minimap_px"],
                                              stationary=self.stationary, vision=PositionVision.classic(profile))
        self.measured = None
        self.skip_turn = getattr(args, "skip_aligned_turn", False)
        self.pet = getattr(args, "pet", None)
        self.loot = getattr(args, "loot", None)
        self.home = (ClassicReturn(profile, args.stationary_return_priority_px)
                     if getattr(args, "stationary_return", False) else None)
        self.prediction = (ClassicPrediction(profile, one_shot=args.one_shot)
                           if getattr(args, "predict_attacks", False) else None)
        self.facing = ClassicFacing(profile, who) if self.skip_turn or self.prediction else None
        # Partial fixes require the current pose even when aligned turn skipping is disabled.
        self.partial_facing = self.facing
        self.locator = None
        self.combat = self.scene = None
        self.direct = ()
        if args.combat == "target":
            self.combat = ClassicCombat(profile, job, args.range_px)
            self.scene = ClassicScene(frame, profile, probe)
            if self.partial_facing is None:
                self.partial_facing = ClassicFacing(profile, who)
        elif self.pet or self.loot or self.home:
            self.locator = ClassicPlayerLocator(frame, profile)
            if not self.locator.ready:
                raise ValueError("国服辅助需要可识别的角色名牌。")
        elif not self.manual and frame is not None:
            # Walking-only sessions do not need a combat scene. Use a local nameplate
            # when available, so they can also survive a missing minimap marker.
            locator = ClassicPlayerLocator(frame, profile)
            if locator.ready:
                self.locator = locator
        self.times = dict(getattr(args, "resume_times", {}))
        self.clock_keys = {}
        for name in ("attack", "potion_hp", "potion_mp", *self.intervals):
            key = controls["keybindings"].get(name)
            if key:
                # A disabled buff can change the index of every following one.
                # Match by kind and normalized physical key, never by row number.
                kind = "buff" if name.startswith("buff_") else name
                clock = sha256(f"{kind}\0{normalize_binding_key(key, name)}".encode()).hexdigest()
                self.clock_keys[name] = clock
                if clock in self.times:
                    self._cooldown(name, self.times[clock])
                    if name == "attack" and self.combat:
                        self.combat.feedback("attack", self.times[clock])

    def snapshot(self, args):
        recent = sorted(self.times.items(), key=lambda item: item[1], reverse=True)
        return dict(window=args.window, pid=args.pid, identity=args.identity, times=dict(recent[:_MAX_CLOCKS]))

    def suspend(self):
        """Keep real tap cooldowns and the original home, not pending actions."""
        self.position_fusion.reset()
        self.measured = None
        self.macro_deadline = None
        self.throws.cancel()
        self.direct = ()
        if self.combat:
            self.combat.reset_position()
        if self.prediction:
            self.prediction.reset()
        if self.home:
            self.home.candidate = self.home.deadline = None
            self.home.confirmed = 0

    def observe_position(self, reader, sample, frame, point, at, row):
        """Use the same fused state as MSCW, with native client pixels and registered map pixels."""
        client = classic_hud._normalize_client_frame(frame, self.profile)
        binding = getattr(reader, "binding", None)
        blocked = False
        if point is not None:
            same = bool(reader.same_map(sample, point))
        elif binding is not None:
            same = binding.visible_title(frame)
            blocked = binding.trace.get("reason") != "minimap_lost"
        else:
            check = getattr(reader, "header_matches", None)
            same = check(frame, sample) if check else None
        locator = getattr(self.scene, "locator", self.locator)
        hits = None
        if self.scene and locator is None:
            player, hits = self.scene.read(frame)
        else:
            player = locator.locate(client) if locator is not None and client is not None else None
        identity = bool(self.identity_ink and _identity_ink(frame, self.profile) == self.identity_ink)
        if player and self.partial_facing and point is None:
            row["facing"] = self.partial_facing.read(frame, player)
        fix = self.position_fusion.observe(
            at, screen=(player.x, player.y) if player else None, marker=point.xy if point else None,
            same_map=same, frame=client, space=id(sample), identity=identity, blocked=blocked,
            visual=self.stationary, pose=row.get("facing") in ("left", "right"))
        if fix.visual:
            player = PlayerPosition(*map(round, fix.screen), score=0.)
        self.measured = client, player, hits
        row["localization"] = fix.summary()
        if player is not None:
            row["player"] = [player.x, player.y]
        return fix

    def choose(self, action, why, hp, mp, at, frame, point, bounds, row, *, trigger=None):
        self.macro_deadline = None
        self.direct = ()
        if action == "stop":
            self.throws.cancel()
            return action, why
        travel = why.startswith(("return_inner", "transfer_"))
        fix = self.position_fusion.fix if self.position_fusion.last == at else None
        if travel or (point is None and not self.manual) or (fix and not fix.located):
            if self.prediction:
                self.prediction.reset()
            if self.combat:
                self.combat.reset_position()
            self.throws.cancel()
        # A missing dot precludes movement but does not hide a low health bar.
        for bar, level in (("hp", hp), ("mp", mp)):
            pct = self.thresholds[bar]
            if (pct is not None and level is not None and level < pct
                    and at >= self.due.get("potion_" + bar, 0)):
                self.throws.cancel()
                return "potion_" + bar, "restore_" + bar
        if fix and not fix.located:
            return ("stop", "position_lost") if fix.expired else ("wait", "position_recovery")
        if fix and (self.scene or self.locator) and fix.state == "map" and not fix.can_patrol:
            self.throws.cancel()
            return "wait", "player_missing"
        if fix and why.startswith("transfer_") and not fix.can_transfer:
            return "wait", "position_recovery"
        if fix and point is None and not self.manual:
            if (fix.state == "screen" and self.combat and self.partial_facing
                    and why == "marker_missing" and (self.stationary or bounds is not None)):
                client, player, hits = self.measured
                facing = row.get("facing")
                if hits is None:
                    _, hits = self.scene.scan(client, player)
                self.direct = hits
                row.update(facing=facing, detected=len(hits))
                action, why, row["target"] = self.combat.screen_attack(player, hits, facing, at)
                return action, why
            return "wait", why
        if travel or (action == "wait" and why not in ("manual", "stationary")):
            self.throws.cancel()
            return action, why
        jump = self.throws.before(at, trigger, point, bounds, fix, row, self.buff_due)
        if jump:
            self.macro_deadline = self.throws.deadline
            return jump
        if self.buffs and at >= self.buff_due and (not self.manual or at >= self.jump_due):
            first = min(self.buffs, key=lambda name: self.due.get(name, 0.))
            if at >= self.due.get(first, 0.):
                return first, "timed_buff"
        player = client = hits = None
        if fix:
            client, player, hits = self.measured
        elif self.pet or self.loot or self.locator:
            client = classic_hud._normalize_client_frame(frame, self.profile)
        if self.scene:
            if hits is None:
                player, hits = self.scene.scan(client, player) if fix else self.scene.read(frame)
            self.direct = hits
            row["detected"] = len(hits)
        elif not fix and self.locator and client is not None:
            player = self.locator.locate(client)
        if player is not None:
            row["player"] = [player.x, player.y]
            if not (fix and fix.visual):
                row["player_score"] = round(player.score, 3)
        if (self.pet and client is not None and self.pet.hungry(client, player, at)):
            row["pet_score"] = round(self.pet.feed.last_score, 3)
            return "pet_food", "pet_hungry"
        if self.combat:
            if fix and fix.visual:
                facing = row["facing"] = self.partial_facing.read_avatar(frame, fix)
                proposal = self.combat.screen_attack(player, hits, facing, at)
            else:
                facing = self.facing.read(frame, player) if self.facing else None
                if self.facing:
                    row["facing"] = facing
                proposal = self.combat.plan(player, hits, action, why, point.xy[0], bounds, at,
                                            stationary=self.stationary, observed_facing=facing,
                                            skip_aligned_turn=self.skip_turn)
                if self.prediction:
                    proposal = self.prediction.choose(player, point, hits, facing, self.combat, at, proposal)
            action, why, row["target"] = proposal
            if row["target"] is None and (why.startswith("patrol_") or why == "stationary"):
                why = "player_missing" if player is None else "no_target"
        if self.home and action != "stop":
            if fix and (not fix.can_correct or (fix.visual and self.home.anchor is None)):
                self.home.confirmed = 0
                return "wait", "player_missing"
            action, why = self.home.choose(player, point, bounds, (action, why), at, row)
        if (self.loot and client is not None and action == "wait"
                and why in ("stationary", "no_target", "attack_cooldown")
                and at >= self.due.get("loot", 0.)):
            if item := self.loot.visible(client, player):
                row["item"] = item
                return "loot", "visible_drop"
        if self.throws.automatic:
            action, why = self.throws.refine(action, why, at, point, bounds, fix, row, self.buff_due)
            self.macro_deadline = self.throws.deadline
        return action, why

    def _cooldown(self, accepted, at):
        if accepted in ("potion_hp", "potion_mp"):
            self.due[accepted] = at + self.cooldown
        if accepted in self.intervals:
            self.due[accepted] = at + self.intervals[accepted]
            if accepted.startswith("buff_"):
                self.buff_due = max(self.buff_due, at + self.timing["buff_spacing_sec"])
            if accepted == "pet_food":
                self.pet.feed.sent(at)
        if accepted == "attack":
            self.jump_due = at + self.profile["classic_combat"]["attack_interval_sec"]
            self.throws.last_cast = at

    def feedback(self, sent, at):
        if sent in self.clock_keys:
            self.times[self.clock_keys[sent]] = at
        self._cooldown(sent.removeprefix("dry_"), at)
        self.throws.feedback(sent, at)
        if self.combat:
            self.combat.feedback(sent, at)
        # Keep the selected track through the jump. Only an actual attack
        # receipt completes an enabled one-shot, never the jump tap itself.
        if self.prediction and not self.throws.pending:
            self.prediction.feedback(sent)


def _capture_stamp(cap, started, captured):
    """Time the pixels from the request, never from the end of a slow grab."""
    stamp = getattr(cap, "request_started_at", None)
    if stamp is None:
        return started
    if (type(stamp) not in (int, float) or not math.isfinite(stamp)
            or not started <= stamp <= captured):
        return None
    return stamp


def _identity_ink(image, profile):
    """Recheck the exact HUD ink already identified at launch without identity OCR."""
    cfg = profile["vision"]["player_identity"]
    client = classic_hud._normalize_client_frame(image, profile)
    if client is None:
        return None
    ink = []
    for field in ("job_box", "name_box"):
        crop = classic_hud._crop(client, classic_hud._as_box(cfg[field]))
        if crop is None or not classic_hud._has_dark_hud_text(crop, cfg):
            return None
        ink.append((cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) >= cfg["glyph_min"]).tobytes())
    return tuple(ink)


def _town_check(cap, route, sample, frame, profile, *, hide=None):
    startup = _identity_ink(frame, profile)

    def check():
        started = time.monotonic()
        current = cap.grab_frame()
        at = _capture_stamp(cap, started, time.monotonic())
        if at is None or current is None:
            return "capture"
        if not startup or _identity_ink(current, profile) != startup:
            return "identity"
        if not route.same_map(route.read(current), sample):
            return "map_changed"
        if hide is not None:
            hidden = hide.active(current)
            if hidden is not False:
                return "already_hidden" if hidden else "hide_uncertain"
        return current, at, *route.vitals(current)

    return check


def _observe_step(monitor, row, cap, frame_at, captured, dispatch, finished, press_at=None):
    """Publish both phases after synchronous dispatch, outside the actuator's guards."""
    stages = row["timing"]
    capture = getattr(cap, "capture_timing", None)
    timing = {k: stages[k] for k in ("gap_ms", "lookup_ms", "capture_ms", "route_ms",
                                     "frame_age_ms", "prior_walk_age_ms") if stages[k] is not None}
    if isinstance(capture, dict):
        timing.update({k: capture[k] for k in ("backend", "grab_ms", "verify_ms", "normalize_ms",
                                                "request_interval_ms") if k in capture})
    timing.update(combat_ms=stages["decision_ms"], decision_age_ms=stages["frame_age_ms"],
                  decision_work_ms=round((dispatch - captured) * 1000, 1))
    # The mini-map dot and the on-screen player are in different coordinate spaces.
    action = row["action"]
    intent = dict(frame=row["frame"], time=frame_at, decided=dispatch, hp=row["hp"], mp=row["mp"],
                  minimap=row["xy"], action=action, reason=row["reason"],
                  decision_ms=stages["frame_age_ms"], timing=timing)
    # Position is not checked on a supply-only frame. Missing that measurement
    # must not synthesize a position_lost event.
    if "localization" in row:
        intent["localization"] = row["localization"]
    if "inference" in row:
        intent["inference"] = row["inference"]
    if row["detected"] is not None:
        intent.update(position=row["player"], mobs=row["detected"])
        if row["player"] is not None:
            intent["has_target"] = row["target"] is not None
    if action in ("potion_hp", "potion_mp", "pet_food"):
        intent["supply"] = action
    monitor.decision(intent)
    monitor.execution(dict(intent, sent=row["sent"], execute_at=dispatch, execute_done=finished, press_time=press_at,
                           queue_ms=0., timing=dict(timing, dispatch_ms=0., apply_ms=stages["actuator_ms"])))


class _ClassicReview:
    """Use capture-space observations only. Minimap spans are never drawn onto the game scene."""
    def __init__(self, args, observer, policy, out, hp_stop):
        self.observer, self.policy = observer, policy
        self.clips = None
        self.errors = 0
        self.layer = policy.profile["classic_combat"]["layer_tolerance_px"]
        if args.incident_clips:
            from src.replay.incidents import IncidentRecorder
            try:
                self.clips = IncidentRecorder(out, enabled=True, images=True, hp_stop_pct=hp_stop,
                                              grace_ms=policy.timing["stale_frame_sec"] * 1000.)
            except (OSError, ValueError):
                self.errors += 1
        if callable(getattr(observer, "bind_review", None)):
            observer.bind_review(self.clips, args.show_evidence)

    def observe(self, row, frame, publish):
        live = publish and getattr(self.observer, "show_evidence", False)
        if not (live or self.clips):
            return None
        try:
            from src.replay.incidents_archive import project
            size = [frame.shape[1], frame.shape[0]]
            position, target = row["player"], row["target"]
            marks = dict(position=position, facing=row.get("facing"),
                         targets=[item["box"] for item in self.policy.direct[:24]])
            if position and self.policy.combat:
                marks.update(origin=position, reach=[self.policy.combat.range_px, self.layer, self.layer])
                if target:
                    marks.update(target=[position[0]+target["dx"], position[1]+target["dy"]],
                                 planned_side="right" if target["dx"] > 0 else "left")
            action, reason = row["action"], row["reason"]
            phase = ("switch" if reason.startswith("transfer_") else "return" if reason == "stationary_return"
                     else "stationary" if self.policy.stationary else "combat" if target else "patrol")
            data = dict(row, time=row["frame_time"], minimap=row["xy"], phase=phase,
                        decision_ms=row["timing"]["frame_age_ms"])
            if row["detected"] is not None or position is not None:
                data.update(position=position, mobs=row["detected"])
            if action in ("potion_hp", "potion_mp", "pet_food"):
                data["supply"] = action
            view = project(data, decision=True, landmarks=marks, size=size)
            if self.clips:
                self.clips.capture(row["frame"], data["time"], frame)
                self.clips.decision(view)
                self.clips.execution(data)
            if live:
                return dict(size=size, decision=view)
        except Exception:
            # A corrupt observation cannot change an input decision or renew its lease.
            self.errors += 1
        return None

    def finish(self, reason):
        if self.clips:
            try:
                stats = self.clips.finish(reason)
                stats["errors"] += self.errors
                return stats
            except Exception:
                self.errors += 1
        return dict(enabled=False, errors=self.errors)


_WAIT_ROUTE = frozenset({
    "position_lost",
    "marker_missing", "title_missing", "sample_invalid", "position_invalid", "map_changed", "atlas_conflict",
    "outside_left", "outside_right", "outside_inner_left", "outside_inner_right", "height_mismatch", "stuck",
    "stationary_return_timeout", "stationary_origin_outside", "stationary_drift",
    "transfer_timeout", "transfer_off_rope", "transfer_reversed",
})


class _Recovery:
    """Resume only the original run, after fresh route and actuator checks."""

    def __init__(self, observer, actuator, policy, route, sample, bounds, monitor):
        self.observer, self.actuator, self.policy = observer, actuator, policy
        self.monitor = monitor
        self.route, self.sample, self.bounds = route, sample, bounds
        self.reason = self.blocked_x = None
        self._floor = None
        self.counts = Counter()

    def enter(self, reason, point=None):
        if reason:
            self.actuator.suspend(reason)
        if self.reason or not self.actuator.waiting or self.actuator.stop_reason:
            return
        self.reason = self.actuator.waiting
        self._floor = None
        self.counts[self.reason] += 1
        self.blocked_x = point.xy[0] if reason == "stuck" and point else None
        self.route.suspend_progress()
        self.policy.suspend()
        self.observer.event("waiting", reason=self.reason)
        if self.monitor is not None:
            self.monitor.event("waiting", reason=self.reason)

    def ready(self, frame, point):
        policy, route, bounds = self.policy, self.route, self.bounds
        if not policy.identity_ink or _identity_ink(frame, policy.profile) != policy.identity_ink:
            return False
        if isinstance(route, FixedPosition) and route.manual and self.sample is None:
            return True
        unbound = isinstance(route, FixedPosition) and self.sample is None and bounds is None
        if not unbound and (point is None or not route.same_map(self.sample, point)):
            return False
        if isinstance(policy, _RunPolicy) and not policy.manual:
            locator = getattr(policy.scene, "locator", policy.locator)
            if locator is not None:
                client = classic_hud._normalize_client_frame(frame, policy.profile)
                if client is None or locator.locate(client) is None:
                    return False
                if unbound:
                    return policy.stationary and policy.home is None
        if unbound:
            return False
        x, y = point.xy
        if (self.blocked_x is not None
                and abs(x - self.blocked_x) < policy.profile["classic_patrol"]["stuck_min_move_px"]):
            return False
        if hasattr(route, "recovery_floor"):
            floor = route.recovery_floor(point)
            previous, self._floor = self._floor, floor
            # Changing floors breaks the actuator's consecutive-frame proof.
            return floor is not None and (previous is None or previous == floor)
        if getattr(route, "atlas_status", "ok") != "ok":
            return False
        if isinstance(route, FixedPosition):
            if route.manual:
                return True
            if abs(y - self.sample.xy[1]) > route.layer:
                return False
        if bounds and (not bounds.left <= x <= bounds.right or abs(y - bounds.y) > bounds.height_tolerance):
            return False
        if policy.home:
            home = policy.home
            if not home.anchor:
                return bounds is not None and bounds.patrol_left <= x <= bounds.patrol_right
            distance = abs(x - home.anchor[0]) * home.scale
            return distance <= (home.arrival if self.reason.startswith("stationary_") else home.maximum)
        return True

    def finish(self, point):
        if hasattr(self.route, "resume_floor"):
            self.route.resume_floor(point)
        else:
            self.route.reset(self.sample)
        self.observer.event("resumed", reason=self.reason)
        if self.monitor is not None:
            self.monitor.event("resumed", reason=self.reason)
        self.reason = None


def _loop(args, observer, cap, route, sample, bounds, actuator, out, *, policy=None, stats=None,
          monitor=None, images=None, review=None, full_writer=None):
    """Only movement accepted by the actuator counts toward the no-progress timeout."""
    from src.decision.classic_live import apply_frame_settings
    from src.telemetry.classic_evidence import ClassicEvidence
    combat_evidence = (ClassicEvidence(policy.profile) if isinstance(policy, _RunPolicy)
                       and policy.combat and policy.profile["classic_combat"].get("battle_evidence") else None)
    settings = route.options
    start = next_report = next_save = time.monotonic()
    due = start + settings["attack_interval_sec"]
    timed = getattr(args, "combat", None) == "timed" or (not hasattr(args, "combat") and args.attack)
    last_move = lost = None
    moving_time = 0.
    prior_start = prior_walk = None
    last_sent_at = move_until = start
    diagnostics = actuator.diagnostics
    frames = 0
    reason = ""
    executed, reasons, arrivals = Counter(), Counter(), Counter()
    route.reset(sample)
    if bounds is not None:
        bounds = resolve_bounds(bounds, settings)
    route_feedback = getattr(route, "feedback", None)
    reader = route.native if isinstance(route, FixedPosition) else route
    manual_only = isinstance(route, FixedPosition) and route.manual and sample is None
    accounting = getattr(monitor, "accounting", None)
    tracking = False
    recovery = (_Recovery(observer, actuator, policy, route, sample, bounds, monitor)
                if getattr(actuator, "recover_transient", False) is True and policy else None)
    with (out / "trial.jsonl").open("x", encoding="utf8") as log:
        while True:
            at = time.monotonic()
            reason = observer.stop_reason() or actuator.stop_reason
            if reason or (args.seconds and at >= start + args.seconds):
                reason = reason or "completed"
                break
            frame = _capture(cap)
            captured = time.monotonic()
            if recovery and classic_hud._normalize_client_frame(frame, policy.profile) is None:
                if tracking:
                    accounting.focus(False, captured)
                    tracking = False
                recovery.enter("capture" if frame is None else "invalid_frame")
                last_move = prior_walk = None
                time.sleep(settings["frame_interval_sec"])
                continue
            if frame is None:
                reason = "capture"
                break
            if monitor is not None:
                monitor.capture()
            frame_at = _capture_stamp(cap, at, captured)
            if frame_at is None:
                reason = "clock"
                break
            hp, mp = route.vitals(frame)
            point = None if manual_only else route.read(frame)
            if recovery:
                recovery.enter(None)
            if sample is None and point is not None and isinstance(route, FixedPosition):
                # A stationary session without a route can lock its first real map later.
                # Never rebase an existing reference or use a projected point here.
                sample = point
                route.reset(sample)
                if recovery:
                    recovery.sample = sample
            row = dict(frame=frames + 1, elapsed=round(at-start, 3), hp=hp, mp=mp,
                       xy=list(point.xy) if point else None, detected=None, target=None, player=None)
            if isinstance(policy, _RunPolicy):
                apply_frame_settings(policy, observer, monitor, row)
            hold = None
            if isinstance(policy, _RunPolicy) and not policy.manual and not (recovery and recovery.reason):
                fix = policy.observe_position(reader, sample, frame, point, frame_at, row)
                if hasattr(route, "hold_transfer"):
                    hold = route.hold_transfer(fix, at)
            if recovery and recovery.reason:
                action, why = "wait", recovery.reason
            elif hold is not None:
                action, why = hold
            elif point is None:
                lost = at if lost is None else lost
                if isinstance(policy, _RunPolicy):
                    action, why = "wait", "manual" if policy.manual else "marker_missing"
                else:
                    action = "stop" if at - lost >= settings["lost_timeout_sec"] else "wait"
                    why = "marker_missing"
            else:
                lost = None
                action, why = route.intent(point, bounds, at, monitor_motion=False)
            row["route"] = why
            if getattr(reader, "binding", None) is not None:
                row["minimap_terrain"] = dict(reader.binding.trace)
                if point is None and reader.binding.trace.get("reason") == "map_mismatch":
                    action, why = "stop", "map_changed"
                    row["route"] = why
            if hasattr(route, "current_bounds"):
                row["floor_y"] = route.current_bounds.y if route.current_bounds else None
            if hasattr(route, "atlas_status"):
                row["atlas_status"] = route.atlas_status
            if why in ("turn_left", "turn_right"):
                arrivals["right" if why == "turn_left" else "left"] += 1
            routed = time.monotonic()
            if policy and not (recovery and recovery.reason):
                listen = (getattr(args, "manual", False) or getattr(args, "low_trigger", None)
                          or getattr(args, "high_trigger", None))
                trigger = actuator.manual_trigger() if listen else None
                action, why = policy.choose(action, why, hp, mp, frame_at, frame, point,
                                            getattr(route, "current_bounds", bounds), row, trigger=trigger)
            if (timed and action == last_move and why in ("patrol_left", "patrol_right")
                    and at >= due and actuator.warning_confirmed):
                action, why = "attack", "timed_attack"
            if prior_walk is not None:
                # Slow processing after key-up must not count as walking in place.
                moving_time += max(0., min(time.monotonic(), move_until) - last_sent_at)
            if (args.execute and action in ("left", "right")
                    and route.stalled(action, point.xy[0], moving_time)):
                action, why = "stop", "stuck"
            dispatch = time.monotonic()
            if recovery and action == "stop" and why in _WAIT_ROUTE:
                recovery.enter(why, point)
            if recovery and recovery.reason:
                action, why = "wait", recovery.reason
                row["waiting"] = why
                sent, halt = actuator.step(frame, frame_at, action, hp, mp, resume=recovery.ready(frame, point))
                if sent == "resumed" and not halt:
                    recovery.finish(point)
                    lost = None
            elif policy and getattr(policy, "macro_deadline", None) is not None:
                sent, halt = actuator.step(frame, frame_at, action, hp, mp, valid_until=policy.macro_deadline)
            else:
                sent, halt = actuator.step(frame, frame_at, action, hp, mp)
            last_sent_at = time.monotonic()
            if recovery and actuator.waiting and not halt:
                recovery.enter(None)
                row["waiting"] = recovery.reason
            if halt and getattr(actuator, "health_exit", None):
                row["health_exit"] = actuator.health_exit
                action, why = (sent if sent in ("town", "hide") else "stop"), "health"
            # Journal stamps share the session origin. Live packets use the
            # corresponding monotonic values. Never borrow a prior tap time.
            row.update(frame_time=frame_at-start, decided=dispatch-start, execute_done=last_sent_at-start)
            press_at = None
            if args.execute:
                tap = getattr(actuator, "last_tap", None)
                if (isinstance(tap, tuple) and len(tap) == 3 and tap[:2] == (frame_at, sent)
                        and type(tap[2]) in (float, int) and dispatch <= tap[2] <= last_sent_at):
                    press_at = tap[2]
                    row["press_time"] = press_at - start
                    if sent in ("jump_low", "jump_high"):
                        row["jump_press_time"] = row["press_time"]
                    elif sent == "attack":
                        row["attack_press_time"] = row["press_time"]
            # Preserve age_ms for comparison with V0.19.0. Only frame_age_ms is
            # the input age at step entry. It includes all post-grab checks.
            row["timing"] = {
                "gap_ms": None if prior_start is None else round((at - prior_start) * 1000, 1),
                "lookup_ms": round((frame_at - at) * 1000, 1),
                "capture_ms": round((captured - frame_at) * 1000, 1),
                "route_ms": round((routed - captured) * 1000, 1),
                "decision_ms": round((dispatch - routed) * 1000, 1),
                "frame_age_ms": round((dispatch - frame_at) * 1000, 1),
                "prior_walk_age_ms": None if prior_walk is None else round((dispatch - prior_walk) * 1000, 1),
                "actuator_ms": round((last_sent_at - dispatch) * 1000, 1),
            }
            prior_start = at
            current = actuator.diagnostics
            changed = current != diagnostics
            if changed:
                row["hold"] = diagnostics = current
            if policy:
                policy.feedback(sent, press_at if press_at is not None else at)
            if route_feedback:
                route_feedback(sent, at)
            if sent in ("attack", "dry_attack"):
                due = at + settings["attack_interval_sec"]
            last_move = action if sent in ("left", "right", "dry_left", "dry_right") else None
            prior_walk = frame_at if sent in ("left", "right") else None
            if prior_walk is not None:
                move_until = actuator.walk_valid_until or last_sent_at
            if not point or sent == "wait_ocr":
                route.suspend_progress()
            frames += 1
            executed[sent] += 1
            reasons[why] += 1
            row.update(action=action, reason=why, sent=sent, stop=halt, age_ms=round((dispatch - at) * 1000, 1))
            if combat_evidence:
                info = combat_evidence.observe(row, frame, policy.direct, frame_at)
                if info:
                    row["inference"] = info
            if monitor is not None:
                _observe_step(monitor, row, cap, frame_at, captured, dispatch, last_sent_at, press_at)
            if accounting is not None:
                # Account only for a verified, uninterrupted session. The reader
                # samples the existing capture after dispatch, never the preview.
                active = not (halt or row.get("waiting") or action == "stop" or sent == "wait_ocr")
                if tracking != active:
                    accounting.focus(active, frame_at)
                    tracking = active
                if tracking:
                    lag = dispatch - frame_at
                    load = min(2, int(max(0., lag) / max(.001, settings["frame_interval_sec"])))
                    accounting.offer(frame, frame_at, load=load)
            if images is not None:
                images.capture(frames, frame, frame_at - start)
                if args.record_mode == "strikes":
                    if sent == "attack" and press_at is not None:
                        images.strikes.append((dict(frame=frames), press_at - start))
                    images.record(frames, frame)
            if full_writer is not None and at >= next_save:
                filename = f"frame_{frames:06d}.jpg"
                if full_writer.offer(filename, frame):
                    row["image"] = filename
                next_save = at + settings["record_interval_sec"]
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            publish = (changed or at >= next_report or halt or press_at is not None
                       or sent.removeprefix("dry_") in ("attack", "potion_hp", "potion_mp", "pet_food", "loot"))
            evidence = review.observe(row, frame, publish) if review else None
            if publish:
                observer.event("classic", **row)
                observer.decision(dict(row, _review=evidence) if evidence else row, frame=frame)
                log.flush()
                next_report = at + .2
            if halt or action == "stop":
                reason = why if halt in (None, "stop") else halt
                break
            wake = at + settings["frame_interval_sec"]
            if isinstance(policy, _RunPolicy):
                combo = policy.throws.wake()
                if combo is not None and combo > at:
                    wake = min(wake, combo)
            time.sleep(max(0., wake - time.monotonic()))
    if stats is not None:
        if recovery:
            stats["wait_reasons"] = dict(recovery.counts)
        stats.update(elapsed=round(time.monotonic()-start, 3), sent=dict(executed),
                     reasons=dict(reasons), arrivals=dict(arrivals))
    return reason, frames


class _RegisteredRoute:
    """Keep the client's combat, health and stuck checks, replacing only position reads."""
    def __init__(self, native, binding):
        self._native, self.binding = native, binding
        self.read = binding.read
        self.same_map = binding.same_map

    def __getattr__(self, name):
        return getattr(self._native, name)


def prepare_same(profile, key, native, sample, *, edit_observer=None, require_bounds=True):
    """One source of truth for single-platform, stationary and automatic starts."""
    from tools.native_routes import lookup, SinglePlan
    from tools.route_channel import current_channel
    route = native
    original = sample
    name = profile["profile_name"]
    marks = lookup(name, key, route, sample, route.options, "same")
    if marks:
        route, sample = _RegisteredRoute(route, marks.map), marks.map.sample
    if edit_observer is not None:
        try:
            if current_channel() is not None:
                bounds = SinglePlan(name, key, sample, route.options, marks, None).edit(edit_observer.stop_reason)
            else:
                bounds = edit_bounds(name, key, sample, route.options, cancelled=edit_observer.stop_reason)
        except EditorCancelled:
            edit_observer.event("final", stop="cancelled")
        else:
            edit_observer.event("final", stop="saved", left=bounds.patrol_left, right=bounds.patrol_right)
        return
    bounds = marks.load() if marks else load_bounds(name, key, sample, route.options)
    source = "library" if marks else "saved"
    if bounds is None and not (marks and marks.revision) and not has_map_bounds(name, key, original, route.options):
        bounds = native.surface_bounds(original)
        if marks and bounds:
            from src.decision.route_marks import translated
            bounds = translated(bounds, *marks.map.native_offset)
        source = "surface"
    if not bounds:
        if not require_bounds:
            return route, sample, None, "stationary", marks
        raise ValueError("当前角色、地图和高度没有唯一匹配的边界，请先绘制单平台范围。")
    bounds = resolve_bounds(bounds, route.options)
    validate_bounds(sample, bounds, route.options)
    return route, sample, bounds, source, marks


_MINIMAP_START = {
    "capture_none": "没有获取到游戏画面。请保持游戏窗口可见后重试。",
    "invalid_frame": "游戏画面尺寸或格式不符。请核对游戏分辨率。",
    "canvas_missing": "未识别到小地图边框。请展开小地图，确保四边完整可见。",
    "marker_missing": "小地图中未找到角色黄点。请移开遮挡后重试。",
    "marker_ambiguous": "小地图中出现多个疑似角色黄点。请等标记分开后重试。",
    "title_missing": "小地图标题不清晰。请露出完整地图名称后重试。",
}


def _read_start(native, cap, frame, profile, observer):
    sample, status = native.inspect(frame)
    if sample is None and cap is not None and getattr(observer, "recover_transient", False) is True:
        observer.event("waiting", reason=status)
        while not observer.stop_reason():
            time.sleep(profile["classic_patrol"]["frame_interval_sec"])
            if observer.stop_reason():
                break
            frame = _capture(cap)
            sample = native.read(frame)
            if sample is not None:
                observer.event("resumed", reason=status)
                return frame, sample
        return None, None
    # A missing animation phase may last only one capture. Never vote
    # between candidates or retry a conflicting marker. The capturer stays
    # pinned to the original window and identity is checked on the new frame.
    if cap is not None and status == "marker_missing" and not observer.stop_reason():
        time.sleep(profile["classic_patrol"]["frame_interval_sec"])
        if observer.stop_reason():
            return None, None
        frame = cap.grab_frame()
        sample, status = native.inspect(frame)
    if sample is None:
        raise ValueError(f"[cn_minimap/{status}] {_MINIMAP_START[status]}")
    return frame, sample


def run_classic(argv, *, observer):
    args, profile = validate_options(argv, config.profile_data("classic_cn"))
    native = ClassicRoute(profile)
    if observer.stop_reason():
        return
    cap, frame = _open_source(args, profile)
    # Manual assistance has no automatic route. A town scroll still needs
    # the original map for its independent final check.
    needs_town_map = args.execute and args.hp_stop_action in ("town", "hide")
    unbound = (not needs_town_map and (args.manual or (
        args.stationary and args.combat == "target" and not args.stationary_return
        and not args.stationary_loot and args.platform_atlas is None)))
    if unbound:
        sample = None if args.manual else native.read(frame)
    else:
        frame, sample = _read_start(native, cap, frame, profile, observer)
    if (sample is None and not unbound) or frame is None or observer.stop_reason():
        return
    who = identify_player(frame, profile, ())
    key = identity_key(who)
    if args.identity and key != args.identity:
        raise ValueError("职业或角色已变化，请重新识别。")
    if args.hide_job and who.job != args.hide_job:
        raise ValueError("隐身仅可用于已校准的实际职业。")
    if observer.stop_reason():
        return
    if args.floor_strategy in ("paired", "auto"):
        from tools.classic_floors import prepare
        plan = prepare(args, profile, key, native, sample, observer, frame)
    elif args.manual:
        plan = native, sample, None, "manual", None
    elif sample is None and unbound:
        plan = native, None, None, "stationary", None
    else:
        plan = prepare_same(profile, key, native, sample, edit_observer=observer if args.edit else None,
                            require_bounds=not args.stationary or args.stationary_return)
    if args.edit or observer.stop_reason():
        return
    route, sample, bounds, source, marks = plan
    if args.platform_atlas is not None:
        from tools.classic_atlas import bind
        route, bounds = bind(args.atlas, profile, route, sample, bounds, frame)
        source = "platform_atlas"
    if args.manual or args.stationary:
        route = FixedPosition(route, profile, manual=args.manual)
    probe = classic_probe(profile, candidates=args.include_candidates) if args.combat == "target" else None
    # The skill preset affects controls and reach only. Keep using the HUD
    # identity for the window guard, facing samples, map and resume state.
    skill_job = args.skill_job or who.job
    policy = _RunPolicy(args, profile, skill_job, frame, probe, who=who)
    if observer.stop_reason():
        return
    if marks:
        marks.check_current()
    out = Path(get_runtime_root()) / "build/classic_cn" / datetime.now().strftime("record_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    stats = dict(profile=profile["profile_name"], include_candidates=args.include_candidates,
                 left=bounds.patrol_left if bounds else None, right=bounds.patrol_right if bounds else None,
                 bounds_source=source, outer=[bounds.left, bounds.right] if bounds else None,
                 tolerance=bounds.tolerance if bounds else None,
                 anchor_y=bounds.y if bounds else (sample.xy[1] if sample else None),
                 height_tolerance=bounds.height_tolerance if bounds else None,
                 route_mode=args.floor_strategy or ("manual" if args.manual else "stationary"),
                 stationary_return=args.stationary_return, stationary_loot=args.stationary_loot,
                 stationary_return_priority_px=policy.home.priority if policy.home else None,
                 predict_attacks=args.predict_attacks, one_shot=args.one_shot, skip_aligned_turn=args.skip_aligned_turn,
                 facing_available=bool(policy.facing and policy.facing.available),
                 pet_food=bool(policy.pet), timed_buffs=len(policy.buffs),
                 buff_intervals_sec=[policy.intervals[key] for key in policy.buffs],
                 manual_macros=bool(args.low_trigger or args.high_trigger),
                 jump_throw=args.jump_throw,
                 seconds=args.seconds, combat=args.combat, recording=args.record, job=who.job, skill_job=skill_job,
                 keyboard_layout=args.keyboard_layout,
                 range_px=policy.combat.range_px if policy.combat else None,
                 species=sorted({p[0] for p in probe.poses}) if probe else [])
    images = None
    if args.record_mode:
        from src.core.patrol_images import BackgroundSamples, TailImages
        options = profile["classic_patrol"]
        recorder = BackgroundSamples if args.record_mode == "strikes" else TailImages
        images = recorder(out, True, dict(
            jpeg444_quality=options.get("jpeg444_quality"),
            tail_sec=0 if args.record_mode == "final_only" else options["tail_sec"],
            tail_frames=0 if args.record_mode == "final_only" else options["tail_frames"],
        ))
    health = profile["classic_controls"]["health"]
    stats["hp_stop_pct"] = health["hp_stop_pct"] if health.get("hp_stop_enabled", True) else 0
    stats["hp_stop_action"] = args.hp_stop_action
    from src.telemetry.combat_review import journal_limits
    stats["combat_review"] = journal_limits(profile)
    stats["initial_settings"] = dict(hp_pct=policy.thresholds["hp"] or 0,
                                     mp_pct=policy.thresholds["mp"] or 0,
                                     one_shot=args.one_shot, skip_aligned_turn=args.skip_aligned_turn)
    stats["record_mode"] = "full" if args.record else args.record_mode or "none"
    from src.earnings.report import role_key
    stats["role_key"] = role_key(profile["profile_name"], key)
    if marks:
        stats["route_map"] = marks.metadata()
    observer.event("classic_ready", output=str(out), **stats)
    from src.telemetry.runtime import observe_run
    mode = "manual" if args.manual else "stationary" if args.stationary else "patrol"
    with observe_run(profile=profile["profile_name"], mode=mode, execute=args.execute) as monitor:
        recheck = (_town_check(cap, route, sample, frame, profile, hide=getattr(args, "hide_detector", None))
                   if needs_town_map else None)
        actuator = ClassicActuator(profile, args.window, args.pid, observer,
                                   execute=args.execute, runtime_sec=args.seconds, town_check=recheck,
                                   recovery_sec=route.options["recover_timeout_sec"])
        review, reason = None, "worker_error"
        from src.core.patrol_images import FullFrameWriter
        full_writer = FullFrameWriter(out, profile["classic_patrol"].get("jpeg444_quality")) if args.record else None
        try:
            review = _ClassicReview(args, observer, policy, out, stats["hp_stop_pct"])
            start_accounting = getattr(monitor, "start_accounting", None)
            if start_accounting is not None:
                start_accounting(profile, observer, character_id=key)
            monitor.event("running", hp_pct=policy.thresholds["hp"], mp_pct=policy.thresholds["mp"])
            reason, count = _loop(args, observer, cap, route, sample, bounds, actuator, out,
                                  policy=policy, stats=stats, monitor=monitor, images=images, review=review,
                                  full_writer=full_writer)
        finally:
            try:
                actuator.close()
            finally:
                if full_writer is not None:
                    stats["full_recording"] = full_writer.finish()
                if review:
                    stats["incidents"] = review.finish(reason)
                if args.record_mode == "strikes":
                    images.drain()
                    stats["samples_dropped"] = images.dropped
        monitor.finish(reason)
    # Encode the final frame and incident tail only after input has been released.
    if images is not None:
        stats["final_frame"] = images.finish()
        if reason not in ("completed", "global_stop", "paused", "cancelled"):
            stats["tail"] = images.dump(reason)
        if args.record_mode == "strikes":
            stats["samples"] = images.sample_index(stats["final_frame"], stats.get("tail", ()))
    if getattr(actuator, "health_exit", None):
        stats["health_exit"] = actuator.health_exit
    summary = dict(stop=reason, detail=actuator.stop_detail if actuator.stop_reason != "closed" else None,
                   frames=count, execute=args.execute, version=__version__, hold=actuator.diagnostics,
                   hp_pct=policy.thresholds["hp"], mp_pct=policy.thresholds["mp"], **stats)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf8")
    if args.execute and reason == "paused":
        summary["classic_resume"] = policy.snapshot(args)
    observer.event("final", **summary)
