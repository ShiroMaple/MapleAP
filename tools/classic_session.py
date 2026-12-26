"""CN single-platform worker. Offline images can only open the editor."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from src.core.config import config
from src.core.paths import get_runtime_root
from src.decision.classic_patrol import ClassicRoute
from src.decision.patrol_bounds import has_map_bounds, load_bounds, resolve_bounds, validate_bounds
from src.decision.classic_combat import ClassicCombat
from src.vision.classic_scene import ClassicScene
from src.vision.mob_templates import TemplateProbe
from src.vision.player_identity import identify_player
from src.version import __version__
from tools import patrol_platform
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


def _args(argv):
    parser = _Parser(allow_abbrev=False, add_help=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("edit", "read-only", "execute"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--image")
    parser.add_argument("--window", type=int)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--identity")
    parser.add_argument("--combat", choices=("target", "walk", "timed"))
    parser.add_argument("--attack")
    parser.add_argument("--range-px", type=int, default=0)
    parser.add_argument("--include-candidates", action="store_true")
    for bar in ("hp", "mp"):
        parser.add_argument(f"--{bar}-key")
        parser.add_argument(f"--{bar}-pct", type=int)
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args(argv)
    if args.image is not None:
        if not args.image or not args.edit or args.window or args.pid:
            raise ValueError("截图仅供标注，不能用于启动。")
    elif not (args.window and args.pid and args.identity):
        raise ValueError("请先确认当前游戏窗口和角色。")
    if args.edit and (args.attack is not None or args.record or args.seconds is not None or
                      args.combat or args.include_candidates or args.range_px or
                      any(v is not None for v in (args.hp_key, args.hp_pct, args.mp_key, args.mp_pct))):
        raise ValueError("标注不接受运行参数。")
    return args


def validate_options(argv, profile):
    """The desktop preflight and the isolated worker share this validator."""
    args = _args(argv)
    profile = deepcopy(profile)
    if args.edit:
        return args, profile
    cap = profile["classic_patrol"]["max_duration_sec"]
    if args.seconds is None or not 0 <= args.seconds <= cap:
        raise ValueError(f"巡航时长应为 0 至 {cap} 秒，0 表示不限时。")
    # Preserve the V0.18 worker's explicit timed and walk-only invocations.
    args.combat = args.combat or ("timed" if args.attack else "walk")
    if (args.combat == "walk") != (args.attack is None):
        raise ValueError("仅巡航不使用攻击键，索敌和定时攻击须选择攻击键。")
    if args.combat != "target" and (args.range_px or args.include_candidates):
        raise ValueError("只有同层索敌才使用攻击距离或候选模板。")
    maximum = profile["classic_combat"]["max_range_px"]
    if not 0 <= args.range_px <= maximum:
        raise ValueError(f"攻击距离应在 0 至 {maximum} 像素之间。")
    controls = profile["classic_controls"]
    bindings = controls["keybindings"]
    if args.attack is not None:
        bindings["attack"] = args.attack
    for bar in ("hp", "mp"):
        key, pct = getattr(args, bar + "_key"), getattr(args, bar + "_pct")
        bindings.pop("potion_" + bar, None)
        if key is None and pct is None:
            continue
        floor = controls["health"].get(bar + "_stop_pct") or 0
        if not key or pct is None or not floor < pct <= 100:
            raise ValueError(f"{bar.upper()} 补给须配置按键和高于 {floor:g}% 的有效阈值。")
        bindings["potion_" + bar] = key
    _load_classic_config(profile)
    return args, profile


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


def _open_source(args, profile):
    if args.image:
        frame = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
        return None, frame
    if not patrol_platform.is_windows():
        raise RuntimeError("国服仅校准了 Windows 客户端。")
    cap = patrol_platform.create_capturer(profile, allow_focus=False)
    if (cap.find_window() != args.window or patrol_platform.window_pid(args.window) != args.pid):
        raise RuntimeError("目标窗口已变化。")
    patrol_platform.pin_window(cap, args.window, args.pid)
    return cap, cap.grab_frame()


class _RunPolicy:
    """Arbitrate route, present-frame combat and supplies before the guarded actuator."""

    def __init__(self, args, profile, job, frame, probe):
        self.thresholds = {k: getattr(args, k + "_pct") for k in ("hp", "mp")}
        self.due = {}
        self.cooldown = profile["classic_controls"]["timing"]["potion_cooldown_sec"]
        self.combat = self.scene = None
        if args.combat == "target":
            self.combat = ClassicCombat(profile, job, args.range_px)
            self.scene = ClassicScene(frame, profile, probe)

    def choose(self, action, why, hp, mp, at, frame, point, bounds, row):
        if action == "stop":
            return action, why
        # A missing dot precludes movement but does not hide a low health bar.
        for bar, level in (("hp", hp), ("mp", mp)):
            pct = self.thresholds[bar]
            if (pct is not None and level is not None and level < pct
                    and at >= self.due.get("potion_" + bar, 0)):
                return "potion_" + bar, "restore_" + bar
        if not self.combat or action == "wait" or why.startswith("return_inner"):
            return action, why
        player, hits = self.scene.read(frame)
        row["detected"] = len(hits)
        if player is not None:
            row.update(player=[player.x, player.y], player_score=round(player.score, 3))
        cmd, reason, target = self.combat.plan(player, hits, action, why, point.xy[0], bounds, at)
        row["target"] = target
        if target is None and reason.startswith("patrol_"):
            reason = "player_missing" if player is None else "no_target"
        return cmd, reason

    def feedback(self, sent, at):
        accepted = sent.removeprefix("dry_")
        if accepted in ("potion_hp", "potion_mp"):
            self.due[accepted] = at + self.cooldown
        if self.combat:
            self.combat.feedback(sent, at)


def _capture_stamp(cap, started, captured):
    """Time the pixels from the request, never from the end of a slow grab."""
    stamp = getattr(cap, "request_started_at", None)
    if stamp is None:
        return started
    if (type(stamp) not in (int, float) or not math.isfinite(stamp)
            or not started <= stamp <= captured):
        return None
    return stamp


def _loop(args, observer, cap, route, sample, bounds, actuator, out, *, policy=None, stats=None):
    """Only movement accepted by the actuator counts toward the no-progress timeout."""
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
    bounds = resolve_bounds(bounds, settings)
    with (out / "trial.jsonl").open("x", encoding="utf8") as log:
        while True:
            at = time.monotonic()
            reason = observer.stop_reason() or actuator.stop_reason
            if reason or (args.seconds and at >= start + args.seconds):
                reason = reason or "completed"
                break
            frame = cap.grab_frame()
            captured = time.monotonic()
            if frame is None:
                reason = "capture"
                break
            frame_at = _capture_stamp(cap, at, captured)
            if frame_at is None:
                reason = "clock"
                break
            hp, mp = route.vitals(frame)
            point = route.read(frame)
            if point is None:
                lost = at if lost is None else lost
                action = "stop" if at - lost >= settings["lost_timeout_sec"] else "wait"
                why = "marker_missing"
            else:
                lost = None
                action, why = route.intent(point, bounds, at, monitor_motion=False)
            row = dict(frame=frames + 1, elapsed=round(at-start, 3), route=why, hp=hp, mp=mp,
                       xy=list(point.xy) if point else None, detected=None, target=None, player=None)
            if why in ("turn_left", "turn_right"):
                arrivals["right" if why == "turn_left" else "left"] += 1
            routed = time.monotonic()
            if policy:
                action, why = policy.choose(action, why, hp, mp, at, frame, point, bounds, row)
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
            sent, halt = actuator.step(frame, frame_at, action, hp, mp)
            last_sent_at = time.monotonic()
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
                policy.feedback(sent, at)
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
            if args.record and at >= next_save:
                filename = f"frame_{frames:06d}.jpg"
                ok, data = cv2.imencode(".jpg", frame)
                if ok:
                    data.tofile(out / filename)
                    row["image"] = filename
                next_save = at + settings["record_interval_sec"]
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if changed or at >= next_report or halt or sent.removeprefix("dry_") in ("attack", "potion_hp", "potion_mp"):
                observer.event("classic", **row)
                observer.decision(row, frame=frame)
                log.flush()
                next_report = at + .2
            if halt or action == "stop":
                reason = why if halt in (None, "stop") else halt
                break
            time.sleep(max(0., at + settings["frame_interval_sec"] - time.monotonic()))
    if stats is not None:
        stats.update(elapsed=round(time.monotonic()-start, 3), sent=dict(executed),
                     reasons=dict(reasons), arrivals=dict(arrivals))
    return reason, frames


def run_classic(argv, *, observer):
    args, profile = validate_options(argv, config.profile_data("classic_cn"))
    route = ClassicRoute(profile)
    if observer.stop_reason():
        return
    cap, frame = _open_source(args, profile)
    sample = route.read(frame)
    if sample is None:
        raise ValueError("没有读到唯一的国服黄点和地图标题，请检查小地图。")
    who = identify_player(frame, profile, ())
    key = identity_key(who)
    if args.identity and key != args.identity:
        raise ValueError("职业或角色已变化，请重新识别。")
    if observer.stop_reason():
        return
    if args.edit:
        try:
            bounds = edit_bounds("classic_cn", key, sample, route.options, cancelled=observer.stop_reason)
        except EditorCancelled:
            observer.event("final", stop="cancelled")
        else:
            observer.event("final", stop="saved", left=bounds.patrol_left, right=bounds.patrol_right)
        return
    bounds = load_bounds("classic_cn", key, sample, route.options)
    source = "saved"
    if bounds is None and not has_map_bounds("classic_cn", key, sample, route.options):
        bounds = route.surface_bounds(sample)
        source = "surface"
    if not bounds:
        raise ValueError("当前角色、地图和高度没有唯一匹配的边界，请先绘制单平台范围。")
    bounds = resolve_bounds(bounds, route.options)
    validate_bounds(sample, bounds, route.options)
    probe = classic_probe(profile, candidates=args.include_candidates) if args.combat == "target" else None
    policy = _RunPolicy(args, profile, who.job, frame, probe)
    if observer.stop_reason():
        return
    out = Path(get_runtime_root()) / "build/classic_cn" / datetime.now().strftime("record_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    stats = dict(left=bounds.patrol_left, right=bounds.patrol_right, bounds_source=source,
                 outer=[bounds.left, bounds.right], anchor_y=bounds.y, height_tolerance=bounds.height_tolerance,
                 seconds=args.seconds, combat=args.combat, recording=args.record, job=who.job,
                 range_px=policy.combat.range_px if policy.combat else None,
                 species=sorted({p[0] for p in probe.poses}) if probe else [])
    observer.event("classic_ready", output=str(out), **stats)
    actuator = ClassicActuator(profile, args.window, args.pid, observer,
                               execute=args.execute, runtime_sec=args.seconds,
                               recovery_sec=route.options["recover_timeout_sec"])
    try:
        reason, count = _loop(args, observer, cap, route, sample, bounds, actuator, out,
                              policy=policy, stats=stats)
    finally:
        actuator.close()
    summary = dict(stop=reason, detail=actuator.stop_detail if actuator.stop_reason != "closed" else None,
                   frames=count, execute=args.execute, version=__version__, hold=actuator.diagnostics, **stats)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf8")
    observer.event("final", **summary)
