"""Offline classic_cn replay using the same native HUD, route and combat policy as live play.

A journal row can outlive its frame. Only the explicit frame ID + time join
authorizes a JPEG read. Never substitute a recorded dot, target or buff state
for pixels, or turn a previous plan into a receipt.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from src.core import player_samples
from src.core.config import config
from src.core.frame_work import elapsed
from src.core.game_profiles import apply_classic_layout
from src.core.image_io import decode_image
from src.decision.classic_live import apply_frame_settings
from src.decision.classic_patrol import ClassicRoute
from src.decision.classic_stationary import FixedPosition
from src.decision.live_settings import LiveSettings
from src.decision.patrol_bounds import Bounds, resolve_bounds
from src.telemetry.schema import VERSION, code, number
from src.version import __version__
from src.vision.classic_hud import _normalize_client_frame
from src.vision.classic_support import ClassicLoot, ClassicPet
from src.vision.player_identity import identify_player
from tools.classic_session import _RunPolicy, _WAIT_ROUTE, classic_probe

from . import review_source as review
from .pixels import (_Frame, ReplayError, _canonical, _compare, _hash_part,
                     _identity, _latency, _project)


def _validate(log):
    if log.get("profile", "classic_cn") != "classic_cn":
        raise ReplayError("Unsupported recording profile")
    version = log.get("version")
    if (not isinstance(version, str) or not VERSION.fullmatch(version)
            or not (0, 19, 0) <= tuple(map(int, version.split("."))) <= tuple(map(int, __version__.split(".")))):
        raise ReplayError("Unsupported recording version")
    mode = log.get("route_mode")
    if mode == "manual" or log.get("manual"):
        raise ReplayError("Manual recordings support playback but have no automatic patrol to reconstruct")
    if (mode not in ("same", "auto", "stationary") or log.get("atlas_sha256")
            or log.get("bounds_source") in ("paired_saved", "paired_library", "platform_atlas")):
        raise ReplayError("Paired floors and external platform atlases cannot be reconstructed")
    if log.get("combat") not in ("target", "timed", "walk"):
        raise ReplayError("Unsupported recorded combat mode")
    if log.get("record_mode") not in ("full", "final_tail", "strikes"):
        raise ReplayError("This run saved no replayable frame sequence")
    if type(log.get("execute")) is not bool:
        raise ReplayError("Unsupported recording mode")
    for key in ("jump_throw", "one_shot", "skip_aligned_turn", "stationary_return", "predict_attacks",
                "stationary_loot", "include_candidates", "pet_food", "facing_available"):
        if type(log.get(key, False)) is not bool:
            raise ReplayError("Invalid recorded patrol option")


def _projection(row):
    target = row.get("target") or {}
    return _project(dict(row, mobs=row.get("detected"), position=row.get("player"),
                         target_dx=target.get("dx"), target_dy=target.get("dy")))


def _lines(path):
    if not review._regular(path) or path.stat().st_size > review._MAX_JOURNAL:
        raise ReplayError("Missing or unsafe trial.jsonl")
    with path.open("rb") as stream:
        for _ in range(review._MAX_LINES):
            raw = stream.readline(review._MAX_LINE + 1)
            if not raw:
                return
            if len(raw) > review._MAX_LINE or stream.tell() > review._MAX_JOURNAL:
                raise ReplayError("Invalid or oversized decision journal")
            yield review._object(raw)
        if stream.read(1):
            raise ReplayError("Too many journal rows")


def _receipt(row, index, at):
    # A directional receipt has no tap clock. The end of execution is the
    # earliest conservative time we can use it for a *later* facing decision.
    sent = row.get("sent")
    if sent in ("left", "right", "face_left", "face_right"):
        when = row.get("execute_done")
    elif sent in ("jump_low", "jump_high") and row.get("throw_owner") != "auto":
        return None
    elif sent in ("attack", "jump_low", "jump_high", "potion_hp", "potion_mp", "pet_food", "loot") or (
            isinstance(sent, str) and sent.startswith("buff_") and sent[5:].isdigit()):
        when = row.get("press_time")
    else:
        return None
    stamp = number(when, low=at)
    if stamp is not None:
        return stamp, index, sent


def _timeline(folder, log, digest, limit):
    full = log["record_mode"] == "full"
    tail = {}
    for field in ("tail", "samples"):
        last, prior = 0, -1
        for entry in log.get(field) or ():
            index, at = _identity(entry)
            name = entry.get("file")
            valid = (name == f"tail_{index}.jpg" if field == "tail"
                     else log["record_mode"] == "strikes" and review._strike_image(name, index))
            if full or not valid or index in tail or index <= last or at <= prior:
                raise ReplayError("Invalid or non-monotonic tail frame")
            tail[index] = at, name
            last, prior = index, at
    if not full and not tail:
        raise ReplayError("This run saved no replayable frame sequence")
    frames, settings, receipts = [], deque(), []
    timed_moves, attack_at, previous_walk = {}, 0., None
    last = saved = total = 0
    prior = -1
    for row in _lines(folder / "trial.jsonl"):
        _hash_part(digest, b"R", _canonical(row))
        index, at = _identity(dict(frame=row.get("frame"), time=row.get("frame_time", row.get("elapsed"))))
        if index <= last or at <= prior:
            raise ReplayError("Non-monotonic decision timeline")
        last, prior = index, at
        total += 1
        if "settings_applied" in row:
            settings.append((index, LiveSettings(**row["settings_applied"])))
        if log["execute"] and (receipt := _receipt(row, index, at)):
            receipts.append(receipt)
        if log["combat"] == "timed":
            # Use only a completed, immediately preceding walk. Its acceptance
            # implies the historical OCR gate was open, not that it still is.
            if previous_walk and attack_at is not None:
                prev, direction, done = previous_walk
                if prev + 1 == index and done <= at:
                    timed_moves[index] = direction, attack_at
            previous_walk = None
            done = number(row.get("execute_done"), low=at)
            direction = str(row.get("sent", "")).removeprefix("dry_") if not log["execute"] else row.get("sent")
            if direction in ("left", "right") and done is not None:
                previous_walk = index, direction, done
            elif direction == "attack":
                attack_at = number(row.get("press_time"), low=at) if log["execute"] else done
        if "image" in row and (not full or row["image"] != f"frame_{index:06d}.jpg"):
            raise ReplayError("Invalid frame filename")
        if full:
            if "image" not in row:
                continue
            name = f"frame_{index:06d}.jpg"
        else:
            if index not in tail:
                continue
            stamp, name = tail.pop(index)
            if stamp != at:
                raise ReplayError("Tail and decision timestamps disagree")
        # Without the saved map raster, world coordinates are only usable
        # on a stationary viewport. Never feed recorded coordinates back in.
        terrain = row.get("minimap_terrain") or {}
        if terrain.get("offset") not in (None, [0, 0]):
            raise ReplayError("Scrolled minimap recordings require the original terrain reference")
        saved += 1
        if limit is None or saved <= limit:
            history = dict(_projection(row), sent=code(row.get("sent")))
            frames.append(_Frame(index, at, name, history))
    if tail or not frames:
        raise ReplayError("Missing matching decision for saved frames")
    return frames, saved, total - saved, settings, deque(sorted(receipts)), timed_moves


def _image(folder, item, profile, digest):
    try:
        raw = review._bounded(folder / item.filename, review.archive.MAX_JPEG)
    except (OSError, ValueError):
        raise ReplayError(f"Missing or unsafe recording frame #{item.index}") from None
    image = decode_image(raw) if review._jpeg(raw) else None
    client = _normalize_client_frame(image, profile)
    if client is None:
        raise ReplayError(f"Invalid or incompatible recording frame #{item.index}")
    _hash_part(digest, b"F" + item.index.to_bytes(8, "big"), raw)
    return client


def _bounds(log, options):
    outer = log.get("outer")
    if outer is None and log["route_mode"] == "stationary" and not log.get("stationary_return"):
        return None
    tolerance = log.get("tolerance", options["default_tolerance_px"])
    if (not isinstance(outer, list) or len(outer) != 2
            or number(tolerance, high=options["max_tolerance_px"]) is None):
        raise ReplayError("Missing or invalid recorded bounds")
    return resolve_bounds(Bounds(*outer, log["anchor_y"], tolerance, log["left"], log["right"],
                                 log["height_tolerance"]), options)

def _setup(log, image, profile, limitations):
    initial = log.get("initial_settings", log)
    values = LiveSettings(initial.get("hp_pct") or 0, initial.get("mp_pct") or 0,
                          initial.get("skip_aligned_turn", False), initial.get("one_shot", False))
    controls = profile["classic_controls"]
    health = controls["health"]
    stop = number(log.get("hp_stop_pct", health["hp_stop_pct"]), high=100)
    if stop is None or (values.hp_pct and values.hp_pct <= stop):
        raise ReplayError("Invalid recorded HP threshold")
    health.update(hp_stop_pct=stop, hp_stop_enabled=bool(stop))
    # LiveSettings verifies availability. Use profile defaults only, never
    # key names or a configuration path read from the recording.
    for key in ("potion_hp", "potion_mp"):
        controls["keybindings"][key] = profile["keybindings"][key]
    controls["jump_throw"] = log.get("jump_throw", False)
    controls["support_cooldowns"] = intervals = {}
    if log.get("pet_food"):
        intervals["pet_food"] = profile["classic_patrol"]["pet_food"]["cooldown_sec"]
    if log.get("stationary_loot"):
        intervals["loot"] = profile["classic_patrol"]["stationary"]["loot_interval_sec"]
    buffs = log.get("buff_intervals_sec", [])
    if not isinstance(buffs, list) or any(number(v, low=1) is None for v in buffs):
        raise ReplayError("Invalid buff intervals")
    if log.get("timed_buffs", 0) != len(buffs):
        limitations.append("missing_buff_schedule")
    intervals.update({f"buff_{i}": seconds for i, seconds in enumerate(buffs, 1)})
    job = log.get("skill_job", log["job"])
    if job not in profile["vision"]["player_identity"]["job_labels"]:
        raise ReplayError("Missing matching classic_cn job")
    args = SimpleNamespace(
        **values.to_dict(), combat=log["combat"], range_px=log.get("range_px") or 0,
        predict_attacks=log.get("predict_attacks", False), stationary=log["route_mode"] == "stationary",
        stationary_return=log.get("stationary_return", False),
        stationary_return_priority_px=log.get("stationary_return_priority_px"),
        pet=ClassicPet(profile) if log.get("pet_food") else None,
        loot=ClassicLoot(profile) if log.get("stationary_loot") else None,
    )
    probe = None
    if args.combat == "target":
        if "include_candidates" not in log:
            limitations.append("legacy_verified_templates_only")
        probe = classic_probe(profile, candidates=log.get("include_candidates", False))
    who = None
    if log.get("facing_available"):
        # Resolve an album only from this frame's identity in the explicit
        # local profile, never from a character name/path stored in a journal.
        who = identify_player(image, profile, ())
    policy = _RunPolicy(args, profile, job, image, probe, who=who)
    if log.get("facing_available") and not (policy.facing and policy.facing.available):
        limitations.append("missing_facing_calibration")
    return policy, stop


def _feedback(policy, receipt):
    at, index, kind = receipt
    if kind in ("left", "right", "face_left", "face_right"):
        if policy.combat:
            policy.combat.feedback(kind, at)
        return False
    if kind in ("jump_low", "jump_high"):
        proposal = policy.throws.proposal
        if proposal and proposal.frame == index and kind == "jump_" + proposal.height:
            policy.feedback(kind, at)
        return False
    if kind not in ("attack", "potion_hp", "potion_mp") and kind not in policy.intervals:
        return False
    policy.feedback(kind, at)
    return True


def _run(folder, log, digest, limit, published_only):
    startup = perf_counter()
    frames, available, unsaved, changes, receipts, timed_moves = _timeline(folder, log, digest, limit)
    profile = config.profile_data("classic_cn")
    if profile.get("game_version") != "classic_cn" or profile.get("profile_name") != "classic_cn":
        raise ReplayError("Recording and game version do not match")
    layout = log.get("keyboard_layout", "classic")
    if layout not in ("modern", "classic"):
        raise ReplayError("Invalid recorded layout")
    if layout == "modern":
        profile = apply_classic_layout(profile, layout)
    calibration = sha256(_canonical(profile))
    first = _image(folder, frames[0], profile, digest)
    limitations = ["recorded_clock_no_capture_latency", "jpeg_pixels", "no_saved_terrain_memory",
                   "recorded_receipts_only", "no_executor", "no_live_focus_or_warning_checks",
                   "no_manual_triggers", "no_live_recovery_interlocks"]
    if log["record_mode"] != "full":
        limitations.append("tail_cold_start")
        if log.get("samples"):
            limitations.append("sparse_strike_samples")
    elif unsaved:
        limitations.append("sampled_decisions_only")
    if log["route_mode"] == "auto":
        limitations.append("auto_single_floor_only")
    if log["combat"] == "timed":
        limitations.append("timed_previous_walk_and_recorded_cooldown_only" if timed_moves
                           else "timed_route_only_no_confirmed_walk")
    policy, hp_stop = _setup(log, first, profile, limitations)
    native = ClassicRoute(profile)
    route = FixedPosition(native, profile) if policy.stationary else native
    bounds = _bounds(log, route.options)
    # JPEG chroma subsampling can erase a four-pixel yellow diamond. Keep
    # native failures visible and explicitly distinguish this offline estimate.
    jpeg_profile = deepcopy(profile)
    minimap = jpeg_profile["vision"]["minimap"]
    minimap["player_hsv"].update(minimap["replay_jpeg_player_hsv"])
    compressed = ClassicRoute(jpeg_profile)
    marker_reads = Counter()
    sample = stop = None
    rows, costs, stages = [], [], defaultdict(list)
    supplied = applied = recovered = 0
    started = perf_counter()
    for item in frames:
        at = item.at
        image = first if item is frames[0] else _image(folder, item, profile, digest)
        row = dict(frame=item.index)
        while changes and changes[0][0] <= item.index:
            _, settings = changes.popleft()
            observer = SimpleNamespace(take_settings=lambda: settings, settings_applied=lambda *_: None)
            apply_frame_settings(policy, observer, None, row)
            applied += 1
        while receipts and receipts[0][0] <= at and receipts[0][1] < item.index:
            supplied += _feedback(policy, receipts.popleft())
        began = perf_counter()
        hp, mp = route.vitals(image)
        stages["health_ms"].append(elapsed(began))
        reading = perf_counter()
        point, state = native.inspect(image)
        marker_reads[state] += 1
        if state == "marker_missing":
            point = compressed.read(image)
        fallback = point is not None and state != "ok"
        recovered += fallback
        if sample is None and point:
            width, height = point.crop.shape[1], point.crop.shape[0]
            if bounds and not (0 <= bounds.left < bounds.right <= width and 0 <= bounds.y < height):
                raise ReplayError("Incompatible recorded patrol bounds")
            anchor = log.get("anchor_y")
            if anchor is not None and number(anchor, high=height) is None:
                raise ReplayError("Incompatible recorded anchor")
            sample = replace(point, xy=(point.xy[0], anchor)) if policy.stationary and anchor is not None else point
            route.reset(sample)
        policy.observe_position(native, sample, image, point, at, row)
        action, why = (route.intent(point, bounds, at, monitor_motion=False)
                       if point is not None else ("wait", "marker_missing"))
        stages["route_ms"].append(elapsed(reading))
        planning = perf_counter()
        if hp is None:
            action, why = "wait", "health_unreadable"
            policy.suspend()
        elif hp <= hp_stop:
            action, why = "stop", "health"
        else:
            action, why = policy.choose(action, why, hp, mp, at, image, point, bounds, row)
            if item.index in timed_moves and why in ("patrol_left", "patrol_right"):
                direction, attack_at = timed_moves[item.index]
                if direction == action and at >= attack_at + route.options["attack_interval_sec"]:
                    action, why = "attack", "timed_attack"
        if action == "stop" and why in _WAIT_ROUTE:
            action = "wait"
            policy.suspend()
            route.reset(sample)
        if action == "stop":
            stop = why
        stages["combat_ms"].append(elapsed(planning))
        costs.append(elapsed(began))
        row.update(action=action, reason=why, hp=hp, mp=mp)
        rows.append(dict(_projection(row), frame=item.index, elapsed_sec=round(at - frames[0].at, 6),
                         native_marker=state, jpeg_marker_used=fallback, published=not stop, historical=item.history))
        if stop:
            break
    if recovered:
        limitations.append("offline_jpeg_marker_estimate")
    return dict(
        recording_id=digest.hexdigest(), calibration_id=calibration.hexdigest(),
        identity_inputs=dict(source_log="summary_json_bytes_and_canonical_rows",
                             frames="consumed_jpeg_bytes_with_frame_ids", calibration="current_classic_cn_profile"),
        profile="classic_cn", version=log["version"], replay_version=__version__,
        mode=log["route_mode"], source="full" if log["record_mode"] == "full" else "tail",
        cadence="published" if published_only else "saved",
        frames=len(rows), stop=code(stop) if stop else None, historical_stop=code(log.get("stop")),
        historical_mode="execute" if log["execute"] else "read_only",
        historical_incident_frame=None, execute=False,
        coverage=dict(available_frames=available, limited=len(frames) < available,
                      filtered_unpublished=0, unsaved_decisions=unsaved,
                      first_frame=rows[0]["frame"], last_frame=rows[-1]["frame"],
                      recording_sec=rows[-1]["elapsed_sec"], frames_without_history=0,
                      frames_after_incident=None, settings_applied=applied, historical_cooldowns=supplied,
                      native_marker_reads=dict(marker_reads), jpeg_marker_recoveries=recovered),
        performance=dict(startup_sec=round(started - startup, 6), elapsed_sec=round(perf_counter() - started, 6),
                         stages={k: _latency(v) for k, v in sorted(stages.items())},
                         decision_work_ms=_latency(costs), species_scan_ms=_latency([])),
        comparison=_compare(rows), limitations=limitations, rows=rows)


def replay_classic(directory, *, limit, samples_root, published_only):
    folder = review._folder(directory)
    if folder is None or not review._regular(folder / "summary.json"):
        raise ReplayError("A local trial.json or summary.json + trial.jsonl recording is required")
    try:
        raw = review._bounded(folder / "summary.json", review._MAX_MANIFEST)
        log = review._object(raw)
        _validate(log)
        digest = sha256(b"mapleap-classic-pixel-recording-v1\0")
        _hash_part(digest, b"L", raw)
        root = Path(samples_root).resolve(strict=True) if samples_root else Path(player_samples.get_runtime_root())
        if not root.is_dir():
            raise ReplayError("Missing local character sample directory")
        with patch.object(config, "_config", {}), patch.object(player_samples, "get_runtime_root", lambda: str(root)):
            return _run(folder, log, digest, limit, published_only)
    except RecursionError:
        raise ReplayError("Invalid recording structure") from None
