"""Replay MSCW decision pixels in an independent offline CLI process.

Only the planner factory is constructed. This code has no capture, focus,
hotkey, input, executor or observer backend. The recorded monotonic clock
drives the planner, while wall-clock timings measure local processing cost.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import yaml

from src.core import player_samples
from src.core.config import config
from src.core.frame_work import FrameWork, elapsed, timed
from src.core.game_profiles import game_version
from src.core.image_io import decode_image
from src.decision.live_settings import LiveSettings
from src.decision.loadout import resolve
from src.decision.minimap_scroll import TerrainReference
from src.decision.patrol_bounds import Bounds, validate_bounds
from src.decision.runtime_bindings import apply_runtime_bindings
from src.decision.v09 import locate
from src.decision.v112 import trial_profile
from src.telemetry.intent import recorded_intent
from src.safety.appearance import AppearanceWatch
from src.telemetry.metrics import DECISION_STAGES
from src.telemetry.schema import VERSION, clean_row, code, number
from src.version import __version__
from tools.patrol_journal import UNBOUNDED_SECONDS, iter_trial_rows
from tools.patrol_setup import PatrolSetup, route_settings


# FrameWork also carries synthetic clock ages, a stub warning poll and the
# previous species scan. None of those measure this decision's local work.
_LOCAL_STAGES = DECISION_STAGES - {
    "input_age_ms", "check_age_ms", "warning_ms", "background_scan_ms", "age_ms",
    "prior_walk_age_ms", "frame_age_ms", "decision_age_ms", "ocr_age_ms", "supply_check_age_ms",
}


class ReplayError(ValueError):
    """Safe diagnostic that does not expose raw input, local paths or identity."""


@dataclass
class _Frame:
    index: int
    at: float
    filename: str
    history: dict | None = None


def _canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _hash_part(digest, tag, data):
    # Length framing keeps byte boundaries unambiguous. Neither file locations
    # nor the current algorithm version are included in a recording's identity.
    digest.update(tag)
    digest.update(len(data).to_bytes(8, "big"))
    digest.update(data)


def _validate(log):
    name = log.get("profile")
    if not isinstance(name, str) or game_version(name) != "mscw":
        raise ReplayError("Pixel replay requires an MSCW recording")
    version = log.get("version")
    if not isinstance(version, str) or not VERSION.fullmatch(version):
        raise ReplayError("Missing or invalid recording version")
    if not (0, 19, 0) <= tuple(map(int, version.split("."))) <= tuple(map(int, __version__.split("."))):
        raise ReplayError("Unsupported recording version")
    if log.get("manual") is True or log.get("floor_strategy") == "manual":
        raise ReplayError("Manual recordings support playback but have no automatic patrol to reconstruct")
    if log.get("floor_strategy") not in ("stationary", "same", "auto") or log.get("atlas_sha256"):
        raise ReplayError("Paired floors and external platform atlases cannot be reconstructed")
    if log["stats"].get("mode") not in ("execute", "read_only"):
        raise ReplayError("Unsupported recording mode")
    if type(log["stats"].get("final_only")) is not bool:
        raise ReplayError("Missing or invalid recording type")
    if not log.get("character") or not log.get("job"):
        raise ReplayError("Missing character calibration reference")


def _identity(row):
    index, at = row.get("frame"), number(row.get("time"))
    if type(index) is not int or not 0 < index < 2**63 or at is None:
        raise ReplayError("Missing or invalid frame number or timestamp")
    return index, at


def _project(row):
    # Only schema-approved codes and numeric observations leave this module.
    fields = ("action", "reason", "side", "supply", "facing", "mobs", "position", "hp", "mp",
              "eligible", "player_evidence", "target_dx", "target_dy", "inference", "patrol_bounds")
    return clean_row({key: row.get(key) for key in fields})


def _timeline(directory, log, limit, digest, *, published_only=False):
    """Join by capture ID. A saved tail contains captures without a decision."""
    tail = log.get("tail") if log["stats"].get("final_only") else None
    if not tail and log["stats"].get("final_only"):
        raise ReplayError("This run saved no replayable frame sequence")
    frames = {}
    for entry in tail or ():
        index, at = _identity(entry)
        name = f"tail_{index}.jpg"
        if entry.get("file") != name or index in frames:
            raise ReplayError("Invalid or duplicate tail frame")
        frames[index] = _Frame(index, at, name)
    settings, feedback = deque(), []
    previous, previous_at = 0, -1
    total = 0
    for row in iter_trial_rows(log, base_dir=directory):
        # Covers the contents of journal shards in the same pass as validation.
        _hash_part(digest, b"R", _canonical(row))
        index, at = _identity(row)
        if index <= previous or at <= previous_at:
            raise ReplayError("Non-monotonic decision timeline")
        previous, previous_at = index, at
        total += 1
        if "settings_applied" in row:
            settings.append((index, LiveSettings(**row["settings_applied"])))
        # Only historical potion cooldowns are carried into the replay. Never
        # infer simulated effects or a press from an intent.
        if log["stats"]["mode"] == "execute" and row.get("sent") in ("potion_hp", "potion_mp"):
            stamp = number(row.get("press_time"), low=at)
            if stamp is not None:
                feedback.append((stamp, index, row["sent"]))
        if tail:
            if index not in frames:
                continue
            if frames[index].at != at:
                raise ReplayError("Tail and decision timestamps disagree")
        elif limit is None or len(frames) < limit:
            frames[index] = _Frame(index, at, f"{index}.jpg")
        else:
            continue
        frames[index].history = dict(_project(recorded_intent(row)), sent=code(row.get("sent")))
    ordered = list(frames.values())
    if tail and published_only:
        # A frame the live planner never consumed can bridge a real tracking
        # gap. Retain the historical decision timestamps, including gaps.
        ordered = [item for item in ordered if item.history is not None]
    if not ordered:
        raise ReplayError("No recorded decision frames")
    for a, b in zip(ordered, ordered[1:]):
        if b.index <= a.index or b.at <= a.at:
            raise ReplayError("Non-monotonic recording timeline")
    return ordered[:limit], len(ordered) if tail else total, settings, deque(sorted(feedback))


def _image(root, item, size, digest):
    path = root / item.filename
    if not path.is_file() or path.is_symlink() or path.resolve().parent != root:
        raise ReplayError(f"Missing or unsafe recording frame #{item.index}")
    data = path.read_bytes()
    _hash_part(digest, b"F" + item.index.to_bytes(8, "big"), data)
    image = decode_image(data)
    if image is None or image.shape != (size[1], size[0], 3):
        raise ReplayError(f"Invalid or incompatible recording frame #{item.index}")
    return image


def _profile(log):
    name = log["profile"]
    if name not in config.list_profiles() or not config.switch_profile(name, persist=False):
        raise ReplayError("Recording profile is unavailable")
    # An editor suggestion can never alter a recorded decision. Keep the
    # replay fingerprint scoped to inputs used by this actual planner.
    base = {k: v for k, v in config.profile_data(name).items() if k not in ("patrol_suggestion", "earnings")}
    if base.get("game_version") != game_version(name):
        raise ReplayError("Recording and game version do not match")
    job, character = log["job"], log["character"]
    profile = resolve(base, job, character, execute=False)
    avatar = profile["loadout"]["character"]
    mode = log["attack_mode"]
    if mode != profile["loadout"]["attack_mode"]:
        binding = "basic_attack" if mode in ("basic", "jump_basic") else "attack"
        key = avatar["keybindings"][binding]
        logical = "jump+" + key if mode in ("jump_throw", "jump_basic") else key
        profile = resolve(base, job, character, execute=False, attack_key=logical)
        if profile["loadout"]["attack_mode"] != mode:
            raise ReplayError("Unsupported attack mode for this calibration")
    configured = apply_runtime_bindings(profile, **log.get("runtime_bindings", {}))
    if any(log[key] != configured["loadout"]["job"][key] for key in ("job", "skill", "attack_strategy")):
        raise ReplayError("Job or attack strategy does not match the recording")
    return trial_profile(configured, log["attack_reach_px"])


class _RecordedWarning:
    """Use recorded startup readiness, never run asynchronous OCR on a replay."""

    waiting = False

    def poll(self, _frame):
        return False, 0


def _planner(log, profile, image):
    from tools import trial_v15

    strategy = log["floor_strategy"]
    stationary = strategy == "stationary"
    initial = log.get("initial_settings") or log
    profile["loadout"].update(combat_mode=log.get("combat_mode", "target"),
                              predict_attacks=log["predict_attacks"], one_shot=initial["one_shot"],
                              disabled_buffs=log["disabled_buffs"], no_pet_food=log["no_pet_food"])
    options = {}
    if stationary:
        profile["stationary_edge_plate"] = True
        options.update(stationary_return=log["stationary_return"], stationary_loot=log["stationary_loot"])
        if log.get("stationary_return_priority_px") is not None:
            options["stationary_return_priority_px"] = log["stationary_return_priority_px"]
    seconds = UNBOUNDED_SECONDS if log.get("unlimited") else number(log.get("seconds"))
    if not seconds:
        raise ReplayError("Invalid run duration")
    first_position = locate(image, profile)
    factory = trial_v15.stationary_variant if stationary else trial_v15.variant
    planner = factory()[0](
        profile, first_position, _RecordedWarning(), executing=False, window_id=0,
        seconds=seconds, floor_strategy=strategy, include_candidates=log["include_candidates"],
        hp_pct=initial["hp_pct"], mp_pct=initial["mp_pct"], **options,
    )
    bound_options = route_settings(profile, strategy, stationary=stationary)
    if bound_options:
        metadata = log["patrol_bounds"]
        if metadata["character"] != log["character"] or metadata["profile"] != profile["profile_name"]:
            raise ReplayError("Patrol bounds belong to a different calibration")
        setup = PatrolSetup(metadata["profile"], metadata["character"], bound_options)
        setup.sample = setup.reader.read(image)
        if setup.sample is None:
            raise ReplayError("Cannot verify the recorded minimap")
        setup.bounds = Bounds(**metadata["bounds"])
        terrain = None
        if "route_map" in metadata:
            from src.decision.route_map import bind_map
            from src.decision.route_marks import translated
            ref = metadata["route_map"]
            route = bind_map(metadata["profile"], setup.reader, setup.sample)
            if (not isinstance(ref, dict) or route is None or route.map_id != ref.get("map_id")
                    or route.canvas_id != ref.get("canvas_id") or not isinstance(ref.get("origin"), list)
                    or len(ref["origin"]) != 2 or not all(type(n) is int for n in ref["origin"])):
                raise ReplayError("The recorded route requires its original local map")
            dx, dy = (n - now for n, now in zip(ref["origin"], route.origin))
            h, w = metadata["size"]
            if (min(dx, dy) < 0 or w+dx > route.image.shape[1] or h+dy > route.image.shape[0]):
                raise ReplayError("The recorded map is not covered by this canvas")
            setup.bounds = translated(setup.bounds, dx, dy)
            setup.sample, setup.reader = route.sample, route
        else:
            if list(setup.sample.crop.shape[:2]) != metadata["size"]:
                raise ReplayError("Cannot verify the recorded minimap")
            terrain = TerrainReference.capture(setup.sample, bound_options.get("horizontal_scroll"))
        if terrain is not None:
            setup.bounds = terrain.project(metadata.get("terrain"), setup.sample, setup.bounds)
            if setup.bounds is None:
                raise ReplayError("Cannot align the recorded scrolling minimap to its patrol range")
        elif "terrain" in metadata:
            raise ReplayError("Recorded patrol range requires a matching scrolling minimap")
        validate_bounds(setup.sample, setup.bounds, bound_options)
        setup.bind(planner, image)
    return planner


def _latency(values):
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return None
    return dict(n=n, p50=ordered[(50*n-1)//100], p95=ordered[(95*n-1)//100],
                p99=ordered[(99*n-1)//100], max=ordered[-1])


def _compare(rows):
    pairs = [(r, r["historical"]) for r in rows if r.get("historical") and r["published"]]
    stats = dict(
        comparable=len(pairs),
        historical_actions=dict(Counter(b.get("action", "unknown") for _, b in pairs)),
        recomputed_actions=dict(Counter(a.get("action", "unknown") for a, _ in pairs)),
    )
    for field in ("action", "reason"):
        known = [(a[field], b[field]) for a, b in pairs
                 if a.get(field) not in (None, "unknown") and b.get(field) not in (None, "unknown")]
        stats[field + "_compared"] = len(known)
        stats[field + "_matches"] = sum(a == b for a, b in known)
    return stats


def _run(directory, log, limit, digest, *, published_only=False):
    startup = perf_counter()
    frames, available, changes, receipts = _timeline(
        directory, log, limit, digest, published_only=published_only)
    profile = _profile(log)
    calibration_id = sha256(_canonical(profile)).hexdigest()
    size = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    first = _image(directory, frames[0], size, digest)
    planner = _planner(log, profile, first)
    if "hp_stop_override" in log:
        try:
            planner.supply_guard.set_health_pause(log["hp_stop_override"])
        except ValueError as exc:
            raise ReplayError("Invalid recorded HP pause threshold") from exc
    if "hp_stop_pct" in log and log["hp_stop_pct"] != planner.supply_guard.hp_stop_pct:
        raise ReplayError("Stop threshold does not match the recording")
    appearance = AppearanceWatch(profile)
    rows, costs, scans = [], [], []
    stages = defaultdict(list)
    next_scan = 0
    applied = supplied = 0
    start = perf_counter()
    for item in frames:
        image = first if item is frames[0] else _image(directory, item, size, digest)
        at = item.at
        while changes and changes[0][0] <= item.index:
            changes.popleft()[1].apply(planner, SimpleNamespace())
            applied += 1
        while receipts and receipts[0][0] <= at and receipts[0][1] < item.index:
            stamp, _, kind = receipts.popleft()
            planner.supply_guard.mark_sent(kind, stamp)
            supplied += 1
        planner.warning.waiting = (item.history or {}).get("reason") == "warning_startup"
        began = perf_counter()
        timing = {}
        with FrameWork(image, timing, None):
            hp, mp = timed("health_ms", planner.read_vitals, image)
            if hp is None or not planner.supply_guard.hp_stop_pct < hp <= 100:
                decision = planner.stop("health")
            elif timed("appearance_ms", appearance.poll, image, at):
                decision = planner.stop("appearance_alert")
            else:
                timed("discovery_ms", planner.discovery.begin_frame, image, at)
                decision = timed("pipeline_ms", planner.step, image, at, clock=lambda stamp=at: stamp)
        costs.append(elapsed(began))
        for key, value in timing.items():
            if key in _LOCAL_STAGES and number(value) is not None:
                stages[key].append(value)
        rows.append(dict(_project(dict(decision, hp=hp, mp=mp)), frame=item.index,
                         elapsed_sec=round(at-frames[0].at, 6), published=not planner.stop_reason,
                         historical=item.history))
        if planner.stop_reason:
            break
        # Same candidate rotation as a live worker. A scan may only change the
        # roster on a later frame. Never seed from the run's final species list.
        if at >= next_scan:
            count = planner.discovery.scans
            began = perf_counter()
            delay = planner.discovery.scan_one()
            if delay is not None:
                if planner.discovery.scans > count:
                    scans.append(elapsed(began))
                next_scan = at + delay
    tail = log["stats"]["final_only"]
    limitations = ["recorded_clock_no_capture_latency", "jpeg_pixels", "recorded_warning_startup_only",
                   "recorded_potion_cooldowns_only", "serial_species_discovery", "no_executor",
                   "no_saved_terrain_memory"]
    if tail:
        limitations.append("tail_cold_start")
    incident = log.get("incident", {}).get("frame")
    if type(incident) is not int or not 0 < incident < 2**63:
        incident = None
    return dict(
        recording_id=digest.hexdigest(), calibration_id=calibration_id,
        identity_inputs=dict(source_log="trial_json_bytes_and_canonical_rows",
                             frames="consumed_jpeg_bytes_with_frame_ids",
                             calibration="current_profile_and_loadout"),
        profile=log["profile"], version=log["version"], replay_version=__version__,
        mode=log["floor_strategy"], source="tail" if tail else "full",
        cadence="published" if published_only else "saved",
        frames=len(rows), stop=code(planner.stop_reason) if planner.stop_reason else None,
        historical_stop=code(log["stats"].get("stop")), historical_mode=log["stats"]["mode"],
        historical_incident_frame=incident, execute=False,
        coverage=dict(available_frames=available, limited=len(frames) < available,
                      filtered_unpublished=(len(log["tail"]) - available if tail and published_only else 0),
                      first_frame=rows[0]["frame"], last_frame=rows[-1]["frame"],
                      recording_sec=rows[-1]["elapsed_sec"],
                      frames_without_history=sum(r["historical"] is None for r in rows),
                      frames_after_incident=(sum(r["frame"] > incident for r in rows)
                                             if incident is not None else None),
                      settings_applied=applied, historical_cooldowns=supplied),
        performance=dict(startup_sec=round(start-startup, 6), elapsed_sec=round(perf_counter()-start, 6),
                         stages={key: _latency(values) for key, values in sorted(stages.items())},
                         decision_work_ms=_latency(costs), species_scan_ms=_latency(scans)),
        comparison=_compare(rows),
        limitations=limitations,
        rows=rows,
    )


def replay_pixels(directory: Path, *, limit: int | None = None, samples_root: Path | None = None,
                  published_only: bool = False) -> dict:
    """Recompute intent on a recording, never send keys or attach to a window.

    Run in a dedicated CLI process. Legacy readers use the process-wide active
    configuration. Scope the selection and local character directory to this
    call and always restore both, including on malformed or missing inputs.
    Without samples_root only the current runtime's sample directory is used.
    For samples from another installation, pass its extracted root explicitly.
    No sibling installation or recording ancestor is searched.
    """
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ReplayError("Expected a positive frame limit")
    if type(published_only) is not bool:
        raise ReplayError("Expected a boolean frame selection")
    try:
        if not (Path(directory) / "trial.json").is_file():
            from .classic_pixels import replay_classic
            return replay_classic(directory, limit=limit, samples_root=samples_root,
                                  published_only=published_only)
        directory = Path(directory).resolve(strict=True)
        source = directory / "trial.json"
        if not source.is_file() or source.is_symlink():
            raise ReplayError("A local trial.json recording is required")
        raw = source.read_bytes()
        digest = sha256(b"mapleap-pixel-recording-v1\0")
        _hash_part(digest, b"L", raw)
        log = json.loads(raw)
        _validate(log)
        root = Path(samples_root).resolve(strict=True) if samples_root else Path(player_samples.get_runtime_root())
        if not root.is_dir():
            raise ReplayError("Missing local character sample directory")
        with patch.object(config, "_config", {}), patch.object(player_samples, "get_runtime_root", lambda: str(root)):
            return _run(directory, log, limit, digest, published_only=published_only)
    except ReplayError:
        raise
    except (KeyError, ValueError, TypeError, AttributeError, IndexError, OverflowError, OSError,
            RuntimeError, cv2.error, yaml.YAMLError):
        raise ReplayError("Invalid recording or missing matching calibration, character samples or assets") from None
