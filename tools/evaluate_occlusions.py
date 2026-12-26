"""Offline occlusion evaluation for TemplateProbe.

Run as:
    .venv/bin/python -m tools.evaluate_occlusions --labels PATH [--baseline] [--output PATH]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, "") and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vision.detector import _bbox_iou
from src.vision.mob_templates import TemplateProbe, with_candidate_templates

MATCH_THRESHOLD = 0.4
IOU_THRESHOLD = 0.4

# Allowlist matching the pre-occlusion TemplateProbe configuration schema in git HEAD.
BASELINE_DETECTION_KEYS = frozenset({
    "sample_studio",
    "template_benchmark",
    "iou_threshold",
    "candidate_directory",
})
BASELINE_SAMPLE_STUDIO_KEYS = frozenset({"directory"})
BASELINE_TEMPLATE_KEYS = frozenset({
    "folders",
    "background_bgr",
    "contrast_templates",
    "luma_templates",
    "anchor_tolerance",
    "pixel_tolerance",
    "min_fraction",
    "candidate_min_fraction",
    "candidate_batch",
    "candidate_hold_frames",
    "priority_candidates",
})
BASELINE_LUMA_KEYS = frozenset({
    "lower_bgr",
    "upper_bgr",
    "anchor_samples",
    "landmark_tolerance",
})
BASELINE_CONTRAST_KEYS = frozenset({
    "poses",
    "channels",
    "dominant",
    "min_chroma",
    "max_pixels",
    "max_anchors",
    "max_difference",
    "edge",
    "face",
    "plume_x",
    "votes",
    "min_contrast",
    "correlation",
})


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_nonempty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _validate_box(value: Any, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4 or not all(_is_number(v) for v in value):
        raise ValueError(f"{label} must be [l, t, r, b] finite numbers")
    l, t, r, b = (float(v) for v in value)
    if l >= r or t >= b:
        raise ValueError(f"{label} must satisfy l < r and t < b, got {value}")
    return [l, t, r, b]


def _filter_mapping(
    mapping: dict[str, Any],
    allowed: frozenset[str],
    prefix: str,
    stripped: list[str],
) -> dict[str, Any]:
    kept: dict[str, Any] = {}
    for key, value in mapping.items():
        if key in allowed:
            kept[key] = copy.deepcopy(value)
        else:
            stripped.append(f"{prefix}.{key}" if prefix else str(key))
    return kept


def filter_baseline_detection(detection: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Strip non-HEAD config fields so --baseline disables newly added occlusion config paths."""
    stripped: list[str] = []
    filtered = _filter_mapping(detection, BASELINE_DETECTION_KEYS, "detection", stripped)

    sample_studio = filtered.get("sample_studio")
    if isinstance(sample_studio, dict):
        filtered["sample_studio"] = _filter_mapping(
            sample_studio,
            BASELINE_SAMPLE_STUDIO_KEYS,
            "detection.sample_studio",
            stripped,
        )

    tb = filtered.get("template_benchmark")
    if isinstance(tb, dict):
        kept_tb = _filter_mapping(tb, BASELINE_TEMPLATE_KEYS, "detection.template_benchmark", stripped)
        for table_name, allowed in (
            ("luma_templates", BASELINE_LUMA_KEYS),
            ("contrast_templates", BASELINE_CONTRAST_KEYS),
        ):
            table = kept_tb.get(table_name)
            if isinstance(table, dict):
                cleaned_table: dict[str, Any] = {}
                for species, cfg in table.items():
                    if isinstance(cfg, dict):
                        cleaned_table[species] = _filter_mapping(
                            cfg,
                            allowed,
                            f"detection.template_benchmark.{table_name}.{species}",
                            stripped,
                        )
                    else:
                        cleaned_table[species] = cfg
                kept_tb[table_name] = cleaned_table
        filtered["template_benchmark"] = kept_tb

    return filtered, sorted(stripped)


def load_profile_data(profile_name: str, *, profiles_dir: Path | None = None) -> dict[str, Any]:
    """Read a profile YAML directly without touching user config state."""
    if profiles_dir is None:
        from src.core.config import config
        return config.profile_data(profile_name)
    base = profiles_dir or (ROOT / "config" / "profiles")
    if Path(profile_name).name != profile_name or profile_name in {"", ".", ".."}:
        raise ValueError(f"Invalid profile name: {profile_name!r}")
    for suffix in (".yaml", ".yml"):
        candidate = (base / f"{profile_name}{suffix}").resolve()
        if candidate.parent != base.resolve():
            raise ValueError(f"Invalid profile path: {profile_name!r}")
        if candidate.is_file():
            data = yaml.safe_load(candidate.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"Profile {profile_name!r} is not a YAML mapping")
            return data
    raise ValueError(f"Unknown profile: {profile_name!r}")


def load_labels(labels_path: Path) -> dict[str, Any]:
    """Load and validate an occlusion evaluation label JSON file."""
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Labels root must be a JSON object")

    profile = _validate_nonempty_str(data.get("profile"), "profile")

    raw_species = data.get("species")
    if not isinstance(raw_species, list) or not raw_species:
        raise ValueError("species must be a non-empty list")
    species: list[str] = []
    seen_species: set[str] = set()
    for idx, name in enumerate(raw_species):
        item = _validate_nonempty_str(name, f"species[{idx}]")
        if item in seen_species:
            raise ValueError(f"Duplicate species entry: {item!r}")
        seen_species.add(item)
        species.append(item)

    raw_frames = data.get("frames")
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ValueError("frames must be a non-empty list")

    frames: list[dict[str, Any]] = []
    track_species: dict[tuple[str, str], str] = {}
    for idx, frame in enumerate(raw_frames):
        prefix = f"frames[{idx}]"
        if not isinstance(frame, dict):
            raise ValueError(f"{prefix} must be an object")
        image = _validate_nonempty_str(frame.get("image"), f"{prefix}.image")
        clip = _validate_nonempty_str(frame.get("clip"), f"{prefix}.clip")
        raw_time = frame.get("time")
        if not _is_number(raw_time):
            raise ValueError(f"{prefix}.time must be a finite number")
        group = _validate_nonempty_str(frame.get("group"), f"{prefix}.group")
        roi = _validate_box(frame.get("roi"), f"{prefix}.roi")

        raw_objects = frame.get("objects")
        if not isinstance(raw_objects, list):
            raise ValueError(f"{prefix}.objects must be a list")
        objects: list[dict[str, Any]] = []
        seen_tracks: set[str] = set()
        for obj_idx, obj in enumerate(raw_objects):
            op = f"{prefix}.objects[{obj_idx}]"
            if not isinstance(obj, dict):
                raise ValueError(f"{op} must be an object")
            obj_species = _validate_nonempty_str(obj.get("species"), f"{op}.species")
            if obj_species not in seen_species:
                raise ValueError(f"{op}.species {obj_species!r} is not listed in top-level species")
            box = _validate_box(obj.get("box"), f"{op}.box")
            parsed_obj: dict[str, Any] = {"species": obj_species, "box": box}
            if "track" in obj and obj["track"] is not None:
                track = _validate_nonempty_str(obj["track"], f"{op}.track")
                if track in seen_tracks:
                    raise ValueError(f"{prefix} contains duplicate track {track!r}")
                seen_tracks.add(track)
                prev_species = track_species.setdefault((clip, track), obj_species)
                if prev_species != obj_species:
                    raise ValueError(
                        f"Track {track!r} in clip {clip!r} changed species from {prev_species!r} to {obj_species!r}"
                    )
                parsed_obj["track"] = track
            objects.append(parsed_obj)

        frames.append({
            "image": image,
            "clip": clip,
            "time": float(raw_time),
            "group": group,
            "roi": roi,
            "objects": objects,
        })

    return {"profile": profile, "species": species, "frames": frames}


def build_probe(
    profile_name: str,
    target_species: list[str],
    *,
    baseline: bool = False,
    profiles_dir: Path | None = None,
) -> tuple[TemplateProbe, list[Any], list[str]]:
    """Build live TemplateProbe (with candidate templates) and select requested species poses."""
    profile = load_profile_data(profile_name, profiles_dir=profiles_dir)
    prepared = with_candidate_templates(profile)
    detection = copy.deepcopy(prepared["vision"]["detection"])
    stripped_keys: list[str] = []
    if baseline:
        detection, stripped_keys = filter_baseline_detection(detection)
    probe = TemplateProbe.for_live(detection)
    available = {pose[0] for pose in probe.poses}
    missing = [name for name in target_species if name not in available]
    if missing:
        raise ValueError(f"Requested species not found in profile {profile_name!r}: {', '.join(missing)}")
    selected = set(target_species)
    poses = [pose for pose in probe.poses if pose[0] in selected]
    return probe, poses, stripped_keys


def center_in_roi(box: list[float] | tuple[float, ...], roi: list[float] | tuple[float, ...]) -> tuple[bool, list[float]]:
    cx = (float(box[0]) + float(box[2])) / 2.0
    cy = (float(box[1]) + float(box[3])) / 2.0
    inside = roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]
    return inside, [round(cx, 3), round(cy, 3)]


def match_same_species(
    objects: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    iou_threshold: float = IOU_THRESHOLD,
) -> list[dict[str, Any]]:
    """Greedy one-to-one same-species matching by descending score with IoU >= threshold."""
    available = set(range(len(objects)))
    pairs: list[dict[str, Any]] = []
    for pi in sorted(range(len(predictions)), key=lambda i: (-float(predictions[i]["score"]), i)):
        pred = predictions[pi]
        candidates = [
            (_bbox_iou(pred["box"], objects[ti]["box"]), -ti, ti)
            for ti in available
            if objects[ti]["species"] == pred["species"]
        ]
        if not candidates:
            continue
        iou, _, ti = max(candidates)
        if iou >= iou_threshold:
            available.remove(ti)
            pairs.append({
                "prediction": pi,
                "truth": ti,
                "species": pred["species"],
                "iou": round(iou, 5),
            })
    return pairs


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator > 0 else None


def _latency_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "p95": None}
    return {
        "median": round(float(median(values)), 3),
        "p95": round(float(np.percentile(values, 95)), 3),
    }


def _duration_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "p95": None, "max": None}
    return {
        "median": round(float(median(values)), 6),
        "p95": round(float(np.percentile(values, 95)), 6),
        "max": round(float(max(values)), 6),
    }


def _summarize_tracks(all_rows: list[dict[str, Any]], *, group: str | None) -> dict[str, Any]:
    """Compute track discovery delays and miss streaks without bridging gaps or unannotated frames."""
    by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        by_clip[row["clip"]].append(row)

    discovered: list[dict[str, Any]] = []
    undiscovered: list[dict[str, Any]] = []
    recovered_durations: list[float] = []
    censored_durations: list[float] = []
    all_miss_lengths: list[int] = []

    for clip in sorted(by_clip):
        clip_rows = sorted(by_clip[clip], key=lambda r: (r["time"], r["index"]))
        track_obs: dict[str, list[tuple[int, float, str, bool]]] = defaultdict(list)
        track_species: dict[str, str] = {}
        for clip_pos, row in enumerate(clip_rows):
            if group is not None and row["group"] != group:
                continue
            matched_truths = {pair["truth"] for pair in row["matches"]}
            for truth_idx, obj in enumerate(row["objects"]):
                track = obj.get("track")
                if track is None:
                    continue
                track_species[track] = obj["species"]
                track_obs[track].append((clip_pos, row["time"], obj["species"], truth_idx in matched_truths))

        for track in sorted(track_obs):
            obs = track_obs[track]
            species = track_species[track]
            first_time = obs[0][1]
            last_time = obs[-1][1]
            first_hit = next((item for item in obs if item[3]), None)
            if first_hit is None:
                undiscovered.append({
                    "clip": clip,
                    "track": track,
                    "species": species,
                    "frames": len(obs),
                    "first_time": round(first_time, 6),
                    "last_time": round(last_time, 6),
                    "observed_span_sec": round(last_time - first_time, 6),
                })
                continue

            # Track miss streaks only across immediately adjacent clip frames in this scope.
            streaks: list[dict[str, Any]] = []
            streak_start: float | None = None
            streak_last: float | None = None
            streak_last_pos: int | None = None
            streak_frames = 0
            for clip_pos, t, _, hit in obs:
                if streak_start is not None and clip_pos != streak_last_pos + 1:
                    dur = round(streak_last - streak_start, 6)
                    streaks.append({
                        "start_time": round(streak_start, 6),
                        "end_time": round(streak_last, 6),
                        "duration_sec": dur,
                        "missed_frames": streak_frames,
                        "recovered": False,
                        "censored": True,
                    })
                    censored_durations.append(dur)
                    all_miss_lengths.append(streak_frames)
                    streak_start = streak_last = streak_last_pos = None
                    streak_frames = 0
                if hit:
                    if streak_start is not None:
                        dur = round(t - streak_start, 6)
                        streaks.append({
                            "start_time": round(streak_start, 6),
                            "end_time": round(t, 6),
                            "duration_sec": dur,
                            "missed_frames": streak_frames,
                            "recovered": True,
                            "censored": False,
                        })
                        recovered_durations.append(dur)
                        all_miss_lengths.append(streak_frames)
                        streak_start = streak_last = streak_last_pos = None
                        streak_frames = 0
                else:
                    if streak_start is None:
                        streak_start = t
                        streak_frames = 1
                    else:
                        streak_frames += 1
                    streak_last = t
                    streak_last_pos = clip_pos
            if streak_start is not None:
                dur = round(streak_last - streak_start, 6)
                streaks.append({
                    "start_time": round(streak_start, 6),
                    "end_time": round(streak_last, 6),
                    "duration_sec": dur,
                    "missed_frames": streak_frames,
                    "recovered": False,
                    "censored": True,
                })
                censored_durations.append(dur)
                all_miss_lengths.append(streak_frames)

            longest = max((s["duration_sec"] for s in streaks), default=0.0)
            discovered.append({
                "clip": clip,
                "track": track,
                "species": species,
                "frames": len(obs),
                "first_time": round(first_time, 6),
                "first_hit_time": round(first_hit[1], 6),
                "first_discovery_delay_sec": round(first_hit[1] - first_time, 6),
                "longest_miss_sec": longest,
                "miss_streaks": streaks,
            })

    delays = [item["first_discovery_delay_sec"] for item in discovered]
    all_durations = recovered_durations + censored_durations
    return {
        "track_count": len(discovered) + len(undiscovered),
        "discovered_count": len(discovered),
        "undiscovered_count": len(undiscovered),
        "first_discovery_delay_sec": _duration_summary(delays),
        "consecutive_miss_sec": {
            "recovered_streaks": len(recovered_durations),
            "censored_streaks": len(censored_durations),
            "max_sec": round(max(all_durations), 6) if all_durations else (0.0 if discovered else None),
            "recovered_median_sec": round(float(median(recovered_durations)), 6) if recovered_durations else None,
            "recovered_p95_sec": round(float(np.percentile(recovered_durations, 95)), 6) if recovered_durations else None,
            "recovered_max_sec": round(max(recovered_durations), 6) if recovered_durations else None,
            "censored_max_sec": round(max(censored_durations), 6) if censored_durations else None,
            "max_missed_frames": max(all_miss_lengths) if all_miss_lengths else (0 if discovered else None),
        },
        "discovered": discovered,
        "undiscovered": undiscovered,
    }


def summarize_rows(
    all_rows: list[dict[str, Any]],
    *,
    group: str | None = None,
) -> dict[str, Any]:
    rows = all_rows if group is None else [row for row in all_rows if row["group"] == group]
    tp = sum(row["tp"] for row in rows)
    fp = sum(row["fp"] for row in rows)
    fn = sum(row["fn"] for row in rows)
    strong_tp = sum(row["strong_tp"] for row in rows)
    strong_fp = sum(row["strong_fp"] for row in rows)
    strong_fn = sum(row["strong_fn"] for row in rows)
    signed_errors = [row["count_error"] for row in rows]
    abs_errors = [row["abs_count_error"] for row in rows]
    frame_count = len(rows)
    return {
        "frames": frame_count,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "strong_only": {
            "tp": strong_tp,
            "fp": strong_fp,
            "fn": strong_fn,
            "precision": _ratio(strong_tp, strong_tp + strong_fp),
            "recall": _ratio(strong_tp, strong_tp + strong_fn),
        },
        "count_error": {
            "mae": round(sum(abs_errors) / frame_count, 6) if frame_count else None,
            "mean_signed": round(sum(signed_errors) / frame_count, 6) if frame_count else None,
            "exact_frames": sum(1 for err in signed_errors if err == 0),
            "total_pred": sum(len(row["predictions"]) for row in rows),
            "total_truth": sum(len(row["objects"]) for row in rows),
        },
        "latency_ms": _latency_summary([row["ms"] for row in rows]),
        "tracks": _summarize_tracks(all_rows, group=group),
    }


def evaluate_dataset(
    labels: dict[str, Any],
    probe: TemplateProbe,
    poses: list[Any],
    *,
    cwd: Path | None = None,
    match_threshold: float = MATCH_THRESHOLD,
    iou_threshold: float = IOU_THRESHOLD,
    baseline: bool = False,
    baseline_stripped_keys: list[str] | None = None,
    labels_path: Path | None = None,
) -> dict[str, Any]:
    """Run full-frame TemplateProbe.match_poses on every labeled frame and aggregate metrics."""
    base_dir = Path.cwd() if cwd is None else cwd
    frame_rows: list[dict[str, Any]] = []

    for idx, frame in enumerate(labels["frames"]):
        image_path = Path(frame["image"])
        if not image_path.is_absolute():
            image_path = base_dir / image_path
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to read image: {image_path}")
        h, w = image.shape[:2]

        start_ns = perf_counter_ns()
        options = {"include_occluded": True} if not baseline and getattr(probe, "occluded_matcher", None) else {}
        strong, weak = probe.match_poses(image, poses, match_threshold, **options)
        elapsed_ms = (perf_counter_ns() - start_ns) / 1e6

        in_roi: list[dict[str, Any]] = []
        strong_in_roi: list[dict[str, Any]] = []
        weak_in_roi = 0
        filtered_out = 0
        for tier, hits in (("strong", strong), ("weak", weak)):
            for hit in hits:
                inside, center = center_in_roi(hit["box"], frame["roi"])
                if not inside:
                    filtered_out += 1
                    continue
                entry = {
                    "box": [float(v) for v in hit["box"]],
                    "center": center,
                    "score": round(float(hit["score"]), 6),
                    "species": hit["species"],
                    "pose": hit["pose"],
                    "mirrored": bool(hit["mirrored"]),
                    "tier": tier,
                }
                if hit.get("occluded"):
                    entry.update(method=hit["method"], raw_score=round(hit["raw_score"], 6),
                                 metrics=hit["occlusion_metrics"])
                in_roi.append(entry)
                if tier == "strong":
                    strong_in_roi.append(entry)
                else:
                    weak_in_roi += 1

        matches = match_same_species(frame["objects"], in_roi, iou_threshold)
        strong_matches = match_same_species(frame["objects"], strong_in_roi, iou_threshold)
        tp = len(matches)
        fp = len(in_roi) - tp
        fn = len(frame["objects"]) - tp
        strong_tp = len(strong_matches)
        strong_fp = len(strong_in_roi) - strong_tp
        strong_fn = len(frame["objects"]) - strong_tp
        count_err = len(in_roi) - len(frame["objects"])

        frame_rows.append({
            "index": idx,
            "image": frame["image"],
            "clip": frame["clip"],
            "time": frame["time"],
            "group": frame["group"],
            "roi": frame["roi"],
            "image_size": [w, h],
            "ms": round(elapsed_ms, 3),
            "objects": frame["objects"],
            "predictions": in_roi,
            "strong_in_roi": len(strong_in_roi),
            "weak_in_roi": weak_in_roi,
            "filtered_out_of_roi": filtered_out,
            "matches": matches,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "strong_tp": strong_tp,
            "strong_fp": strong_fp,
            "strong_fn": strong_fn,
            "count_error": count_err,
            "abs_count_error": abs(count_err),
        })

    groups = sorted({row["group"] for row in frame_rows})
    return {
        "profile": labels["profile"],
        "species": labels["species"],
        "baseline": bool(baseline),
        "baseline_stripped_keys": list(baseline_stripped_keys or ()),
        "match_threshold": match_threshold,
        "iou_threshold": iou_threshold,
        "labels_path": str(labels_path) if labels_path is not None else None,
        "cwd": str(base_dir),
        "overall": summarize_rows(frame_rows, group=None),
        "by_group": {group: summarize_rows(frame_rows, group=group) for group in groups},
        "frames": frame_rows,
    }


def _short_summary(report: dict[str, Any]) -> str:
    ov = report["overall"]
    p = "n/a" if ov["precision"] is None else f"{ov['precision']:.3f}"
    r = "n/a" if ov["recall"] is None else f"{ov['recall']:.3f}"
    mode = "baseline" if report["baseline"] else "current"
    return (
        f"[{mode}] frames={ov['frames']} TP={ov['tp']} FP={ov['fp']} FN={ov['fn']} "
        f"P={p} R={r} mae={ov['count_error']['mae']} "
        f"med={ov['latency_ms']['median']}ms p95={ov['latency_ms']['p95']}ms "
        f"tracks={ov['tracks']['discovered_count']}/{ov['tracks']['track_count']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline occlusion evaluation using TemplateProbe.")
    parser.add_argument("--labels", type=Path, required=True, help="Path to annotation JSON.")
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Whitelist git HEAD TemplateProbe config keys to disable new occlusion config paths.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    labels = load_labels(args.labels)
    probe, poses, stripped_keys = build_probe(
        labels["profile"],
        labels["species"],
        baseline=args.baseline,
    )
    report = evaluate_dataset(
        labels,
        probe,
        poses,
        cwd=Path.cwd(),
        baseline=args.baseline,
        baseline_stripped_keys=stripped_keys,
        labels_path=args.labels,
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print(f"{_short_summary(report)} -> {args.output}")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
