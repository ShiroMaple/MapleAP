"""V0.13.1: rope-independent lower-floor discovery and safe down-jump planning.

All returned coordinates are camera-compensated (world x, world feet y).
"""
from collections import deque
from dataclasses import dataclass
from math import isfinite
from typing import Iterable, List, Optional, Tuple

import yaml

from src.decision.v09 import ROOT

Span = Tuple[int, int]

_POSITIVE_KEYS = (
    "landing_recovery_sec",
    "min_drop_px",
    "max_drop_px",
    "fail_detect_sec",
    "drop_timeout_sec",
    "align_timeout_sec",
    "drop_retry_sec",
)
_NON_NEGATIVE_KEYS = (
    "landing_margin_px",
    "edge_margin_px",
    "min_overlap_px",
    "align_tol_px",
    "hud_edge_px",
    "align_settle_sec",
)


@dataclass(frozen=True)
class LowerFloor:
    feet: int
    count: int
    spans: Tuple[Span, ...]
    monster_spans: Tuple[Span, ...]
    occluded: Tuple[Span, ...] = ()


@dataclass(frozen=True)
class DropPlan:
    feet: int | None
    span: Span
    overlap: Tuple[float, float]
    target_x: float
    in_place: bool
    count: int
    occluded: bool


def drop_settings(profile: dict) -> dict:
    name = profile["profile_name"]
    path = ROOT / "config/profiles" / name / "v131.yaml"
    if not path.is_file():
        raise ValueError(f"No V0.13.1 drop profile for {name}")
    options = yaml.safe_load(path.read_text())
    validate_drop_settings(options, name)
    return options


def validate_drop_settings(options: dict, profile_name: str) -> None:
    if not isinstance(options, dict) or options.get("profile") != profile_name:
        raise ValueError("Invalid V0.13.1 drop profile")
    for key in _POSITIVE_KEYS:
        val = options.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not isfinite(val) or val <= 0:
            raise ValueError(f"Invalid positive drop parameter: {key}")
    for key in _NON_NEGATIVE_KEYS:
        val = options.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not isfinite(val) or val < 0:
            raise ValueError(f"Invalid non-negative drop parameter: {key}")
    if not isinstance(options.get("allow_hud_bridge"), bool):
        raise ValueError("Invalid boolean drop parameter: allow_hud_bridge")
    if options["max_drop_px"] <= options["min_drop_px"]:
        raise ValueError("max_drop_px must exceed min_drop_px")
    if options["drop_timeout_sec"] <= options["fail_detect_sec"]:
        raise ValueError("drop_timeout_sec must exceed fail_detect_sec")


def _merged_hud(ignore, y: int) -> List[Span]:
    intervals = sorted((int(l), int(r)) for l, t, r, b in ignore if t <= y < b and l < r)
    merged: List[Span] = []
    for l, r in intervals:
        if merged and l <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], r))
        else:
            merged.append((l, r))
    return merged


def _inside_hud(x: int, hud: List[Span]) -> bool:
    return any(l <= x < r for l, r in hud)


def _probe_span(support, frame, x: int, y: int, hud: List[Span], width: int) -> Optional[Span]:
    if not (0 <= x < width) or _inside_hud(x, hud):
        return None
    span = support.span(frame, x, y)
    if not span or span[0] >= span[1]:
        return None
    return int(span[0]), int(span[1])


def _merge_spans(spans: Iterable[Span]) -> List[Span]:
    ordered = sorted(spans)
    merged: List[Span] = []
    for l, r in ordered:
        if merged and l <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], r))
        else:
            merged.append((l, r))
    return merged


def _hit_visible_span(support, frame, left: float, right: float, y: int,
                      hud: List[Span], width: int, pad: int, hud_edge: int) -> Optional[Span]:
    cx = int(round((left + right) / 2))
    if 0 <= cx < width and not _inside_hud(cx, hud):
        span = _probe_span(support, frame, cx, y, hud, width)
        if span is not None:
            return span
        # Near a HUD boundary, Support.span's convolution window is clipped by the mask.
        for hl, hr in hud:
            if 0 < hl - cx <= pad:
                span = _probe_span(support, frame, hl - pad, y, hud, width)
                if span and -1 <= hl - span[1] <= hud_edge:
                    return span
            elif 0 <= cx - hr < pad:
                span = _probe_span(support, frame, hr + pad, y, hud, width)
                if span and -1 <= span[0] - hr <= hud_edge:
                    return span
        return None
    # Monster box straddles a HUD edge: check only visible flanking support outside the rect.
    for hl, hr in hud:
        if hl <= cx < hr:
            if left < hl:
                span = _probe_span(support, frame, hl - pad, y, hud, width)
                if span and -1 <= hl - span[1] <= hud_edge:
                    return span
            if right > hr:
                span = _probe_span(support, frame, hr + pad, y, hud, width)
                if span and -1 <= span[0] - hr <= hud_edge:
                    return span
            break
    return None


def _expand_flanks(support, frame, y: int, seed_spans: List[Span],
                   hud: List[Span], width: int, pad: int, hud_edge: int) -> Tuple[List[Span], List[Span]]:
    """Expand verified visible segments flanking the same HUD rect at level y.

    A HUD-bridged span is emitted only when verified support exists on BOTH sides.
    """
    visible = set(seed_spans)
    queue = deque(seed_spans)
    adjacency = {s: set() for s in visible}
    while queue:
        seg = queue.popleft()
        sl, sr = seg
        for hl, hr in hud:
            if -1 <= hl - sr <= hud_edge:
                other = _probe_span(support, frame, hr + pad, y, hud, width)
                if other and -1 <= other[0] - hr <= hud_edge:
                    if other not in visible:
                        visible.add(other)
                        adjacency[other] = set()
                        queue.append(other)
                    adjacency[seg].add(other)
                    adjacency[other].add(seg)
            if -1 <= sl - hr <= hud_edge:
                other = _probe_span(support, frame, hl - pad, y, hud, width)
                if other and -1 <= hl - other[1] <= hud_edge:
                    if other not in visible:
                        visible.add(other)
                        adjacency[other] = set()
                        queue.append(other)
                    adjacency[seg].add(other)
                    adjacency[other].add(seg)

    # Keep only components connected to a monster-bearing visible segment.
    seen = set()
    kept: List[Span] = []
    occluded: List[Span] = []
    for start in seed_spans:
        if start in seen:
            continue
        comp = []
        bfs = deque([start])
        seen.add(start)
        while bfs:
            cur = bfs.popleft()
            comp.append(cur)
            for nxt in adjacency[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    bfs.append(nxt)
        kept.extend(comp)
        if len(comp) >= 2:
            occluded.append((min(s[0] for s in comp), max(s[1] for s in comp)))
    return sorted(set(kept)), _merge_spans(occluded)


def discover_lower_floors(pipe, frame, ref: dict, options: dict) -> List[LowerFloor]:
    """Discover monster-occupied lower floors without requiring any rope."""
    h, w = frame.shape[:2]
    support = pipe.scene.support
    dx, dy = pipe.scene.offset
    slop = pipe.cfg["search"]["floor_slop"]
    scan_height = pipe.cfg["search"]["scan_height"]
    hud_edge = int(options["hud_edge_px"])
    ignore = getattr(support, "ignore", ())
    window = getattr(getattr(support, "cfg", None), "window", 2)
    pad = max(1, window // 2 + 1)

    low = int(round(ref["feet"] + options["min_drop_px"]))
    high = min(h - 1, int(round(ref["feet"] + options["max_drop_px"])))
    if low > high:
        return []
    top = max(0, low - scan_height)
    hits = pipe.probe.detect(frame[top : high + 1])
    if not hits:
        return []

    records: List[Tuple[int, Span]] = []
    for hit in hits:
        l, _, r, b = hit["box"]
        y = int(round(top + b))
        if not low <= y <= high:
            continue
        hud = _merged_hud(ignore, y)
        span = _hit_visible_span(support, frame, l, r, y, hud, w, pad, hud_edge)
        if span is not None:
            records.append((y, span))
    if not records:
        return []

    records.sort(key=lambda item: item[0])
    clusters: List[List[Tuple[int, Span]]] = []
    for item in records:
        if not clusters or item[0] - clusters[-1][0][0] > slop:
            clusters.append([item])
        else:
            clusters[-1].append(item)

    floors: List[LowerFloor] = []
    for cluster in clusters:
        counts = {}
        for y, _ in cluster:
            counts[y] = counts.get(y, 0) + 1
        floor_y = min(counts, key=lambda y: (-counts[y], abs(y - ref["feet"]), y))
        monster_spans = _merge_spans(span for _, span in cluster)
        hud = _merged_hud(ignore, floor_y)
        visible_spans, occluded_spans = _expand_flanks(
            support, frame, floor_y, monster_spans, hud, w, pad, hud_edge
        )
        # V0.13.2 only. A sprite can sit a few rows off the ground. Recheck
        # BOTH edges on the same row, still connected to the observed flank.
        slop_px = options.get("flank_slop_px", 0)
        if slop_px and hud and not occluded_spans and options["allow_hud_bridge"]:
            for hl, hr in hud:
                for y in range(floor_y - slop_px, floor_y + slop_px + 1):
                    if (hl, hr) not in _merged_hud(ignore, y):
                        continue
                    left = _probe_span(support, frame, hl - hud_edge, y, hud, w)
                    right = _probe_span(support, frame, hr + hud_edge, y, hud, w)
                    if not (left and right and -1 <= hl-left[1] <= hud_edge
                            and -1 <= right[0]-hr <= hud_edge):
                        continue
                    if any(max(l, a) < min(r, b) for l, r in monster_spans for a, b in (left, right)):
                        occluded_spans.append((left[0], right[1]))
                        break
        floors.append(
            LowerFloor(
                feet=floor_y - dy,
                count=len(cluster),
                spans=tuple((l - dx, r - dx) for l, r in visible_spans),
                monster_spans=tuple((l - dx, r - dx) for l, r in monster_spans),
                occluded=tuple((l - dx, r - dx) for l, r in occluded_spans),
            )
        )
    floors.sort(key=lambda f: (f.feet, -f.count))
    return floors


def select_drop_plan(
    floors: Iterable[LowerFloor],
    ref: dict,
    offset: Tuple[int, int],
    origin_world_feet: int,
    player_margin: float,
    blocked: Iterable[Tuple[int, Optional[int]]],
    align: int,
    options: dict,
) -> Optional[DropPlan]:
    """Choose the safest overlap for in-place or horizontally aligned down-jump."""
    dx, _ = offset
    blocked_pairs = tuple(blocked)
    world_x = ref["x"] - dx
    ref_left = ref["left"] - dx
    ref_right = ref["right"] - dx
    ref_margin = max(float(player_margin), float(options["edge_margin_px"]))
    land_margin = float(options["landing_margin_px"])
    min_overlap = float(options["min_overlap_px"])
    align_tol = float(options["align_tol_px"])
    allow_bridge = bool(options["allow_hud_bridge"])

    candidates: List[Tuple[tuple, DropPlan]] = []

    def consider(floor: LowerFloor, span: Span, occluded: bool, direct_mob: bool) -> None:
        lo = max(ref_left + ref_margin, span[0] + land_margin)
        hi = min(ref_right - ref_margin, span[1] - land_margin)
        if hi - lo < min_overlap:
            return
        in_place = lo <= world_x <= hi
        if in_place:
            target_x = float(world_x)
        else:
            inset = min(align_tol, (hi - lo) / 2.0)
            target_x = (lo + inset) if world_x < lo else (hi - inset)
        plan = DropPlan(
            feet=floor.feet,
            span=span,
            overlap=(lo, hi),
            target_x=target_x,
            in_place=in_place,
            count=floor.count,
            occluded=occluded,
        )
        rank = (
            1 if occluded else 0,
            0 if in_place else 1,
            abs(target_x - world_x),
            0 if direct_mob else 1,
            abs(floor.feet - origin_world_feet),
            -floor.count,
            floor.feet,
        )
        if options.get("prefer_in_place"):
            rank = (not in_place, occluded, *rank[2:])
        candidates.append((rank, plan))

    for floor in floors:
        if floor.count <= 0:
            continue
        # A minimap-only attempt has no measured destination. Its retry
        # block still applies when a later scan switches to visual planning.
        if any(abs(origin_world_feet - bo) <= align and (bf is None or abs(floor.feet - bf) <= align)
               for bo, bf in blocked_pairs):
            continue
        mob_set = set(floor.monster_spans)
        for span in floor.spans:
            consider(floor, span, occluded=False, direct_mob=span in mob_set)
        if allow_bridge:
            for span in floor.occluded:
                consider(floor, span, occluded=True, direct_mob=False)

    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]
