"""One visible connection at a time. Route coordinates are camera-compensated."""
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple


@dataclass(frozen=True)
class Route:
    direction: str
    x: int
    feet: int
    count: int


def choose(
    routes: Iterable[Route],
    x: int,
    blocked: Iterable[Tuple[int, int]],
    align: int,
) -> Optional[Route]:
    blocked_points = tuple(blocked)
    return min(
        (
            route
            for route in routes
            if route.count > 0
            and not any(
                abs(route.x - bx) <= align and abs(route.feet - bf) <= align
                for bx, bf in blocked_points
            )
        ),
        key=lambda route: (abs(route.x - x), -route.count, route.x, route.feet),
        default=None,
    )


def connections(pipe, frame, ref, vision):
    """Scan only the landing bands of ropes reachable from the current span."""
    support, c = pipe.scene.support, vision.c
    dx, dy = pipe.scene.offset
    slop = pipe.cfg["search"]["floor_slop"]
    height = pipe.cfg["search"]["scan_height"]
    for rope in vision.find(frame, support):
        if not vision.nearest([rope], ref, pipe.policy.cfg.margin):
            continue
        down = abs(ref["feet"] - rope.top) <= c["align"]
        if down and rope.end is None:
            continue
        low, high = ((rope.end, min(rope.end+c["max_grab_gap"], rope.top+c["max_drop"]))
                     if down else (rope.top-slop, rope.top+slop))
        top = max(0, low-height)
        hits = pipe.probe.detect(frame[top:high+1])
        floors = {}
        for hit in hits:
            l, _, r, b = hit["box"]
            y = top+b
            if not low <= y <= high:
                continue
            # A knot has a stronger floor estimate than a bouncing sprite.
            feet = y if down else rope.top
            span = support.span(frame, rope.x, feet)
            if span and span[0] < (l+r)/2 < span[1]:
                floors[feet] = floors.get(feet, 0)+1
        if floors:
            feet = min(floors, key=lambda y: abs(y-ref["feet"]))
            yield Route("down" if down else "up", rope.x-dx, feet-dy, floors[feet]), rope


def short_return(pipe, frame, ref, previous, options):
    """Only hop back onto the last occupied ledge, rechecking it in this image."""
    dx, dy = pipe.scene.offset
    left, right, level = previous
    y = level+dy
    if not 0 < ref["feet"]-y <= options["max_hop_rise_px"]:
        return None
    left, right = left+dx, right+dx
    if left >= ref["right"]:
        side, edge, sign = "right", left, 1
    elif right <= ref["left"]:
        side, edge, sign = "left", right, -1
    else:
        return None
    margin = round(pipe.policy.cfg.margin)
    probe = edge + sign*margin
    if not 0 <= probe < frame.shape[1] or not left <= probe <= right:
        return None
    span = pipe.scene.support.span(frame, probe, y)
    if not span:
        return None
    boundary = span[0] if sign > 0 else span[1]
    if (abs(boundary-edge) <= pipe.cfg["search"]["floor_slop"]
            and 0 < sign*(boundary-ref["x"]) <= options["max_hop_dx_px"]):
        return side
    return None
