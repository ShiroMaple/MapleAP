"""Shared target crops for a calibrated patrol or stationary scene."""
from src.core import frame_work


def _edge_crop(pipe, frame):
    x, y = pipe.center
    w = frame.shape[1]
    poses = pipe.probe.poses
    above = pipe.above
    if getattr(pipe, "discovery", None) is not None:
        poses = pipe.discovery.active_poses
        if not poses:
            return None
        above = max(p[4] for p in poses) + pipe.motion.search_px
    padding = getattr(pipe, "vertical_padding", 0)
    l, t = max(0, x-pipe.radius), max(0, y-above-padding)
    r = min(w, x+pipe.radius)
    # Keep normal template scores and NMS. Only extend actual screen edges.
    pad = max(p[3] for p in poses)
    left, right = pad if l == 0 else 0, pad if r == w else 0
    crop = frame_work.padded_crop(frame, l, t, r, y+pipe.below+padding, left, right)
    bounds = {}
    if getattr(pipe.probe, "has_candidates", False) is True:
        bounds["min_bottom"] = max(0, y - t - pipe.motion.search_px - padding)
    return crop, bounds, l, t, r, left


def prepare_edge_targets(pipe, frame):
    # Read only the last published roster. begin_frame may replace it;
    # detect() will reuse work only when every input still matches.
    probe = getattr(pipe, "discovery", None)
    route = getattr(pipe, "route", None)
    prepare = getattr(probe, "prepare_match", None)
    if not callable(prepare) or probe is not pipe.probe or (route and route.phase != "combat"):
        return
    prepared = _edge_crop(pipe, frame)
    if prepared is not None:
        crop, bounds = prepared[:2]
        prepare(crop, pipe.minimum, **bounds)


def detect_edge_targets(pipe, frame):
    prepared = _edge_crop(pipe, frame)
    if prepared is None:
        return dict(direct=[], partial_candidates=[])
    crop, bounds, l, t, r, left = prepared
    strong, weak = pipe.probe.detect_with_support(crop, pipe.minimum, **bounds)
    for hits in (strong, weak):
        hits[:] = [hit for hit in hits if left <= (hit["box"][0]+hit["box"][2])/2 < left+r-l]
    for item in strong+weak:
        a, b, c, d = item["box"]
        item["box"] = [max(l, a+l-left), b+t, min(r, c+l-left), d+t]
    return dict(direct=strong, partial_candidates=weak)
