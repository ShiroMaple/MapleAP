"""Foreground-ground translation fallback for parallax scenes."""
from math import hypot, isfinite

import cv2
import numpy as np

_INT_KEYS = ("radius", "columns", "rows", "votes", "min_cols", "min_lower_votes")
_FLOAT_KEYS = (
    "y_min_ratio",
    "y_max_ratio",
    "lower_y_ratio",
    "min_std",
    "min_grad",
    "score",
    "peak_margin",
    "min_span_x_ratio",
    "parallax_tol_px",
)


def _is_int(value):
    return type(value) is int


def _is_num(value):
    return type(value) in (int, float) and isfinite(value)


def validate_ground_config(cfg):
    """Validate profile-supplied ground translation parameters with no defaults."""
    if not isinstance(cfg, dict):
        raise ValueError("camera_patch.ground must be a mapping")
    for key in _INT_KEYS:
        if key not in cfg or not _is_int(cfg[key]):
            raise ValueError(f"Invalid camera_patch.ground.{key}")
    for key in _FLOAT_KEYS:
        if key not in cfg or not _is_num(cfg[key]):
            raise ValueError(f"Invalid camera_patch.ground.{key}")
    if cfg["radius"] <= 0 or cfg["columns"] < 2 or cfg["rows"] < 1:
        raise ValueError("Invalid camera_patch.ground grid dimensions")
    if not (0.0 <= cfg["y_min_ratio"] < cfg["y_max_ratio"] <= 1.0):
        raise ValueError("Invalid camera_patch.ground y ratio bounds")
    if not (cfg["y_min_ratio"] <= cfg["lower_y_ratio"] <= cfg["y_max_ratio"]):
        raise ValueError("Invalid camera_patch.ground.lower_y_ratio")
    if cfg["votes"] < 2 or not (1 <= cfg["min_lower_votes"] <= cfg["votes"]):
        raise ValueError("Invalid camera_patch.ground vote requirements")
    if not (2 <= cfg["min_cols"] <= cfg["columns"]):
        raise ValueError("Invalid camera_patch.ground.min_cols")
    if not (0.0 < cfg["min_span_x_ratio"] < 1.0):
        raise ValueError("Invalid camera_patch.ground.min_span_x_ratio")
    if cfg["min_std"] <= 0 or cfg["min_grad"] <= 0:
        raise ValueError("Invalid camera_patch.ground texture thresholds")
    if not (0.0 < cfg["score"] <= 1.0) or not (0.0 < cfg["peak_margin"] < 1.0):
        raise ValueError("Invalid camera_patch.ground match thresholds")
    if cfg["parallax_tol_px"] < 0.0:
        raise ValueError("Invalid camera_patch.ground.parallax_tol_px")


def _dominates(fg, other, tol):
    """Componentwise parallax dominance: 0 <= p_x, p_y <= 1 within tol."""
    fx, fy = fg["dx"], fg["dy"]
    ox, oy = other["dx"], other["dy"]
    x_ok = (-tol <= ox <= fx + tol) if fx >= 0.0 else (fx - tol <= ox <= tol)
    y_ok = (-tol <= oy <= fy + tol) if fy >= 0.0 else (fy - tol <= oy <= tol)
    return x_ok and y_ok


def estimate_ground_shift(old, valid, gray, mask, max_step_px, inlier_px, cfg):
    """Estimate foreground camera shift from horizontally dispersed textured patches.

    Returns ``((dx, dy), metrics)`` on a high-confidence, unambiguous match, or
    ``(None, metrics)`` when the frame is uninformative or multi-layer ambiguous.
    """
    validate_ground_config(cfg)
    if not _is_num(max_step_px) or max_step_px <= 0 or not _is_num(inlier_px) or inlier_px <= 0:
        raise ValueError("Invalid motion step or inlier tolerance")
    step = int(max_step_px)
    r = cfg["radius"]
    if (step < 1 or old.ndim != 2 or gray.ndim != 2
            or old.shape != gray.shape or valid.shape != gray.shape or mask.shape != gray.shape):
        return None, {"ground_failure": "shape"}
    h, w = gray.shape
    if h <= 2 * r or w <= 2 * r:
        return None, {"ground_failure": "shape"}

    cols, rows = cfg["columns"], cfg["rows"]
    step_x = max(1, w // cols)
    step_y = max(1, h // rows)
    y_min = h * cfg["y_min_ratio"]
    y_max = h * cfg["y_max_ratio"]
    lower_y = h * cfg["lower_y_ratio"]
    min_std = cfg["min_std"]
    min_grad = cfg["min_grad"]
    min_score = cfg["score"]
    peak_margin = cfg["peak_margin"]
    suppress = min(r, max(1, step // 2))

    votes = []
    for y in range(step_y // 2, h - r + 1, step_y):
        if y < r or y < y_min or y > y_max:
            continue
        for x in range(step_x // 2, w - r + 1, step_x):
            if x < r or not valid[y - r:y + r, x - r:x + r].all():
                continue
            tile = old[y - r:y + r, x - r:x + r]
            if float(tile.std()) < min_std:
                continue
            gx = cv2.Sobel(tile, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(tile, cv2.CV_32F, 0, 1, ksize=3)
            if float(np.hypot(gx, gy).mean()) < min_grad:
                continue
            l, t = max(0, x - r - step), max(0, y - r - step)
            rr, bb = min(w, x + r + step), min(h, y + r + step)
            area = gray[t:bb, l:rr]
            scores = cv2.matchTemplate(area, tile, cv2.TM_CCOEFF_NORMED)
            _, best, _, (u, v) = cv2.minMaxLoc(scores)
            if not isfinite(best) or best < min_score:
                continue
            a, b = u + l, v + t
            if not mask[b:b + 2 * r, a:a + 2 * r].all():
                continue
            scores[max(0, v - suppress):v + suppress + 1, max(0, u - suppress):u + suppress + 1] = -1.0
            if best - float(scores.max()) < peak_margin:
                continue
            votes.append((a + r - x, b + r - y, x, y, float(best)))

    min_votes = cfg["votes"]
    if len(votes) < min_votes:
        return None, {"ground_failure": "votes", "ground_total": len(votes)}

    data = np.asarray(votes, dtype=np.float64)
    deltas = data[:, :2]
    diff = deltas[:, None, :] - deltas[None, :, :]
    dists = np.hypot(diff[:, :, 0], diff[:, :, 1])
    remaining = np.ones(len(data), dtype=bool)
    clusters = []
    while remaining.any():
        idx = np.flatnonzero(remaining)
        sub = dists[np.ix_(idx, idx)] <= inlier_px
        counts = sub.sum(axis=1)
        best_count = int(counts.max())
        best_pos = max(
            (k for k in range(len(idx)) if counts[k] == best_count),
            key=lambda k: (float(data[idx[sub[k]], 4].mean()), -int(idx[k])),
        )
        members = idx[sub[best_pos]]
        center = np.median(deltas[members], axis=0)
        refined = idx[np.hypot(deltas[idx, 0] - center[0], deltas[idx, 1] - center[1]) <= inlier_px]
        if len(refined) >= len(members):
            members = refined
            center = np.median(deltas[members], axis=0)
        remaining[members] = False
        xs = data[members, 2]
        ys = data[members, 3]
        cols_used = len({min(cols - 1, int(xv * cols // w)) for xv in xs})
        clusters.append({
            "dx": float(center[0]),
            "dy": float(center[1]),
            "votes": int(len(members)),
            "lower_votes": int((ys >= lower_y).sum()),
            "cols": cols_used,
            "span_x": float((xs.max() - xs.min()) / w),
            "score": float(data[members, 4].mean()),
        })

    min_lower = cfg["min_lower_votes"]
    min_cols = cfg["min_cols"]
    min_span_x = cfg["min_span_x_ratio"]
    tol = cfg["parallax_tol_px"]

    qualifying = [
        c for c in clusters
        if c["votes"] >= min_votes
        and c["lower_votes"] >= min_lower
        and c["cols"] >= min_cols
        and c["span_x"] >= min_span_x
    ]
    if not qualifying:
        return None, {
            "ground_failure": "consensus",
            "ground_total": len(votes),
            "ground_clusters": len(clusters),
        }

    rivals = [c for c in clusters if c["votes"] >= min_votes and c["lower_votes"] >= min_lower]
    dominators = [c for c in qualifying if all(_dominates(c, o, tol) for o in rivals)]
    if len(dominators) != 1:
        return None, {
            "ground_failure": "ambiguous",
            "ground_total": len(votes),
            "ground_clusters": len(clusters),
        }

    winner = dominators[0]
    dx, dy = round(winner["dx"]), round(winner["dy"])
    if hypot(dx, dy) > max_step_px:
        return None, {
            "ground_failure": "step",
            "ground_total": len(votes),
            "ground_clusters": len(clusters),
        }

    return (dx, dy), {
        "ground": True,
        "confidence": round(winner["score"], 3),
        "ground_votes": winner["votes"],
        "ground_total": len(votes),
        "ground_lower_votes": winner["lower_votes"],
        "ground_cols": winner["cols"],
        "ground_span_x": round(winner["span_x"], 3),
        "ground_clusters": len(clusters),
    }
