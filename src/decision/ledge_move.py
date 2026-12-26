"""Local connected-ledge detection and bounded step-crossing for same-floor mode."""
from dataclasses import dataclass
from math import isfinite
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from src.decision.v09 import command

LEDGE_HOP_REASONS = frozenset(("ledge_hop_up", "ledge_hop_down"))
LEDGE_MOVE_REASONS = frozenset(("ledge_hop_up", "ledge_hop_down", "ledge_approach"))
_IDLE_STUCK_REASONS = frozenset(("narrow_support", "edge_guard"))
_IDLE_WAIT_REASONS = frozenset(("empty", "await_spawn"))

_INT_POS_KEYS = (
    "min_step_px", "max_up_px", "max_down_px", "same_layer_max_dy_px",
    "min_landing_px", "edge_probe_px", "scan_ahead_px", "approach_max_px",
    "up_takeoff_max_px", "down_takeoff_max_px", "confirm_frames",
    "match_tol_x", "match_tol_y", "lip_min_votes", "stable_frames",
)
_INT_NON_NEG_KEYS = ("screen_margin_px", "max_edge_gap_px", "lip_run_gap_px")
_FLOAT_POS_KEYS = (
    "lip_contrast", "chroma_dist", "approach_pulse_sec", "up_hold_sec",
    "down_hold_sec", "fail_detect_sec", "hop_timeout_sec", "retry_sec",
)
_FLOAT_UNIT_KEYS = (
    "body_match_min", "riser_match_min", "floor_conn_min", "air_above_max",
    "shadow_scale", "texture_ratio", "min_lip_density",
)


@dataclass(frozen=True)
class LedgeCandidate:
    side: str
    kind: str
    step_x: int
    landing_y: int
    landing_feet: int
    dy: int
    landing_span: Tuple[int, int]
    landing_width: int
    distance: int
    riser_ratio: float
    lip_coverage: int
    floor_connected: bool
    takeoff_max_px: Optional[int] = None


def _validate_bounded_rock_step(raw) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("ledge_move.bounded_rock_step must be a mapping")
    if type(raw.get("enabled", True)) is not bool:
        raise ValueError("Invalid ledge_move.bounded_rock_step.enabled")
    if not raw.get("enabled", True):
        return {"enabled": False}
    out = {"enabled": True}
    for key in ("top_sat_min", "max_above_sat", "min_above_sat_gap", "crack_val_min"):
        val = raw.get(key)
        if type(val) is not int or not 0 <= val <= 255:
            raise ValueError(f"Invalid ledge_move.bounded_rock_step.{key}")
        out[key] = val
    for key in ("max_riser_run_px",):
        val = raw.get(key)
        if type(val) is not int or val <= 0:
            raise ValueError(f"Invalid positive int ledge_move.bounded_rock_step.{key}")
        out[key] = val
    for key in ("max_gap_px", "max_air_gap_px"):
        val = raw.get(key)
        if type(val) is not int or val < 0:
            raise ValueError(f"Invalid non-negative int ledge_move.bounded_rock_step.{key}")
        out[key] = val
    for key in ("max_top_slope", "max_top_residual_px", "min_riser_slope"):
        val = raw.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not isfinite(val) or val <= 0:
            raise ValueError(f"Invalid positive float ledge_move.bounded_rock_step.{key}")
        out[key] = float(val)
    ratio = raw.get("min_lip_rock_ratio")
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not isfinite(ratio) or not 0 < ratio <= 1.0:
        raise ValueError("Invalid unit float ledge_move.bounded_rock_step.min_lip_rock_ratio")
    out["min_lip_rock_ratio"] = float(ratio)
    return out


def ledge_settings(job: dict) -> Optional[dict]:
    """Return validated job-scoped ledge_move config, or None when disabled/absent."""
    raw = job.get("ledge_move")
    if not raw:
        return None
    if not isinstance(raw, dict):
        raise ValueError("ledge_move must be a mapping")
    if not raw.get("enabled", True):
        return None
    cfg = dict(raw)
    for key in ("shadow_sat_min", "shadow_val_min"):
        if type(cfg.get(key)) is not int or not 0 <= cfg[key] <= 255:
            raise ValueError(f"Invalid ledge_move.{key}")
    for key in _INT_POS_KEYS:
        val = cfg.get(key)
        if type(val) is not int or val <= 0:
            raise ValueError(f"Invalid positive int ledge_move.{key}")
    for key in _INT_NON_NEG_KEYS:
        val = cfg.get(key)
        if type(val) is not int or val < 0:
            raise ValueError(f"Invalid non-negative int ledge_move.{key}")
    for key in _FLOAT_POS_KEYS:
        val = cfg.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not isfinite(val) or val <= 0:
            raise ValueError(f"Invalid positive float ledge_move.{key}")
    for key in _FLOAT_UNIT_KEYS:
        val = cfg.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not isfinite(val) or not 0 < val <= 1.0:
            raise ValueError(f"Invalid unit float ledge_move.{key}")
    for key in ("lip_min_luma", "cooldown_sec"):
        val = cfg.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not isfinite(val) or val < 0:
            raise ValueError(f"Invalid non-negative float ledge_move.{key}")
    close = cfg.get("tall_up_takeoff_px", cfg["up_takeoff_max_px"])
    if type(close) is not int or not 0 < close <= cfg["up_takeoff_max_px"]:
        raise ValueError("Invalid ledge_move.tall_up_takeoff_px")
    if cfg["max_up_px"] < cfg["min_step_px"] or cfg["max_down_px"] < cfg["min_step_px"]:
        raise ValueError("ledge_move max step height must be >= min_step_px")
    if cfg["hop_timeout_sec"] <= cfg["fail_detect_sec"]:
        raise ValueError("ledge_move hop_timeout_sec must exceed fail_detect_sec")
    if "bounded_rock_step" in cfg and cfg["bounded_rock_step"] is not None:
        cfg["bounded_rock_step"] = _validate_bounded_rock_step(cfg["bounded_rock_step"])
    return cfg


def _valid_mask(h: int, w: int, ignore: Sequence[Sequence[int]]) -> np.ndarray:
    mask = np.ones((h, w), dtype=bool)
    for l, t, r, b in ignore:
        mask[max(0, int(t)):min(h, int(b)), max(0, int(l)):min(w, int(r))] = False
    return mask


def _find_cur_lip(gray: np.ndarray, valid: np.ndarray, cur_l: int, cur_r: int, feet_y: int) -> Tuple[int, float, float]:
    h, w = gray.shape
    x0, x1 = max(0, cur_l), min(w, cur_r)
    if x1 <= x0:
        return max(4, min(h - 12, feet_y - 2)), 0.0, 0.0
    best_y = max(4, min(h - 12, feet_y - 2))
    best_step = -1e9
    best_luma = 0.0
    for yy in range(max(4, feet_y - 8), min(h - 10, feet_y + 4)):
        ok = valid[yy, x0:x1] & valid[yy - 4, x0:x1]
        if ok.sum() < 8:
            continue
        lip = gray[yy:yy + 3, x0:x1].mean(axis=0)[ok]
        above = gray[yy - 5:yy - 1, x0:x1].mean(axis=0)[ok]
        step = float(np.median(lip - above))
        if step > best_step:
            best_step = step
            best_y = yy
            best_luma = float(np.median(lip))
    if best_step == -1e9:
        yy = max(4, min(h - 12, feet_y - 2))
        best_luma = float(np.median(gray[yy:yy + 3, x0:x1]))
        best_step = 0.0
        best_y = yy
    return best_y, best_step, best_luma


def _material_mask(
    image: np.ndarray,
    valid: np.ndarray,
    x0: int,
    x1: int,
    y_cur: int,
    rock_cfg: Optional[dict],
    cfg: dict,
) -> Optional[np.ndarray]:
    h, w = image.shape[:2]
    y0, y1 = min(h - 1, y_cur + 4), min(h, y_cur + 36)
    if y1 <= y0 or x1 <= x0:
        return None
    strip = image[y0:y1, x0:x1]
    strip_valid = valid[y0:y1, x0:x1]
    if strip_valid.sum() < 60:
        return None

    use_rock = False
    ref_bgr = None
    hmin = hmax = sat_min = val_min = None
    if rock_cfg and rock_cfg.get("hue_min") is not None and rock_cfg.get("hue_max") is not None:
        hmin, hmax = int(rock_cfg["hue_min"]), int(rock_cfg["hue_max"])
        sat_min = int(rock_cfg["sat_min"])
        val_min = int(rock_cfg["val_min"])
        hs = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        hue = hs[:, :, 0]
        hue_ok = ((hue >= hmin) & (hue <= hmax)) if hmin <= hmax else ((hue >= hmin) | (hue <= hmax))
        prior = strip_valid & hue_ok & (hs[:, :, 1] >= sat_min) & (hs[:, :, 2] >= val_min)
        if int(prior.sum()) >= 80:
            ref_bgr = np.median(strip[prior], axis=0).astype(np.float32)
            use_rock = True

    if ref_bgr is None:
        ref_bgr = np.median(strip[strip_valid], axis=0).astype(np.float32)
    ref_n2 = float(np.dot(ref_bgr, ref_bgr))
    if ref_n2 <= 1.0:
        return None

    chroma = max(float(cfg["chroma_dist"]),
                 float(rock_cfg["chroma_dist"]) * 1.45 if use_rock and rock_cfg else 0.0)
    shadow = float(cfg["shadow_scale"])
    px = image.astype(np.float32)
    scale = np.clip((px @ ref_bgr) / ref_n2, shadow, 1.35)
    diff = px - scale[..., None] * ref_bgr
    mat = np.einsum("ijk,ijk->ij", diff, diff) <= chroma * chroma

    if use_rock:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0]
        hue_ok = ((hue >= hmin) & (hue <= hmax)) if hmin <= hmax else ((hue >= hmin) | (hue <= hmax))
        mat &= hue_ok & (hsv[:, :, 1] >= cfg["shadow_sat_min"]) & (hsv[:, :, 2] >= cfg["shadow_val_min"])
    return mat & valid


def _longest_run(col_ok: np.ndarray, max_gap: int) -> Optional[Tuple[int, int, int]]:
    idxs = np.flatnonzero(col_ok)
    if len(idxs) == 0:
        return None
    s = p = int(idxs[0])
    best = (0, -1, 0)
    votes = 1
    for raw in idxs[1:]:
        idx = int(raw)
        if idx - p <= max_gap + 1:
            p = idx
            votes += 1
        else:
            if (votes, p - s) > (best[2], best[1] - best[0]):
                best = (s, p, votes)
            s = p = idx
            votes = 1
    if (votes, p - s) > (best[2], best[1] - best[0]):
        best = (s, p, votes)
    return best


def _floor_connected(mat_v: np.ndarray, y_cur: int, x_a: int, x_b: int, cur_l: int, cur_r: int, min_ratio: float) -> bool:
    lo, hi = sorted((int(x_a), int(x_b)))
    if hi <= lo:
        return True
    if lo >= cur_l - 8 and hi <= cur_r + 8:
        return True
    h = mat_v.shape[0]
    strip = mat_v[min(h - 1, y_cur + 4):min(h, y_cur + 20), max(0, lo):min(mat_v.shape[1], hi)]
    if strip.size == 0:
        return False
    return float(strip.mean()) >= min_ratio


def _rollback_up_edge(
    mat_v: np.ndarray,
    y_up: int,
    y_cur: int,
    start_x: int,
    x_player: int,
    d: int,
    riser_min: float,
) -> int:
    """Walk back toward player along a continuous solid riser column to find the step face."""
    w = mat_v.shape[1]
    y0, y1 = y_up + 4, min(mat_v.shape[0], y_cur + 4)
    if y1 <= y0:
        return start_x
    limit = x_player + 8 if d > 0 else x_player - 8
    step_x = start_x
    gap = 0
    cx = start_x - d
    while (cx >= limit if d > 0 else cx <= limit) and 0 <= cx < w:
        ratio = float(mat_v[y0:y1, cx].mean())
        if ratio >= riser_min:
            step_x = cx
            gap = 0
        else:
            gap += 1
            if gap > 4:
                break
        cx -= d
    return step_x


def _rollback_down_edge(
    mat_v: np.ndarray,
    y_cur: int,
    y_down: int,
    start_x: int,
    x_player: int,
    d: int,
    body_min: float,
    air_max: float,
) -> int:
    """Walk back toward player along the lower landing until hitting the current floor's drop wall."""
    h, w = mat_v.shape
    b0, b1 = min(h - 1, y_down + 4), min(h, y_down + 20)
    a0, a1 = min(h - 1, y_cur + 2), max(min(h, y_cur + 3), y_down - 3)
    limit = x_player + 8 if d > 0 else x_player - 8
    step_x = start_x
    gap = 0
    cx = start_x - d
    while (cx >= limit if d > 0 else cx <= limit) and 0 <= cx < w:
        body_ok = float(mat_v[b0:b1, cx].mean()) >= body_min if b1 > b0 else False
        air_ok = float(mat_v[a0:a1, cx].mean()) <= air_max if a1 > a0 else True
        if body_ok and air_ok:
            step_x = cx
            gap = 0
        else:
            gap += 1
            if gap > 4:
                break
        cx -= d
    return step_x


def _not_tall_wall(gray: np.ndarray, mat_v: np.ndarray, yy: int, lx0: int, lx1: int, lip_min_luma: float) -> np.ndarray:
    """Reject horizontal brick seams inside a taller solid wall above yy."""
    a0, a1 = max(0, yy - 18), max(1, yy - 3)
    if a1 <= a0:
        return np.ones(lx1 - lx0, dtype=bool)
    wall_mat = mat_v[a0:a1, lx0:lx1]
    wall_bright = gray[a0:a1, lx0:lx1] >= max(40.0, lip_min_luma * 0.68)
    return (wall_mat & wall_bright).mean(axis=0) <= 0.65


def _hue_mask(hsv: np.ndarray, hmin: int, hmax: int) -> np.ndarray:
    hue = hsv[:, :, 0]
    return ((hue >= hmin) & (hue <= hmax)) if hmin <= hmax else ((hue >= hmin) | (hue <= hmax))


def _chroma_match(img_f: np.ndarray, ref_bgr: np.ndarray, shadow: float, chroma: float) -> np.ndarray:
    ref_n2 = float(np.dot(ref_bgr, ref_bgr))
    if ref_n2 <= 1.0:
        return np.zeros(img_f.shape[:2], dtype=bool)
    scale = np.clip((img_f @ ref_bgr) / ref_n2, shadow, 1.35)
    diff = img_f - scale[..., None] * ref_bgr
    return np.einsum("ijk,ijk->ij", diff, diff) <= chroma * chroma


def _max_bad_run(ok_1d: np.ndarray) -> int:
    bad = ~ok_1d
    if not bad.any():
        return 0
    padded = np.concatenate(([False], bad, [False]))
    diff = np.diff(padded.astype(np.int8))
    return int((np.flatnonzero(diff == -1) - np.flatnonzero(diff == 1)).max())


def _rock_prior_refs(
    roi: np.ndarray,
    valid: np.ndarray,
    hsv: np.ndarray,
    cur_l: int,
    cur_r: int,
    x_p: int,
    feet_r: int,
    rock_cfg: Optional[dict],
    top_sat_min: int,
) -> Optional[Tuple[int, int, np.ndarray, Optional[np.ndarray], np.ndarray]]:
    if not rock_cfg or rock_cfg.get("hue_min") is None or rock_cfg.get("hue_max") is None:
        return None
    rh, w = roi.shape[:2]
    hmin, hmax = int(rock_cfg["hue_min"]), int(rock_cfg["hue_max"])
    sat_min, val_min = int(rock_cfg["sat_min"]), int(rock_cfg["val_min"])
    hue_ok = _hue_mask(hsv, hmin, hmax)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    sl, sr = max(0, max(cur_l, x_p - 220)), min(w, min(cur_r, x_p + 220))
    if sr <= sl:
        return None
    by0, by1 = min(rh - 1, feet_r + 4), min(rh, feet_r + 36)
    if by1 <= by0:
        return None
    b_prior = valid[by0:by1, sl:sr] & hue_ok[by0:by1, sl:sr] & (sat[by0:by1, sl:sr] >= sat_min) & (val[by0:by1, sl:sr] >= val_min)
    if int(b_prior.sum()) < 80:
        return None
    body_ref = np.median(roi[by0:by1, sl:sr][b_prior], axis=0).astype(np.float32)
    ty0, ty1 = max(0, feet_r - 4), min(rh, feet_r + 6)
    top_ref = None
    if ty1 > ty0:
        t_prior = valid[ty0:ty1, sl:sr] & hue_ok[ty0:ty1, sl:sr] & (sat[ty0:ty1, sl:sr] >= top_sat_min) & (val[ty0:ty1, sl:sr] >= val_min)
        if int(t_prior.sum()) >= 40:
            top_ref = np.median(roi[ty0:ty1, sl:sr][t_prior], axis=0).astype(np.float32)
    return hmin, hmax, body_ref, top_ref, hue_ok


def _lip_matches_rock(
    hsv: np.ndarray,
    valid: np.ndarray,
    hue_ok: np.ndarray,
    yy: int,
    land_l: int,
    land_r: int,
    top_sat_min: int,
    val_min: int,
    min_ratio: float,
) -> bool:
    rh, w = valid.shape
    y0, y1 = max(0, yy), min(rh, yy + 3)
    x0, x1 = max(0, land_l), min(w, land_r)
    if y1 <= y0 or x1 <= x0:
        return False
    ok = valid[y0:y1, x0:x1]
    if int(ok.sum()) < 12:
        return False
    match = hue_ok[y0:y1, x0:x1] & (hsv[y0:y1, x0:x1, 1] >= top_sat_min) & (hsv[y0:y1, x0:x1, 2] >= val_min)
    return float(match[ok].mean()) >= min_ratio


def _is_gentle_rock_slope(
    roi: np.ndarray,
    valid: np.ndarray,
    hsv: np.ndarray,
    hue_ok: np.ndarray,
    x_player: int,
    feet_r: int,
    cand: LedgeCandidate,
    roi_y0: int,
    cfg: dict,
    rc: dict,
) -> bool:
    """Reject small rock candidates sitting on an unbroken gentle slope without a steep riser."""
    if abs(cand.dy) > int(cfg["same_layer_max_dy_px"]):
        return False
    rh, w = valid.shape
    top_sat_min = int(rc["top_sat_min"])
    val_min = int(cfg["shadow_val_min"])
    min_step = int(cfg["min_step_px"])
    min_riser_slope = float(rc["min_riser_slope"])
    d = 1 if cand.side == "right" else -1
    if d > 0:
        sx0, sx1 = max(0, x_player), min(w, min(cand.landing_span[1], cand.step_x + 24))
    else:
        sx0, sx1 = max(0, max(cand.landing_span[0], cand.step_x - 24)), min(w, x_player + 1)
    if sx1 - sx0 < 20:
        return False
    cand_y = cand.landing_y - roi_y0
    lo_y = max(4, min(feet_r, cand_y) - 16)
    hi_y = min(rh - 6, max(feet_r, cand_y) + 16)
    if hi_y <= lo_y:
        return False
    rk = valid[lo_y:hi_y + 1, sx0:sx1] & hue_ok[lo_y:hi_y + 1, sx0:sx1] & (hsv[lo_y:hi_y + 1, sx0:sx1, 1] >= top_sat_min) & (hsv[lo_y:hi_y + 1, sx0:sx1, 2] >= val_min)
    pts = []
    for i in range(sx1 - sx0):
        col = rk[:, i]
        ys = np.flatnonzero(col)
        for off in ys:
            if off + 5 <= len(col) and float(col[off:off + 5].mean()) >= 0.8:
                pts.append((sx0 + i, lo_y + int(off)))
                break
    if len(pts) < max(16, (sx1 - sx0) // 3):
        return False
    # Check both overall slope and absence of a sharp step jump along the rock surface contour.
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dx = x1 - x0
        if dx <= 0 or dx > 8:
            continue
        jump = abs(y1 - y0)
        if jump >= min_step and jump / dx >= min_riser_slope:
            return False
    xs = np.array([p[0] for p in pts], dtype=np.float32)
    ys = np.array([p[1] for p in pts], dtype=np.float32)
    slope, intercept = np.polyfit(xs, ys, 1)
    if abs(slope) >= min_riser_slope:
        return False
    residual = np.abs(ys - (slope * xs + intercept))
    return float((residual <= float(rc["max_top_residual_px"])).mean()) >= 0.75


def _detect_bounded_rock_up(
    roi: np.ndarray,
    roi_y0: int,
    valid: np.ndarray,
    hsv: np.ndarray,
    ref: dict,
    priors: Tuple[int, int, np.ndarray, Optional[np.ndarray], np.ndarray],
    rock_cfg: dict,
    cfg: dict,
    rc: dict,
    side: str,
) -> Optional[LedgeCandidate]:
    """Detect a connected, possibly tilted rock UP step obscured by bright sky or narrow foreground props."""
    rh, w = roi.shape[:2]
    cur_l, cur_r = int(ref["left"]), int(ref["right"])
    x_p, feet_r = int(ref["x"]), int(ref["feet"]) - roi_y0
    max_up, min_step = int(cfg["max_up_px"]), int(cfg["min_step_px"])
    min_landing = int(cfg["min_landing_px"])
    min_votes = int(cfg["lip_min_votes"])
    min_density = float(cfg["min_lip_density"])
    margin = int(cfg["screen_margin_px"])
    scan_ahead = int(cfg["scan_ahead_px"])
    approach_max = int(cfg["approach_max_px"])
    riser_min = float(cfg["riser_match_min"])
    floor_conn_min = float(cfg["floor_conn_min"])
    max_edge_gap = int(cfg["max_edge_gap_px"])

    d = 1 if side == "right" else -1
    edge_anchor = cur_r if d > 0 else cur_l
    if d > 0:
        lx0 = max(x_p + 8, edge_anchor - 40)
        lx1 = min(w - margin, edge_anchor + scan_ahead)
    else:
        lx0 = max(margin, edge_anchor - scan_ahead)
        lx1 = min(x_p - 8, edge_anchor + 40)
    if lx1 - lx0 < min_landing:
        return None
    cx0 = max(margin, min(lx0, x_p))
    cx1 = min(w - margin, max(lx1, x_p + 1))

    _, _, body_ref, top_ref, hue_ok = priors
    top_sat_min = int(rc["top_sat_min"])
    val_min = int(cfg["shadow_val_min"])
    max_above_sat = float(rc["max_above_sat"])
    abv_sat_gap = float(rc["min_above_sat_gap"])
    max_gap = int(rc["max_gap_px"])
    max_air = int(rc["max_air_gap_px"])
    chroma = max(float(cfg["chroma_dist"]), float(rock_cfg["chroma_dist"]) * 1.45)
    shadow = float(cfg["shadow_scale"])

    sub_f = roi[:, cx0:cx1].astype(np.float32)
    sub_v = valid[:, cx0:cx1]
    sub_h = hue_ok[:, cx0:cx1]
    sub_s = hsv[:, cx0:cx1, 1].astype(np.float32)
    sub_val = hsv[:, cx0:cx1, 2]
    mat_body = _chroma_match(sub_f, body_ref, shadow, chroma)
    if top_ref is not None:
        mat_body |= _chroma_match(sub_f, top_ref, shadow, chroma)
    rock_lip = sub_v & sub_h & (sub_s >= top_sat_min) & (sub_val >= val_min)
    rock_mat = rock_lip & mat_body
    # Dark vertical cracks inside a solid rock wall stay connected while open sky breaks solidity.
    rock_solid = rock_lip | (sub_v & sub_h & (sub_s >= top_sat_min) & (sub_val >= rc["crack_val_min"]))

    col_n = cx1 - cx0
    # A column qualifies only if everything between its top and the
    # floor is sufficiently solid. Evaluate all candidate heights in one
    # pass instead of scanning the same rock pixels for each possible lip.
    lo_y = max(6, feet_r - max_up)
    base_bot = min(rh, feet_r + 12)
    end_y = min(rh - 11, base_bot - 3)
    if end_y <= lo_y:
        return None
    height = np.arange(lo_y, end_y)[:, None]
    visible = rock_lip[lo_y:end_y].copy()
    visible &= rock_mat[max(0, feet_r - 2):base_bot].any(axis=0)
    body_count = np.cumsum(rock_mat[lo_y + 2:base_bot][::-1], axis=0, dtype=np.int32)[::-1]
    visible &= body_count[:len(height)] / (base_bot - height - 2) >= riser_min
    # A gap of max_air+1 cells wholly below the candidate invalidates it.
    window = max_air + 1
    if window < base_bot - lo_y:
        solid = rock_solid[lo_y + 1:base_bot]
        counts = np.zeros((len(solid) + 1, col_n), np.int32)
        np.cumsum(solid, axis=0, out=counts[1:])
        gaps = counts[window:] == counts[:-window]
        bad = np.logical_or.accumulate(gaps[::-1], axis=0)[::-1]
        n = min(len(height), len(bad))
        visible[:n] &= ~bad[:n]
    above = np.zeros((end_y - lo_y, col_n), np.uint8)
    for off in range(1, 7):
        above += rock_lip[lo_y - off:end_y - off]
    visible &= above <= 1
    y_top = np.where(visible.any(axis=0), visible.argmax(axis=0) + lo_y, -1)
    cols = np.flatnonzero((y_top >= lo_y) & (y_top <= feet_r - min_step))
    if len(cols) < min_votes:
        return None
    ys = y_top[cols]
    abv_s = sub_s[ys[:, None] - np.arange(1, 7), cols[:, None]].mean(axis=1)
    lip_s = (sub_s[ys, cols] + sub_s[ys + 1, cols]) * 0.5
    y_plat_ok = np.zeros(col_n, dtype=bool)
    y_plat_ok[cols] = (abv_s <= max_above_sat) & (lip_s - abv_s >= abv_sat_gap)

    off0, off1 = lx0 - cx0, lx1 - cx0
    run = _longest_run(y_plat_ok[off0:off1], max_gap)
    if run is None or run[2] < min_votes:
        return None
    rl, rr = off0 + run[0], off0 + run[1] + 1
    idxs = np.array([i for i in range(rl, rr) if y_plat_ok[i]])
    ys = y_top[idxs].astype(np.float32)
    # Trim any steep riser ramp columns when fitting the upper plateau slope.
    fit_mask = np.ones(len(idxs), dtype=bool)
    if len(idxs) >= 40:
        fit_mask = ((idxs - idxs[0]) >= 24) if d > 0 else ((idxs[-1] - idxs) >= 24)
    slope, intercept = np.polyfit(idxs[fit_mask].astype(np.float32), ys[fit_mask], 1)
    if abs(slope) > float(rc["max_top_slope"]):
        return None
    p_idxs = idxs[np.abs(ys - (slope * idxs + intercept)) <= float(rc["max_top_residual_px"])]
    if len(p_idxs) < min_votes:
        return None
    plat_mask = np.zeros(col_n, dtype=bool)
    plat_mask[p_idxs] = True
    prun = _longest_run(plat_mask, max_gap)
    if prun is None or prun[2] < min_votes:
        return None
    pl, pr = prun[0], prun[1] + 1
    land_w = pr - pl
    if land_w < min_landing or prun[2] / land_w < min_density:
        return None

    step_i = pl if d > 0 else pr - 1
    step_x = cx0 + step_i
    step_y = int(round(slope * step_i + intercept))
    dy = step_y - feet_r
    if not (-max_up <= dy <= -min_step):
        return None
    dist = (step_x - x_p) * d
    if not (0 <= dist <= approach_max):
        return None

    # Require a steep continuous riser connecting the player's floor level to step_x.
    base_i = None
    lim_i = max(0, step_i - int(rc["max_riser_run_px"])) if d > 0 else min(col_n - 1, step_i + int(rc["max_riser_run_px"]))
    j = step_i - d
    while (j >= lim_i if d > 0 else j <= lim_i):
        if y_top[j] >= feet_r - 6:
            base_i = j
            break
        j -= d
    if base_i is None:
        return None
    run_px = abs(step_i - base_i)
    rise_px = feet_r - step_y
    if rise_px / max(1, run_px) < float(rc["min_riser_slope"]):
        return None

    # Reject solid walls standing directly above the lower floor before the riser.
    if d > 0:
        ax0, ax1 = max(x_p - cx0 + 6, base_i - 32), max(x_p - cx0 + 6, base_i - 4)
    else:
        ax0, ax1 = min(x_p - cx0 - 6, base_i + 4), min(x_p - cx0 - 6, base_i + 32)
    if ax1 > ax0 and feet_r - 8 > step_y + 4:
        if float(rock_mat[step_y + 4:feet_r - 8, ax0:ax1].mean()) > 0.45:
            return None

    # Verify solid floor connection from player to the riser base without a chasm.
    conn_lo, conn_hi = sorted((x_p - cx0, base_i))
    conn_strip = rock_mat[min(rh - 1, feet_r + 2):min(rh, feet_r + 20), max(0, conn_lo):min(col_n, conn_hi)]
    if conn_strip.size:
        if float(conn_strip.mean()) < floor_conn_min:
            return None
        col_conn = conn_strip.mean(axis=0) >= 0.25
        if _max_bad_run(col_conn) > max_edge_gap:
            return None

    r_lo, r_hi = (step_i, min(pr, step_i + 48)) if d > 0 else (max(pl, step_i - 48), step_i + 1)
    riser_slice = rock_mat[step_y + 3:min(rh, feet_r + 6), r_lo:r_hi]
    riser_ratio = float(riser_slice.mean()) if riser_slice.size else 0.0
    if riser_ratio < riser_min:
        return None
    takeoff_max = (int(cfg.get("tall_up_takeoff_px", cfg["up_takeoff_max_px"]))
                   if -dy > int(cfg["same_layer_max_dy_px"]) else None)
    return LedgeCandidate(
        side=side, kind="up", step_x=int(step_x), landing_y=int(step_y + roi_y0),
        landing_feet=int(step_y + roi_y0), dy=int(dy),
        landing_span=(int(cx0 + pl), int(cx0 + pr)), landing_width=int(land_w),
        distance=int(dist), riser_ratio=round(riser_ratio, 3),
        lip_coverage=int(prun[2]), floor_connected=True,
        takeoff_max_px=takeoff_max,
    )


def detect_ledges(
    frame: Optional[np.ndarray],
    ref: dict,
    ignore: Sequence[Sequence[int]],
    rock_cfg: Optional[dict],
    cfg: dict,
    sides: Sequence[str] = ("right", "left"),
    bounded_rock_step: bool = False,
) -> list[LedgeCandidate]:
    """Detect visibly connected UP/DOWN steps immediately beside the current floor span."""
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3 or not ref:
        return []
    h, w = frame.shape[:2]
    cur_l, cur_r = int(ref["left"]), int(ref["right"])
    x_player, feet_y = int(ref["x"]), int(ref["feet"])
    if not (0 <= cur_l < cur_r <= w and 0 <= x_player < w and 8 <= feet_y < h - 8):
        return []

    max_up = int(cfg["max_up_px"])
    max_down = int(cfg["max_down_px"])
    roi_y0 = max(0, feet_y - max_up - 32)
    roi_y1 = min(h, feet_y + max_down + 44)
    if roi_y1 - roi_y0 < 24:
        return []
    roi = frame[roi_y0:roi_y1]
    roi_ignore = [(l, t - roi_y0, r, b - roi_y0) for l, t, r, b in ignore if t < roi_y1 and b > roi_y0]
    rh = roi.shape[0]
    feet_r = feet_y - roi_y0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    valid = _valid_mask(rh, w, roi_ignore)
    y_cur, cur_lip_step, cur_lip_luma = _find_cur_lip(gray, valid, cur_l, cur_r, feet_r)
    lip_offset = feet_r - y_cur

    sample_l = max(cur_l, x_player - 220)
    sample_r = min(cur_r, x_player + 220)
    # Keep lip search coordinates intact, but classify material only where
    # a requested side or the reference strip can query it.
    reach = int(cfg["scan_ahead_px"])
    lo = max(0, min(sample_l, cur_l-reach)) if "left" in sides else sample_l
    hi = min(w, max(sample_r, cur_r+reach)) if "right" in sides else sample_r
    region = _material_mask(roi[:, lo:hi], valid[:, lo:hi], sample_l-lo, sample_r-lo,
                            y_cur, rock_cfg, cfg)
    if region is None:
        return []
    mat_v = np.zeros_like(valid)
    mat_v[:, lo:hi] = region

    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    body_y0, body_y1 = min(rh - 1, y_cur + 6), min(rh, y_cur + 36)
    cur_valid_body = valid[body_y0:body_y1, sample_l:sample_r]
    cur_gx = float(np.median(gx[body_y0:body_y1, sample_l:sample_r][cur_valid_body])) if cur_valid_body.any() else 0.0
    min_tex = cur_gx * float(cfg["texture_ratio"]) if cur_gx >= 6.0 else 0.0

    lip_contrast = float(cfg["lip_contrast"])
    lip_floor_luma = min(float(cfg["lip_min_luma"]), max(40.0, cur_lip_luma - 35.0))
    use_signed_lip = cur_lip_step >= 10.0
    body_min = float(cfg["body_match_min"])
    riser_min = float(cfg["riser_match_min"])
    floor_conn_min = float(cfg["floor_conn_min"])
    air_max = float(cfg["air_above_max"])
    min_landing = int(cfg["min_landing_px"])
    min_votes = int(cfg["lip_min_votes"])
    run_gap = int(cfg["lip_run_gap_px"])
    margin = int(cfg["screen_margin_px"])
    scan_ahead = int(cfg["scan_ahead_px"])
    approach_max = int(cfg["approach_max_px"])
    max_edge_gap = int(cfg["max_edge_gap_px"])

    def lip_mask(yy: int, lx0: int, lx1: int) -> np.ndarray:
        lip = gray[yy:yy + 3, lx0:lx1].mean(axis=0)
        above = gray[yy - 5:yy - 1, lx0:lx1].mean(axis=0)
        delta = (lip - above) if use_signed_lip else np.abs(lip - above)
        body_ok = mat_v[yy + 4:min(rh, yy + 20), lx0:lx1].mean(axis=0) >= body_min
        return valid[yy, lx0:lx1] & body_ok & (delta >= lip_contrast) & (lip >= lip_floor_luma)

    min_density = float(cfg["min_lip_density"])
    same_lip_luma = max(40.0, cur_lip_luma - 32.0)

    def _same_lip_ok(yy: int, l_x: int, r_x: int) -> bool:
        if r_x <= l_x:
            return False
        ok = valid[yy, l_x:r_x]
        if int(ok.sum()) < min_votes:
            return False
        med = float(np.median(gray[yy:yy + 3, l_x:r_x].mean(axis=0)[ok]))
        return med >= same_lip_luma

    def _cur_lip_continues(l_x: int, r_x: int) -> bool:
        # Reject mist/props/floating platforms hovering above an uninterrupted flat floor lip.
        if r_x - l_x < 16 or y_cur < 5 or y_cur + 3 >= rh:
            return False
        ok = valid[y_cur, l_x:r_x] & valid[y_cur - 4, l_x:r_x]
        if int(ok.sum()) < 16:
            return False
        old_lip = gray[y_cur:y_cur + 3, l_x:r_x].mean(axis=0)[ok]
        old_above = gray[y_cur - 5:y_cur - 1, l_x:r_x].mean(axis=0)[ok]
        step = float(np.median(old_lip - old_above))
        luma = float(np.median(old_lip))
        return step >= lip_contrast and luma >= same_lip_luma

    out: list[LedgeCandidate] = []
    for side in sides:
        if side not in ("left", "right"):
            continue
        d = 1 if side == "right" else -1
        edge_anchor = cur_r if d > 0 else cur_l
        if d > 0:
            lx0 = max(x_player + 8, edge_anchor - 40)
            lx1 = min(w - margin, edge_anchor + scan_ahead)
        else:
            lx0 = max(margin, edge_anchor - scan_ahead)
            lx1 = min(x_player - 8, edge_anchor + 40)
        if lx1 - lx0 < min_landing:
            continue

        best_up: Optional[LedgeCandidate] = None
        for dy in range(-max_up, -int(cfg["min_step_px"]) + 1):
            yy = y_cur + dy
            if yy < 8 or yy + 20 >= rh:
                continue
            lm = lip_mask(yy, lx0, lx1)
            if int(lm.sum()) < min_votes:
                continue
            riser_ok = mat_v[yy + 4:min(rh, y_cur + 6), lx0:lx1].mean(axis=0) >= riser_min
            wall_ok = _not_tall_wall(gray, mat_v, yy, lx0, lx1, lip_floor_luma)
            if min_tex > 0.0:
                tex_ok = gx[yy + 4:max(yy + 5, y_cur + 4), lx0:lx1].mean(axis=0) >= min_tex
            else:
                tex_ok = True
            col_ok = lm & riser_ok & wall_ok & tex_ok
            if int(col_ok.sum()) < min_votes:
                continue
            run = _longest_run(col_ok, run_gap)
            if run is None or run[2] < min_votes:
                continue
            rl, rr = lx0 + run[0], lx0 + run[1] + 1
            raw_edge = rl if d > 0 else rr - 1
            step_x = _rollback_up_edge(mat_v, yy, y_cur, raw_edge, x_player, d, riser_min)
            dist = (step_x - x_player) * d
            if not (0 <= dist <= approach_max):
                continue
            land_l, land_r = (step_x, rr) if d > 0 else (rl, step_x + 1)
            land_w = land_r - land_l
            if land_w < min_landing:
                continue
            if run[2] / land_w < min_density or not _same_lip_ok(yy, land_l, land_r):
                continue
            chk_l, chk_r = (land_l + 8, land_r) if d > 0 else (land_l, land_r - 8)
            if _cur_lip_continues(chk_l, chk_r):
                continue
            # Check vertical air clearance on the player's side directly before the step face.
            if d > 0:
                ax0, ax1 = max(x_player + 6, step_x - 32), max(x_player + 6, step_x - 4)
            else:
                ax0, ax1 = min(x_player - 6, step_x + 4), min(x_player - 6, step_x + 32)
            if ax1 > ax0 and y_cur - 4 > yy + 4:
                air_ratio = float(mat_v[yy + 4:y_cur - 4, ax0:ax1].mean())
                if air_ratio > 0.45:
                    # Only reject when the region directly before step_x is genuinely solid wall.
                    if float((gray[yy + 4:y_cur - 4, ax0:ax1] >= max(40.0, lip_floor_luma * 0.68)).mean()) > 0.45:
                        continue
            connected = _floor_connected(mat_v, y_cur, x_player, step_x, cur_l, cur_r, floor_conn_min)
            if not connected:
                continue
            riser_slice = mat_v[yy + 4:min(rh, y_cur + 6), land_l:min(land_r, land_l + 48)]
            if d < 0:
                riser_slice = mat_v[yy + 4:min(rh, y_cur + 6), max(land_l, land_r - 48):land_r]
            riser_ratio = float(riser_slice.mean()) if riser_slice.size else 0.0
            if riser_ratio < riser_min:
                continue
            cand = LedgeCandidate(
                side=side, kind="up", step_x=int(step_x), landing_y=int(yy + roi_y0),
                landing_feet=int(yy + roi_y0 + lip_offset), dy=int(dy),
                landing_span=(int(land_l), int(land_r)), landing_width=int(land_w),
                distance=int(dist), riser_ratio=round(riser_ratio, 3),
                lip_coverage=int(run[2]), floor_connected=connected,
            )
            if best_up is None or (cand.lip_coverage, cand.landing_width) > (best_up.lip_coverage, best_up.landing_width):
                best_up = cand

        best_down: Optional[LedgeCandidate] = None
        for dy in range(int(cfg["min_step_px"]), max_down + 1):
            yy = y_cur + dy
            if yy < 8 or yy + 20 >= rh:
                continue
            # Restrict down-step landing strictly outside the player's current floor span.
            if d > 0:
                dx0 = max(lx0, cur_r - 8)
                dx1 = lx1
            else:
                dx0 = lx0
                dx1 = min(lx1, cur_l + 8)
            if dx1 - dx0 < min_landing:
                continue
            lm = lip_mask(yy, dx0, dx1)
            if int(lm.sum()) < min_votes:
                continue
            air_y0, air_y1 = min(rh - 1, y_cur + 2), max(min(rh, y_cur + 3), yy - 3)
            air_ok = mat_v[air_y0:air_y1, dx0:dx1].mean(axis=0) <= air_max if air_y1 > air_y0 else True
            if min_tex > 0.0:
                tex_ok = gx[yy + 4:min(rh, yy + 24), dx0:dx1].mean(axis=0) >= min_tex
            else:
                tex_ok = True
            col_ok = lm & air_ok & tex_ok
            if int(col_ok.sum()) < min_votes:
                continue
            run = _longest_run(col_ok, run_gap)
            if run is None or run[2] < min_votes:
                continue
            rl, rr = dx0 + run[0], dx0 + run[1] + 1
            raw_edge = rl if d > 0 else rr - 1
            step_x = _rollback_down_edge(mat_v, y_cur, yy, raw_edge, x_player, d, body_min, air_max)
            # Reject gaps/chasms between current platform edge and lower landing.
            gap_from_edge = (step_x - cur_r) if d > 0 else (cur_l - step_x)
            if gap_from_edge > max_edge_gap and not _floor_connected(
                    mat_v, y_cur, edge_anchor, step_x, cur_l, cur_r, floor_conn_min):
                continue
            dist = (step_x - x_player) * d
            if not (0 <= dist <= approach_max):
                continue
            land_l, land_r = (step_x, rr) if d > 0 else (rl, step_x + 1)
            land_w = land_r - land_l
            if land_w < min_landing:
                continue
            if run[2] / land_w < min_density or not _same_lip_ok(yy, land_l, land_r):
                continue
            # Require solid connecting drop riser face under the player's side of step_x.
            if d > 0:
                wx0, wx1 = max(0, step_x - 36), max(1, step_x)
            else:
                wx0, wx1 = min(w - 1, step_x), min(w, step_x + 36)
            wall = mat_v[min(rh - 1, y_cur + 4):min(rh, yy + 2), wx0:wx1]
            wall_ratio = float(wall.mean()) if wall.size else 0.0
            if wall_ratio < riser_min:
                continue
            cand = LedgeCandidate(
                side=side, kind="down", step_x=int(step_x), landing_y=int(yy + roi_y0),
                landing_feet=int(yy + roi_y0 + lip_offset), dy=int(dy),
                landing_span=(int(land_l), int(land_r)), landing_width=int(land_w),
                distance=int(dist), riser_ratio=round(wall_ratio, 3),
                lip_coverage=int(run[2]), floor_connected=True,
            )
            if best_down is None or (cand.lip_coverage, cand.landing_width) > (best_down.lip_coverage, best_down.landing_width):
                best_down = cand

        chosen = None
        if best_up and best_down:
            chosen = max((best_up, best_down), key=lambda c: (c.lip_coverage, -c.distance))
        else:
            chosen = best_up or best_down
        if chosen is not None:
            out.append(chosen)

    rc = cfg.get("bounded_rock_step")
    if bounded_rock_step and isinstance(rc, dict) and rc.get("enabled", False):
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        priors = _rock_prior_refs(roi, valid, hsv, cur_l, cur_r, x_player, feet_r,
                                  rock_cfg, int(rc["top_sat_min"]))
        if priors is not None:
            hmin, hmax, _, _, hue_ok = priors
            top_sat_min = int(rc["top_sat_min"])
            val_min = int(cfg["shadow_val_min"])
            min_lip_rock = float(rc["min_lip_rock_ratio"])
            by_side = {}
            for cand in out:
                if not _lip_matches_rock(hsv, valid, hue_ok, cand.landing_y - roi_y0,
                                         cand.landing_span[0], cand.landing_span[1],
                                         top_sat_min, val_min, min_lip_rock):
                    continue
                if _is_gentle_rock_slope(roi, valid, hsv, hue_ok, x_player, feet_r,
                                         cand, roi_y0, cfg, rc):
                    continue
                by_side[cand.side] = cand
            ordered: list[LedgeCandidate] = []
            for side in sides:
                if side not in ("left", "right"):
                    continue
                cand = by_side.get(side)
                if cand is None:
                    cand = _detect_bounded_rock_up(roi, roi_y0, valid, hsv, ref,
                                                   priors, rock_cfg, cfg, rc, side)
                if cand is not None:
                    ordered.append(cand)
            return ordered
    return out


def confirm_connected_small_step(
    frame: Optional[np.ndarray],
    ref: dict,
    old_feet_screen: int,
    new_feet_screen: int,
    ignore: Sequence[Sequence[int]],
    rock_cfg: Optional[dict],
    cfg: dict,
) -> bool:
    """Confirm that a small height change stays connected to the previous floor material."""
    if frame is None or getattr(frame, "ndim", 0) != 3 or not ref:
        return False
    h, w = frame.shape[:2]
    x_player = int(ref["x"])
    y_top = min(int(old_feet_screen), int(new_feet_screen))
    y_bot = max(int(old_feet_screen), int(new_feet_screen))
    if y_bot - y_top <= 0 or y_bot - y_top > int(cfg["same_layer_max_dy_px"]):
        return False
    roi_y0 = max(0, y_top - 16)
    roi_y1 = min(h, y_bot + 20)
    if roi_y1 - roi_y0 < 12:
        return False
    roi = frame[roi_y0:roi_y1]
    roi_ignore = [(l, t - roi_y0, r, b - roi_y0) for l, t, r, b in ignore if t < roi_y1 and b > roi_y0]
    valid = _valid_mask(roi.shape[0], w, roi_ignore)
    sl, sr = max(0, int(ref["left"])), min(w, int(ref["right"]))
    sx0, sx1 = max(sl, x_player - 180), min(sr, x_player + 180)
    seed_y = int(new_feet_screen) - roi_y0
    # Seed directly from the immediate slab below the new surface so sky under a
    # thin floating platform never becomes the reference material.
    seed_slice = roi[max(0, seed_y + 1):min(roi.shape[0], seed_y + 8), sx0:sx1]
    seed_valid = valid[max(0, seed_y + 1):min(roi.shape[0], seed_y + 8), sx0:sx1]
    if seed_valid.sum() < 40:
        return False
    ref_bgr = np.median(seed_slice[seed_valid], axis=0).astype(np.float32)
    if rock_cfg and rock_cfg.get("hue_min") is not None and rock_cfg.get("hue_max") is not None:
        hmin, hmax = int(rock_cfg["hue_min"]), int(rock_cfg["hue_max"])
        sat_min = int(rock_cfg["sat_min"])
        val_min = int(rock_cfg["val_min"])
        hs = cv2.cvtColor(seed_slice, cv2.COLOR_BGR2HSV)
        hue = hs[:, :, 0]
        hue_ok = ((hue >= hmin) & (hue <= hmax)) if hmin <= hmax else ((hue >= hmin) | (hue <= hmax))
        prior = seed_valid & hue_ok & (hs[:, :, 1] >= sat_min) & (hs[:, :, 2] >= val_min)
        if int(prior.sum()) >= 40:
            ref_bgr = np.median(seed_slice[prior], axis=0).astype(np.float32)
    ref_n2 = float(np.dot(ref_bgr, ref_bgr))
    if ref_n2 <= 1.0:
        return False
    px = roi.astype(np.float32)
    scale = np.clip((px @ ref_bgr) / ref_n2, float(cfg["shadow_scale"]), 1.35)
    diff = px - scale[..., None] * ref_bgr
    chroma = float(cfg["chroma_dist"])
    mat_v = (np.einsum("ijk,ijk->ij", diff, diff) <= chroma * chroma) & valid
    strip = mat_v[max(0, y_top - roi_y0 + 2):min(roi.shape[0], y_bot - roi_y0 + 16),
                  max(0, x_player - 40):min(w, x_player + 40)]
    return bool(strip.size and float(strip.mean()) >= float(cfg["riser_match_min"]))


class LedgeMover:
    """Bounded, two-frame-confirmed autonomous step-crossing for same-floor mode."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.attempts = 0
        self.successes = 0
        self.aborts = 0
        self.missed_lip = None
        self.blocked: dict[Tuple[str, str, int], float] = {}
        self.cooldown_until = float("-inf")
        self.reset_active()

    def reset_active(self) -> None:
        self.stage: Optional[str] = None
        self.side: Optional[str] = None
        self.kind: Optional[str] = None
        self.origin_feet: Optional[int] = None
        self.dest_feet: Optional[int] = None
        self.step_x_world: Optional[int] = None
        self.landing_world: Optional[Tuple[int, int]] = None
        self.hop_sent_at = float("-inf")
        self.hop_until = float("-inf")
        self.stable_level: Optional[int] = None
        self.stable_count = 0
        self._clear_pending()
        self.small_level: Optional[int] = None
        self.small_votes = 0

    def reset(self) -> None:
        self.missed_lip = None
        self.blocked.clear()
        self.cooldown_until = float("-inf")
        self.reset_active()

    @property
    def active(self) -> bool:
        return self.stage == "wait"

    def stats(self) -> dict:
        return dict(attempts=self.attempts, successes=self.successes, aborts=self.aborts)

    def _bucket(self, world_feet: int) -> int:
        return int(round(world_feet / 16.0))

    def _stable(self, level: int) -> bool:
        if self.stable_level is not None and abs(level - self.stable_level) <= int(self.cfg["match_tol_y"]):
            self.stable_count += 1
        else:
            self.stable_level = level
            self.stable_count = 1
        return self.stable_count >= int(self.cfg["stable_frames"])

    def _clear_pending(self) -> None:
        self.pending = None
        self.pending_votes = 0
        self.approach_sig: Optional[Tuple[str, str, int, int]] = None
        self.approach_started_at = float("-inf")
        self.approach_progress_at = float("-inf")
        self.approach_best_dist: Optional[int] = None
        self.approach_exec_count = 0
        self.approach_hold_sec = 0.0
        self.approach_reject_count = 0
        self.approach_last_reject: Optional[str] = None
        self.approach_exec_progress_at = float("-inf")
        self.approach_exec_best_dist: Optional[int] = None
        self.approach_exec_turn_side: Optional[str] = None
        self.approach_turned_side: Optional[str] = None
        self.approach_last_hold_ms: Optional[float] = None
        self.approach_last_press_at: Optional[float] = None
        self.approach_last_release_at: Optional[float] = None
        self._approach_abort_reason: Optional[str] = None

    def approach_stats(self) -> dict:
        return dict(
            exec_count=self.approach_exec_count,
            no_progress_hold_ms=round(self.approach_hold_sec*1000, 1),
            reject_count=self.approach_reject_count,
            last_reject=self.approach_last_reject,
            last_hold_ms=self.approach_last_hold_ms,
            last_press_at=self.approach_last_press_at,
            last_release_at=self.approach_last_release_at,
        )

    def record_approach_feedback(
        self,
        item,
        status: str,
        reason: Optional[str],
        event_at: float,
        release_at: Optional[float],
        hold_sec: float,
    ) -> bool:
        """Apply executor feedback for the active approach sig; ignore stale receipts."""
        if (
            self.approach_sig is None
            or item.sig is None
            or not self._same_sig(self.approach_sig, item.sig)
            or item.captured < self.approach_started_at
        ):
            return False
        if status == "sent":
            self.approach_exec_count += 1
            self.approach_hold_sec += max(0., hold_sec)
            self.approach_last_hold_ms = round(max(0.0, float(hold_sec)) * 1000, 1)
            self.approach_last_press_at = float(event_at)
            self.approach_last_release_at = float(release_at) if release_at is not None else float(event_at)
            if self.approach_exec_progress_at == float("-inf"):
                self.approach_exec_progress_at = float(event_at)
                if item.distance is not None:
                    self.approach_exec_best_dist = int(item.distance)
            if item.need_turn and self.approach_turned_side != item.side:
                self.approach_exec_turn_side = item.side
            return True
        if status == "aborted":
            self.approach_reject_count += 1
            self.approach_last_reject = reason
            return True
        return False

    def _same_sig(self, a: Optional[Tuple[str, str, int, int]], b: Tuple[str, str, int, int]) -> bool:
        return (a is not None
                and a[0] == b[0] and a[1] == b[1]
                and abs(a[2] - b[2]) <= int(self.cfg["match_tol_x"])
                and abs(a[3] - b[3]) <= int(self.cfg["match_tol_y"]))

    def _undo_edge_reached(self, pipe, row: dict, side: str) -> None:
        if row.get("edge_reached") != side:
            return
        row.pop("edge_reached", None)
        pipe.search.visited.discard(side)
        pipe.search.rest_until = None

    def _hold_approach_direction(self, pipe, row: dict, side: str) -> None:
        """Patrol ran first. A freshly confirmed approach takes precedence over its edge turn."""
        pipe.search.direction = side
        pipe.search.edge_frames = 0
        self._undo_edge_reached(pipe, row, side)

    def _approach_stalled(
        self,
        pipe,
        sig: Tuple[str, str, int, int],
        distance: int,
        at: float,
        *,
        feedback_enabled: bool = False,
        facing: Optional[str] = None,
    ) -> bool:
        if not self._same_sig(self.approach_sig, sig):
            self.approach_sig = sig
            self.approach_started_at = at
            self.approach_progress_at = at
            self.approach_best_dist = distance
            self.approach_exec_count = 0
            self.approach_hold_sec = 0.
            self.approach_reject_count = 0
            self.approach_last_reject = None
            self.approach_exec_progress_at = float("-inf")
            self.approach_exec_best_dist = None
            self.approach_exec_turn_side = None
            self.approach_turned_side = sig[1] if facing == sig[1] else None
            self.approach_last_hold_ms = None
            self.approach_last_press_at = None
            self.approach_last_release_at = None
            self._approach_abort_reason = None
            return False
        min_prog = max(1, int(pipe.search.options["min_progress_px"]))
        if not feedback_enabled:
            if self.approach_best_dist is None or distance <= self.approach_best_dist - min_prog:
                self.approach_best_dist = distance
                self.approach_progress_at = at
            if at - self.approach_progress_at >= float(self.cfg["fail_detect_sec"]):
                self._approach_abort_reason = "approach_no_progress"
                return True
            if at - self.approach_started_at >= float(self.cfg["hop_timeout_sec"]):
                self._approach_abort_reason = "approach_wait_timeout"
                return True
            return False

        # With executor feedback, only genuinely executed pulses start/advance no-progress checks.
        if self.approach_exec_count > 0:
            if self.approach_exec_turn_side is not None and facing == self.approach_exec_turn_side:
                self.approach_exec_turn_side = None
                self.approach_exec_best_dist = distance
                self.approach_exec_progress_at = at
                self.approach_hold_sec = 0.
            elif self.approach_exec_best_dist is None or distance <= self.approach_exec_best_dist - min_prog:
                self.approach_exec_best_dist = distance
                self.approach_exec_progress_at = at
                self.approach_hold_sec = 0.
        if facing == sig[1]:
            self.approach_turned_side = sig[1]
        # One pulse followed by a string of rejected commands is scheduling
        # starvation, not evidence that a wall blocked the character.
        if (self.approach_hold_sec >= float(self.cfg["approach_pulse_sec"]) * int(self.cfg["confirm_frames"]) - 1e-6
                and at - self.approach_exec_progress_at >= float(self.cfg["fail_detect_sec"])):
            self._approach_abort_reason = "approach_no_progress"
            return True
        if at - self.approach_started_at >= float(self.cfg["hop_timeout_sec"]):
            self._approach_abort_reason = "approach_wait_timeout"
            return True
        return False

    def try_same_layer(self, pipe, route, row: dict, frame, ignore, rock_cfg) -> bool:
        """Accept a visually connected small step without faulting patrol."""
        ref = row.get("platform")
        if (route.home is None or not ref or row.get("position") is None
                or row.get("facing") not in ("left", "right")
                or row.get("ramp") or row.get("head_only")
                or row.get("camera", {}).get("view") not in ("stable", "shift")):
            self.small_level = None
            self.small_votes = 0
            return False
        dx, dy = pipe.scene.offset
        level = int(ref["feet"] - dy)
        slop = int(pipe.search.options["floor_slop_px"])
        diff = abs(level - route.home)
        if diff <= slop or diff > int(self.cfg["same_layer_max_dy_px"]):
            self.small_level = None
            self.small_votes = 0
            return False
        if self.small_level is not None and abs(level - self.small_level) <= 6:
            self.small_votes += 1
        else:
            self.small_level = level
            self.small_votes = 1
        if self.small_votes < int(self.cfg["stable_frames"]):
            return False
        if not confirm_connected_small_step(frame, ref, int(route.home + dy), int(ref["feet"]),
                                            ignore, rock_cfg, self.cfg):
            return False
        route.home = pipe.search.level = level
        row["ledge_same_layer"] = True
        self.small_level = None
        self.small_votes = 0
        return True

    def step_active(self, pipe, route, row: dict, at: float) -> None:
        """Wait for landing confirmation without issuing any second jump."""
        if pipe.scene.pending_since is not None:
            self.stable_count = 0
            row.update(command("pause", "camera_recovery"), travel=True, phase="ledge")
            return
        ref = row.get("platform")
        dx, dy = pipe.scene.offset
        location = getattr(getattr(pipe.scene, "support", None), "location", None)
        if location and location["status"] != "ok":
            ref = None
        level = int(ref["feet"] - dy) if ref and row.get("position") is not None else None
        slop = int(pipe.search.options["floor_slop_px"])
        land_tol = max(slop, int(self.cfg["match_tol_y"]) * 2)
        key = (self.kind, self.side, self._bucket(self.origin_feet))

        if row.get("facing") == "back":
            self.aborts += 1
            self.blocked[key] = at + float(self.cfg["retry_sec"])
            self.reset_active()
            route.phase = "combat"
            row.update(command("pause", "ledge_caught_rope"), travel=False, phase="combat")
            return

        if at >= self.hop_until:
            self.aborts += 1
            self.blocked[key] = at + float(self.cfg["retry_sec"])
            if level is not None and row.get("facing") in ("left", "right") and self._stable(level):
                self.reset_active()
                route._adopt(pipe, row, at, "ledge_timeout_adopted")
                return
            self.reset_active()
            route.phase = "combat"
            row.update(command("pause", "ledge_timeout"), travel=False, phase="combat")
            return

        row.update(
            command("pause", "await_ledge"),
            travel=True,
            phase="ledge",
            valid_until=self.hop_until,
            ledge_kind=self.kind,
            ledge_dest=self.dest_feet,
        )
        if level is None or row.get("facing") not in ("left", "right"):
            self.stable_count = 0
            return
        if abs(level - self.dest_feet) <= land_tol and abs(level - self.origin_feet) > slop // 2:
            # A vertical jump at the wall can mimic the new height. Verify the
            # body crossed the lip in world coordinates before counting a landing.
            x = ref["x"] - dx
            if not (self.landing_world[0] <= x < self.landing_world[1]):
                self.stable_count = 0
                return
            if self._stable(level):
                side = self.side
                self.missed_lip = None
                self.successes += 1
                self.cooldown_until = at + float(self.cfg["cooldown_sec"])
                self.reset_active()
                route._adopt(pipe, row, at, "ledge_landed")
                pipe.search.direction = side
                row["ledge_stats"] = self.stats()
            return
        if abs(level - self.origin_feet) <= slop:
            self.stable_count = 0
            if at - self.hop_sent_at >= float(self.cfg["fail_detect_sec"]):
                self.aborts += 1
                self.blocked[key] = at + float(self.cfg["retry_sec"])
                self.missed_lip = (self.kind, self.side, self.step_x_world, self.dest_feet-self.origin_feet)
                self.reset_active()
                route.phase = "combat"
                row.update(command("pause", "ledge_no_cross"), travel=False, phase="combat",
                           ledge_stats=self.stats())
            return
        if self._stable(level):
            self.aborts += 1
            self.blocked[key] = at + float(self.cfg["retry_sec"])
            self.reset_active()
            route._adopt(pipe, row, at, "ledge_unexpected_landing")
            row["ledge_stats"] = self.stats()

    def _eligible_idle_row(self, pipe, route, row: dict, at: float) -> bool:
        if (pipe.floor_strategy != "same" or route.phase != "combat"
                or pipe.stop_reason or pipe.warning.waiting or pipe.scene.pending_since is not None
                or getattr(pipe, "rebuilding", False)):
            return False
        if (row.get("supply") or row.get("hungry") or row.get("travel")
                or row.get("head_only") or row.get("camera_rebuilding")
                or row.get("camera", {}).get("view") not in ("stable", "shift")):
            return False
        if at < self.cooldown_until:
            return False
        ref = row.get("platform")
        if (not ref or row.get("position") is None or row.get("facing") not in ("left", "right")
                or not ref["left"] < ref["x"] < ref["right"]):
            return False
        action, reason = row.get("action"), row.get("reason")
        if action == "pause" and reason in _IDLE_STUCK_REASONS:
            return True
        if action in ("left", "right") and reason == "explore":
            return True
        if action == "wait" and reason in _IDLE_WAIT_REASONS:
            return row.get("patrol_mode") != "idle"
        return False

    def _candidate_sides(self, pipe, row: dict) -> Tuple[str, ...]:
        ref = row["platform"]
        probe_px = max(int(self.cfg["edge_probe_px"]), int(getattr(pipe.search, "buffer", 0)))
        rooms = {"left": ref["x"] - ref["left"], "right": ref["right"] - ref["x"]}
        action, reason = row.get("action"), row.get("reason")
        if action in ("left", "right") and reason == "explore":
            return (action,) if rooms[action] <= probe_px else ()
        pref = getattr(pipe.search, "direction", None)
        sides = []
        if self.pending is not None and self.pending[1] in rooms and rooms[self.pending[1]] <= probe_px:
            sides.append(self.pending[1])
        if pref in ("left", "right") and pref not in sides and rooms[pref] <= probe_px:
            sides.append(pref)
        for s in ("right", "left"):
            if s not in sides and rooms[s] <= probe_px:
                sides.append(s)
        return tuple(sides)

    def step_idle(self, pipe, route, row: dict, frame, at: float, ignore, rock_cfg) -> bool:
        """Inspect for connected steps when idle or stuck near a boundary."""
        if not self._eligible_idle_row(pipe, route, row, at):
            self._clear_pending()
            return False
        ref = row["platform"]
        dx, dy = pipe.scene.offset
        feet_world = int(ref["feet"] - dy)
        slop = int(pipe.search.options["floor_slop_px"])
        if route.home is not None and abs(feet_world - route.home) > max(10, slop // 2):
            self._clear_pending()
            return False
        sides = self._candidate_sides(pipe, row)
        limits = row.get("patrol_bounds")
        if limits is not None:
            # Finish confirming an interior step even when the horizontal sweep
            # just reversed at the apparent end of the local support.
            allowed = limits["allowed"]
            if self.pending and self.pending[1] in allowed:
                pending = self.pending[1]
                room = abs(ref["x"] - ref[pending])
                if room <= self.cfg["edge_probe_px"]:
                    sides = (pending,) + tuple(s for s in sides if s != pending)
            sides = tuple(s for s in sides if s in allowed)
        if not sides:
            self._clear_pending()
            return False

        self.blocked = {k: until for k, until in self.blocked.items() if until > at}
        origin_feet = int(route.home if route.home is not None else feet_world)
        support = getattr(pipe.scene, "support", None)
        bounded_rock = bool(
            limits is not None
            and isinstance(self.cfg.get("bounded_rock_step"), dict)
            and self.cfg["bounded_rock_step"].get("enabled", False)
        )
        if hasattr(support, "candidates"):
            cands = support.candidates(ref, sides, self.cfg, frame.shape[1])
        else:
            cands = detect_ledges(frame, ref, ignore, rock_cfg, self.cfg, sides=sides,
                                  bounded_rock_step=bounded_rock)
        cands = [c for c in cands if (c.kind, c.side, self._bucket(origin_feet)) not in self.blocked]
        if not cands:
            self._clear_pending()
            return False

        if limits is not None:
            cands = [c for c in cands if pipe.patrol_bounds.can_land(row, c, self.cfg["min_landing_px"])]
            if not cands:
                self._clear_pending()
                row["patrol_ledge_rejected"] = "landing_outside"
                return False
        cand = cands[0]
        row["ledge_candidate"] = dict(
            side=cand.side, kind=cand.kind, step_x=cand.step_x, dy=cand.dy,
            landing=list(cand.landing_span), distance=cand.distance, riser=cand.riser_ratio,
        )
        sig = (cand.kind, cand.side, int(cand.step_x - dx), int(cand.dy))
        if self._same_sig(self.pending, sig):
            self.pending_votes += 1
        else:
            self._clear_pending()
            self.pending = sig
            self.pending_votes = 1

        if self.pending_votes < int(self.cfg["confirm_frames"]):
            return False

        takeoff_max = int(self.cfg["up_takeoff_max_px"] if cand.kind == "up" else self.cfg["down_takeoff_max_px"])
        if (cand.kind == "up" and -cand.dy > self.cfg["same_layer_max_dy_px"]
                and (hasattr(support, "candidates") or self._same_sig(self.missed_lip, sig))):
            takeoff_max = self.cfg.get("tall_up_takeoff_px", takeoff_max)
        if cand.takeoff_max_px is not None:
            takeoff_max = min(takeoff_max, int(cand.takeoff_max_px))
        row["ledge_candidate"]["takeoff_max"] = takeoff_max
        need_approach = cand.distance > takeoff_max
        need_turn = row["facing"] != cand.side
        if need_approach or need_turn:
            feedback = getattr(route, "ledge_feedback", None)
            feedback_enabled = feedback is not None and getattr(feedback, "events", None) is not None
            if self._approach_stalled(
                pipe, sig, cand.distance, at,
                feedback_enabled=feedback_enabled,
                facing=row["facing"],
            ):
                row["ledge_approach_abort"] = self._approach_abort_reason or "approach_wait_timeout"
                row["ledge_approach_stats"] = self.approach_stats()
                self._clear_pending()
                if feedback is not None:
                    feedback.clear_approaches()
                self.blocked[(cand.kind, cand.side, self._bucket(origin_feet))] = at + float(self.cfg["retry_sec"])
                return False
            # Move safely closer (or turn to face the ledge) via a single bounded pulse.
            self._hold_approach_direction(pipe, row, cand.side)
            row.update(
                command(cand.side, "ledge_approach", cand.side),
                travel=True,
                valid_until=min(route.deadline, at + float(pipe.policy.cfg.grace)),
                ledge_kind=cand.kind,
                ledge_dest=int(cand.landing_feet - dy),
                ledge_step_x=int(cand.step_x - dx),
                ledge_sig=list(sig),
                ledge_distance=int(cand.distance),
                ledge_need_turn=bool(need_turn),
            )
            return True

        # Confirmed connected step within takeoff reach with sufficient landing braking room.
        self._clear_pending()
        self._undo_edge_reached(pipe, row, cand.side)
        self.stage = "wait"
        self.side = cand.side
        self.kind = cand.kind
        self.origin_feet = origin_feet
        self.dest_feet = int(cand.landing_feet - dy)
        self.step_x_world = int(cand.step_x - dx)
        self.landing_world = (int(cand.landing_span[0] - dx), int(cand.landing_span[1] - dx))
        self.hop_sent_at = at
        self.hop_until = min(route.deadline, at + float(self.cfg["hop_timeout_sec"]))
        self.stable_level = None
        self.stable_count = 0
        self.attempts += 1
        route.phase = "ledge"
        pipe.search.reset()
        reason = "ledge_hop_up" if cand.kind == "up" else "ledge_hop_down"
        row.update(
            command(cand.side, reason, cand.side),
            travel=True,
            phase="ledge",
            valid_until=min(route.deadline, at + float(pipe.policy.cfg.grace)),
            ledge_kind=cand.kind,
            ledge_dest=self.dest_feet,
            ledge_step_x=self.step_x_world,
            ledge_landing=list(self.landing_world),
            ledge_stats=self.stats(),
        )
        return True
