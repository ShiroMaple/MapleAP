"""Detect a continuous walkable steep slope connecting left and right flat spans."""
from dataclasses import dataclass
import math
from typing import Optional, Tuple

import cv2
import numpy as np


_INT_FIELDS = (
    "contrast",
    "seed_radius",
    "seed_band",
    "seed_tol",
    "seed_votes",
    "surface_rows",
    "body_depth",
    "step_y",
    "max_gap",
    "slope_window",
    "flat_tol",
    "min_flat_px",
    "min_rise",
    "max_rise",
    "max_reverse",
)
_FLOAT_FIELDS = (
    "min_color_norm_sq",
    "body_lum_tol",
    "chroma_dist",
    "shadow_scale",
    "max_scale",
    "surface_dist",
    "min_slope",
    "max_slope",
    "flat_slope",
    "min_r2",
)


@dataclass(frozen=True)
class SteepGradeSettings:
    contrast: int
    seed_radius: int
    seed_band: int
    seed_tol: int
    seed_votes: int
    surface_rows: int
    body_depth: int
    min_color_norm_sq: float
    body_lum_tol: float
    chroma_dist: float
    shadow_scale: float
    max_scale: float
    surface_dist: float
    step_y: int
    max_gap: int
    slope_window: int
    min_slope: float
    max_slope: float
    flat_slope: float
    flat_tol: int
    min_flat_px: int
    min_rise: int
    max_rise: int
    max_reverse: int
    min_r2: float

    def __post_init__(self):
        for name in _INT_FIELDS:
            if type(getattr(self, name)) is not int:
                raise ValueError(f"Invalid steep_grade setting {name}")
        for name in _FLOAT_FIELDS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Invalid steep_grade setting {name}")
        if (not 1 <= self.contrast <= 255
                or self.seed_radius < 4
                or self.seed_band < 2
                or self.seed_tol < 0
                or not 3 <= self.seed_votes <= 2 * self.seed_radius + 1
                or self.surface_rows < 1
                or self.body_depth < self.surface_rows + 1
                or self.min_color_norm_sq <= 0
                or self.body_lum_tol < 0
                or self.chroma_dist <= 0
                or not 0 < self.shadow_scale <= 1.0
                or self.max_scale < 1.0
                or self.surface_dist <= 0
                or self.step_y < 1
                or self.max_gap < 0
                or self.slope_window < 4
                or not 0 < self.min_slope <= self.max_slope <= 2.5
                or not 0 < self.flat_slope < self.min_slope
                or self.flat_tol < 1
                or self.min_flat_px < 8
                or self.min_rise < 4
                or self.max_rise < self.min_rise
                or self.max_reverse < 0
                or not 0 < self.min_r2 <= 1.0):
            raise ValueError("Invalid steep_grade settings")


def _parse_settings(options) -> SteepGradeSettings:
    if isinstance(options, SteepGradeSettings):
        return options
    if not isinstance(options, dict):
        raise ValueError("steep_grade options must be a mapping or SteepGradeSettings")
    return SteepGradeSettings(**options)


def _normalize_ignore(ignore):
    if not ignore:
        return ()
    return tuple((int(l), int(t), int(r), int(b)) for l, t, r, b in ignore)


def _is_masked(masks, cx: int, cy: int, top_pad: int, bot_pad: int) -> bool:
    for l, t, r, b in masks:
        if l <= cx < r and t <= cy + bot_pad and b > cy - top_pad:
            return True
    return False


def _color_match_mask(px: np.ndarray, ref: np.ndarray, ref_n2: float, cfg: SteepGradeSettings) -> np.ndarray:
    # Separate planes avoid temporary H x W x 3 arrays in the hot path.
    b, g, r = cv2.split(px)
    if ref_n2 >= cfg.min_color_norm_sq:
        scale = np.clip((b*ref[0] + g*ref[1] + r*ref[2]) / ref_n2, cfg.shadow_scale, cfg.max_scale)
        limit = cfg.chroma_dist
    else:
        scale, limit = 1., cfg.surface_dist
    return ((b-scale*ref[0])**2 + (g-scale*ref[1])**2 + (r-scale*ref[2])**2) <= limit**2


def _find_seed(image: np.ndarray, x: int, feet: int, masks, cfg: SteepGradeSettings):
    """Learn surface rim/body appearance near (x, feet), supporting flat and mid-slope stances."""
    h, w = image.shape[:2]
    x0 = max(0, x - cfg.seed_radius)
    x1 = min(w, x + cfg.seed_radius + 1)
    # Allow a wider vertical window so a mid-slope stance sees diagonal surface columns.
    slope_pad = int(math.ceil(cfg.seed_radius * min(cfg.max_slope, 1.0)))
    y_pad = cfg.seed_band + slope_pad
    y0 = max(2, feet - y_pad)
    y1 = min(h - cfg.surface_rows - 1, feet + y_pad + 1)
    if x1 - x0 < cfg.seed_votes or y1 <= y0:
        return None

    roi_i16 = image[y0 - 2:y1 + cfg.surface_rows, x0:x1].astype(np.int16)
    # Contrast directly above each candidate top-edge row y in [y0, y1).
    rim0 = roi_i16[2:2 + (y1 - y0)]
    above1 = roi_i16[1:1 + (y1 - y0)]
    above2 = roi_i16[0:y1 - y0]
    step = np.maximum(np.abs(rim0 - above1).max(axis=2), np.abs(rim0 - above2).max(axis=2))
    cand = step >= cfg.contrast

    # Zero out ignore rectangles overlapping the candidate edge row.
    for l, t, r, b in masks:
        cl0, cl1 = max(l, x0) - x0, min(r, x1) - x0
        ct0, ct1 = max(t, y0) - y0, min(b, y1) - y0
        if cl0 < cl1 and ct0 < ct1:
            cand[ct0:ct1, cl0:cl1] = False

    ys, xs = np.nonzero(cand)
    if len(xs) < cfg.seed_votes:
        return None
    abs_xs = xs + x0
    abs_ys = ys + y0

    # Test horizontal (flat) first, then tilted hypotheses for mid-slope stances.
    step_s = 0.25
    slopes = [0.0]
    s = step_s
    while s <= cfg.max_slope + 1e-6:
        slopes.extend((s, -s))
        s += step_s

    best_score = None
    best_entry = None
    slope_candidates = []
    rel_xs = abs_xs - x
    lo_p = feet - cfg.seed_band
    hi_p = feet + cfg.seed_band

    for slope in slopes:
        proj = abs_ys - slope * rel_xs
        keep = (proj >= lo_p - cfg.seed_tol) & (proj <= hi_p + cfg.seed_tol)
        if not np.any(keep):
            continue
        p_vals = np.rint(proj[keep]).astype(np.int32)
        p_xs = abs_xs[keep]
        # Vote once per source column for every candidate intercept at once.
        votes = np.zeros((hi_p-lo_p+1+2*cfg.seed_tol, x1-x0), np.uint8)
        votes[p_vals-lo_p+cfg.seed_tol, p_xs-x0] = 1
        votes = cv2.dilate(votes, np.ones((2*cfg.seed_tol+1, 1), np.uint8))
        for k, count in enumerate(votes.sum(axis=1)[cfg.seed_tol:cfg.seed_tol+hi_p-lo_p+1]):
            n_cols = int(count)
            intercept = lo_p+k
            if n_cols < cfg.seed_votes:
                continue
            # Slight preference for horizontal seed and closeness to reported feet.
            score = (n_cols, -abs(slope) * 0.5, -abs(intercept - feet))
            entry = (n_cols, intercept, slope, proj)
            slope_candidates.append(entry)
            if best_score is None or score > best_score:
                best_score = score
                best_entry = entry

    if best_entry is None:
        return None

    # Among lines sharing the winning slope direction and near-full support, keep
    # high-contrast intercepts and pick the uppermost one (separates a true top rim
    # from a dark bevel underside).
    best_cols, best_y0, best_slope, best_proj = best_entry
    min_same_cols = max(cfg.seed_votes, int(best_cols * 0.90))
    if best_slope == 0.0:
        same_slope = [c for c in slope_candidates if c[2] == 0.0 and c[0] >= min_same_cols]
    else:
        same_slope = [
            c for c in slope_candidates
            if c[2] * best_slope > 0 and c[0] >= min_same_cols
        ]
    if len(same_slope) > 1:
        scored = []
        for entry in same_slope:
            nc, ic, _sl, proj = entry
            m = np.abs(proj - ic) <= cfg.seed_tol
            rim_med = np.median(image[abs_ys[m], abs_xs[m]], axis=0)
            abv_med = np.median(image[np.maximum(0, abs_ys[m] - 2), abs_xs[m]], axis=0)
            ct = float(np.abs(rim_med - abv_med).max())
            scored.append((ct, entry))
        max_ct = max(ct for ct, _ in scored)
        strong = [entry for ct, entry in scored if ct >= max(float(cfg.contrast), 0.55 * max_ct)]
        if strong:
            best_cols, best_y0, best_slope, best_proj = min(strong, key=lambda e: (e[1], -e[0]))
        else:
            best_cols, best_y0, best_slope, best_proj = max(scored, key=lambda item: (item[0], -item[1][1]))[1]

    # Pick one edge pixel per column near the winning line, preferring the strongest edge.
    full_mask = np.abs(best_proj - best_y0) <= cfg.seed_tol
    ixs = abs_xs[full_mask]
    iys = abs_ys[full_mask]
    istr = step[ys[full_mask], xs[full_mask]]
    order = np.lexsort((-istr, ixs))
    first = order[np.r_[True, np.diff(ixs[order]) != 0]]
    sel_xs = ixs[first]
    sel_ys = iys[first]
    if len(sel_xs) < cfg.seed_votes:
        return None

    # Sample rim rows just below the top edge; reject outlier occluders (player boots, mobs, props).
    rim_offsets = np.arange(0, cfg.surface_rows)
    rim_ys = np.clip(sel_ys[:, None] + rim_offsets[None, :], 0, h - 1)
    rim_samples = np.median(image[rim_ys, sel_xs[:, None]], axis=1).astype(np.float32)
    ref_rim = np.median(rim_samples, axis=0)
    ref_n2 = float(ref_rim @ ref_rim)
    rim_keep = _color_match_mask(rim_samples[:, None, :], ref_rim, ref_n2, cfg)[:, 0]
    sel_xs = sel_xs[rim_keep]
    sel_ys = sel_ys[rim_keep]
    if len(sel_xs) < cfg.seed_votes:
        return None

    # Re-estimate robust reference colors from surviving inliers.
    rim_ys = np.clip(sel_ys[:, None] + rim_offsets[None, :], 0, h - 1)
    ref_rim = np.median(image[rim_ys, sel_xs[:, None]].reshape(-1, 3), axis=0).astype(np.float32)
    ref_n2 = float(ref_rim @ ref_rim)

    body_start = min(cfg.surface_rows + 1, cfg.body_depth - 1)
    body_end = min(h, int(sel_ys.max()) + cfg.body_depth + 1)
    body_rows = np.arange(body_start, cfg.body_depth)
    if body_rows.size == 0:
        body_rows = np.array([cfg.surface_rows], dtype=np.int32)
    b_ys = np.clip(sel_ys[:, None] + body_rows[None, :], 0, h - 1)
    b_px = image[b_ys, sel_xs[:, None]].astype(np.float32)
    b_lum = b_px.mean(axis=2)
    # Dark lip-over-body platforms have a darker rock interior below a bright rim bevel.
    ref_rim_lum = float(ref_rim.mean())
    ref_body_min_lum = float(np.median(b_lum.min(axis=1)))
    is_lip_over_dark = (ref_rim_lum - ref_body_min_lum) >= cfg.contrast
    ref_body = np.median(b_px[:, min(body_rows.size - 1, 1), :], axis=0).astype(np.float32)
    ref_body_n2 = float(ref_body @ ref_body)

    # Re-center the line vertically onto the median rim pixel so a boot/shoe
    # highlight at x cannot pull the starting trace height off the real floor.
    raw_line = best_y0 + best_slope * (sel_xs - x)
    line_offset = float(np.median(sel_ys - raw_line))
    line_ys = raw_line + line_offset
    on_line = np.abs(sel_ys - line_ys) <= 1.5
    if np.any(on_line):
        cand_xs = sel_xs[on_line]
        cand_ys = sel_ys[on_line]
        pick = int(np.argmin(np.abs(cand_xs - x)))
        seed_x = int(cand_xs[pick])
        seed_y = int(cand_ys[pick])
    else:
        seed_idx = int(np.argmin(np.abs(sel_xs - x)))
        seed_x = int(sel_xs[seed_idx])
        seed_y = int(round(float(line_ys[seed_idx])))
    if _is_masked(masks, x, seed_y, cfg.step_y, cfg.surface_rows):
        return None
    if abs(seed_x - x) > max(cfg.max_gap * 3, 20):
        return None
    if body_end <= 0:
        return None
    return seed_x, seed_y, best_slope, ref_rim, ref_n2, ref_body, ref_body_n2, ref_body_min_lum, is_lip_over_dark


def _build_surface_mask(
    image: np.ndarray,
    seed_y: int,
    ref_rim: np.ndarray,
    ref_n2: float,
    ref_body: np.ndarray,
    ref_body_n2: float,
    ref_body_min_lum: float,
    is_lip_over_dark: bool,
    cfg: SteepGradeSettings,
):
    """Build a vectorized per-pixel mask of valid top-edge rim pixels in a bounded vertical strip."""
    h = image.shape[0]
    strip_top = max(2, seed_y - cfg.max_rise - cfg.step_y - 2)
    strip_bot = min(h - cfg.body_depth, seed_y + cfg.max_rise + cfg.step_y + 2)
    if strip_bot <= strip_top + 2:
        return strip_top, None

    # Fetch padding above (2px) and below (body_depth) once.
    ext = image[strip_top - 2:strip_bot + cfg.body_depth]
    # Absolute differences of two uint8 pixels are exact in uint8. Keep the
    # padded strip compact and only convert edge candidates to float.
    pixels = ext if ext.dtype == np.uint8 else ext.astype(np.float32, copy=False)
    n = strip_bot - strip_top

    rim_px = pixels[2:2 + n]
    above1 = pixels[1:1 + n]
    above2 = pixels[0:n]
    delta = cv2.max(cv2.absdiff(rim_px, above1), cv2.absdiff(rim_px, above2))
    edge_ok = cv2.inRange(delta, (0,)*3, (cfg.contrast-1,)*3) == 0
    # The final mask is the intersection of three independent tests. Neither
    # color test can restore an absent edge. Keep the same full-frame indices.
    mask = edge_ok.ravel()
    candidates = np.flatnonzero(mask)
    if not candidates.size:
        return strip_top, edge_ok
    colors = rim_px.reshape(-1, 3)[candidates].astype(np.float32, copy=False)
    rim_ok = _color_match_mask(colors[:, None, :], ref_rim, ref_n2, cfg).ravel()
    mask[candidates] = rim_ok

    if is_lip_over_dark:
        # Bright textured rim over dark rock body: require dark pixels within body window below edge.
        lum_u8 = cv2.transform(ext, np.full((1, 3), 1/3, np.float32))
        b0 = 2 + min(cfg.surface_rows + 1, cfg.body_depth - 1)
        b_len = max(1, cfg.body_depth - min(cfg.surface_rows + 1, cfg.body_depth - 1))
        body_slice = lum_u8[b0:b0 + n + b_len - 1]
        kernel = np.ones((b_len, 1), dtype=np.uint8)
        min_body_lum = cv2.erode(body_slice, kernel, anchor=(0, 0))[:n]
        body_ok = min_body_lum <= ref_body_min_lum + cfg.body_lum_tol
        edge_ok &= body_ok
    else:
        # Uniform or low-contrast body: verify material directly below the rim matches ref_body.
        b_off = 2 + min(cfg.surface_rows, max(1, cfg.body_depth - 1))
        candidates = candidates[rim_ok]
        if candidates.size:
            body = pixels[b_off:b_off + n].reshape(-1, 3)[candidates].astype(np.float32, copy=False)
            mask[candidates] = _color_match_mask(body[:, None, :], ref_body, ref_body_n2, cfg).ravel()

    return strip_top, edge_ok


def _trace_side(
    valid_mask: np.ndarray,
    strip_top: int,
    seed_x: int,
    seed_y: int,
    init_slope: float,
    side: int,
    masks,
    cfg: SteepGradeSettings,
):
    """Trace a contiguous walkable top edge toward `side` (-1 left, +1 right)."""
    h_s, w = valid_mask.shape
    min_y = max(strip_top, seed_y - cfg.max_rise)
    max_y = min(strip_top + h_s - 1, seed_y + cfg.max_rise)

    pts = [(seed_x, seed_y)]
    cur_y = float(seed_y)
    gap = 0
    cx = seed_x + side
    win = cfg.slope_window
    recent = [(seed_x, float(seed_y))]

    while 0 <= cx < w:
        iy = int(round(cur_y))
        if _is_masked(masks, cx, iy, cfg.step_y, cfg.surface_rows):
            break

        # Extrapolate modestly from recent local slope while bridging tiny cracks/occlusions.
        if len(recent) >= 4:
            rx0, ry0 = recent[0]
            dx_r = (cx - side) - rx0
            loc_s = (cur_y - ry0) / dx_r if dx_r != 0 else 0.0
            loc_s = max(-cfg.max_slope, min(cfg.max_slope, loc_s))
        else:
            loc_s = max(-cfg.max_slope, min(cfg.max_slope, init_slope * side))
        pred_y = cur_y + loc_s * (gap + 1)

        pad = cfg.step_y + (min(gap, 2) if gap > 0 else 0)
        lo = max(0, int(math.floor(pred_y - pad)) - strip_top)
        hi = min(h_s - 1, int(math.ceil(pred_y + pad)) - strip_top)
        if lo > hi:
            break

        hits = valid_mask[lo:hi + 1, cx].nonzero()[0]
        if hits.size == 0:
            gap += 1
            if gap > cfg.max_gap:
                break
            cx += side
            continue

        # Track the candidate closest to predicted height (using a 3-point median
        # anchor so a 1-2px sprite highlight above a flat floor does not yank the trace).
        if len(recent) >= 3 and gap == 0:
            a, b, c = recent[-3][1], recent[-2][1], recent[-1][1]
            pred_pick = (a + b + c - min(a, b, c) - max(a, b, c)) + loc_s
        else:
            pred_pick = pred_y
        if hits.size == 1:
            cand_y = int(strip_top + lo + hits[0])
        else:
            cand_ys = strip_top + lo + hits
            cand_y = int(cand_ys[int(np.argmin(np.abs(cand_ys - pred_pick)))])
        if cand_y < min_y or cand_y > max_y:
            break
        if _is_masked(masks, cx, cand_y, 0, cfg.surface_rows):
            break

        # Enforce maximum jump per column relative to last accepted height.
        max_jump = cfg.step_y + cfg.max_slope * gap
        if abs(cand_y - cur_y) > max_jump:
            gap += 1
            if gap > cfg.max_gap:
                break
            cx += side
            continue

        # Enforce bounded local slope over slope_window to stop at walls and steep risers.
        while len(recent) > 1 and abs(cx - recent[0][0]) > win:
            recent.pop(0)
        hx, hy = recent[0]
        dx = abs(cx - hx)
        if dx >= win and abs(cand_y - hy) > cfg.max_slope * dx:
            break

        gap = 0
        cur_y = float(cand_y)
        pts.append((cx, cand_y))
        recent.append((cx, cand_y))
        cx += side

    return pts


def _rolling_median(values: np.ndarray, k: int = 5) -> np.ndarray:
    if k <= 1 or len(values) < k:
        return values.astype(np.float64)
    pad = k // 2
    padded = np.pad(values.astype(np.float64), pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    return np.median(windows, axis=1)


def _find_steep_slope_geometry(
    xs: np.ndarray,
    ys: np.ndarray,
    char_x: int,
    cfg: SteepGradeSettings,
) -> Optional[Tuple[int, int]]:
    """Validate that contour contains a monotonic steep slope flanked by flat extensions."""
    n = len(ys)
    min_needed = cfg.min_flat_px * 2 + max(cfg.slope_window, cfg.min_rise)
    if n < min_needed:
        return None

    smooth = _rolling_median(ys, 5)
    w = min(cfg.slope_window, max(4, n // 6))
    grads = (smooth[w:] - smooth[:-w]) / float(w)
    active = np.abs(grads) >= cfg.flat_slope
    if not np.any(active):
        return None

    # Gather contiguous active slope candidate intervals.
    edges = np.diff(np.r_[False, active, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)

    candidates = []
    for s_i, e_i in zip(starts, ends):
        seg_grads = grads[s_i:e_i]
        peak_rel = int(np.argmax(np.abs(seg_grads)))
        peak_val = float(seg_grads[peak_rel])
        if abs(peak_val) < cfg.flat_slope:
            continue
        mid_idx = s_i + peak_rel + w // 2
        candidates.append((abs(int(xs[min(mid_idx, n - 1)]) - char_x), s_i, min(n - 1, e_i + w - 1), 1 if peak_val > 0 else -1))

    # Prefer the valid steep slope closest to the character.
    candidates.sort(key=lambda item: item[0])

    exp_w = max(4, cfg.slope_window // 2)
    for _, raw_l, raw_r, sign in candidates:
        # Refine slope edges toward the actual toe/crest where elevation levels off.
        sl = raw_l
        while sl > 0 and sign * (smooth[min(n - 1, sl + exp_w)] - smooth[sl]) > 1.0:
            sl -= 1
        sr = raw_r
        while sr < n - 1 and sign * (smooth[sr] - smooth[max(0, sr - exp_w)]) > 1.0:
            sr += 1

        # Trim flat tails inside [sl, sr] back to the corner where slope actually departs.
        left_end = max(0, sl)
        right_start = min(n - 1, sr)
        if left_end < cfg.min_flat_px or (n - 1 - right_start) < cfg.min_flat_px:
            continue

        left_win = ys[left_end - cfg.min_flat_px:left_end]
        right_win = ys[right_start + 1:right_start + 1 + cfg.min_flat_px]
        left_y = float(np.median(left_win))
        right_y = float(np.median(right_win))

        # Trim leading/trailing pixels still sitting on either flat plateau.
        while sl < sr and abs(smooth[sl] - left_y) <= 2.0:
            sl += 1
        while sr > sl and abs(smooth[sr] - right_y) <= 2.0:
            sr -= 1
        if sl > 0:
            sl -= 1
        if sr < n - 1:
            sr += 1

        # Re-check adjacent flat extensions right next to the refined toe/crest.
        if sl < cfg.min_flat_px or (n - 1 - sr) < cfg.min_flat_px:
            continue
        left_win = ys[sl - cfg.min_flat_px:sl]
        right_win = ys[sr + 1:sr + 1 + cfg.min_flat_px]
        left_y = float(np.median(left_win))
        right_y = float(np.median(right_win))

        if np.max(np.abs(left_win - left_y)) > cfg.flat_tol:
            continue
        if np.max(np.abs(right_win - right_y)) > cfg.flat_tol:
            continue
        if abs(float(np.median(left_win[-4:]) - np.median(left_win[:4]))) / float(len(left_win)) > cfg.flat_slope:
            continue
        if abs(float(np.median(right_win[-4:]) - np.median(right_win[:4]))) / float(len(right_win)) > cfg.flat_slope:
            continue

        rise = abs(right_y - left_y)
        run = int(xs[sr] - xs[sl])
        if run <= 0 or not (cfg.min_rise <= rise <= cfg.max_rise):
            continue
        overall_slope = rise / float(run)
        if not (cfg.min_slope <= overall_slope <= cfg.max_slope):
            continue
        if sign * (right_y - left_y) <= 0:
            continue

        # Enforce monotonicity inside the slope (no deep hump or dip).
        seg_y = smooth[sl:sr + 1]
        seg_x = xs[sl:sr + 1].astype(np.float64)
        best = seg_y[0]
        max_rev = 0.0
        for val in seg_y:
            rev = sign * (best - val)
            if rev > max_rev:
                max_rev = rev
            if sign * (val - best) > 0:
                best = val
        if max_rev > cfg.max_reverse:
            continue

        # Enforce linear trend (reject wavy terrain, bumps, or step-like flat+cliff shapes).
        y_mean = float(seg_y.mean())
        ss_tot = float(((seg_y - y_mean) ** 2).sum())
        if ss_tot <= 1e-6:
            continue
        dx = seg_x - float(seg_x.mean())
        denom = float((dx * dx).sum())
        if denom <= 1e-6:
            continue
        coef = float((dx * (seg_y - y_mean)).sum()) / denom
        pred = y_mean + coef * dx
        ss_res = float(((seg_y - pred) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot
        if r2 < cfg.min_r2:
            continue

        lower_y = int(round(max(left_y, right_y)))
        upper_y = int(round(min(left_y, right_y)))
        return lower_y, upper_y

    return None


def detect_steep_grade(
    frame: np.ndarray,
    x: int,
    feet: int,
    ignore,
    cfg,
) -> Optional[Tuple[int, int, int, int]]:
    """Return (left, right, lower_y, upper_y) for a continuous flat-slope-flat span, or None."""
    settings = _parse_settings(cfg)
    if (frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3):
        return None
    h, w = frame.shape[:2]
    px, py = int(x), int(feet)
    min_span = settings.min_flat_px * 2 + max(settings.slope_window, settings.min_rise)
    if w < min_span or h < settings.body_depth + 4:
        return None
    if not (0 <= px < w and 0 <= py < h):
        return None

    masks = _normalize_ignore(ignore)
    seed = _find_seed(frame, px, py, masks, settings)
    if seed is None:
        return None
    (seed_x, seed_y, seed_slope, ref_rim, ref_n2,
     ref_body, ref_body_n2, ref_body_min_lum, is_lip_over_dark) = seed

    strip_top, valid_mask = _build_surface_mask(
        frame, seed_y, ref_rim, ref_n2,
        ref_body, ref_body_n2, ref_body_min_lum, is_lip_over_dark,
        settings,
    )
    if valid_mask is None:
        return None

    left_pts = _trace_side(valid_mask, strip_top, seed_x, seed_y, seed_slope, -1, masks, settings)
    right_pts = _trace_side(valid_mask, strip_top, seed_x, seed_y, seed_slope, 1, masks, settings)

    # Combine left (reversed, excluding duplicate seed) + right into a sorted contour.
    all_pts = left_pts[:0:-1] + right_pts
    left_x = all_pts[0][0]
    right_x = all_pts[-1][0] + 1
    if not (0 <= left_x <= px < right_x <= w):
        return None

    # Interpolate any small bridged gaps (<= max_gap) onto a dense per-column array.
    raw_xs = np.array([p[0] for p in all_pts], dtype=np.int32)
    raw_ys = np.array([p[1] for p in all_pts], dtype=np.float64)
    dense_xs = np.arange(left_x, right_x, dtype=np.int32)
    dense_ys = np.interp(dense_xs, raw_xs, raw_ys)

    elev = _find_steep_slope_geometry(dense_xs, dense_ys, px, settings)
    if elev is None:
        return None
    lower_y, upper_y = elev
    return int(left_x), int(right_x), int(lower_y), int(upper_y)
