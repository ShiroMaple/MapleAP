"""Pure offline masked-correlation benchmark for translucent veil review."""

from __future__ import annotations

import math

import cv2
import numpy as np

_NUM_KEYS = (
    "min_corr",
    "min_denom",
    "gain_min",
    "gain_max",
    "offset_min",
    "offset_max",
    "anchor_tolerance",
    "min_anchor_chroma",
    "chroma_percentile",
    "pixel_tolerance",
    "min_match_ratio",
)


def _is_int(v) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def apply_veil(image: np.ndarray, color_bgr, alpha: float) -> np.ndarray:
    """Blend a uniform translucent veil over a uint8 BGR image."""
    out = (1.0 - float(alpha)) * image.astype(np.float32) + float(alpha) * np.asarray(
        color_bgr, dtype=np.float32
    )
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _to_luma(colors: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    if colors.dtype.kind == "b":
        raise ValueError("Template colors must be numeric")
    if colors.ndim == 1 or (colors.ndim == 2 and colors.shape[1] == 1):
        return colors.reshape(-1).astype(np.float32), None
    if colors.ndim != 2 or colors.shape[1] != 3:
        raise ValueError("Expected template colors with shape (N,), (N, 1), or (N, 3)")
    bgr = colors.astype(np.float32)
    luma, finite = np.full(len(bgr), np.nan, dtype=np.float32), np.all(np.isfinite(bgr), axis=1)
    if np.any(finite):
        if colors.dtype.kind in ("i", "u") and bool(np.all((colors[finite] >= 0) & (colors[finite] <= 255))):
            luma[finite] = cv2.cvtColor(
                colors[finite].astype(np.uint8)[:, None, :], cv2.COLOR_BGR2GRAY
            ).reshape(-1)
        else:
            with np.errstate(invalid="ignore", over="ignore"):
                luma[finite] = bgr[finite] @ np.array([0.114, 0.587, 0.299], dtype=np.float32)
    return luma, bgr


def cloud_matches(
    image: np.ndarray, pose: tuple, config: dict, *, min_bottom: int | None = None
) -> list[tuple[int, int, float]]:
    """Find veiled matches on a uint8 BGR image via masked corr, luma fit, and tint-corrected color checks."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected uint8 BGR image with shape (H, W, 3)")
    if not isinstance(pose, (tuple, list)) or len(pose) != 9:
        raise ValueError("Expected 9-tuple pose matching TemplateProbe.poses")
    if image.size == 0:
        return []
    species, _, flip, tw_raw, th_raw, raw_anchors, raw_dx, raw_dy, raw_colors = pose
    p = {**config["defaults"], **config.get("species_overrides", {}).get(species, {})}
    if not all(math.isfinite(float(p[k])) for k in _NUM_KEYS):
        raise ValueError("Non-finite cloud_review parameter")
    if not (_is_int(tw_raw) and _is_int(th_raw)) or int(tw_raw) <= 0 or int(th_raw) <= 0:
        return []
    tw, th = int(tw_raw), int(th_raw)
    dx_a, dy_a, col_a = np.asarray(raw_dx), np.asarray(raw_dy), np.asarray(raw_colors)
    if (
        dx_a.ndim != 1
        or dy_a.ndim != 1
        or len(dx_a) != len(dy_a)
        or len(dx_a) != len(col_a)
        or dx_a.dtype.kind == "b"
        or dy_a.dtype.kind == "b"
    ):
        raise ValueError("Invalid pose sample arrays")
    ref_all, bgr_all = _to_luma(col_a)
    anchors = [
        (c_arr.astype(np.float32), int(a[1]), int(a[2]))
        for a in raw_anchors
        if isinstance(a, (tuple, list))
        and len(a) == 3
        and _is_int(a[1])
        and _is_int(a[2])
        and 0 <= int(a[1]) < tw
        and 0 <= int(a[2]) < th
        and (c_arr := np.asarray(a[0])).shape == (3,)
        and c_arr.dtype.kind != "b"
        and np.all(np.isfinite(c_arr.astype(np.float32)))
    ]
    if len(dx_a) == 0 or len(anchors) < int(p["min_anchors"]):
        return []
    dx_f, dy_f = dx_a.astype(np.float64), dy_a.astype(np.float64)
    with np.errstate(invalid="ignore"):
        keep = (
            np.isfinite(dx_f)
            & np.isfinite(dy_f)
            & (dx_f == np.floor(dx_f))
            & (dy_f == np.floor(dy_f))
            & (dx_f >= 0)
            & (dx_f < tw)
            & (dy_f >= 0)
            & (dy_f < th)
            & np.isfinite(ref_all)
        )
    dx_i, dy_i = np.where(keep, dx_f, 0).astype(np.intp), np.where(keep, dy_f, 0).astype(np.intp)
    if (box := p.get("sample_box")) is not None:
        x0, y0, x1, y1 = (int(v) for v in box)
        if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0:
            raise ValueError("Invalid sample_box")
        lo, hi = (tw - x1, tw - x0) if bool(flip) else (x0, x1)
        keep &= (dx_i >= lo) & (dx_i < hi) & (dy_i >= y0) & (dy_i < y1)
    dx, dy, ref, ref_bgr = dx_i[keep], dy_i[keep], ref_all[keep], (None if bgr_all is None else bgr_all[keep])
    if len(ref) < int(p["min_samples"]):
        return []
    with np.errstate(invalid="ignore", over="ignore"):
        ref_mean, centered = float(ref.mean()), ref - float(ref.mean())
        denom = float(centered @ centered)
    if (
        not (math.isfinite(ref_mean) and math.isfinite(denom))
        or denom < float(p["min_denom"])
        or float(np.ptp(ref)) == 0.0
    ):
        return []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    top = max(0, int(p["min_bottom"] if min_bottom is None else min_bottom) - th)
    if top + th > gray.shape[0] or tw > gray.shape[1]:
        return []
    use_u8 = bool(np.all((ref >= 0.0) & (ref <= 255.0)) and np.all(np.abs(ref - np.rint(ref)) <= 1e-4))
    if use_u8 and int(np.ptp(np.rint(ref).astype(np.uint8))) == 0:
        return []
    tpl, mask = np.zeros((2, th, tw), dtype=np.uint8 if use_u8 else np.float32)
    tpl[dy, dx], mask[dy, dx] = (np.rint(ref).astype(np.uint8) if use_u8 else ref), 1
    corr = cv2.matchTemplate(
        gray[top:] if use_u8 else gray[top:].astype(np.float32), tpl, cv2.TM_CCOEFF_NORMED, mask=mask
    )
    ys, xs = np.where(np.isfinite(corr) & (corr >= float(p["min_corr"])))
    ys, hits = ys + top, []
    min_ch, pct, min_ratio, pix_tol, anc_tol = (
        float(p[k])
        for k in (
            "min_anchor_chroma",
            "chroma_percentile",
            "min_match_ratio",
            "pixel_tolerance",
            "anchor_tolerance",
        )
    )
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        for s in range(0, len(xs), 512):
            x, y = xs[s : s + 512], ys[s : s + 512]
            sample = gray[y[:, None] + dy, x[:, None] + dx].astype(np.float32)
            means = sample.mean(axis=1)
            cs = sample - means[:, None]
            gain, s_denom = (cs @ centered) / denom, np.einsum("ij,ij->i", cs, cs)
            offset = means - gain * ref_mean
            valid = (
                np.isfinite(s_denom)
                & (s_denom > 1e-6)
                & np.isfinite(gain)
                & np.isfinite(offset)
                & (gain >= float(p["gain_min"]))
                & (gain <= float(p["gain_max"]))
                & (offset >= float(p["offset_min"]))
                & (offset <= float(p["offset_max"]))
            )
            if not np.any(valid):
                continue
            x, y, sample, gain, offset = x[valid], y[valid], sample[valid], gain[valid], offset[valid]
            ratio = (np.abs(sample - (gain[:, None] * ref[None, :] + offset[:, None])) <= pix_tol).mean(axis=1)
            ok = np.isfinite(ratio) & (ratio >= min_ratio)
            if not np.any(ok):
                continue
            x, y, gain, offset, ratio = x[ok], y[ok], gain[ok], offset[ok], ratio[ok]
            patch = image[y[:, None] + dy, x[:, None] + dx].astype(np.float32)
            bias = np.median(patch - patch.mean(axis=2, keepdims=True), axis=1)  # constant veil tint
            sample_ch = np.percentile(np.ptp(patch - bias[:, None, :], axis=2), pct, axis=1) >= min_ch
            o_vec = (
                np.median(patch - gain[:, None, None] * ref_bgr[None, :, :], axis=1)
                if ref_bgr is not None
                else np.broadcast_to(offset[:, None], (len(x), 3))
            )
            color_ok = (
                (
                    np.abs(patch - (gain[:, None, None] * ref_bgr[None, :, :] + o_vec[:, None, :])).max(axis=2)
                    <= pix_tol
                ).mean(axis=1)
                >= min_ratio
                if ref_bgr is not None
                else np.ones(len(x), dtype=bool)
            )
            anc_hits = np.zeros(len(x), dtype=np.int32)
            for c_vec, ax, ay in anchors:
                act = image[y + ay, x + ax].astype(np.float32)
                diff_ok = np.abs(act - (gain[:, None] * c_vec[None, :] + o_vec)).max(axis=1) <= anc_tol
                ch_ok = (sample_ch | (np.ptp(act - bias, axis=1) >= min_ch)) & (
                    True if ref_bgr is None else (np.ptp(act - o_vec, axis=1) >= min_ch)
                )
                anc_hits += (diff_ok & ch_ok).astype(np.int32)
            hits.extend(
                (int(x[i]), int(y[i]), float(ratio[i]))
                for i in np.flatnonzero(color_ok & (anc_hits >= int(p["min_anchor_hits"])))
            )
    return hits
