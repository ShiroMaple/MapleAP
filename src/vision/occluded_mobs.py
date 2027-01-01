"""Generic multi-type occluded template matching using color-independent proposals.

Combines bounded coarse oriented-gradient proposals with native-resolution
local-block normalized luminance (ZNCC), affine contrast-gain, and interior
gradient-orientation verification. Always emits weak-only evidence so callers
never treat occluded hypotheses as direct movement/jump authorization.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

_ALLOWED_BASE_KEYS = frozenset({
    "enabled",
    "species",
    "downsample",
    "core_min_fg",
    "prototype_similarity",
    "max_prototypes_per_species",
    "proposal_score",
    "proposal_nms_radius",
    "max_candidates_per_prototype",
    "max_total_candidates",
    "refine_radius",
    "max_verify_poses_per_candidate",
    "budget_ms",
    "block_grid",
    "min_block_pixels",
    "min_block_template_std",
    "block_min_corr",
    "block_min_gain",
    "block_min_std",
    "block_max_gain",
    "min_valid_blocks",
    "min_block_fraction",
    "min_block_span",
    "min_global_corr",
    "min_global_gain",
    "max_global_gain",
    "min_global_std",
    "edge_mag_threshold",
    "min_grad_corr",
    "min_edge_agreement",
    "dedup_iou",
    "dedup_contain",
    "min_weak_score",
    "weak_max_score",
    "overrides",
})

_ALLOWED_OVERRIDE_KEYS = _ALLOWED_BASE_KEYS - frozenset({"enabled", "species", "overrides"})

_DEFAULTS = {
    "enabled": False,
    "species": (),
    "downsample": 2,
    "core_min_fg": 15,
    "prototype_similarity": 0.82,
    "max_prototypes_per_species": 5,
    "proposal_score": 0.36,
    "proposal_nms_radius": 16,
    "max_candidates_per_prototype": 8,
    "max_total_candidates": 24,
    "refine_radius": 2,
    "max_verify_poses_per_candidate": 4,
    "budget_ms": 50.0,
    "block_grid": (3, 3),
    "min_block_pixels": 45,
    "min_block_template_std": 14.0,
    "block_min_corr": 0.50,
    "block_min_gain": 0.14,
    "block_min_std": 5.0,
    "block_max_gain": 2.5,
    "min_valid_blocks": 4,
    "min_block_fraction": 0.55,
    "min_block_span": (2, 2),
    "min_global_corr": 0.55,
    "min_global_gain": 0.16,
    "max_global_gain": 2.5,
    "min_global_std": 8.0,
    "edge_mag_threshold": 40.0,
    "min_grad_corr": 0.62,
    "min_edge_agreement": 0.58,
    "dedup_iou": 0.45,
    "dedup_contain": 0.65,
    "min_weak_score": 0.40,
    "weak_max_score": 0.549,
}


def _is_int(value) -> bool:
    return type(value) is int


def _is_num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_pair(value, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not all(_is_int(v) and v >= 1 for v in value):
        raise ValueError(f"Invalid occluded_templates.{name}: expected pair of positive ints")
    return int(value[0]), int(value[1])


def _validate_params(params: dict, label: str) -> dict:
    for name in ("downsample", "core_min_fg", "max_prototypes_per_species", "proposal_nms_radius",
                 "max_candidates_per_prototype", "max_total_candidates", "max_verify_poses_per_candidate",
                 "min_block_pixels", "min_valid_blocks"):
        v = params[name]
        if not _is_int(v) or v < 1:
            raise ValueError(f"Invalid {label}.{name}: expected positive int")
    if params["downsample"] > 4:
        raise ValueError(f"Invalid {label}.downsample: expected 1..4")
    if not _is_int(params["refine_radius"]) or params["refine_radius"] < 0:
        raise ValueError(f"Invalid {label}.refine_radius: expected non-negative int")
    grid = _check_pair(params["block_grid"], f"{label}.block_grid")
    span = _check_pair(params["min_block_span"], f"{label}.min_block_span")
    if span[0] > grid[0] or span[1] > grid[1]:
        raise ValueError(f"Invalid {label}.min_block_span: exceeds block_grid")
    params["block_grid"] = grid
    params["min_block_span"] = span

    for name in ("prototype_similarity", "proposal_score", "block_min_corr", "min_block_fraction",
                 "min_global_corr", "min_grad_corr", "min_edge_agreement", "dedup_iou",
                 "dedup_contain", "min_weak_score", "weak_max_score"):
        v = params[name]
        if not _is_num(v) or not 0.0 < float(v) <= 1.0:
            raise ValueError(f"Invalid {label}.{name}: expected float in (0, 1]")
        params[name] = float(v)
    if params["min_weak_score"] > params["weak_max_score"]:
        raise ValueError(f"Invalid {label}: min_weak_score exceeds weak_max_score")

    for name in ("block_min_gain", "block_max_gain", "min_global_gain", "max_global_gain", "budget_ms"):
        v = params[name]
        if not _is_num(v) or float(v) <= 0.0:
            raise ValueError(f"Invalid {label}.{name}: expected positive float")
        params[name] = float(v)
    if params["block_min_gain"] >= params["block_max_gain"]:
        raise ValueError(f"Invalid {label}: block_min_gain must be < block_max_gain")
    if params["min_global_gain"] >= params["max_global_gain"]:
        raise ValueError(f"Invalid {label}: min_global_gain must be < max_global_gain")

    for name in ("min_block_template_std", "block_min_std", "min_global_std", "edge_mag_threshold"):
        v = params[name]
        if not _is_num(v) or float(v) < 0.0:
            raise ValueError(f"Invalid {label}.{name}: expected non-negative float")
        params[name] = float(v)
    return params


def validate_occluded_config(raw: dict) -> dict:
    """Validate and normalize template_benchmark.occluded_templates settings."""
    if not isinstance(raw, dict):
        raise ValueError("Invalid occluded_templates: expected mapping")
    unknown = set(raw) - _ALLOWED_BASE_KEYS
    if unknown:
        raise ValueError(f"Unknown occluded_templates keys: {', '.join(sorted(unknown))}")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("Invalid occluded_templates.enabled: expected bool")
    species = raw.get("species", ())
    if not isinstance(species, (list, tuple)) or not all(isinstance(s, str) and s for s in species):
        raise ValueError("Invalid occluded_templates.species: expected list of non-empty strings")
    if enabled and not species:
        raise ValueError("occluded_templates.species must not be empty when enabled")
    overrides_raw = raw.get("overrides", {})
    if not isinstance(overrides_raw, dict):
        raise ValueError("Invalid occluded_templates.overrides: expected mapping")
    base = dict(_DEFAULTS)
    for k, v in raw.items():
        if k not in ("enabled", "species", "overrides"):
            base[k] = v
    base = _validate_params(base, "occluded_templates")
    overrides = {}
    for sp, ov in overrides_raw.items():
        if not isinstance(sp, str) or not isinstance(ov, dict):
            raise ValueError(f"Invalid occluded_templates override for {sp!r}")
        bad = set(ov) - _ALLOWED_OVERRIDE_KEYS
        if bad:
            raise ValueError(f"Unknown occluded_templates override keys for {sp}: {', '.join(sorted(bad))}")
        merged = dict(base, **ov)
        overrides[sp] = _validate_params(merged, f"occluded_templates.overrides.{sp}")
    return {
        "enabled": enabled,
        "species": tuple(dict.fromkeys(species)),
        "base": base,
        "overrides": overrides,
    }


def _box_iou_and_contain(a, b) -> tuple[float, float]:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0, 0.0
    inter = float(iw * ih)
    aa = float(max(0, a[2] - a[0]) * max(0, a[3] - a[1]))
    ab = float(max(0, b[2] - b[0]) * max(0, b[3] - b[1]))
    if aa <= 0.0 or ab <= 0.0:
        return 0.0, 0.0
    union = aa + ab - inter
    return inter / max(union, 1e-6), inter / min(aa, ab)


def deduplicate_occluded(candidates: list[dict], existing=(), *, iou_threshold=0.45,
                         contain_threshold=0.65) -> list[dict]:
    """Suppress redundant occluded hypotheses internally and against existing hits.

    Rules:
    - Existing hits (fast-path strong/weak) always win over occluded hypotheses.
    - Across all species, drop when IoU >= iou_threshold.
    - Within the same species, also drop when intersection / min(area) >= contain_threshold.
    - Among occluded hits, highest raw_score (then top-left coordinate) survives.
    """
    ordered = sorted(
        candidates,
        key=lambda h: (-h.get("raw_score", h["score"]), h["box"][1], h["box"][0],
                       h["species"], h.get("pose", ""), bool(h.get("mirrored", False))),
    )
    existing_items = list(existing) if existing else []
    kept: list[dict] = []
    for item in ordered:
        box = item["box"]
        sp = item["species"]
        suppressed = False
        for ref in existing_items:
            iou, contain = _box_iou_and_contain(box, ref["box"])
            if iou >= iou_threshold or (ref.get("species") == sp and contain >= contain_threshold):
                suppressed = True
                break
        if suppressed:
            continue
        for ref in kept:
            iou, contain = _box_iou_and_contain(box, ref["box"])
            if iou >= iou_threshold or (ref["species"] == sp and contain >= contain_threshold):
                suppressed = True
                break
        if not suppressed:
            kept.append(item)
    return kept


@dataclass(frozen=True)
class _BlockRef:
    row: int
    col: int
    ys: np.ndarray
    xs: np.ndarray
    centered: np.ndarray
    norm: float
    var: float


@dataclass(frozen=True)
class _PoseIndex:
    species: str
    pose: str
    mirrored: bool
    tw: int
    th: int
    core_x0: int
    core_y0: int
    core_w: int
    core_h: int
    core_gray: np.ndarray
    core_fg: np.ndarray
    fg_ys: np.ndarray
    fg_xs: np.ndarray
    fg_centered: np.ndarray
    fg_norm: float
    fg_var: float
    blocks: tuple[_BlockRef, ...]
    min_valid_blocks: int
    edge_ys: np.ndarray
    edge_xs: np.ndarray
    edge_gx: np.ndarray
    edge_gy: np.ndarray
    edge_mag: np.ndarray
    edge_norm: float
    coarse_gx: np.ndarray
    coarse_gy: np.ndarray
    coarse_energy: float


@dataclass(frozen=True)
class _Prototype:
    proto: _PoseIndex
    members: tuple[tuple[_PoseIndex, int, int], ...]  # (member, core_dx_in_1x, core_dy_in_1x)


def _core_crop(tg: np.ndarray, fg: np.ndarray, min_fg: int) -> tuple[int, int, np.ndarray, np.ndarray]:
    row_sums = fg.sum(axis=1)
    col_sums = fg.sum(axis=0)
    eff_min = min(min_fg, max(1, int(min(row_sums.max(), col_sums.max()) // 4)))
    rk = np.nonzero(row_sums >= eff_min)[0]
    ck = np.nonzero(col_sums >= eff_min)[0]
    if not len(rk) or not len(ck):
        rk = np.nonzero(row_sums > 0)[0]
        ck = np.nonzero(col_sums > 0)[0]
    y0, y1 = int(rk[0]), int(rk[-1]) + 1
    x0, x1 = int(ck[0]), int(ck[-1]) + 1
    return x0, y0, np.ascontiguousarray(tg[y0:y1, x0:x1]), np.ascontiguousarray(fg[y0:y1, x0:x1])


def _build_pose_index(species: str, pose_name: str, mirrored: bool, gray: np.ndarray,
                      fg: np.ndarray, cfg: dict) -> _PoseIndex | None:
    th, tw = gray.shape
    ds = cfg["downsample"]
    x0, y0, core_gray, core_fg = _core_crop(gray, fg, cfg["core_min_fg"])
    ch, cw = core_gray.shape
    if ch < max(6, ds * 3) or cw < max(6, ds * 3):
        x0, y0, core_gray, core_fg = _core_crop(gray, fg, 1)
        ch, cw = core_gray.shape
    if ch < 4 or cw < 4:
        return None
    fg_ys, fg_xs = np.nonzero(core_fg)
    if len(fg_ys) < 16:
        return None
    fg_vals = core_gray[fg_ys, fg_xs].astype(np.float32)
    fg_centered = fg_vals - fg_vals.mean()
    fg_norm = float(np.linalg.norm(fg_centered))
    fg_var = float(np.var(fg_vals))
    if fg_norm < 1e-3 or fg_var < 1.0:
        return None

    # Local spatial blocks for occlusion-robust verification.
    rows, cols = cfg["block_grid"]
    min_px = cfg["min_block_pixels"]
    min_tpl_std = cfg["min_block_template_std"]
    blocks: list[_BlockRef] = []
    for r in range(rows):
        by0 = ch * r // rows
        by1 = ch * (r + 1) // rows
        for c in range(cols):
            bx0 = cw * c // cols
            bx1 = cw * (c + 1) // cols
            my, mx = np.nonzero(core_fg[by0:by1, bx0:bx1])
            if len(my) < min_px:
                continue
            ys = (by0 + my).astype(np.int32)
            xs = (bx0 + mx).astype(np.int32)
            vals = core_gray[ys, xs].astype(np.float32)
            centered = vals - vals.mean()
            norm = float(np.linalg.norm(centered))
            std = norm / math.sqrt(len(vals))
            if std < min_tpl_std:
                continue
            blocks.append(_BlockRef(r, c, ys, xs, centered, norm, float(np.var(vals))))
    if len(blocks) < max(2, min(cfg["min_valid_blocks"], 2)):
        return None
    min_valid = min(cfg["min_valid_blocks"], len(blocks))

    # Native-resolution interior edges resist background bleed and sparse VFX spikes.
    tgx = cv2.Sobel(core_gray, cv2.CV_32F, 1, 0, ksize=3)
    tgy = cv2.Sobel(core_gray, cv2.CV_32F, 0, 1, ksize=3)
    tmag = np.sqrt(tgx * tgx + tgy * tgy)
    eroded = cv2.erode(core_fg, np.ones((3, 3), np.uint8))
    interior = eroded > 0 if int(eroded.sum()) >= 100 else (core_fg > 0)
    edge_mask = interior & (tmag >= cfg["edge_mag_threshold"])
    if int(edge_mask.sum()) < 24 and interior.any():
        fallback_thr = max(10.0, float(np.percentile(tmag[interior], 70)))
        edge_mask = interior & (tmag >= fallback_thr)
    ey, ex = np.nonzero(edge_mask)
    if len(ey) < 8:
        return None
    egx = tgx[ey, ex].astype(np.float32)
    egy = tgy[ey, ex].astype(np.float32)
    emag = tmag[ey, ex].astype(np.float32)
    enorm = float(np.sqrt(float((emag * emag).sum())))
    if enorm < 1e-3:
        return None

    # Coarse oriented-gradient template for fast, color-independent candidate proposals.
    sh = max(3, ch // ds)
    sw = max(3, cw // ds)
    st = cv2.resize(core_gray, (sw, sh), interpolation=cv2.INTER_AREA)
    sm_f = cv2.resize(core_fg.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    sm = (sm_f > 0.45).astype(np.uint8)
    if int(sm.sum()) < 4:
        sm = (sm_f > 0.2).astype(np.uint8)
    cgx = np.ascontiguousarray(cv2.Sobel(st, cv2.CV_32F, 1, 0, ksize=3) * sm)
    cgy = np.ascontiguousarray(cv2.Sobel(st, cv2.CV_32F, 0, 1, ksize=3) * sm)
    c_energy = float(math.sqrt(float((cgx * cgx + cgy * cgy).sum())))
    if c_energy < 1e-3:
        return None

    return _PoseIndex(
        species=species,
        pose=pose_name,
        mirrored=mirrored,
        tw=tw,
        th=th,
        core_x0=x0,
        core_y0=y0,
        core_w=cw,
        core_h=ch,
        core_gray=core_gray,
        core_fg=core_fg,
        fg_ys=fg_ys.astype(np.int32),
        fg_xs=fg_xs.astype(np.int32),
        fg_centered=fg_centered,
        fg_norm=fg_norm,
        fg_var=fg_var,
        blocks=tuple(blocks),
        min_valid_blocks=min_valid,
        edge_ys=ey.astype(np.int32),
        edge_xs=ex.astype(np.int32),
        edge_gx=egx,
        edge_gy=egy,
        edge_mag=emag,
        edge_norm=enorm,
        coarse_gx=cgx,
        coarse_gy=cgy,
        coarse_energy=c_energy,
    )


def _pair_coarse_sim(proto: _PoseIndex, member: _PoseIndex, ds: int) -> tuple[float, int, int]:
    """Return (max gradient cosine, member_core_dx, member_core_dy) in native 1x px."""
    if proto is member:
        return 1.0, 0, 0
    pad = 2
    ph = max(proto.coarse_gx.shape[0] + 2 * pad, member.coarse_gx.shape[0])
    pw = max(proto.coarse_gx.shape[1] + 2 * pad, member.coarse_gx.shape[1])
    bx = np.zeros((ph, pw), dtype=np.float32)
    by = np.zeros((ph, pw), dtype=np.float32)
    oh = (ph - proto.coarse_gx.shape[0]) // 2
    ow = (pw - proto.coarse_gx.shape[1]) // 2
    bx[oh:oh + proto.coarse_gx.shape[0], ow:ow + proto.coarse_gx.shape[1]] = proto.coarse_gx
    by[oh:oh + proto.coarse_gy.shape[0], ow:ow + proto.coarse_gy.shape[1]] = proto.coarse_gy
    score = (
        cv2.matchTemplate(bx, member.coarse_gx, cv2.TM_CCORR)
        + cv2.matchTemplate(by, member.coarse_gy, cv2.TM_CCORR)
    ) / max(proto.coarse_energy * member.coarse_energy, 1e-5)
    _, mx, _, loc = cv2.minMaxLoc(score)
    # loc is where member top-left aligns inside padded proto canvas -> offset relative to proto core.
    dx_px = (loc[0] - ow) * ds
    dy_px = (loc[1] - oh) * ds
    return float(mx), int(dx_px), int(dy_px)


def _cluster_poses(poses: list[_PoseIndex], cfg: dict) -> tuple[_Prototype, ...]:
    if not poses:
        return ()
    ds = cfg["downsample"]
    sim_thr = cfg["prototype_similarity"]
    max_protos = cfg["max_prototypes_per_species"]
    n = len(poses)
    sims = [[(0.0, 0, 0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            sims[i][j] = _pair_coarse_sim(poses[i], poses[j], ds)

    uncovered = set(range(n))
    chosen: list[int] = []
    while uncovered and len(chosen) < max_protos:
        best_idx = -1
        best_key = (-1, -1.0, 0)
        for i in range(n):
            if i in chosen:
                continue
            covered = [j for j in uncovered if sims[i][j][0] >= sim_thr]
            avg_sim = sum(sims[i][j][0] for j in covered) / max(1, len(covered))
            key = (len(covered), avg_sim, -i)
            if key > best_key:
                best_key = key
                best_idx = i
        if best_idx < 0:
            break
        chosen.append(best_idx)
        uncovered -= {j for j in uncovered if sims[best_idx][j][0] >= sim_thr}

    # Assign each pose to its highest-similarity chosen prototype.
    buckets: dict[int, list[tuple[float, _PoseIndex, int, int]]] = {i: [] for i in chosen}
    for j in range(n):
        best_proto = max(chosen, key=lambda i: (sims[i][j][0], -i))
        sim_val, dx_px, dy_px = sims[best_proto][j]
        buckets[best_proto].append((sim_val, poses[j], dx_px, dy_px))

    prototypes: list[_Prototype] = []
    for i in chosen:
        ordered = sorted(buckets[i], key=lambda item: (0 if item[1] is poses[i] else 1, -item[0]))
        members = tuple((m, dx, dy) for _, m, dx, dy in ordered)
        prototypes.append(_Prototype(proto=poses[i], members=members))
    return tuple(prototypes)


class OccludedMatcher:
    """Bounded, color-independent occluded template verifier for configured species."""

    def __init__(self, sprites: list[tuple[str, str, np.ndarray]], raw_config: dict, *, background_bgr):
        parsed = validate_occluded_config(raw_config)
        self.enabled = parsed["enabled"]
        self.species_order = parsed["species"]
        self.base_cfg = parsed["base"]
        self.overrides = parsed["overrides"]
        self._species_cfg: dict[str, dict] = {}
        self._prototypes: dict[str, tuple[_Prototype, ...]] = {}
        self._all_poses: dict[str, list[_PoseIndex]] = {}
        self._background = np.asarray(background_bgr, dtype=np.uint8)
        if not self.enabled or not sprites:
            return

        grouped: dict[tuple[str, bool], list[_PoseIndex]] = {}
        order_rank = {sp: idx for idx, sp in enumerate(self.species_order)}
        ordered_sprites = sorted(
            (item for item in sprites if item[0] in order_rank),
            key=lambda item: (order_rank[item[0]], item[1]),
        )
        for sp, name, rgba in ordered_sprites:
            cfg = self.overrides.get(sp, self.base_cfg)
            self._species_cfg[sp] = cfg
            bgr = rgba[:, :, :3]
            fg = ((rgba[:, :, 3] > 0) & np.any(bgr != self._background, axis=2)).astype(np.uint8)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            for mirrored in (False, True):
                g_use = cv2.flip(gray, 1) if mirrored else gray
                f_use = cv2.flip(fg, 1) if mirrored else fg
                idx = _build_pose_index(sp, name, mirrored, g_use, f_use, cfg)
                if idx is not None:
                    grouped.setdefault((sp, mirrored), []).append(idx)
                    self._all_poses.setdefault(sp, []).append(idx)

        for sp in self.species_order:
            if sp not in self._all_poses:
                continue
            cfg = self._species_cfg[sp]
            by_flip = [_cluster_poses(grouped.get((sp, mirrored), []), cfg) for mirrored in (False, True)]
            # Interleave facing directions so a tight budget_ms never starves one side.
            protos: list[_Prototype] = []
            max_len = max((len(g) for g in by_flip), default=0)
            for idx in range(max_len):
                for group in by_flip:
                    if idx < len(group):
                        protos.append(group[idx])
            if protos:
                self._prototypes[sp] = tuple(protos)

    @property
    def configured_species(self) -> tuple[str, ...]:
        return tuple(sp for sp in self.species_order if sp in self._prototypes)

    def _extract_peaks(self, score_map: np.ndarray, threshold: float, nms_radius: int,
                       max_peaks: int) -> list[tuple[float, int, int]]:
        flat = score_map.ravel()
        valid = np.flatnonzero(np.isfinite(flat) & (flat >= threshold))
        if not len(valid):
            return []
        cap = min(len(valid), max_peaks * 16)
        if len(valid) > cap:
            part = np.argpartition(flat[valid], len(valid) - cap)[-cap:]
            valid = valid[part]
        order = np.argsort(flat[valid])[::-1]
        w = score_map.shape[1]
        peaks: list[tuple[float, int, int]] = []
        for pos in valid[order]:
            y, x = divmod(int(pos), w)
            if any(abs(x - px) <= nms_radius and abs(y - py) <= nms_radius for _, px, py in peaks):
                continue
            peaks.append((float(flat[pos]), x, y))
            if len(peaks) >= max_peaks:
                break
        return peaks

    def _verify_pose(self, gray: np.ndarray, member: _PoseIndex, est_x: int, est_y: int,
                     cfg: dict, min_bottom: int) -> dict | None:
        h, w = gray.shape
        r = cfg["refine_radius"]
        cw, ch = member.core_w, member.core_h
        sx0 = max(0, est_x - r)
        sy0 = max(0, est_y - r)
        sx1 = min(w, est_x + cw + r)
        sy1 = min(h, est_y + ch + r)
        if sx1 - sx0 < cw or sy1 - sy0 < ch:
            return None

        if sx1 - sx0 == cw and sy1 - sy0 == ch:
            rx, ry = sx0, sy0
        else:
            search = gray[sy0:sy1, sx0:sx1]
            res = cv2.matchTemplate(search, member.core_gray, cv2.TM_CCOEFF_NORMED, mask=member.core_fg)
            res[~np.isfinite(res)] = -1.0
            _, _, _, loc = cv2.minMaxLoc(res)
            rx, ry = sx0 + loc[0], sy0 + loc[1]

        lx = rx - member.core_x0
        ty = ry - member.core_y0
        if lx < 0 or ty < 0 or lx + member.tw > w or ty + member.th > h:
            return None
        if min_bottom and ty + member.th < min_bottom:
            return None

        patch = gray[ry:ry + ch, rx:rx + cw]
        pv = patch[member.fg_ys, member.fg_xs].astype(np.float32)
        p0 = pv - pv.mean()
        pn = float(np.linalg.norm(p0))
        if pn < 1e-3:
            return None
        g_dot = float(np.dot(p0, member.fg_centered))
        g_zncc = g_dot / (pn * member.fg_norm)
        g_gain = g_dot / (member.fg_norm * member.fg_norm)
        g_std = pn / math.sqrt(len(pv))
        if (g_zncc < cfg["min_global_corr"] or g_gain < cfg["min_global_gain"]
                or g_gain > cfg["max_global_gain"] or g_std < cfg["min_global_std"]):
            return None

        good_blocks = 0
        agree_corrs: list[float] = []
        agree_rows: set[int] = set()
        agree_cols: set[int] = set()
        b_min_corr = cfg["block_min_corr"]
        b_min_gain = cfg["block_min_gain"]
        b_max_gain = cfg["block_max_gain"]
        b_min_std = cfg["block_min_std"]
        for blk in member.blocks:
            pb = patch[blk.ys, blk.xs].astype(np.float32)
            p_b0 = pb - pb.mean()
            p_bn = float(np.linalg.norm(p_b0))
            if p_bn < 1e-3:
                continue
            dot = float(np.dot(p_b0, blk.centered))
            corr = dot / (p_bn * blk.norm)
            gain = dot / (blk.norm * blk.norm)
            b_std = p_bn / math.sqrt(len(pb))
            if corr >= b_min_corr and b_min_gain <= gain <= b_max_gain and b_std >= b_min_std:
                good_blocks += 1
                agree_corrs.append(corr)
                agree_rows.add(blk.row)
                agree_cols.add(blk.col)

        total_blocks = len(member.blocks)
        min_span_r, min_span_c = cfg["min_block_span"]
        if (good_blocks < member.min_valid_blocks
                or good_blocks / total_blocks < cfg["min_block_fraction"]
                or len(agree_rows) < min_span_r or len(agree_cols) < min_span_c):
            return None

        # Native-resolution gradient cosine and per-edge direction agreement.
        pgx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)[member.edge_ys, member.edge_xs]
        pgy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)[member.edge_ys, member.edge_xs]
        pmag = np.sqrt(pgx * pgx + pgy * pgy)
        p_enorm = float(np.sqrt(float((pmag * pmag).sum())))
        if p_enorm < 1e-3:
            return None
        dot_edge = pgx * member.edge_gx + pgy * member.edge_gy
        grad_corr = float(dot_edge.sum()) / (p_enorm * member.edge_norm)
        cos_edge = dot_edge / (np.maximum(pmag, 1e-3) * member.edge_mag)
        edge_agree = float((cos_edge >= 0.5).mean())
        if grad_corr < cfg["min_grad_corr"] or edge_agree < cfg["min_edge_agreement"]:
            return None

        agree_corr = float(sum(agree_corrs) / len(agree_corrs))
        raw_score = min(1.0, float(0.35 * agree_corr + 0.35 * grad_corr + 0.30 * edge_agree))
        if not math.isfinite(raw_score) or raw_score < cfg["min_weak_score"]:
            return None

        return {
            "box": [int(lx), int(ty), int(lx + member.tw), int(ty + member.th)],
            "score": raw_score,
            "raw_score": raw_score,
            "source": "external",
            "evidence": "weak",
            "occluded": True,
            "method": "occluded_luma_blocks",
            "species": member.species,
            "pose": member.pose,
            "mirrored": member.mirrored,
            "occlusion_metrics": {
                "global_zncc": round(float(g_zncc), 4),
                "global_gain": round(float(g_gain), 4),
                "global_std": round(float(g_std), 2),
                "blocks_agreed": good_blocks,
                "blocks_total": total_blocks,
                "block_span": [len(agree_rows), len(agree_cols)],
                "block_corr_mean": round(agree_corr, 4),
                "grad_corr": round(float(grad_corr), 4),
                "edge_agreement": round(float(edge_agree), 4),
            },
        }

    def match(self, image: np.ndarray, *, gray: np.ndarray | None = None,
              min_bottom: int = 0, existing=(), species=None, allowed_poses=None,
              roi=None, budget_ms: float | None = None, candidate_limit=None) -> list[dict]:
        """Run bounded occluded template matching and return deduplicated weak hits."""
        if not self.enabled or not self._prototypes or image is None or image.size == 0:
            return []
        if gray is None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        if gray.dtype != np.uint8:
            return []

        h, w = gray.shape
        start = perf_counter()
        deadline = start + ((self.base_cfg["budget_ms"] if budget_ms is None else float(budget_ms)) / 1000.0)

        target_species = [sp for sp in self.configured_species if species is None or sp in species]
        if not target_species:
            return []

        if roi is not None:
            rx0, ry0, rx1, ry1 = (max(0, int(roi[0])), max(0, int(roi[1])),
                                  min(w, int(roi[2])), min(h, int(roi[3])))
        else:
            rx0, ry0, rx1, ry1 = 0, 0, w, h
        if rx1 <= rx0 or ry1 <= ry0:
            return []

        # Collect eligible prototypes respecting optional allowed_poses filter.
        active_protos: list[tuple[str, dict, _Prototype, tuple[tuple[_PoseIndex, int, int], ...]]] = []
        max_th = 0
        for sp in target_species:
            cfg = self._species_cfg[sp]
            for proto in self._prototypes[sp]:
                if allowed_poses is None:
                    members = proto.members
                else:
                    members = tuple(
                        item for item in proto.members
                        if (item[0].species, item[0].pose, item[0].mirrored) in allowed_poses
                    )
                if not members:
                    continue
                active_protos.append((sp, cfg, proto, members))
                for m, _, _ in members:
                    if m.th > max_th:
                        max_th = m.th
        if not active_protos:
            return []

        if min_bottom:
            ry0 = max(ry0, int(min_bottom) - max_th)
        if ry1 <= ry0:
            return []

        scan_gray = gray[ry0:ry1, rx0:rx1]
        sh_img, sw_img = scan_gray.shape
        ds_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        proposals: list[tuple[float, dict, _Prototype, tuple[tuple[_PoseIndex, int, int], ...], int, int]] = []

        for _, cfg, proto, members in active_protos:
            if perf_counter() >= deadline:
                break
            ds = cfg["downsample"]
            if sw_img < ds * 4 or sh_img < ds * 4:
                continue
            p = proto.proto
            psh, psw = p.coarse_gx.shape
            ds_w, ds_h = sw_img // ds, sh_img // ds
            if ds_w < psw or ds_h < psh:
                continue
            if ds not in ds_cache:
                small = cv2.resize(scan_gray, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
                gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
                g2 = gx * gx + gy * gy
                ds_cache[ds] = (gx, gy, g2)
            gx, gy, g2 = ds_cache[ds]
            rx = cv2.matchTemplate(gx, p.coarse_gx, cv2.TM_CCORR)
            ry = cv2.matchTemplate(gy, p.coarse_gy, cv2.TM_CCORR)
            ie = cv2.boxFilter(g2, -1, (psw, psh), anchor=(0, 0), normalize=False,
                               borderType=cv2.BORDER_CONSTANT)[:rx.shape[0], :rx.shape[1]]
            denom = np.maximum(np.sqrt(np.maximum(ie, 0.0)), 1e-4) * p.coarse_energy
            score_map = (rx + ry) / denom
            # A flat window has no gradient correlation. FFT round-off in
            # TM_CCORR can otherwise outrank a real peak and waste the entire
            # verification budget on empty background (observed on Windows).
            score_map[ie <= 0] = 0.

            if min_bottom:
                # Filter out peaks whose lowest possible member foot sits above min_bottom.
                max_member_below = max(m.th - m.core_y0 + dy for m, _, dy in members)
                min_cy = math.ceil((min_bottom - max_member_below - ry0) / ds)
                if min_cy > 0:
                    score_map[:min(min_cy, score_map.shape[0]), :] = -1.0

            nms_r = max(1, cfg["proposal_nms_radius"] // ds)
            peaks = self._extract_peaks(score_map, cfg["proposal_score"], nms_r,
                                        cfg["max_candidates_per_prototype"])
            for coarse_score, cx, cy in peaks:
                proposals.append((coarse_score, cfg, proto, members, rx0 + cx * ds, ry0 + cy * ds))

        if not proposals:
            return []

        proposals.sort(key=lambda item: (-item[0], item[5], item[4]))
        max_total = self.base_cfg["max_total_candidates"]
        if candidate_limit is not None:
            max_total = min(max_total, candidate_limit)
        if len(proposals) > max_total:
            proposals = proposals[:max_total]

        existing_items = list(existing) if existing else []
        verified: list[dict] = []
        for coarse_score, cfg, proto, members, base_x, base_y in proposals:
            if perf_counter() >= deadline:
                break
            p = proto.proto
            rough_box = [base_x - p.core_x0, base_y - p.core_y0,
                         base_x - p.core_x0 + p.tw, base_y - p.core_y0 + p.th]
            early_iou = max(0.65, cfg["dedup_iou"])
            if any(_box_iou_and_contain(rough_box, ref["box"])[0] >= early_iou for ref in existing_items):
                continue

            best_hit = None
            for member, dx_px, dy_px in members[:cfg["max_verify_poses_per_candidate"]]:
                if perf_counter() >= deadline:
                    break
                hit = self._verify_pose(gray, member, base_x + dx_px, base_y + dy_px, cfg, min_bottom)
                if hit is not None and (best_hit is None or hit["raw_score"] > best_hit["raw_score"]):
                    best_hit = hit
                    m = hit["occlusion_metrics"]
                    if hit["raw_score"] >= 0.85 and m["blocks_agreed"] == m["blocks_total"]:
                        break
            if best_hit is not None:
                best_hit["occlusion_metrics"]["coarse_score"] = round(float(coarse_score), 4)
                verified.append(best_hit)

        return deduplicate_occluded(
            verified,
            existing_items,
            iou_threshold=self.base_cfg["dedup_iou"],
            contain_threshold=self.base_cfg["dedup_contain"],
        )
