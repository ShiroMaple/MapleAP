"""Profile-scoped sprite matching for live detection and offline review."""
from __future__ import annotations

import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from src.core.image_io import decode_image
from src.core.paths import asset_path, get_bundle_root
from src.vision.occluded_mobs import OccludedMatcher, validate_occluded_config


def pose_directory(directory):
    """Bind profile-relative assets to the project or bundle, independent of cwd."""
    if not directory:
        raise ValueError("No monster template directory configured")
    return asset_path(directory, project_root=get_bundle_root())


def with_candidate_templates(profile):
    """Opt in for this run without changing the profile or the verified allowlist."""
    directory = profile.get("navigation", {}).get("single_platform", {}).get("candidate_directory")
    if not directory:
        raise ValueError("Missing candidate template directory for this profile")
    vision = profile["vision"]
    detection = dict(vision["detection"], candidate_directory=directory)
    return dict(profile, vision=dict(vision, detection=detection))


def _exact_max_misses(sample_count, cutoff):
    """Largest miss count still guaranteed to satisfy matches / sample_count >= cutoff."""
    min_matches = math.ceil(sample_count * cutoff)
    while min_matches > 0 and (min_matches - 1) / sample_count >= cutoff:
        min_matches -= 1
    while min_matches <= sample_count and min_matches / sample_count < cutoff:
        min_matches += 1
    return sample_count - min_matches


def _channel_cdf(channel):
    """Prefix histogram on a coarse stride for O(1) color-rarity estimates."""
    cdf = np.empty(257, dtype=np.int32)
    cdf[0] = 0
    np.cumsum(np.bincount(channel[::8, ::8].ravel(), minlength=256), out=cdf[1:])
    return cdf


def _dedupe_proposals(proposals, counts_buf):
    """Return flat indices occurring in at least two anchor proposal sets."""
    if len(proposals) >= 255:
        ids, counts = np.unique(np.concatenate(proposals), return_counts=True)
        return ids[counts >= 2]
    emitted = []
    counts_buf[proposals[0]] = 1
    for prop in proposals[1:]:
        seen = counts_buf[prop]
        hits = prop[seen == 1]
        if len(hits):
            emitted.append(hits)
        counts_buf[prop] = seen + 1
    for prop in proposals:
        counts_buf[prop] = 0
    if not emitted:
        return np.empty(0, dtype=proposals[0].dtype)
    return emitted[0] if len(emitted) == 1 else np.concatenate(emitted)


def _index_colors(image, colors, tolerance, depths, min_bottom, cache):
    """Locate up to eight BGR ranges in one pass. A bit represents one range;
    intersections keep each color's own three-channel test even for overlaps.
    """
    height, width = image.shape[:2]
    for start in range(0, len(colors), 8):
        group = colors[start:start + 8]
        tops = [max(0, min_bottom - depths.get(c, 0)) for c in group]
        top = min(tops)
        if len(group) < 3 or top >= height:
            continue
        lut = np.zeros((256, 1, 3), np.uint8)
        for i, color in enumerate(group):
            for channel, v in enumerate(color):
                v = int(v)
                lut[max(0, v-tolerance):v+tolerance+1, 0, channel] |= 1 << i
        blue, green, red = cv2.split(cv2.LUT(image[top:], lut))
        both = cv2.bitwise_and(blue, green, dst=blue)
        codes = cv2.bitwise_and(both, red, dst=blue)
        points = cv2.findNonZero(codes)
        if points is None:
            cache.update(dict.fromkeys(group))
            continue
        xs, ys = points.reshape(-1, 2).T
        bits = codes[ys, xs]
        ys += top
        for i, (color, first) in enumerate(zip(group, tops)):
            keep = ((bits & (1 << i)) != 0) & (ys >= first)
            if not keep.any():
                cache[color] = None
                continue
            x, y = xs[keep], ys[keep]
            cache[color] = (x, y, y*width + x)


def _gate_positions(gray, key, cache, image, gate, anchors, dx, dy, colors,
                    tw, th, min_y, pixel_tol):
    """Vote before checking the two luminance landmarks, once per unique origin."""
    h, w = gray.shape
    if min_y + th > h or len(anchors) < 2:
        return np.empty(0, np.int32)
    if key not in cache:
        mask = cv2.inRange(image[min_y:], tuple(gate["lower_bgr"]), tuple(gate["upper_bgr"]))
        points = cv2.findNonZero(mask)
        if points is None:
            cache[key] = None
        else:
            xs, ys = points.reshape(-1, 2).T
            cache[key] = (mask, (ys + min_y) * w + xs)
    if cache[key] is None:
        return np.empty(0, np.int32)
    mask, flat = cache[key]
    tol = gate.get("landmark_tolerance", pixel_tol)
    landmarks = (colors.argmax(), colors.argmin())
    if len(flat) * len(anchors) > w * (h - min_y) // 8:
        # Dense fills can produce millions of votes. Use one byte per legal
        # origin and saturating addition; only a second vote matters.
        shape = (h - th + 1 - min_y, w - tw + 1)
        votes = np.zeros(shape, np.uint8)
        unit = cv2.threshold(mask, 0, 1, cv2.THRESH_BINARY)[1]
        for _, ax, ay in anchors:
            cv2.add(votes, unit[ay:ay+shape[0], ax:ax+shape[1]], dst=votes)
        hits = cv2.inRange(votes, 2, 255)
        for j in landmarks:
            y, x = min_y + dy[j], dx[j]
            view = gray[y:y+shape[0], x:x+shape[1]]
            value = int(colors[j, 0])
            cv2.bitwise_and(hits, cv2.inRange(view, value-tol, value+tol), dst=hits)
        pts = cv2.findNonZero(hits)
        if pts is None:
            return np.empty(0, np.int32)
        xs, ys = pts.reshape(-1, 2).T
        return (ys + min_y) * w + xs

    offsets = np.array([int(ay)*w + int(ax) for _, ax, ay in anchors], np.int32)
    votes = (flat[None, :] - offsets[:, None]).ravel()
    votes.sort()
    repeated = votes[1:] == votes[:-1]
    repeated[1:] &= ~repeated[:-1]
    pos = votes[:-1][repeated]
    # An anchor that crosses a row start lands beyond the last legal column.
    pos = pos[(pos >= min_y*w) & (pos < (h-th+1)*w) & (pos % w <= w-tw)]
    pixels = gray.ravel()
    for j in landmarks:
        offset = int(dy[j])*w + int(dx[j])
        pos = pos[np.abs(pixels[pos+offset] - colors[j, 0]) <= tol]
    return pos


def _stage_groups(indices, best_ch, offsets, lo, span):
    if best_ch is None:
        return ((0, offsets[indices], lo[indices, 0], span[indices, 0]),)
    groups = []
    for ch_i in (0, 1, 2):
        sel = indices[best_ch[indices] == ch_i]
        if len(sel):
            groups.append((ch_i, offsets[sel], lo[sel, ch_i], span[sel, ch_i]))
    return tuple(groups)


def _prune_positions(positions, channels, cdfs, dx, dy, colors, width, pixel_tol, cutoff, *, prune_min=64):
    """Exact miss-budget pruning using the rarest single channel per sample."""
    if pixel_tol < 0:
        return np.empty(0, dtype=positions.dtype)
    if len(positions) < prune_min:
        return positions
    sample_count = len(dx)
    max_miss = _exact_max_misses(sample_count, cutoff)
    if max_miss >= sample_count:
        return positions
    lo = np.clip(colors - pixel_tol, 0, 255).astype(np.uint8)
    hi = np.clip(colors + pixel_tol, 0, 255).astype(np.uint8)
    span = hi - lo
    offsets = dy.astype(np.int32) * width + dx.astype(np.int32)
    if len(channels) == 1:
        rates = cdfs[0][hi[:, 0].astype(np.int32) + 1] - cdfs[0][lo[:, 0]]
        best_ch = None
    else:
        r0 = cdfs[0][hi[:, 0].astype(np.int32) + 1] - cdfs[0][lo[:, 0]]
        r1 = cdfs[1][hi[:, 1].astype(np.int32) + 1] - cdfs[1][lo[:, 1]]
        r2 = cdfs[2][hi[:, 2].astype(np.int32) + 1] - cdfs[2][lo[:, 2]]
        rates = np.minimum(np.minimum(r0, r1), r2)
        best_ch = np.where(r0 <= r1, np.where(r0 <= r2, 0, 2), np.where(r1 <= r2, 1, 2))
    order = np.argsort(rates, kind="stable")
    k1 = min(sample_count, max_miss + 8)
    k2 = min(sample_count, k1 + 24)
    stage1 = _stage_groups(order[:k1], best_ch, offsets, lo, span)
    stage2 = _stage_groups(order[k1:k2], best_ch, offsets, lo, span) if k2 > k1 else ()
    kept = []
    for start in range(0, len(positions), 4096):
        pos = positions[start:start + 4096]
        miss = np.zeros(len(pos), dtype=np.uint16)
        # Single-channel mismatch implies full-channel mismatch, so miss is a lower bound.
        for ch_i, off_s, lo_s, span_s in stage1:
            vals = channels[ch_i][pos[:, None] + off_s]
            miss += (vals - lo_s > span_s).sum(axis=1, dtype=np.uint16)
        alive = miss <= max_miss
        pos = pos[alive]
        if len(pos) and stage2:
            miss = miss[alive]
            for ch_i, off_s, lo_s, span_s in stage2:
                vals = channels[ch_i][pos[:, None] + off_s]
                miss += (vals - lo_s > span_s).sum(axis=1, dtype=np.uint16)
            pos = pos[miss <= max_miss]
        if len(pos):
            kept.append(pos)
    if not kept:
        return np.empty(0, dtype=positions.dtype)
    return kept[0] if len(kept) == 1 else np.concatenate(kept)


class TemplateProbe:
    @classmethod
    def for_live(cls, detection):
        if detection.get("library_profile"):
            return cls.from_library(detection)
        root = pose_directory(detection["sample_studio"]["directory"])
        settings = detection["template_benchmark"]
        missing = [folder for folder in settings["folders"].values()
                   if not any((root / folder).glob("*.png"))]
        if missing:
            raise ValueError(f"Missing monster templates under {root}: {', '.join(missing)}")
        extra = []
        if "candidate_directory" in detection:
            if not (0 < settings["candidate_min_fraction"] <= 1
                    and isinstance(settings["candidate_batch"], int) and settings["candidate_batch"] > 0
                    and isinstance(settings["candidate_hold_frames"], int) and settings["candidate_hold_frames"] >= 0):
                raise ValueError("Invalid candidate scan settings")
            directory = pose_directory(detection["candidate_directory"])
            try:
                catalog = json.loads((root.parent / "catalog.json").read_text(encoding="utf8"))
            except (OSError, ValueError) as exc:
                raise ValueError("Unable to load monster catalog") from exc
            folders = dict(settings["folders"])
            for entry in catalog:
                if entry["group"] != "candidates":
                    continue
                name = entry["id"]
                paths = sorted((directory / name).glob("*.png"))
                if not paths or len(paths) != entry["files"] or name in folders:
                    raise ValueError(f"Invalid candidate templates: {name}")
                folders[name] = name
                extra.extend(paths)
            if not extra:
                raise ValueError("No candidate monster templates")
            settings = dict(settings, folders=folders)
        return cls(root, settings, detection["iou_threshold"], extra=extra)

    @classmethod
    def from_library(cls, detection, library=None, *, include_candidates=None):
        """Use the profile's allowlist, not the location or language of the PNG."""
        from src.core.template_library import TemplateLibrary
        library = library or TemplateLibrary()
        settings = detection["template_benchmark"]
        include = "candidate_directory" in detection if include_candidates is None else include_candidates
        if include and (not 0 < settings["candidate_min_fraction"] <= 1
                        or type(settings["candidate_batch"]) is not int or settings["candidate_batch"] <= 0
                        or type(settings["candidate_hold_frames"]) is not int or settings["candidate_hold_frames"] < 0):
            raise ValueError("Invalid candidate scan settings")
        entries = [row for row in library.entries(detection["library_profile"]) if row["kind"] == "monster"]
        by_id = {row["id"]: row for row in entries}
        missing = set(settings["folders"]) - by_id.keys()
        if missing:
            raise ValueError("Missing monster templates: " + ", ".join(sorted(missing)))
        # Stable tie breaks matter for NMS and for replay comparisons.
        order = dict.fromkeys([*settings["folders"], *by_id])
        selected = {}
        candidates = set()
        records = []
        for key in order:
            row = by_id[key]
            if row["status"] == "candidate" and include:
                candidates.add(key)
            elif row["status"] != "verified":
                continue
            selected[key] = key
            records.extend((key, p["name"], Path(p["path"])) for p in row["poses"])
        # Approval affects inclusion. It must never lower the calibrated
        # score gate or move the full archive into the foreground scan.
        rotating = set(selected).difference(settings["folders"]) | candidates
        return cls(library.root, dict(settings, folders=selected), detection["iou_threshold"],
                   records=records, candidates=candidates, rotating=rotating)

    def __init__(self, root, settings, iou, *, extra=(), records=None, candidates=None, rotating=None):
        self.settings, self.iou = settings, iou
        if not settings:
            raise ValueError("No template benchmark settings for this profile")
        if records is None:
            files = sorted(root.glob("*/*.png")) + list(extra)
            records = [(p.parent.name, p.name, p) for p in files]
        if not records:
            raise ValueError(f"No candidate PNGs under {root}")
        self.poses = []
        # JPEG-derived poses have reliable luminance but chroma can bleed across
        # the outline. Keep a color gate for proposals on the raw game image.
        self.luma = settings.get("luma_templates", {})
        occluded_cfg = settings.get("occluded_templates")
        if occluded_cfg is not None:
            parsed_occluded = validate_occluded_config(occluded_cfg)
            occluded_species = set(parsed_occluded["species"]) if parsed_occluded["enabled"] else set()
        else:
            parsed_occluded = None
            occluded_species = set()
        occluded_sprites = []
        self.candidate_species = candidates if candidates is not None else {path.parent.name for path in extra}
        self.rotating_species = self.candidate_species if rotating is None else rotating
        self.strict_species = self.rotating_species
        self.candidate_tick = 0
        self.recent_candidates = {}
        folders = {v: k for k, v in settings["folders"].items()}
        inventory = Counter()
        unique, tested, catalog = set(), set(), sha256()
        # Folder renames must not change which equal-score box survives NMS.
        priority = {folder: i for i, folder in enumerate(folders)}
        records.sort(key=lambda record: priority.get(record[0], len(priority)))
        for folder, filename, path in records:
            data = path.read_bytes()
            digest = sha256(data).hexdigest()
            catalog.update(f"{folder}/{filename}:{digest}\n".encode())
            unique.add(digest)
            inventory[folder] += 1
            species = folders.get(folder)
            if not species or (species, digest) in tested:
                continue
            tested.add((species, digest))
            sprite = decode_image(data, cv2.IMREAD_UNCHANGED)
            if sprite is None or sprite.ndim != 3 or sprite.shape[2] != 4 or not sprite.dtype == np.uint8:
                raise ValueError(f"Expected RGBA template: {path}")
            self._add(sprite, species, filename)
            if species in occluded_species:
                occluded_sprites.append((species, filename, sprite))
        self.occluded_matcher = (
            OccludedMatcher(occluded_sprites, occluded_cfg, background_bgr=settings["background_bgr"])
            if parsed_occluded and parsed_occluded["enabled"] and occluded_sprites
            else None
        )
        self.candidates = [p for p in self.poses if p[0] in self.rotating_species]
        priority = settings.get("priority_candidates", ())
        if not isinstance(priority, (list, tuple)) or not all(isinstance(name, str) for name in priority):
            raise ValueError("Invalid priority_candidates setting")
        if priority and self.candidates:
            rank = {name: i for i, name in enumerate(priority)}
            self.candidates.sort(key=lambda p: rank.get(p[0], len(rank)))
        if not self.poses:
            raise ValueError("No compatible candidate folders")
        self.identity = dict(inventory=dict(inventory), files=len(records), unique_files=len(unique),
                             tested_unique=len(tested), catalog_sha256=catalog.hexdigest(), settings=settings)

    def _add(self, sprite, species, filename):
        bgr = sprite[:, :, :3]
        key = self.settings["background_bgr"]
        if not np.array_equal(bgr[0, 0], key):
            raise ValueError(f"Unexpected background in {filename}")
        y, x = np.nonzero((sprite[:, :, 3] > 0) & np.any(bgr != key, axis=2))
        if not len(x):
            raise ValueError(f"Empty foreground in {filename}")
        pixels = bgr[y, x]
        # Use colored landmarks for proposals, then verify independent foreground samples.
        palette = Counter(map(tuple, pixels.tolist())).most_common(12)
        colors = sorted((color for color, _ in palette), key=lambda c: max(c) - min(c), reverse=True)
        seeds = []
        # Several sparse landmarks let a narrower color mask survive JPEG
        # chroma bleed without relaxing the final full-sprite score.
        gate = self.luma.get(species, {})
        n = gate.get("anchor_samples", 2)
        if type(n) is not int or n < 2:
            raise ValueError(f"Invalid anchor_samples for {species}")
        for color in colors[:3]:
            indices = np.flatnonzero(np.all(pixels == color, axis=1))
            if n == 2:
                picks = {indices[0], indices[-1]}
            else:
                picks = indices[np.linspace(0, len(indices)-1, min(n, len(indices)), dtype=int)]
            seeds.extend((color, x[i], y[i]) for i in picks)
        idx = np.linspace(0, len(x) - 1, min(192, len(x)), dtype=int)
        samples = pixels[idx]
        if species in self.luma:
            gate = self.luma[species]
            low, high = gate["lower_bgr"], gate["upper_bgr"]
            seeds = [(color, sx, sy) for color, sx, sy in seeds
                     if np.all(np.greater_equal(color, low)) and np.all(np.less_equal(color, high))]
            if len(seeds) < 2:
                raise ValueError(f"Insufficient color anchors for {species}")
            samples = cv2.cvtColor(samples[:, None], cv2.COLOR_BGR2GRAY)
        h, w = bgr.shape[:2]
        for flip in (False, True):
            anchors = [(c, w - 1 - sx if flip else sx, sy) for c, sx, sy in seeds]
            offsets = w - 1 - x[idx] if flip else x[idx]
            self.poses.append((species, filename, flip, w, h, anchors, offsets, y[idx], samples.astype(np.int16)))

    def _scan_poses(self):
        if not self.candidates:
            return self.poses
        # Preserve the existing verified selection. Rotate through the whole
        # candidate library even when the active-species filter is in fast mode.
        selected = [p for p in self.poses if p[0] not in self.rotating_species]
        batch = self.settings["candidate_batch"]
        start = (self.candidate_tick * batch) % len(self.candidates)
        self.candidate_tick += 1
        selected.extend(p for i, p in enumerate(self.candidates)
                        if (i - start) % len(self.candidates) < batch
                        or self.recent_candidates.get(p[0], 0) >= self.candidate_tick)
        return selected

    def detect(self, image):
        return self.detect_with_support(image, self.settings["min_fraction"])[0]

    def detect_with_support(self, image, minimum, *, min_bottom=0):
        """Lower-scoring hypotheses are returned separately, never as detections."""
        if not 0 < minimum <= self.settings["min_fraction"]:
            raise ValueError("Invalid partial template threshold")
        strong, weak = self.match_poses(image, self._scan_poses(), minimum, min_bottom=min_bottom)
        for hit in strong:
            if hit["species"] in self.rotating_species:
                self.recent_candidates[hit["species"]] = self.candidate_tick + self.settings["candidate_hold_frames"]
        return strong, weak

    def _contrast_hits(self, image, gray, pose, cfg, cache, min_bottom):
        """Check local shape under a brightness shift, retaining independent color evidence."""
        species, _, flip, tw, th, _, dx, dy, colors = pose
        height, width = gray.shape
        top = max(0, min_bottom-th)
        if top+th > height:
            return
        key = ("contrast", species)
        first, second, third = cfg["channels"]
        if key not in cache:
            base = cv2.extractChannel(image, third)
            blue, green = cv2.extractChannel(image, first), cv2.extractChannel(image, second)
            if cfg.get("dominant"):
                delta = cv2.subtract(base, cv2.max(blue, green))
            else:
                delta = cv2.subtract(cv2.min(blue, green), base)
            vivid = cv2.inRange(delta, cfg["min_chroma"], 255)
            balanced = cv2.inRange(cv2.absdiff(blue, green), 0, cfg["max_difference"])
            mask = cv2.bitwise_and(vivid, balanced)
            # A large solid color field is not a useful sparse landmark.
            cache[key] = cv2.findNonZero(mask) if cv2.countNonZero(mask) <= cfg["max_pixels"] else None
        if cache[key] is None:
            return
        raw_x = tw-1-dx if flip else dx
        l, t, r, b = cfg["face"]
        face = (raw_x >= l) & (raw_x < r) & (dy >= t) & (dy < b)
        plume = raw_x >= cfg["plume_x"]
        if colors.shape[1] == 3:
            plume &= colors[:, third] - np.maximum(colors[:, first], colors[:, second]) >= cfg["min_chroma"]
            colors = cv2.cvtColor(colors.astype(np.uint8)[:, None], cv2.COLOR_BGR2GRAY).reshape(-1, 1)
        anchors = np.flatnonzero(plume)
        if len(anchors) > cfg["max_anchors"]:
            anchors = anchors[np.linspace(0, len(anchors)-1, cfg["max_anchors"], dtype=int)]
        if not face.any() or len(anchors) < cfg["votes"]:
            return
        xs, ys = cache[key].reshape(-1, 2).T
        px = xs[:, None]-dx[anchors].astype(np.int32)
        py = ys[:, None]-dy[anchors].astype(np.int32)
        valid = (px >= 0) & (py >= top) & (px <= width-tw) & (py <= height-th)
        yy, xx = py[valid], px[valid]
        ref = colors[face, 0].astype(np.float32)
        ref -= ref.mean()
        norm = np.linalg.norm(ref)
        if not norm:
            return
        ref /= norm
        fx, fy = dx[face], dy[face]
        # Reject flat background proposals before sampling the full face.
        light, dark = ref.argmax(), ref.argmin()
        peak = gray[yy+fy[light], xx+fx[light]].astype(np.int16)
        edges = peak-gray[yy+fy[dark], xx+fx[dark]] >= cfg["edge"]
        ids, counts = np.unique(yy[edges]*width+xx[edges], return_counts=True)
        points = ids[counts >= cfg["votes"]]
        for start in range(0, len(points), 512):
            y, x = np.divmod(points[start:start+512], width)
            samples = gray[y[:, None]+fy, x[:, None]+fx].astype(np.float32)
            samples -= samples.mean(axis=1, keepdims=True)
            lengths = np.linalg.norm(samples, axis=1)
            corr = np.einsum("ij,j->i", samples, ref) / np.maximum(lengths, 1)
            # A perfect float32 match may round above 1, invalidating Observation.
            ok = (lengths >= norm*cfg["min_contrast"]) & np.isfinite(corr) & (corr >= cfg["correlation"])
            for i in np.flatnonzero(ok):
                yield int(x[i]), int(y[i]), min(1.0, float(corr[i]))

    def match_occluded(self, image, poses=None, *, min_bottom=0, existing=(), species=None,
                       roi=None, budget_ms=None, candidate_limit=None):
        """Run optional color-independent occluded matching; returns deduplicated weak hits only."""
        if self.occluded_matcher is None:
            return []
        allowed_poses = None if poses is None else {(p[0], p[1], p[2]) for p in poses}
        return self.occluded_matcher.match(
            image,
            min_bottom=min_bottom,
            existing=existing,
            species=species,
            allowed_poses=allowed_poses,
            roi=roi,
            budget_ms=budget_ms, candidate_limit=candidate_limit,
        )

    def match_poses(self, image, poses, minimum, *, min_bottom=0, include_occluded=False):
        """Read-only matching of an explicit selection. No rotation or history updates."""
        # The color index and verification both visit this selection.
        if poses is not None and not isinstance(poses, (tuple, list)):
            poses = tuple(poses)
        if not poses:
            return [], []
        h, w = image.shape[:2]
        cache, predictions, boxes, scores = {}, [], [], []
        gray = None
        bgr_channels = None
        bgr_cdfs = None
        gray_channels = None
        gray_cdfs = None
        counts_buf = None
        use_fast_index = h * w < (1 << 31) and image.dtype == np.uint8
        can_prune_bgr = use_fast_index and image.ndim == 3 and image.shape[2] == 3
        tol = self.settings["anchor_tolerance"]
        pixel_tol = self.settings["pixel_tolerance"]
        threshold = self.settings["min_fraction"]
        # An anchor ay lies th-ay above the feet. Search the union of reachable
        # rows per color, so one tall candidate doesn't enlarge every scan.
        depths = {}
        if min_bottom:
            for _, _, _, _, th, anchors, *_ in poses:
                for color, _, ay in anchors:
                    depths[color] = max(depths.get(color, 0), th - ay)
        if can_prune_bgr and isinstance(tol, int) and tol >= 0:
            palette = list(dict.fromkeys(
                color for species, _, _, tw, th, anchors, *_ in poses
                if tw <= w and th <= h and species not in self.luma
                for color, _, _ in anchors
            ))
            _index_colors(image, palette, tol, depths, min_bottom, cache)
        for species, name, flip, tw, th, anchors, dx, dy, colors in poses:
            if tw > w or th > h:
                continue
            proposals = []
            gate = self.luma.get(species)
            contrast = self.settings.get("contrast_templates", {}).get(species)
            if (gate or contrast) and gray is None:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if contrast and ("poses" not in contrast or name in contrast["poses"]):
                pose = species, name, flip, tw, th, anchors, dx, dy, colors
                for l, t, score in self._contrast_hits(image, gray, pose, contrast, cache, min_bottom):
                    if score < max(minimum, self.settings["candidate_min_fraction"]):
                        continue
                    boxes.append([l, t, tw, th])
                    scores.append(score)
                    predictions.append(dict(box=[l, t, l+tw, t+th], score=score, source="external",
                                            species=species, pose=name, mirrored=flip))
            min_y = max(0, min_bottom - th)
            if gate:
                positions = _gate_positions(gray, (species, min_y), cache, image, gate,
                                            anchors, dx, dy, colors, tw, th, min_y, pixel_tol)
            else:
                for color, ax, ay in anchors:
                    ax, ay = int(ax), int(ay)
                    top = max(0, min_bottom - depths.get(color, 0))
                    key = color
                    if key not in cache:
                        low = tuple(max(0, v - tol) for v in color)
                        high = tuple(min(255, v + tol) for v in color)
                        points = cv2.findNonZero(cv2.inRange(image[top:], low, high))
                        if points is None:
                            cache[key] = None
                        else:
                            xs, ys = points.reshape(-1, 2).T
                            if top:
                                ys += top
                            flat = (ys * w + xs) if use_fast_index else None
                            cache[key] = (xs, ys, flat)
                    if cache[key] is None:
                        continue
                    xs, ys, flat = cache[key]
                    if use_fast_index:
                        valid = (xs >= ax) & (xs <= w - tw + ax) & (ys >= min_y + ay) & (ys <= h - th + ay)
                        proposals.append(flat[valid] - (ay * w + ax))
                    else:
                        x, y = xs - ax, ys - ay
                        valid = (x >= 0) & (y >= min_y) & (x + tw <= w) & (y + th <= h)
                        proposals.append(y[valid] * w + x[valid])
                if len(proposals) < 2:
                    continue
                if use_fast_index:
                    if counts_buf is None:
                        counts_buf = np.zeros(h * w, dtype=np.uint8)
                    positions = _dedupe_proposals(proposals, counts_buf)
                else:
                    ids, counts = np.unique(np.concatenate(proposals), return_counts=True)
                    positions = ids[counts >= 2]
            if not len(positions):
                continue
            cutoff = (max(threshold, self.settings["candidate_min_fraction"])
                      if species in self.strict_species else minimum)
            if gate and use_fast_index and len(positions) >= 64:
                if gray_channels is None:
                    gray_channels = (gray.ravel(),)
                    gray_cdfs = (_channel_cdf(gray),)
                positions = _prune_positions(positions, gray_channels, gray_cdfs, dx, dy, colors, w, pixel_tol, cutoff)
            elif not gate and can_prune_bgr and len(positions) >= 64:
                if bgr_channels is None:
                    b, g, r = cv2.split(image)
                    bgr_channels = (b.ravel(), g.ravel(), r.ravel())
                    bgr_cdfs = (_channel_cdf(b), _channel_cdf(g), _channel_cdf(r))
                positions = _prune_positions(positions, bgr_channels, bgr_cdfs, dx, dy, colors, w, pixel_tol, cutoff)
            if not len(positions):
                continue
            if use_fast_index and not gate:
                # Preserve ascending coordinate order for deterministic NMS tie-breaking.
                positions.sort()
            for start in range(0, len(positions), 512):
                yy, xx = np.divmod(positions[start:start + 512], w)
                source = gray[:, :, None] if gate else image
                sampled = source[yy[:, None] + dy, xx[:, None] + dx]
                ratio = (np.abs(sampled - colors).max(axis=2) <= pixel_tol).mean(axis=1)
                for i in np.flatnonzero(ratio >= cutoff):
                    l, t, score = int(xx[i]), int(yy[i]), float(ratio[i])
                    boxes.append([l, t, tw, th])
                    scores.append(score)
                    predictions.append(dict(box=[l, t, l + tw, t + th], score=score, source="external",
                                            species=species, pose=name, mirrored=flip))
        keep = cv2.dnn.NMSBoxes(boxes, scores, 0.0, self.iou) if boxes else []
        strong, weak = [], []
        # NMS processes higher scores first, so weak proposals cannot suppress a strong one.
        for i in np.asarray(keep).reshape(-1):
            (strong if scores[i] >= threshold else weak).append(predictions[i])
        if include_occluded and self.occluded_matcher is not None:
            occluded_hits = self.match_occluded(
                image,
                poses=poses,
                min_bottom=min_bottom,
                existing=strong + weak,
            )
            weak_cap = min(
                self.occluded_matcher.base_cfg["weak_max_score"],
                max(0.0, threshold - 1e-3),
            )
            for hit in occluded_hits:
                routed = dict(hit)
                routed["score"] = min(float(hit["raw_score"]), weak_cap)
                weak.append(routed)
        return strong, weak
