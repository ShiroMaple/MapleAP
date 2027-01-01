"""V132 nameplate localization-loss recovery.

Wraps ``src.scene.motion.Nameplate`` without changing normal tracking or
mutating the original glyph template.
"""
from dataclasses import dataclass
from math import hypot, isfinite
from typing import Optional, Tuple

import cv2
import numpy as np
import yaml

from src.decision.player_evidence import PlateSample
from src.decision.v09 import ROOT

Rect = Tuple[int, int, int, int]
Point = Tuple[int, int]


def _is_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and isfinite(value)


def _is_int(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def _normalize_rect(value, name: str) -> Rect:
    if not isinstance(value, (list, tuple)) or len(value) != 4 or not all(_is_int(v) for v in value):
        raise ValueError(f"Invalid rect for {name}")
    l, t, r, b = (int(v) for v in value)
    if l >= r or t >= b:
        raise ValueError(f"Invalid rect bounds for {name}")
    return (l, t, r, b)


def _normalize_rects(items, name: str) -> Tuple[Rect, ...]:
    seen = set()
    rects = []
    for item in items or ():
        rect = _normalize_rect(item, name)
        if rect not in seen:
            seen.add(rect)
            rects.append(rect)
    return tuple(rects)


@dataclass(frozen=True)
class RecoverySettings:
    timeout_s: float
    partial_top_ratio: float
    partial_min_rows: int
    partial_min_glyph_px: int
    partial_score: float
    partial_margin: float
    partial_search_px: int
    partial_confirm_frames: int
    full_score: float
    full_margin: float
    full_confirm_frames: int
    confirm_step_px: float
    ignore_rects: Tuple[Rect, ...] = ()
    area: Optional[Rect] = None
    plate_side: Optional[dict] = None

    def __post_init__(self) -> None:
        for key in ("timeout_s", "confirm_step_px"):
            val = getattr(self, key)
            if not _is_number(val) or val <= 0:
                raise ValueError(f"Invalid positive recovery parameter: {key}")
        for key in ("partial_score", "full_score"):
            val = getattr(self, key)
            if not _is_number(val) or not 0 < val <= 1:
                raise ValueError(f"Invalid score recovery parameter: {key}")
        for key in ("partial_top_ratio", "partial_margin", "full_margin"):
            val = getattr(self, key)
            if not _is_number(val) or not 0 < val < 1:
                raise ValueError(f"Invalid fraction recovery parameter: {key}")
        for key in ("partial_min_rows", "partial_min_glyph_px", "partial_search_px"):
            val = getattr(self, key)
            if not _is_int(val) or val <= 0:
                raise ValueError(f"Invalid integer recovery parameter: {key}")
        for key in ("partial_confirm_frames", "full_confirm_frames"):
            val = getattr(self, key)
            if not _is_int(val) or val < 2:
                raise ValueError(f"Confirmation frames must be >= 2: {key}")
        object.__setattr__(self, "ignore_rects", _normalize_rects(self.ignore_rects, "ignore_rects"))
        if self.area is not None:
            object.__setattr__(self, "area", _normalize_rect(self.area, "area"))


def validate_recovery_settings(options: dict, profile_name: str) -> RecoverySettings:
    if not isinstance(options, dict) or options.get("profile") != profile_name:
        raise ValueError("Invalid V132 recovery profile")
    try:
        return RecoverySettings(**{k: v for k, v in options.items() if k != "profile"})
    except TypeError as exc:
        raise ValueError("Invalid V132 recovery settings") from exc


def recovery_settings(profile: dict) -> RecoverySettings:
    name = profile["profile_name"]
    path = ROOT / "config/profiles" / name / "recovery_v132.yaml"
    if not path.is_file():
        raise ValueError(f"No V132 recovery profile for {name}")
    options = yaml.safe_load(path.read_text())
    options["plate_side"] = profile.get("loadout", {}).get("character", {}).get("plate_side")
    detection = profile["vision"]["detection"]
    studio = detection["sample_studio"]
    options.setdefault("area", studio.get("area"))
    options["ignore_rects"] = [rect for source in (detection["motion"], studio, options)
                               for rect in source.get("ignore_rects", ())]
    return validate_recovery_settings(options, name)


def _match_unique(
    image: np.ndarray,
    template: np.ndarray,
    min_score: float,
    min_margin: float,
    suppress_w: int,
    suppress_h: int,
) -> Tuple[Optional[Point], float, bool]:
    ih, iw = image.shape[:2]
    th, tw = template.shape[:2]
    if ih < th or iw < tw or not np.std(template):
        return None, 0.0, False
    scores = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    return _unique_peak(scores, min_score, min_margin, suppress_w, suppress_h)


def _unique_peak(scores, min_score, min_margin, suppress_w, suppress_h):
    """Consume a correlation plane and reject competing spatial hypotheses."""
    if not np.all(np.isfinite(scores)):
        scores = np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, score, _, (u, v) = cv2.minMaxLoc(scores)
    score = float(score)
    if score < min_score:
        return None, score, False
    scores[
        max(0, v - suppress_h // 2) : v + suppress_h // 2 + 1,
        max(0, u - suppress_w // 2) : u + suppress_w // 2 + 1,
    ] = -1.0
    second = float(scores.max())
    if score - second < min_margin:
        return None, score, True
    return (u, v), score, False


class RecoveringPlate:
    """Wrap a Nameplate with confirmed upper-partial and distant full recovery."""

    def __init__(self, plate, settings: RecoverySettings):
        self.head = None
        self.head_only = False
        self.observation = None
        self.plate = plate
        self.settings = settings
        # Keep an immutable snapshot so recovery never learns from or alters template.
        self._template = np.array(plate.template, copy=True)
        self._template.flags.writeable = False
        h = self._template.shape[0]
        rows = (
            min(h - 1, max(settings.partial_min_rows, int(round(h * settings.partial_top_ratio))))
            if h > 1
            else 0
        )
        if (
            rows >= settings.partial_min_rows
            and int(np.count_nonzero(self._template[:rows])) >= settings.partial_min_glyph_px
            and np.std(self._template[:rows])
        ):
            self._partial: Optional[np.ndarray] = self._template[:rows]
        else:
            self._partial = None
        side = settings.plate_side
        if side is not None and not (
            isinstance(side, dict) and _is_int(side.get("width"))
            and 0 < side["width"] <= self._template.shape[1] // 2
            and _is_int(side.get("min_pixels")) and side["min_pixels"] >= settings.partial_min_glyph_px
            and _is_number(side.get("min_score")) and settings.full_score <= side["min_score"] <= 1
        ):
            raise ValueError("Invalid side glyph recovery settings")
        self._reset_state()

    def _reset_state(self) -> None:
        self._partial_active = False
        self._anchor = None
        self._reset_candidate()

    def _reset_candidate(self) -> None:
        self._mode = None
        self._candidate = None
        self._streak = 0

    @property
    def center(self):
        return self.plate.center

    @center.setter
    def center(self, value) -> None:
        self.plate.center = value
        self.observation = None
        self._reset_state()

    def __getattr__(self, name: str):
        return getattr(self.plate, name)

    def _clip_rect(self, img_w: int, img_h: int, rect: Rect) -> Rect:
        l, t, r, b = rect
        al, at, ar, ab = (0, 0, img_w, img_h) if self.settings.area is None else self.settings.area
        return (
            max(0, al, l),
            max(0, at, t),
            min(img_w, ar, r),
            min(img_h, ab, b),
        )

    def _masked_glyphs(self, gray: np.ndarray, rect: Rect) -> np.ndarray:
        l, t, r, b = rect
        binary = np.array(self.plate.glyphs(gray[t:b, l:r]), copy=True)
        for il, it, ir, ib in self.settings.ignore_rects:
            xl, yt = max(l, il), max(t, it)
            xr, yb = min(r, ir), min(b, ib)
            if xl < xr and yt < yb:
                binary[yt - t : yb - t, xl - l : xr - l] = 0
        return binary

    def _search_full(self, gray: np.ndarray) -> Tuple[Optional[Point], float, bool]:
        img_h, img_w = gray.shape[:2]
        w, h = self.plate.size
        rect = self._clip_rect(img_w, img_h, (0, 0, img_w, img_h))
        if rect[2] - rect[0] < w or rect[3] - rect[1] < h:
            return None, 0.0, False
        binary = self._masked_glyphs(gray, rect)
        min_score = max(self.settings.full_score, self.plate.cfg.plate_score)
        min_margin = max(self.settings.full_margin, self.plate.cfg.plate_margin)
        hit, score, ambiguous = _match_unique(binary, self._template, min_score, min_margin, w, h)
        if hit is None:
            return None, score, ambiguous
        return (rect[0] + hit[0] + w // 2, rect[1] + hit[1] + h // 2), score, False

    def _search_partial(self, gray: np.ndarray, anchor: Point) -> Tuple[Optional[Point], float, bool]:
        if self._partial is None:
            return None, 0.0, False
        img_h, img_w = gray.shape[:2]
        w, h = self.plate.size
        ph = self._partial.shape[0]
        radius = self.settings.partial_search_px
        l, t = anchor[0] - w // 2, anchor[1] - h // 2
        rect = self._clip_rect(img_w, img_h, (l - radius, t - radius, l + w + radius, t + ph + radius))
        if rect[2] - rect[0] < w or rect[3] - rect[1] < ph:
            return None, 0.0, False
        binary = self._masked_glyphs(gray, rect)
        hit, score, ambiguous = _match_unique(
            binary,
            self._partial,
            self.settings.partial_score,
            self.settings.partial_margin,
            w,
            h,
        )
        side = self.settings.plate_side
        if hit is None and not ambiguous and side:
            # Match a visible end of the original glyphs within the local search.
            width = side["width"]
            hits = []
            for start in (0, w-width):
                part = self._template[:, start:start+width]
                if np.count_nonzero(part) < side["min_pixels"]:
                    continue
                region = binary[:, start:start+binary.shape[1]-w+width]
                point, confidence, tie = _match_unique(
                    region, part, side["min_score"], self.settings.partial_margin, w, h)
                if tie:
                    return None, confidence, True
                if point is not None:
                    hits.append((point, confidence))
            if len({point for point, _ in hits}) > 1:
                return None, score, True
            if hits:
                hit, score = hits[0]
        if hit is None or rect[1] + hit[1] + h > img_h:
            return None, score, ambiguous
        return (rect[0] + hit[0] + w // 2, rect[1] + hit[1] + h // 2), score, False

    def _confirm(self, mode: str, cand: Point, score: float, dx: int, dy: int):
        if self._candidate is not None and self._mode == mode:
            expected = (self._candidate[0] + dx, self._candidate[1] + dy)
            if hypot(cand[0] - expected[0], cand[1] - expected[1]) <= self.settings.confirm_step_px:
                self._streak += 1
            else:
                self._streak = 1
        else:
            self._mode = mode
            self._streak = 1
        self._candidate = cand
        needed = (
            self.settings.full_confirm_frames
            if mode == "full"
            else self.settings.partial_confirm_frames
        )
        if self._streak >= needed:
            self.plate.center = cand
            self._reset_candidate()
            if mode == "partial":
                self._partial_active = True
                self._anchor = cand
            else:
                self._reset_state()
            return cand, round(float(score), 3)
        return None, round(float(score), 3)

    def configure_head(self, cfg, poses):
        l, t, r, b = cfg["crop"]
        samples = [poses[side][t:b, l:r] for side in ("left", "right")]
        if not all(s.shape == (b-t, r-l) and s.size and s.std() for s in samples):
            raise ValueError("Invalid head recovery crop")
        self.head = cfg, samples

    def _head_hit(self, gray):
        cfg, samples = self.head
        dx, dy = cfg["origin"]
        x, y = self._anchor
        h, w = samples[0].shape
        radius = self.settings.partial_search_px
        l, t, r, b = self._clip_rect(gray.shape[1], gray.shape[0],
            (x+dx-radius, y+dy-radius, x+dx+w+radius, y+dy+h+radius))
        if r-l < w or b-t < h:
            return None
        scores = np.maximum.reduce([cv2.matchTemplate(gray[t:b, l:r], s, cv2.TM_CCOEFF_NORMED)
                                    for s in samples])
        _, best, _, (u, v) = cv2.minMaxLoc(scores)
        if best < cfg["score"]:
            return None
        scores[max(0,v-h):v+h+1, max(0,u-w):u+w+1] = -1
        if best - scores.max() < cfg["margin"]:
            return None
        cx, cy = l+u-dx, t+v-dy
        if any(il < l+u+w and l+u < ir and it < t+v+h and t+v < ib
               for il,it,ir,ib in self.settings.ignore_rects):
            return None
        if not (0 <= cx < gray.shape[1] and 0 <= cy < gray.shape[0]):
            return None
        return (cx, cy), best

    def _observed(self, kind, result, *, head="unknown"):
        """Keep the return contract intact. A head score is never a glyph score."""
        pending = kind in ("full", "partial") and result[0] is None
        self.observation = PlateSample(
            kind + "_pending" if pending else kind,
            None if head in ("hint", "pending") else float(result[1]),
            self._streak if pending else 0,
            head,
        )
        return result

    def locate(self, gray, delta):
        prior_head, self.head_only = self.head_only, False
        pos, score = self.plate.locate(gray, delta)
        if pos is not None:
            self._reset_state()
            return self._observed("full", (pos, score))

        dx, dy = int(round(delta[0])), int(round(delta[1]))
        if self._anchor is None:
            self._partial_active = False
            self._anchor = (self.plate.center[0] + dx, self.plate.center[1] + dy)
        else:
            self._anchor = (self._anchor[0] + dx, self._anchor[1] + dy)

        if self._partial_active:
            expected = (self.plate.center[0] + dx, self.plate.center[1] + dy)
            cand, pscore, ambiguous = self._search_partial(gray, expected)
            if cand is not None and hypot(cand[0] - expected[0], cand[1] - expected[1]) <= self.settings.confirm_step_px:
                self.plate.center = cand
                self._anchor = cand
                return self._observed("partial", (cand, round(float(pscore), 3)))
            self._partial_active = False
            self._reset_candidate()
            if ambiguous:
                return self._observed("ambiguous", (None, round(float(pscore), 3)))

        full_cand, fscore, full_ambiguous = self._search_full(gray)
        if full_ambiguous:
            self._reset_candidate()
            return self._observed("ambiguous", (None, round(float(fscore), 3)))
        if full_cand is not None:
            return self._observed("full", self._confirm("full", full_cand, fscore, dx, dy))

        part_cand, pscore, part_ambiguous = self._search_partial(gray, self._anchor)
        if part_ambiguous:
            self._reset_candidate()
            return self._observed("ambiguous", (None, round(float(pscore), 3)))
        if part_cand is not None:
            return self._observed("partial", self._confirm("partial", part_cand, pscore, dx, dy))

        if self.head is not None:
            hit = self._head_hit(gray)
            if hit is not None:
                point, confidence = hit
                if prior_head and hypot(point[0]-self._anchor[0], point[1]-self._anchor[1]) <= self.settings.confirm_step_px:
                    self.plate.center = self._anchor = point
                    result = point, confidence
                else:
                    result = self._confirm("head", point, confidence, dx, dy)
                self.head_only = result[0] is not None
                if self.head_only:
                    self._anchor = point
                    if self.head[0].get("anchor_only"):
                        # A short user capture can guide the next glyph
                        # search. It cannot authorize an action, clear the
                        # loss timeout, or substitute for a verified plate.
                        result = None, result[1]
                return self._observed("missing", result, head="hint" if self.head_only else "pending")
        self._reset_candidate()
        return self._observed("missing", (None, round(float(max(float(score), fscore, pscore)), 3)),
                              head="missing" if self.head is not None else "unknown")
