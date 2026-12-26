"""Optional offline-built platform atlas and lightweight landmark locator.

Coordinate convention:
    world = screen + offset    (offset = [dx, dy])

Data format (JSON, schema_version = 1):
    {
      "schema_version": 1,
      "map_id": str,
      "profile": str,
      "size": [width, height],
      "canvas_size": [canvas_width, canvas_height],
      "frames": [{"id": str, "offset": [dx, dy], ...}, ...],       # optional
      "landmarks": [
        {
          "id": str,
          "x": int, "y": int, "w": int, "h": int,
          "template": "relative/path.png"   # OR "template_b64": "<base64 PNG>"
        },
        ...
      ],
      "platforms": [{"id": str, "left": num, "right": num, "feet": num}, ...],
      "links": [{"lower": str, "upper": str, "side": "left" | "right"}, ...]
    }

No input, window, or GUI dependencies. All thresholds come from
``config/profiles/{profile}/atlas.yaml``.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import yaml

SCHEMA_VERSION = 1
VALID_COLOR_MODES = ("gray", "bgr")
VALID_LINK_SIDES = ("left", "right")
_REPO_ROOT = Path(__file__).resolve().parents[2]

_LOCATE_INT_KEYS = (
    "max_dy",
    "nms_radius_px",
    "max_peaks_per_landmark",
    "min_matches",
    "min_unique_matches",
    "min_span_x_px",
    "min_cluster_lead",
)
_LOCATE_FLOAT_KEYS = (
    "min_score",
    "min_peak_margin",
    "inlier_px",
    "min_score_lead",
    "min_std",
    "min_grad",
)
_STITCH_INT_KEYS = (
    "patch_w",
    "patch_h",
    "grid_cols",
    "grid_rows",
    "nms_radius_px",
    "max_dy",
    "min_matches",
)
_STITCH_FLOAT_KEYS = (
    "strip_y_min_ratio",
    "strip_y_max_ratio",
    "min_std",
    "min_grad",
    "min_score",
    "peak_margin",
    "inlier_px",
    "min_span_x_ratio",
)


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_num(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parse_size_pair(value: Any, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a [width, height] pair")
    w, h = value
    if not (_is_int(w) and _is_int(h) and w > 0 and h > 0):
        raise ValueError(f"{name} entries must be positive integers")
    return (w, h)


def default_atlas_config_path(profile: str) -> Path:
    if not _is_nonempty_str(profile) or "/" in profile or "\\" in profile or ".." in profile:
        raise ValueError(f"Invalid profile name: {profile!r}")
    return _REPO_ROOT / "config" / "profiles" / profile / "atlas.yaml"


def validate_locate_config(cfg: Any) -> dict[str, Any]:
    """Validate the ``locate`` section of ``atlas.yaml`` with no hidden defaults."""
    if not isinstance(cfg, Mapping):
        raise ValueError("atlas.locate must be a mapping")
    color_mode = cfg.get("color_mode")
    if color_mode not in VALID_COLOR_MODES:
        raise ValueError(f"Invalid atlas.locate.color_mode: {color_mode!r}")
    for key in _LOCATE_INT_KEYS:
        if key not in cfg or not _is_int(cfg[key]):
            raise ValueError(f"Invalid atlas.locate.{key}")
    for key in _LOCATE_FLOAT_KEYS:
        if key not in cfg or not _is_num(cfg[key]):
            raise ValueError(f"Invalid atlas.locate.{key}")
    max_offset_x = cfg.get("max_offset_x")
    if max_offset_x is not None and (not _is_int(max_offset_x) or max_offset_x <= 0):
        raise ValueError("Invalid atlas.locate.max_offset_x")
    if cfg["max_dy"] < 0 or cfg["nms_radius_px"] < 1 or cfg["max_peaks_per_landmark"] < 2:
        raise ValueError("Invalid atlas.locate search/peak parameters")
    if cfg["min_matches"] < 2:
        raise ValueError("atlas.locate.min_matches must be >= 2")
    if not (1 <= cfg["min_unique_matches"] <= cfg["min_matches"]):
        raise ValueError("Invalid atlas.locate.min_unique_matches")
    if cfg["min_span_x_px"] < 0 or cfg["min_cluster_lead"] < 0:
        raise ValueError("Invalid atlas.locate span/cluster parameters")
    if not (0.0 < cfg["min_score"] <= 1.0):
        raise ValueError("Invalid atlas.locate.min_score")
    if not (0.0 < cfg["min_peak_margin"] < 1.0) or not (0.0 < cfg["min_score_lead"] < 1.0):
        raise ValueError("Invalid atlas.locate margin/lead thresholds")
    if cfg["inlier_px"] <= 0 or cfg["inlier_px"] > cfg["nms_radius_px"]:
        raise ValueError("atlas.locate.inlier_px must be in (0, nms_radius_px]")
    if cfg["min_std"] <= 0 or cfg["min_grad"] <= 0:
        raise ValueError("Invalid atlas.locate texture thresholds")
    return dict(cfg)


def validate_stitch_config(cfg: Any) -> dict[str, Any]:
    """Validate the ``stitch`` section of ``atlas.yaml`` with no hidden defaults."""
    if not isinstance(cfg, Mapping):
        raise ValueError("atlas.stitch must be a mapping")
    color_mode = cfg.get("color_mode")
    if color_mode not in VALID_COLOR_MODES:
        raise ValueError(f"Invalid atlas.stitch.color_mode: {color_mode!r}")
    for key in _STITCH_INT_KEYS:
        if key not in cfg or not _is_int(cfg[key]):
            raise ValueError(f"Invalid atlas.stitch.{key}")
    for key in _STITCH_FLOAT_KEYS:
        if key not in cfg or not _is_num(cfg[key]):
            raise ValueError(f"Invalid atlas.stitch.{key}")
    if cfg["patch_w"] < 8 or cfg["patch_h"] < 8:
        raise ValueError("Invalid atlas.stitch patch dimensions")
    if cfg["grid_cols"] < 2 or cfg["grid_rows"] < 1:
        raise ValueError("Invalid atlas.stitch grid dimensions")
    if cfg["nms_radius_px"] < 1 or cfg["max_dy"] < 0 or cfg["min_matches"] < 2:
        raise ValueError("Invalid atlas.stitch matching parameters")
    if not (0.0 <= cfg["strip_y_min_ratio"] < cfg["strip_y_max_ratio"] <= 1.0):
        raise ValueError("Invalid atlas.stitch strip y ratios")
    if cfg["min_std"] <= 0 or cfg["min_grad"] <= 0:
        raise ValueError("Invalid atlas.stitch texture thresholds")
    if not (0.0 < cfg["min_score"] <= 1.0) or not (0.0 < cfg["peak_margin"] < 1.0):
        raise ValueError("Invalid atlas.stitch score/margin thresholds")
    if cfg["inlier_px"] <= 0 or cfg["inlier_px"] > cfg["nms_radius_px"]:
        raise ValueError("atlas.stitch.inlier_px must be in (0, nms_radius_px]")
    if not (0.0 < cfg["min_span_x_ratio"] < 1.0):
        raise ValueError("Invalid atlas.stitch.min_span_x_ratio")
    return dict(cfg)


def load_atlas_config(profile: str, config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate profile atlas YAML config."""
    path = Path(config_path) if config_path is not None else default_atlas_config_path(profile)
    if not path.is_file():
        raise FileNotFoundError(f"Atlas config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Atlas config must be a mapping: {path}")
    if raw.get("profile") != profile:
        raise ValueError(f"Atlas config profile mismatch: expected {profile!r}, got {raw.get('profile')!r}")
    return {
        "profile": profile,
        "locate": validate_locate_config(raw.get("locate")),
        "stitch": validate_stitch_config(raw.get("stitch")),
    }


def _to_match_image(bgr: np.ndarray, color_mode: str) -> np.ndarray:
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError("Expected uint8 BGR image with shape (height, width, 3)")
    if color_mode == "gray":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return np.ascontiguousarray(bgr)


def _texture_stats(gray: np.ndarray) -> tuple[float, float]:
    std = float(gray.std())
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = float(np.hypot(gx, gy).mean())
    return std, grad


def _suppress_peak(scores: np.ndarray, x: int, y: int, radius: int) -> None:
    h, w = scores.shape
    x0 = max(0, x - radius)
    y0 = max(0, y - radius)
    x1 = min(w, x + radius + 1)
    y1 = min(h, y + radius + 1)
    scores[y0:y1, x0:x1] = -2.0


def _decode_template(entry: Mapping[str, Any], base_dir: Path) -> np.ndarray:
    has_file = "template" in entry and entry["template"] is not None
    has_b64 = "template_b64" in entry and entry["template_b64"] is not None
    if has_file == has_b64:
        raise ValueError(f"Landmark {entry.get('id')!r} must define exactly one of 'template' or 'template_b64'")
    if has_file:
        rel = entry["template"]
        if not _is_nonempty_str(rel):
            raise ValueError(f"Landmark {entry.get('id')!r} has invalid 'template' path")
        rel_path = Path(rel)
        if rel_path.is_absolute():
            raise ValueError(f"Landmark {entry.get('id')!r} template path must be relative")
        resolved_base = base_dir.resolve()
        target = (resolved_base / rel_path).resolve()
        if not target.is_relative_to(resolved_base):
            raise ValueError(f"Landmark {entry.get('id')!r} template path escapes atlas directory")
        if not target.is_file():
            raise FileNotFoundError(f"Landmark {entry.get('id')!r} template not found: {target}")
        buf = np.fromfile(str(target), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    else:
        payload = entry["template_b64"]
        if not _is_nonempty_str(payload):
            raise ValueError(f"Landmark {entry.get('id')!r} has invalid 'template_b64'")
        if "," in payload and payload.lstrip().startswith("data:"):
            payload = payload.split(",", 1)[1]
        try:
            raw = base64.b64decode(payload, validate=True)
        except Exception as exc:
            raise ValueError(f"Landmark {entry.get('id')!r} has invalid base64 template") from exc
        buf = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Landmark {entry.get('id')!r} template failed to decode as BGR image")
    return img


def encode_png_b64(bgr: np.ndarray) -> str:
    """Encode a BGR uint8 image as lossless PNG base64 string."""
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Failed to encode image as PNG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


@dataclass(frozen=True)
class _Landmark:
    id: str
    x: int
    y: int
    w: int
    h: int
    template: np.ndarray
    bgr: np.ndarray


class PlatformAtlas:
    """Validated map landmark locator and static platform/link metadata."""

    def __init__(
        self,
        *,
        map_id: str,
        profile: str,
        size: tuple[int, int],
        canvas_size: tuple[int, int],
        landmarks: Sequence[_Landmark],
        platforms: Sequence[dict[str, Any]],
        links: Sequence[dict[str, Any]],
        locate_cfg: dict[str, Any],
        frames: Sequence[dict[str, Any]] = (),
    ) -> None:
        self.map_id = map_id
        self.profile = profile
        self.size = size
        self.canvas_size = canvas_size
        self._landmarks = tuple(landmarks)
        self._platforms = tuple(dict(p) for p in platforms)
        self._links = tuple(dict(k) for k in links)
        self._frames = tuple(dict(f) for f in frames)
        self.locate_cfg = dict(locate_cfg)

    @property
    def platforms(self) -> list[dict[str, Any]]:
        return [dict(p) for p in self._platforms]

    @property
    def links(self) -> list[dict[str, Any]]:
        return [dict(k) for k in self._links]

    @property
    def landmark_ids(self) -> list[str]:
        return [lm.id for lm in self._landmarks]

    @property
    def frames(self) -> list[dict[str, Any]]:
        return [dict(f) for f in self._frames]

    @classmethod
    def load(
        cls,
        path: str | Path,
        profile: str,
        size: Sequence[int],
        *,
        config_path: str | Path | None = None,
    ) -> "PlatformAtlas":
        """Load and validate an atlas JSON bound to ``profile`` and ``size=(width, height)``."""
        if not _is_nonempty_str(profile):
            raise ValueError("profile must be a non-empty string")
        req_size = _parse_size_pair(size, "size")
        atlas_path = Path(path)
        if not atlas_path.is_file():
            raise FileNotFoundError(f"Atlas file not found: {atlas_path}")
        raw = json.loads(atlas_path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("Atlas JSON root must be an object")
        if raw.get("profile") != profile:
            raise ValueError(f"Atlas profile mismatch: expected {profile!r}, got {raw.get('profile')!r}")
        declared_size = _parse_size_pair(raw.get("size"), "atlas.size")
        if declared_size != req_size:
            raise ValueError(f"Atlas size mismatch: expected {req_size}, got {declared_size}")
        cfg = load_atlas_config(profile, config_path=config_path)
        return cls.from_dict(raw, profile, req_size, cfg["locate"], base_dir=atlas_path.parent)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        profile: str,
        size: Sequence[int],
        locate_cfg: Mapping[str, Any],
        *,
        base_dir: str | Path | None = None,
    ) -> "PlatformAtlas":
        """Validate an in-memory atlas dict and construct a ``PlatformAtlas``."""
        if not isinstance(data, Mapping):
            raise ValueError("Atlas JSON root must be an object")
        req_size = _parse_size_pair(size, "size")
        cfg = validate_locate_config(locate_cfg)

        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported atlas schema_version: {data.get('schema_version')!r}")
        map_id = data.get("map_id")
        if not _is_nonempty_str(map_id):
            raise ValueError("Atlas map_id must be a non-empty string")
        map_id = map_id.strip()
        if data.get("profile") != profile:
            raise ValueError(f"Atlas profile mismatch: expected {profile!r}, got {data.get('profile')!r}")
        declared_size = _parse_size_pair(data.get("size"), "atlas.size")
        if declared_size != req_size:
            raise ValueError(f"Atlas size mismatch: expected {req_size}, got {declared_size}")
        canvas_size = _parse_size_pair(data.get("canvas_size"), "atlas.canvas_size")
        cw, ch = canvas_size
        if cw < req_size[0] or ch < req_size[1]:
            raise ValueError(f"atlas.canvas_size {canvas_size} must be >= atlas.size {req_size}")

        root_dir = Path(base_dir) if base_dir is not None else Path.cwd()
        raw_landmarks = data.get("landmarks")
        if not isinstance(raw_landmarks, list):
            raise ValueError("atlas.landmarks must be a list")
        landmarks: list[_Landmark] = []
        seen_lm: set[str] = set()
        for entry in raw_landmarks:
            if not isinstance(entry, Mapping):
                raise ValueError("Each landmark must be an object")
            lm_id = entry.get("id")
            if not _is_nonempty_str(lm_id):
                raise ValueError("Landmark id must be a non-empty string")
            lm_id = lm_id.strip()
            if lm_id in seen_lm:
                raise ValueError(f"Duplicate landmark id: {lm_id!r}")
            seen_lm.add(lm_id)
            x, y, w, h = entry.get("x"), entry.get("y"), entry.get("w"), entry.get("h")
            if not all(_is_int(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
                raise ValueError(f"Landmark {lm_id!r} has invalid bbox {(x, y, w, h)}")
            if x < 0 or y < 0 or x + w > cw or y + h > ch:
                raise ValueError(f"Landmark {lm_id!r} bbox exceeds canvas_size {canvas_size}")
            bgr = _decode_template(entry, root_dir)
            if bgr.shape[1] != w or bgr.shape[0] != h:
                raise ValueError(
                    f"Landmark {lm_id!r} template size {(bgr.shape[1], bgr.shape[0])} != bbox {(w, h)}"
                )
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            std, grad = _texture_stats(gray)
            if std < cfg["min_std"] or grad < cfg["min_grad"]:
                raise ValueError(
                    f"Landmark {lm_id!r} texture too weak (std={std:.1f}, grad={grad:.1f})"
                )
            tpl = gray if cfg["color_mode"] == "gray" else np.ascontiguousarray(bgr)
            landmarks.append(_Landmark(id=lm_id, x=x, y=y, w=w, h=h, template=tpl, bgr=bgr))

        raw_platforms = data.get("platforms", [])
        if not isinstance(raw_platforms, list):
            raise ValueError("atlas.platforms must be a list")
        platforms: list[dict[str, Any]] = []
        platform_by_id: dict[str, dict[str, Any]] = {}
        for entry in raw_platforms:
            if not isinstance(entry, Mapping):
                raise ValueError("Each platform must be an object")
            pid = entry.get("id")
            if not _is_nonempty_str(pid):
                raise ValueError("Platform id must be a non-empty string")
            pid = pid.strip()
            if pid in platform_by_id:
                raise ValueError(f"Duplicate platform id: {pid!r}")
            left, right, feet = entry.get("left"), entry.get("right"), entry.get("feet")
            if not (_is_num(left) and _is_num(right) and _is_num(feet)):
                raise ValueError(f"Platform {pid!r} coordinates must be finite numbers")
            if not (0.0 <= float(left) < float(right) <= float(cw)):
                raise ValueError(f"Platform {pid!r} horizontal span [{left}, {right}] out of canvas [0, {cw}]")
            if not (0.0 <= float(feet) <= float(ch)):
                raise ValueError(f"Platform {pid!r} feet {feet} out of canvas [0, {ch}]")
            item = {"id": pid, "left": float(left), "right": float(right), "feet": float(feet)}
            platforms.append(item)
            platform_by_id[pid] = item

        raw_links = data.get("links", [])
        if not isinstance(raw_links, list):
            raise ValueError("atlas.links must be a list")
        links: list[dict[str, Any]] = []
        seen_links: set[tuple[str, str, str]] = set()
        for entry in raw_links:
            if not isinstance(entry, Mapping):
                raise ValueError("Each link must be an object")
            lower = entry.get("lower")
            upper = entry.get("upper")
            side = entry.get("side")
            if lower not in platform_by_id or upper not in platform_by_id:
                raise ValueError(f"Link references unknown platform: lower={lower!r}, upper={upper!r}")
            if lower == upper:
                raise ValueError(f"Link cannot connect platform {lower!r} to itself")
            if side not in VALID_LINK_SIDES:
                raise ValueError(f"Link side must be one of {VALID_LINK_SIDES}, got {side!r}")
            if platform_by_id[lower]["feet"] <= platform_by_id[upper]["feet"]:
                raise ValueError(
                    f"Link {lower!r}->{upper!r} invalid vertical order: lower.feet must be > upper.feet"
                )
            key = (lower, upper, side)
            if key in seen_links:
                raise ValueError(f"Duplicate link: {key!r}")
            seen_links.add(key)
            links.append({"lower": lower, "upper": upper, "side": side})

        raw_frames = data.get("frames", [])
        if not isinstance(raw_frames, list):
            raise ValueError("atlas.frames must be a list")
        frames = [dict(f) for f in raw_frames if isinstance(f, Mapping)]

        return cls(
            map_id=map_id,
            profile=profile,
            size=req_size,
            canvas_size=canvas_size,
            landmarks=landmarks,
            platforms=platforms,
            links=links,
            locate_cfg=cfg,
            frames=frames,
        )

    def _result(
        self,
        status: str,
        reason: str,
        *,
        offset: list[float] | None = None,
        matches: list[dict[str, Any]] | None = None,
        unique_count: int = 0,
        score: float = 0.0,
        candidates: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return {
            "status": status,
            "offset": offset,
            "map_id": self.map_id,
            "profile": self.profile,
            "matches": matches if matches is not None else [],
            "match_count": len(matches) if matches is not None else 0,
            "unique_count": unique_count,
            "score": float(score),
            "reason": reason,
            "candidates": candidates if candidates is not None else [],
        }

    def locate(self, bgr: np.ndarray, *, near=None, radius=None) -> dict[str, Any]:
        """Locate camera offset ``[dx, dy]`` such that ``world = screen + offset``.

        Returns dict with ``status`` in ``{'ok', 'lost', 'ambiguous'}``.
        """
        cfg = self.locate_cfg
        img = _to_match_image(bgr, cfg["color_mode"])
        h, w = img.shape[:2]
        if (w, h) != self.size:
            raise ValueError(f"Frame size {(w, h)} does not match atlas size {self.size}")
        if not self._landmarks:
            return self._result("lost", "no_landmarks")

        max_dy = cfg["max_dy"]
        max_dx = cfg["max_offset_x"]
        min_score = cfg["min_score"]
        min_margin = cfg["min_peak_margin"]
        nms_r = cfg["nms_radius_px"]
        max_peaks = cfg["max_peaks_per_landmark"]
        inlier_px = cfg["inlier_px"]
        min_matches = cfg["min_matches"]
        min_unique = cfg["min_unique_matches"]
        min_span_x = cfg["min_span_x_px"]
        min_cluster_lead = cfg["min_cluster_lead"]
        min_score_lead = cfg["min_score_lead"]

        votes: list[dict[str, Any]] = []
        ambiguous_single = False

        for lm in self._landmarks:
            y0 = max(0, lm.y - max_dy)
            y1 = min(h, lm.y + lm.h + max_dy)
            if max_dx is not None:
                x0 = max(0, lm.x - max_dx)
                x1 = min(w, lm.x + lm.w + max_dx)
            else:
                x0, x1 = 0, w
            if near is not None:
                # Optical motion restricts the search, never supplies a vote.
                cx, cy = round(lm.x-near[0]), round(lm.y-near[1])
                x0, x1 = max(x0, cx-radius), min(x1, cx+lm.w+radius)
                y0, y1 = max(y0, cy-radius), min(y1, cy+lm.h+radius)
            if y1 - y0 < lm.h or x1 - x0 < lm.w:
                continue
            strip = img[y0:y1, x0:x1]
            res = cv2.matchTemplate(strip, lm.template, cv2.TM_CCOEFF_NORMED)
            if not np.isfinite(res).all():
                np.nan_to_num(res, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
            work = res.copy()
            _, best_val, _, (ux, uy) = cv2.minMaxLoc(work)
            if best_val < min_score:
                continue
            _suppress_peak(work, ux, uy, nms_r)
            _, next_val, _, (nx, ny) = cv2.minMaxLoc(work)
            raw_peaks: list[tuple[int, int, float]] = [(ux, uy, float(best_val))]
            while len(raw_peaks) < max_peaks and next_val >= min_score:
                raw_peaks.append((nx, ny, float(next_val)))
                _suppress_peak(work, nx, ny, nms_r)
                _, next_val, _, (nx, ny) = cv2.minMaxLoc(work)
            top_other = raw_peaks[1][2] if len(raw_peaks) > 1 else float(next_val)
            if raw_peaks[0][2] - top_other < min_margin:
                ambiguous_single = True
            for idx, (px, py, score) in enumerate(raw_peaks):
                other = top_other if idx == 0 else raw_peaks[0][2]
                sx = x0 + px
                sy = y0 + py
                votes.append(
                    {
                        "id": lm.id,
                        "score": score,
                        "margin": float(score - other),
                        "screen": [sx, sy],
                        "world": [lm.x, lm.y],
                        "offset": [float(lm.x - sx), float(lm.y - sy)],
                    }
                )

        if not votes:
            return self._result("lost", "no_matches")

        # Order-independent clustering: seed one hypothesis per vote, keep best vote per landmark.
        clusters: list[dict[str, Any]] = []
        seen_clusters: set[tuple[frozenset[str], int, int]] = set()
        for seed in votes:
            sdx, sdy = seed["offset"]
            best_per_lm: dict[str, dict[str, Any]] = {}
            for vote in votes:
                vdx, vdy = vote["offset"]
                if math.hypot(vdx - sdx, vdy - sdy) <= inlier_px:
                    prev = best_per_lm.get(vote["id"])
                    if prev is None or vote["score"] > prev["score"]:
                        best_per_lm[vote["id"]] = vote
            members = sorted(best_per_lm.values(), key=lambda m: (-m["score"], m["id"]))
            dxs = [m["offset"][0] for m in members]
            dys = [m["offset"][1] for m in members]
            mdx = float(np.median(dxs))
            mdy = float(np.median(dys))
            sig = (frozenset(best_per_lm.keys()), int(round(mdx)), int(round(mdy)))
            if sig in seen_clusters:
                continue
            seen_clusters.add(sig)
            wxs = [m["world"][0] for m in members]
            span_x = max(wxs) - min(wxs)
            unique_cnt = sum(1 for m in members if m["margin"] >= min_margin)
            mean_score = float(np.mean([m["score"] for m in members]))
            clusters.append(
                {
                    "offset": [mdx, mdy],
                    "count": len(members),
                    "unique_count": unique_cnt,
                    "span_x": span_x,
                    "score": mean_score,
                    "members": members,
                }
            )

        clusters.sort(
            key=lambda c: (
                c["count"] >= min_matches and c["span_x"] >= min_span_x,
                c["count"],
                c["unique_count"],
                c["score"],
            ),
            reverse=True,
        )
        summaries = [
            {
                "offset": c["offset"],
                "count": c["count"],
                "unique_count": c["unique_count"],
                "span_x": c["span_x"],
                "score": round(c["score"], 4),
            }
            for c in clusters[:4]
        ]

        best = clusters[0]
        if best["count"] < min_matches:
            if ambiguous_single:
                return self._result("ambiguous", "ambiguous_single_landmark", candidates=summaries)
            return self._result("lost", "insufficient_matches", candidates=summaries)
        if best["span_x"] < min_span_x:
            return self._result("lost", "insufficient_span", candidates=summaries)

        competing = [
            c
            for c in clusters[1:]
            if c["count"] >= min_matches
            and math.hypot(c["offset"][0] - best["offset"][0], c["offset"][1] - best["offset"][1]) > inlier_px
        ]
        if competing:
            runner = max(competing, key=lambda c: (c["count"], c["score"]))
            lead = best["count"] - runner["count"]
            if lead < min_cluster_lead:
                return self._result("ambiguous", "competing_offset", candidates=summaries)
            if lead == 0 and best["score"] - runner["score"] < min_score_lead:
                return self._result("ambiguous", "competing_offset", candidates=summaries)
            if lead == 1 and runner["score"] > best["score"] + min_score_lead:
                return self._result("ambiguous", "competing_offset", candidates=summaries)

        if best["unique_count"] < min_unique:
            return self._result("ambiguous", "no_unique_landmark", candidates=summaries)

        return self._result(
            "ok",
            "ok",
            offset=best["offset"],
            matches=best["members"],
            unique_count=best["unique_count"],
            score=best["score"],
            candidates=summaries,
        )

    def check_landmark_uniqueness(
        self,
        canvas_bgr: np.ndarray,
        *,
        warn_margin: float | None = None,
    ) -> list[dict[str, Any]]:
        """Check each landmark against the stitched canvas inside ``max_dy`` for duplicates."""
        cfg = self.locate_cfg
        img = _to_match_image(canvas_bgr, cfg["color_mode"])
        ch, cw = img.shape[:2]
        if (cw, ch) != self.canvas_size:
            raise ValueError(f"Canvas size {(cw, ch)} != atlas canvas_size {self.canvas_size}")
        margin_req = cfg["min_peak_margin"] if warn_margin is None else warn_margin
        max_dy = cfg["max_dy"]
        nms_r = cfg["nms_radius_px"]
        report: list[dict[str, Any]] = []
        for lm in self._landmarks:
            y0 = max(0, lm.y - max_dy)
            y1 = min(ch, lm.y + lm.h + max_dy)
            strip = img[y0:y1, :]
            res = cv2.matchTemplate(strip, lm.template, cv2.TM_CCOEFF_NORMED)
            if not np.isfinite(res).all():
                np.nan_to_num(res, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
            self_x, self_y = lm.x, lm.y - y0
            self_score = float(res[self_y, self_x])
            _suppress_peak(res, self_x, self_y, nms_r)
            _, sec_score, _, (sx, sy) = cv2.minMaxLoc(res)
            margin = self_score - float(sec_score)
            report.append(
                {
                    "id": lm.id,
                    "self_score": round(self_score, 4),
                    "second_score": round(float(sec_score), 4),
                    "second_at": [int(sx), int(y0 + sy)],
                    "margin": round(margin, 4),
                    "unique": margin >= margin_req,
                }
            )
        return report


def _extract_stitch_anchors(img: np.ndarray, gray: np.ndarray, cfg: dict[str, Any]) -> list[tuple[int, int, np.ndarray]]:
    h, w = gray.shape
    pw, ph = cfg["patch_w"], cfg["patch_h"]
    if h < ph or w < pw:
        return []
    y_min = int(round(h * cfg["strip_y_min_ratio"]))
    y_max = int(round(h * cfg["strip_y_max_ratio"])) - ph
    if y_max < y_min:
        return []
    xs = np.linspace(0, w - pw, cfg["grid_cols"], dtype=int)
    ys = np.linspace(y_min, y_max, cfg["grid_rows"], dtype=int) if cfg["grid_rows"] > 1 else [y_min]
    anchors: list[tuple[int, int, np.ndarray]] = []
    for y in sorted(set(int(v) for v in ys)):
        for x in sorted(set(int(v) for v in xs)):
            gpatch = gray[y:y + ph, x:x + pw]
            std, grad = _texture_stats(gpatch)
            if std < cfg["min_std"] or grad < cfg["min_grad"]:
                continue
            tpl = gpatch if cfg["color_mode"] == "gray" else np.ascontiguousarray(img[y:y + ph, x:x + pw])
            anchors.append((x, y, tpl))
    return anchors


def _match_pair_offset(
    ref_img: np.ndarray,
    ref_gray: np.ndarray,
    ref_anchors: Sequence[tuple[int, int, np.ndarray]],
    cand_img: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[tuple[int, int] | None, dict[str, Any]]:
    """Estimate ``(dx, dy)`` such that ``pos_in_ref = pos_in_cand + (dx, dy)``."""
    h, w = ref_gray.shape
    pw, ph = cfg["patch_w"], cfg["patch_h"]
    max_dy = cfg["max_dy"]
    min_score = cfg["min_score"]
    peak_margin = cfg["peak_margin"]
    nms_r = cfg["nms_radius_px"]
    inlier_px = cfg["inlier_px"]
    min_matches = cfg["min_matches"]
    min_span_x = w * cfg["min_span_x_ratio"]

    votes: list[tuple[int, int, int, float]] = []
    for ax, ay, tpl in ref_anchors:
        y0 = max(0, ay - max_dy)
        y1 = min(h, ay + ph + max_dy)
        if y1 - y0 < ph:
            continue
        strip = cand_img[y0:y1, :]
        res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)
        if not np.isfinite(res).all():
            np.nan_to_num(res, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, best, _, (bx, by) = cv2.minMaxLoc(res)
        if best < min_score:
            continue
        _suppress_peak(res, bx, by, nms_r)
        _, second, _, _ = cv2.minMaxLoc(res)
        if best - second < peak_margin:
            continue
        votes.append((ax - bx, ay - (y0 + by), ax, float(best)))

    if len(votes) < min_matches:
        return None, {"reason": "insufficient_anchors", "anchors": len(votes)}

    clusters: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int]] = set()
    for sdx, sdy, _, _ in votes:
        members = [v for v in votes if math.hypot(v[0] - sdx, v[1] - sdy) <= inlier_px]
        if len(members) < min_matches:
            continue
        mdx = int(round(float(np.median([m[0] for m in members]))))
        mdy = int(round(float(np.median([m[1] for m in members]))))
        sig = (len(members), mdx, mdy)
        if sig in seen:
            continue
        seen.add(sig)
        span_x = max(m[2] for m in members) - min(m[2] for m in members)
        if span_x < min_span_x:
            continue
        clusters.append(
            {
                "offset": (mdx, mdy),
                "count": len(members),
                "span_x": span_x,
                "score": float(np.mean([m[3] for m in members])),
            }
        )

    if not clusters:
        return None, {"reason": "no_consensus", "anchors": len(votes)}

    clusters.sort(
        key=lambda c: (c["count"], math.hypot(c["offset"][0], c["offset"][1]), c["score"]),
        reverse=True,
    )
    best = clusters[0]
    for other in clusters[1:]:
        if math.hypot(other["offset"][0] - best["offset"][0], other["offset"][1] - best["offset"][1]) > inlier_px:
            if other["count"] == best["count"]:
                return None, {"reason": "ambiguous_overlap", "clusters": clusters[:3]}
    return best["offset"], {"count": best["count"], "span_x": best["span_x"], "score": round(best["score"], 4)}


def stitch_horizontal_frames(
    frames: Sequence[np.ndarray],
    stitch_cfg: Mapping[str, Any],
    *,
    frame_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Stitch same-resolution overlapping frames into a crisp reference canvas.

    Uses nearest-to-frame-center pixel ownership (no blending/ghosting) so manual
    landmark crops match runtime frames cleanly.
    """
    cfg = validate_stitch_config(stitch_cfg)
    if not frames:
        raise ValueError("At least one frame is required to stitch")
    if frame_ids is not None and len(frame_ids) != len(frames):
        raise ValueError("frame_ids length must match frames length")
    ids = [str(i) for i in frame_ids] if frame_ids is not None else [str(i) for i in range(len(frames))]
    if len(set(ids)) != len(ids):
        raise ValueError("frame_ids must be unique")

    first = frames[0]
    if not isinstance(first, np.ndarray) or first.ndim != 3 or first.shape[2] != 3 or first.dtype != np.uint8:
        raise ValueError("Frames must be uint8 BGR arrays with shape (height, width, 3)")
    h, w = first.shape[:2]
    for fid, frame in zip(ids[1:], frames[1:]):
        if not isinstance(frame, np.ndarray) or frame.shape != (h, w, 3) or frame.dtype != np.uint8:
            raise ValueError(f"Frame {fid!r} resolution mismatch: expected {(w, h)}")

    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    match_imgs = grays if cfg["color_mode"] == "gray" else [np.ascontiguousarray(f) for f in frames]
    anchor_cache: dict[int, list[tuple[int, int, np.ndarray]]] = {}

    placed: dict[int, tuple[int, int]] = {0: (0, 0)}
    meta: dict[int, dict[str, Any]] = {
        0: {"id": ids[0], "anchor_count": 0, "score": 1.0, "matched_to": None}
    }
    placed_order: list[int] = [0]
    unplaced = list(range(1, len(frames)))

    while unplaced:
        matched_idx: int | None = None
        best_match: tuple[int, int, int, dict[str, Any]] | None = None
        # Prefer matching in order against already-placed frames (most recent first).
        for cand in unplaced:
            local_best: tuple[int, int, int, dict[str, Any]] | None = None
            for ref in reversed(placed_order):
                if ref not in anchor_cache:
                    anchor_cache[ref] = _extract_stitch_anchors(match_imgs[ref], grays[ref], cfg)
                shift, info = _match_pair_offset(
                    match_imgs[ref], grays[ref], anchor_cache[ref], match_imgs[cand], cfg
                )
                if shift is None:
                    continue
                rx, ry = placed[ref]
                cand_info = {**info, "matched_to": ids[ref]}
                choice = (rx + shift[0], ry + shift[1], ref, cand_info)
                if local_best is None or (cand_info["count"], cand_info["score"]) > (
                    local_best[3]["count"],
                    local_best[3]["score"],
                ):
                    local_best = choice
            if local_best is not None:
                matched_idx = cand
                best_match = local_best
                break
        if matched_idx is None or best_match is None:
            missing = [ids[i] for i in unplaced]
            raise ValueError(f"Could not stitch overlapping frame(s): {missing}")
        ox, oy, _, cand_info = best_match
        placed[matched_idx] = (ox, oy)
        meta[matched_idx] = {
            "id": ids[matched_idx],
            "anchor_count": int(cand_info["count"]),
            "score": float(cand_info["score"]),
            "matched_to": cand_info["matched_to"],
        }
        placed_order.append(matched_idx)
        unplaced.remove(matched_idx)

    min_ox = min(ox for ox, _ in placed.values())
    min_oy = min(oy for _, oy in placed.values())
    norm_placed = {i: (ox - min_ox, oy - min_oy) for i, (ox, oy) in placed.items()}
    cw = max(ox + w for ox, _ in norm_placed.values())
    ch = max(oy + h for _, oy in norm_placed.values())

    canvas = np.zeros((ch, cw, 3), dtype=np.uint8)
    best_dist = np.full((ch, cw), float("inf"), dtype=np.float32)
    xs = np.abs(np.arange(w, dtype=np.float32) - (w - 1) * 0.5)
    for i in placed_order:
        ox, oy = norm_placed[i]
        region_dist = best_dist[oy:oy + h, ox:ox + w]
        take = xs[None, :] < region_dist
        canvas[oy:oy + h, ox:ox + w][take] = frames[i][take]
        region_dist[take] = np.broadcast_to(xs[None, :], (h, w))[take]

    frame_entries = [
        {
            "id": meta[i]["id"],
            "offset": [int(norm_placed[i][0]), int(norm_placed[i][1])],
            "anchor_count": meta[i]["anchor_count"],
            "score": meta[i]["score"],
            "matched_to": meta[i]["matched_to"],
        }
        for i in range(len(frames))
    ]
    return {
        "size": [int(w), int(h)],
        "canvas_size": [int(cw), int(ch)],
        "canvas": canvas,
        "frames": frame_entries,
    }
