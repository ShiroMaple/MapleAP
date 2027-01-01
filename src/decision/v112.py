"""Opt-in stability overlay for the frozen scene and execution stack."""
from math import isfinite
import os
from time import perf_counter

import cv2
import numpy as np
import yaml

from src.core import frame_work
from src.decision.v09 import ROOT
from src.scene.dynamic import DynamicScene
from src.scene.ground_shift import estimate_ground_shift
from src.scene.motion import Camera


def settings(profile):
    name = profile["profile_name"]
    path = ROOT / "config/profiles" / name / "v112.yaml"
    if not path.is_file():
        raise ValueError(f"Missing camera calibration for {name}")
    cfg = yaml.safe_load(path.read_text())
    w, h = profile["vision"]["detection"]["mob_appearance"]["frame_size"]
    if cfg["profile"] != name or not cfg["camera_exclusions"]:
        raise ValueError("Incorrect camera calibration")
    for rect in cfg["camera_exclusions"]:
        l, t, r, b = rect
        if any(type(v) is not int for v in rect) or not (0 <= l < r <= w and 0 <= t < b <= h):
            raise ValueError("Invalid camera exclusion")
    for key in ("confirm_frames", "tail_frames"):
        if type(cfg[key]) is not int or cfg[key] < 2:
            raise ValueError(f"Invalid {key}")
    for key in ("recovery_sec", "tail_sec"):
        if not isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"Invalid {key}")
    return cfg


def trial_profile(profile, attack_reach=None):
    """Apply the horizontal range only to this trial's perception and policy."""
    if attack_reach is None:
        attack_reach = (profile["combat"]["attack_reach_x"] if "loadout" in profile
                        else settings(profile)["attack_reach_px"])
    combat = profile["combat"]
    width = profile["vision"]["detection"]["mob_appearance"]["frame_size"][0]
    if not isfinite(attack_reach) or not combat["facing_deadzone_px"] < attack_reach <= width:
        raise ValueError(f"--attack-reach must exceed {combat['facing_deadzone_px']} and be <= {width} px")
    return dict(profile, combat=dict(combat, attack_reach_x=float(attack_reach)))


class LostTranslation(Exception):
    """The current image cannot replace the last trusted reference."""


class MeasuredCamera(Camera):
    """Same optical flow gates as V0.6, with vote counts and a retained anchor."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._reference_work = None
        self._prepare_reference = os.environ.get("MAPLEAP_CAMERA_PREFETCH") != "0"

    @staticmethod
    def _features(old, valid):
        start = perf_counter()
        points = cv2.goodFeaturesToTrack(old, 320, .01, 10, mask=valid)
        return points, frame_work.elapsed(start)

    @staticmethod
    def _tracks(old, valid, gray, prepared=None):
        """Optical flow is always computed with the new image and both masks."""
        features = None
        if prepared is not None:
            try:
                features = prepared.result()
            except Exception:
                # A failed optimization supplies no evidence.
                pass
        points, features_ms = features if features is not None else MeasuredCamera._features(old, valid)
        if points is None or len(points) < 12:
            return points, None, features_ms, 0.
        start = perf_counter()
        moved, found, err = cv2.calcOpticalFlowPyrLK(old, gray, points, None)
        back, returned, _ = cv2.calcOpticalFlowPyrLK(gray, old, moved, None)
        return points, (moved, found, err, back, returned), features_ms, frame_work.elapsed(start)

    def _arguments(self, old, valid, gray):
        pair = getattr(self, "_reference_work", None)
        if pair is not None and pair[0][0] is old and pair[0][1] is valid:
            return old, valid, gray, pair[1]
        return old, valid, gray

    def prepare_pixels(self, frame):
        # A reset or a different reference cannot consume this prediction.
        if self.previous is not None:
            frame_work.prefetch(self._tracks, *self._arguments(*self.previous, frame_work.grayscale(frame)))

    def inspect(self, gray, boxes=(), reset=False):
        # Compute corners for the NEXT observation during current-frame ground
        # checks. Never retain a failed translation or skip present-frame flow.
        result = self._inspect(gray, boxes, reset)
        old = getattr(self, "_reference_work", None)
        self._reference_work = None
        if old is not None:
            old[1].cancel()
        if getattr(self, "_prepare_reference", False) and self.previous is not None:
            pending = frame_work.prepare_next(self._features, *self.previous)
            if pending is not None:
                self._reference_work = self.previous, pending
        return result

    def _inspect(self, gray, boxes, reset):
        # Use the frozen camera's mask builder without advancing the trusted
        # reference on failure. Extra masks belong only to this camera.
        previous = self.previous
        super().inspect(gray, boxes, reset=True)
        self.metrics = dict(view="reference")
        if reset or previous is None:
            return "reference", (0, 0), 0.
        _, mask = self.previous
        try:
            return self.translate(*previous, gray, mask)
        except LostTranslation as exc:
            patch = getattr(self, "patch", None)
            if patch:
                shift = self.patch_shift(*previous, gray, mask)
                if shift is not None:
                    view = "shift" if any(shift) else "stable"
                    self.metrics.update(view=view, delta=list(shift), patch=True)
                    return view, shift, self.metrics["confidence"]
                ground = patch.get("ground")
                if ground and ground.get("enabled"):
                    shift, info = estimate_ground_shift(
                        *previous, gray, mask, self.cfg.max_step_px, self.cfg.inlier_px, ground
                    )
                    if shift is not None:
                        view = "shift" if any(shift) else "stable"
                        self.metrics.update(view=view, delta=list(shift), **info)
                        return view, shift, self.metrics["confidence"]
                    self.metrics.update(info)
            self.previous = previous
            self.metrics.update(view="uncertain", failure=str(exc))
            raise

    def patch_shift(self, old, valid, gray, mask):
        """Independent texture votes when moving sprites dominate optical flow."""
        c, step = self.patch, self.cfg.max_step_px
        h, w = gray.shape
        r = c["radius"]
        votes = []
        for y in range(h//(2*c["rows"]), h-r, h//c["rows"]):
            for x in range(w//(2*c["columns"]), w-r, w//c["columns"]):
                if not valid[y-r:y+r, x-r:x+r].all():
                    continue
                tile = old[y-r:y+r, x-r:x+r]
                if not tile.std():
                    continue
                l, t = max(0, x-r-step), max(0, y-r-step)
                area = gray[t:y+r+step, l:x+r+step]
                scores = cv2.matchTemplate(area, tile, cv2.TM_CCOEFF_NORMED)
                _, score, _, (u, v) = cv2.minMaxLoc(scores)
                a, b = u+l, v+t
                if score >= c["score"] and mask[b:b+2*r, a:a+2*r].all():
                    votes.append((a+r-x, b+r-y, x, y))
        if len(votes) < c["votes"]:
            return None
        votes = np.asarray(votes)
        center = np.median(votes[:, :2], axis=0)
        ok = np.linalg.norm(votes[:, :2]-center, axis=1) <= self.cfg.inlier_px
        if (ok.sum() < c["votes"] or ok.mean() < self.cfg.consensus
                or not np.ptp(votes[ok, 2:], axis=0).all()):
            return None
        shift = tuple(map(round, np.median(votes[ok, :2], axis=0)))
        if np.linalg.norm(shift) <= step:
            self.metrics.update(confidence=float(ok.mean()), patch_votes=int(ok.sum()))
            return shift

    def translate(self, old, valid, gray, mask):
        h, w = gray.shape
        args = self._arguments(old, valid, gray)
        points, tracks, features_ms, flow_ms = frame_work.resolve("tracking_ms", self._tracks, *args)
        frame_work.note("reference_features_ms" if len(args) == 4 else "features_ms", features_ms)
        frame_work.note("flow_ms", flow_ms)
        self.metrics["points"] = 0 if points is None else len(points)
        if tracks is None:
            raise LostTranslation("features")
        moved, found, err, back, returned = tracks
        start, end = points[:, 0], moved[:, 0]
        ok = (found[:, 0] & returned[:, 0]).astype(bool) & (err[:, 0] < 25)
        ok &= np.linalg.norm(back[:, 0]-start, axis=1) <= self.cfg.inlier_px
        xx, yy = np.rint(end).astype(int).T
        ok &= (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        ok &= mask[yy.clip(0, h-1), xx.clip(0, w-1)] != 0
        self.metrics["tracked"] = int(ok.sum())
        if ok.sum() < max(12, len(points)*.25):
            raise LostTranslation("tracks")
        cells = (start[ok] * [6/w, 4/h]).astype(int)
        delta = (end-start)[ok]
        votes, keys = [], []
        for key in np.unique(cells, axis=0):
            samples = delta[(cells == key).all(axis=1)]
            if len(samples) >= 2:
                votes.append(np.median(samples, axis=0))
                keys.append(key)
        self.metrics["cells"] = len(votes)
        if len(votes) < 4:
            raise LostTranslation("cells")
        votes = np.array(votes)
        center = np.median(votes, axis=0)
        agree = np.linalg.norm(votes-center, axis=1) <= self.cfg.inlier_px
        confidence = float(agree.mean())
        self.metrics.update(agree=int(agree.sum()), confidence=round(confidence, 3))
        if confidence < self.cfg.consensus or agree.sum() < 4:
            raise LostTranslation("consensus")
        if np.min(np.ptp(np.array(keys)[agree], axis=0)) < 1:
            raise LostTranslation("spread")
        shift = np.median(votes[agree], axis=0)
        if np.linalg.norm(shift) > self.cfg.max_step_px:
            raise LostTranslation("step")
        dx, dy = map(round, map(float, shift))
        view = "shift" if dx or dy else "stable"
        self.metrics.update(view=view, delta=[dx, dy])
        return view, (dx, dy), round(confidence, 3)


class RecoveringScene(DynamicScene):
    def __init__(self, original, studio, cfg):
        super().__init__(original.cfg, original.tracker, original.density, studio,
                         original.glyph_min, original.seed)
        self.camera = MeasuredCamera(self.cfg, studio)
        self.camera.ignore.extend(cfg["camera_exclusions"])
        self.camera.metrics = {}
        self.relocalize = None
        self.options = cfg
        self.pending_since = None
        self.confirmed = self.recoveries = 0

    def step(self, image, frame):
        previous = self.last
        now = frame["captured"]
        # Only a recovered camera with a visible player can wait longer for
        # knockback to settle. Keep the absolute deadline tied to the first loss.
        timeout = self.options["recovery_sec"]
        if self.pending_since is not None and self.camera.metrics.get("waiting_for_support"):
            timeout = self.options.get("landing_recovery_sec", timeout)
        if self.pending_since is not None and now-self.pending_since >= timeout:
            if self.relocalize is not None:
                fresh = self.relocalize(image, now)
                if fresh is not None:
                    return fresh.step(image, frame)
            self.camera.metrics = dict(view="timeout", at=now)
            return dict(registered=False)
        try:
            row = super().step(image, frame)
        except LostTranslation:
            # Camera.inspect runs before any player, support or tracker updates.
            # Keep the trusted optical anchor, but count this captured frame
            # for gap detection when bounded re-localization is enabled.
            if self.relocalize is None:
                self.last = previous
            if self.pending_since is None:
                self.pending_since = now
                self.support.bounds.clear()
                self.trackers.clear()
            self.confirmed = 0
            # Keep the existing registration but supply no usable observation.
            row = dict(frame, view="uncertain", registered=self.registered,
                       player=dict(screen=None), reference=None,
                       streams={key: dict(density=dict(platform=None)) for key in frame["streams"]})
        self.camera.metrics["at"] = now
        if self.pending_since is not None:
            reliable = row["reference"] and row["player"]["state"] in ("moving", "still")
            self.confirmed = self.confirmed+1 if reliable else 0
            if self.confirmed >= self.options["confirm_frames"]:
                self.pending_since = None
                self.recoveries += 1
                self.camera.metrics["recovered"] = True
            else:
                row["reference"] = None
                self.camera.metrics["waiting"] = True
                if (self.camera.metrics.get("view") in ("shift", "stable")
                        and row["player"].get("screen") and "landing_recovery_sec" in self.options):
                    self.camera.metrics["waiting_for_support"] = True
        return row
