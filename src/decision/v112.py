"""Opt-in stability overlay for the frozen scene and execution stack."""
from math import isfinite

import cv2
import numpy as np
import yaml

from src.decision.v09 import ROOT
from src.scene.dynamic import DynamicScene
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
        attack_reach = settings(profile)["attack_reach_px"]
    combat = profile["combat"]
    width = profile["vision"]["detection"]["mob_appearance"]["frame_size"][0]
    if not isfinite(attack_reach) or not combat["facing_deadzone_px"] < attack_reach <= width:
        raise ValueError(f"--attack-reach must exceed {combat['facing_deadzone_px']} and be <= {width} px")
    return dict(profile, combat=dict(combat, attack_reach_x=float(attack_reach)))


class LostTranslation(Exception):
    """The current image cannot replace the last trusted reference."""


class MeasuredCamera(Camera):
    """Same optical flow gates as V0.6, with vote counts and a retained anchor."""

    def inspect(self, gray, boxes=(), reset=False):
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
            self.previous = previous
            self.metrics.update(view="uncertain", failure=str(exc))
            raise

    def translate(self, old, valid, gray, mask):
        h, w = gray.shape
        points = cv2.goodFeaturesToTrack(old, 320, .01, 10, mask=valid)
        self.metrics["points"] = 0 if points is None else len(points)
        if points is None or len(points) < 12:
            raise LostTranslation("features")
        moved, found, err = cv2.calcOpticalFlowPyrLK(old, gray, points, None)
        back, returned, _ = cv2.calcOpticalFlowPyrLK(gray, old, moved, None)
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
        self.options = cfg
        self.pending_since = None
        self.confirmed = self.recoveries = 0

    def step(self, image, frame):
        previous = self.last
        now = frame["captured"]
        if self.pending_since is not None and now-self.pending_since >= self.options["recovery_sec"]:
            self.camera.metrics = dict(view="timeout", at=now)
            return dict(registered=False)
        try:
            row = super().step(image, frame)
        except LostTranslation:
            # Camera.inspect runs before any player, support or tracker updates.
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
        return row
