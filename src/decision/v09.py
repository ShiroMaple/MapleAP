"""Opt-in MSCW trial. No changes to the frozen V0.8 runner."""
from pathlib import Path
from time import monotonic

import cv2
import yaml

from src.decision.realtime import Realtime
from src.decision.scene_execution import SceneExecution

ROOT = Path(__file__).resolve().parents[2]


def settings(profile):
    name = profile["profile_name"]
    path = ROOT/"config/profiles"/name/"v09.yaml"
    if not path.is_file():
        raise ValueError(f"No V0.9 calibration for {name}")
    cfg = yaml.safe_load(path.read_text())
    if cfg["profile"] != name:
        raise ValueError("Wrong calibration profile")
    return cfg


def template(cfg, name):
    path = ROOT/"assets/templates/profiles"/cfg["profile"]/"v09"/name
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.is_file() else None
    if image is None or not image.std():
        raise ValueError(f"Missing or invalid profile sample: {path}")
    return image


class Pose:
    def __init__(self, cfg):
        self.cfg = cfg["pose"]
        self.samples = {side: template(cfg, name) for side, name in self.cfg["templates"].items()}

    def read(self, frame, position):
        if not position:
            return None
        x, y = position
        l, t, r, b = self.cfg["region"]
        if x+l < 0 or y+t < 0 or x+r > frame.shape[1] or y+b > frame.shape[0]:
            return None
        crop = cv2.cvtColor(frame[y+t:y+b, x+l:x+r], cv2.COLOR_BGR2GRAY)
        scores = sorted((float(cv2.matchTemplate(crop, sample, cv2.TM_CCOEFF_NORMED).max()), side)
                        for side, sample in self.samples.items())
        score, side = scores[-1]
        if score >= self.cfg["similarity"] and score-scores[-2][0] >= self.cfg["separation"]:
            return side
        return None


def command(action, reason, side=None):
    return dict(action=action, reason=reason, side=side, eligible=False, target_dx=None)


class Search:
    """Only movement from distant observations. No synthetic target enters the attack path."""
    def __init__(self, cfg, profile, policy):
        self.cfg, self.policy = cfg["search"], policy
        self.radius = (profile["navigation"]["local_patrol"]["radius_px"]
                       * profile["vision"]["camera"]["pixels_per_minimap_px"])
        self.reset()

    def reset(self):
        self.start = self.origin = self.goal = self.direction = None
        self.next_scan = self.votes = 0
        self.reversed = False

    def step(self, row, at, offset, scan):
        ref = row.get("platform")
        if not ref or row["reason"] != "empty" or row["action"] != "wait":
            self.reset()
            return
        cfg, x = self.cfg, ref["x"]
        world = x-offset[0]
        if self.start is None:
            self.start, self.origin = at, world
            self.level = ref["feet"]-offset[1]
        if abs(ref["feet"]-offset[1]-self.level) > cfg["floor_slop"]:
            self.reset()
            return
        elapsed = at-self.start
        if elapsed < cfg["delay"]:
            return
        if at >= self.next_scan:
            points = scan(ref)
            self.next_scan = at+cfg["interval"]
            aim = min(points, key=lambda p: abs(p-x), default=None)
            target = None if aim is None else aim-offset[0]
            if target is not None and self.goal is not None and abs(target-self.goal) <= self.policy.step_px:
                self.votes += 1
            else:
                self.votes = int(target is not None)
            self.goal = target
        left, right = ref["left"]+self.policy.margin, ref["right"]-self.policy.margin
        if self.goal is not None:
            if self.votes < cfg["confirmations"]:
                return
            goal = self.goal+offset[0]
            if not ref["left"] < goal < ref["right"] or abs(goal-x) <= self.policy.reach:
                return
            side = "right" if goal > x else "left"
            reason = "distant"
        else:
            if not cfg["patrol_delay"] <= elapsed < cfg["patrol_timeout"]:
                return
            if not self.direction:
                self.direction = "right" if right-x >= x-left else "left"
            limit = self.radius-self.policy.step_px
            if ((self.direction == "right" and (world-self.origin >= limit or x >= right)) or
                    (self.direction == "left" and (self.origin-world >= limit or x <= left))):
                if self.reversed:
                    return
                self.direction = "left" if self.direction == "right" else "right"
                self.reversed = True
            side, reason = self.direction, "sweep"
        if (side == "right" and x < right) or (side == "left" and x > left):
            row.update(command(side, reason, side))


class Pipeline(Realtime):
    def __init__(self, profile, plate, warning):
        super().__init__(profile, plate, warning)
        self.cfg = settings(profile)
        self.age_limit = self.cfg["search"].get("stale_stop_sec", self.age_limit)
        self.pose = Pose(self.cfg)
        self.search = Search(self.cfg, profile, self.policy.cfg)
        self.route = None

    def detect(self, frame):
        # Travel has its own platform scan. Don't run the combat probe twice.
        if self.route and self.route.phase != "combat":
            return dict(direct=[], partial_candidates=[])
        return super().detect(frame)

    def targets(self, frame, ref):
        cfg = self.cfg["search"]
        y, l, r = ref["feet"], ref["left"], ref["right"]
        top = max(0, y-cfg["scan_height"])
        hits = self.probe.detect(frame[top:y+cfg["floor_slop"], l:r])
        return [l+(a+c)/2 for hit in hits for a, _, c, b in [hit["box"]]
                if abs(b+top-y) <= cfg["floor_slop"]]

    def step(self, frame, captured, clock=monotonic):
        row = super().step(frame, captured, clock)
        if self.stop_reason:
            return row
        row["facing"] = self.pose.read(frame, row["position"])
        if not self.warning.waiting:
            if self.route:
                self.route.step(self, row, frame, captured)
            if not self.route or self.route.phase == "combat":
                self.search.step(row, captured, self.scene.offset, lambda ref: self.targets(frame, ref))
        if row["facing"] == "back" and not row.get("travel"):
            row.update(command("pause", "hanging"))
        extra = (clock()-captured)*1000-row["age_ms"]
        row["process_ms"] += extra
        row["age_ms"] += extra
        if row["age_ms"] > self.policy.cfg.grace*1000:
            row.update(command("pause", "late_scan"))
            self.search.reset()
        return row


class Executor(SceneExecution):
    def __init__(self, *args, cfg, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_expired = cfg["search"]["max_expired"]
        self.expired = 0
        self.rope = cfg["rope"]
        self.travel = {}
        self.release_at = float("-inf")

    def publish(self, row, channel):
        with self.lock:
            if not row.get("eligible") or (self.pending and row["side"] != self.pending[0]):
                self.pending = None
            super().publish(row, channel)

    def apply(self, row, at, hp):
        if not row.get("travel"):
            result = super().apply(row, at, hp)
            if result == "idle" and 0 <= self.clock()-at <= self.cfg.grace:
                self.expired = 0
            return result
        self.processing, self.last_press, self.pending = row, None, None
        if not self.check():
            return self.reason
        if hp is None or not self.hp_min < hp <= 100:
            return self.halt("health")
        if row["action"] not in ("left", "right", "up", "down", "grab"):
            return "idle"
        if row.get("reason") == "align_rope" and row.get("fast_align"):
            return self.tap(row["action"], self.move, at)
        if row["action"] == "grab" or row.get("reason") == "catch_rope":
            return self.tap(row["action"], self.rope["pulse_sec"], at)
        if at < self.release_at:
            return "idle"
        return self.tap(row["action"], self.rope["pulse_sec"], at)

    def tap(self, action, duration, at):
        row = self.processing
        keys = []
        try:
            with self.lock:
                if not self.check():
                    return self.reason
                if self.latest is not None and self.latest is not row:
                    self.pending = None
                    return "superseded"
                now = self.clock()
                if now < at:
                    return self.halt("clock")
                if now-at > self.cfg.grace:
                    self.pending = None
                    self.expired += 1
                    return self.halt("expired") if self.expired >= self.max_expired else "discarded"
                if now >= row.get("valid_until", float("inf")):
                    self.pending = None
                    return "phase_end"
                if action == "attack" and row.get("facing") != row["side"]:
                    self.ready = now
                    return "face_unconfirmed"
                if action == "grab":
                    sequence = [self.travel["up"], self.travel["jump"]]
                else:
                    sequence = [self.bindings[action] if action in self.bindings else self.travel[action]]
                self.expired = 0
                self.cancel.clear()
                self.active = action
                self.last_press = now
                for key in sequence:
                    keys.append(key)
                    self.keys.key_down(key)
            self.cancel.wait(min(duration, max(0, row.get("valid_until", float("inf"))-now)))
        finally:
            with self.lock:
                for key in reversed(keys):
                    self.keys.key_up(key)
                if keys and row.get("travel"):
                    self.release_at = self.clock()
                self.active = None
        return self.reason or action


def locate(frame, profile):
    """Reject ambiguous labels, including a duplicate of the character name in the HUD."""
    vision = profile["vision"]
    detection = vision["detection"]
    studio, motion = detection["sample_studio"], detection["motion"]
    cfg = settings(profile)
    name = template(cfg, cfg["plate"])
    h, w = name.shape
    if [w, h] != motion["plate_size"]:
        raise ValueError("Nameplate calibration mismatch")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    glyphs = cv2.inRange(gray, vision["player_tracker"]["glyph_min_gray"], 255)
    for l, t, r, b in studio["ignore_rects"]:
        glyphs[t:b, l:r] = 0
    scores = cv2.matchTemplate(glyphs, name, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    scores[max(0,y-h):y+h, max(0,x-w):x+w] = -1
    if best < motion["plate_score"] or best-scores.max() < motion["plate_margin"]:
        raise ValueError("No unique character nameplate")
    return x+w//2, y+h//2
