"""Opt-in MSCW trial. No changes to the frozen V0.8 runner."""
from pathlib import Path
from time import monotonic
from threading import Condition

from src.core import frame_work
from src.core.paths import asset_path
import cv2
import yaml

from src.core.image_io import read_image
from src.combat.jump_sequence import JumpSequence, SHORT_COMBO_SLACK_MS
from src.decision.loadout import sample_jump_delay_ms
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
    if client := profile.get("vision", {}).get("detection", {}).get("library_profile"):
        cfg["library_profile"] = client
    if "loadout" in profile:
        avatar = profile["loadout"]["character"]
        cfg["character"] = avatar["character"]
        if avatar.get("sample_revision"):
            cfg["sample_revision"] = avatar["sample_revision"]
        cfg["pose"]["region"] = avatar["pose_region"]
        cfg["pose"]["available"] = avatar.get("poses_ready", True)
        cfg["pose"]["front_fraction"] = avatar.get("pose_front_fraction")
        cfg["pose"]["face_crop"] = avatar.get("face_crop")
    return cfg


def drop_templates(cfg):
    """World drops have a separate allowlist. Never use an inventory icon by accident."""
    if not cfg.get("library_profile"):
        return [template(cfg, name) for name in cfg["floor_drops"]["templates"]]
    from src.core.template_library import TemplateLibrary
    images = []
    for entry in TemplateLibrary().entries(cfg["library_profile"]):
        if entry["kind"] != "item" or entry["status"] != "verified":
            continue
        for pose in entry["poses"]:
            image = read_image(pose["path"], cv2.IMREAD_GRAYSCALE)
            if image is None or not image.std():
                raise ValueError(f"Missing or invalid item: {entry['id']}")
            images.append(image)
    return images


def template(cfg, name):
    path = asset_path("assets/templates/profiles", project_root=ROOT)/cfg["profile"]/"v09"/name
    if "character" in cfg and (name == cfg["plate"] or name in cfg["pose"]["templates"].values()):
        if "sample_revision" in cfg:
            # One worker must keep a single outfit, even after another
            # window has saved a new one for the same character.
            from src.core.player_samples import read_portrait
            portrait = read_portrait(cfg["profile"], cfg["character"], cfg["sample_revision"])
            path = portrait.path(Path(name).stem)
        else:
            from src.decision.loadout import avatar_dir
            path = avatar_dir(cfg["profile"], cfg["character"]) / name
    image = read_image(path, cv2.IMREAD_GRAYSCALE) if path.is_file() else None
    if image is None or not image.std():
        raise ValueError(f"Missing or invalid profile sample: {path}")
    return image


def masked_pose(crop, sample, side, fraction):
    if side not in ("left", "right") or not (0 < fraction <= 1):
        return -1.0
    if crop is None or sample is None or crop.ndim != 2 or sample.ndim != 2:
        return -1.0

    ch, cw = crop.shape
    sh, sw = sample.shape
    if sh == 0 or sw == 0 or ch < sh or cw < sw:
        return -1.0

    part_w = int(round(sw * fraction))
    if part_w <= 0 or part_w > sw:
        return -1.0

    offset_x = 0 if side == "left" else sw - part_w
    part = sample[:, offset_x:offset_x + part_w]
    if not part.std():
        return -1.0
    # Restrict the search so the full pose fits even when one side is hidden.
    region = crop[:, offset_x:offset_x + cw - sw + part_w]
    return float(cv2.matchTemplate(region, part, cv2.TM_CCOEFF_NORMED).max())


class Pose:
    def __init__(self, cfg):
        self.cfg = cfg["pose"]
        self.samples = ({side: template(cfg, name) for side, name in self.cfg["templates"].items()}
                        if self.cfg.get("available", True) else {})

    def read(self, frame, position):
        if not position or not self.samples:
            return None
        x, y = position
        l, t, r, b = self.cfg["region"]
        if x+l < 0 or y+t < 0 or x+r > frame.shape[1] or y+b > frame.shape[0]:
            return None
        crop = cv2.cvtColor(frame[y+t:y+b, x+l:x+r], cv2.COLOR_BGR2GRAY)
        scores = sorted((float(cv2.matchTemplate(crop, sample, cv2.TM_CCOEFF_NORMED).max()), side)
                        for side, sample in self.samples.items())
        return self.classify(crop, scores)

    def classify(self, crop, scores):
        score, side = scores[-1]
        if score >= self.cfg["similarity"] and score-scores[-2][0] >= self.cfg["separation"]:
            return side
        fraction = self.cfg.get("front_fraction")
        if fraction and side in ("left", "right") and score < self.cfg["similarity"]:
            # A fragment can strengthen the leading pose, never reverse a decision.
            partial = masked_pose(crop, self.samples[side], side, fraction)
            rival = max(scores[-2][0], *(masked_pose(crop, img, k, fraction)
                        for k, img in self.samples.items() if k != side))
            if partial >= self.cfg["similarity"] and partial-rival >= self.cfg["separation"]:
                return side
        # A separate, taller face sample must confirm direction even after a head lock.
        face = self.cfg.get("face_crop")
        if face and side != "back" and score < self.cfg["similarity"]:
            l, t, r, b = face
            candidates = []
            for direction in ("left", "right"):
                sample = self.samples[direction]
                h, w = sample.shape
                if not (0 <= l < r <= w and 0 <= t < b <= h):
                    continue
                roi = crop[t:crop.shape[0]-h+b, l:crop.shape[1]-w+r]
                patch = sample[t:b, l:r]
                if patch.std():
                    candidates.append((float(cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED).max()), direction))
            if len(candidates) == 2:
                (other, _), (best, direction) = sorted(candidates)
                if (direction == side and best >= self.cfg["similarity"]
                        and best-max(other, scores[-2][0]) >= self.cfg["separation"]):
                    return direction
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
        row["facing"] = frame_work.timed("facing_ms", self.pose.read, frame, row["position"])
        if not self.warning.waiting:
            if self.route:
                frame_work.timed("route_ms", self.route.step, self, row, frame, captured)
            if not row.get("supply") and not row.get("travel") and (not self.route or self.route.phase == "combat"):
                frame_work.timed("search_ms", self.search.step, row, captured, self.scene.offset,
                                 lambda ref: self.targets(frame, ref))
        if row["facing"] == "back" and not row.get("travel") and not self.stop_reason:
            row.update(command("pause", "hanging"))
        extra = (clock()-captured)*1000-row["age_ms"]
        row["process_ms"] += extra
        row["age_ms"] += extra
        if row["age_ms"] > self.policy.cfg.grace*1000:
            row.update(command("pause", "late_scan"))
            self.search.reset()
        return row


def _combo_interrupt(row):
    if row.get("supply"):
        return str(row["supply"])
    if row.get("travel"):
        return "travel"
    if row.get("action") == "pause" and row.get("reason") not in ("await_support", "narrow_support", "edge_guard", "await_apex_target"):
        return row.get("reason") or "pause"
    if row.get("phase", "combat") != "combat":
        return "phase_changed"
    return None


class Executor(SceneExecution):
    def __init__(self, keys, bindings, *args, cfg, **kwargs):
        super().__init__(keys, bindings, *args, **kwargs)
        self._combo_frame = Condition(self.lock)
        self.timing_jump = False
        self._combo_cancel_reason = None
        self.jump_combo = bindings.get("jump_combo")
        self.max_expired = cfg["search"]["max_expired"]
        self.expired = 0
        self.rope = cfg["rope"]
        self.travel = {}
        self.release_at = float("-inf")
        self.pose_missing = cfg.get("pose", {}).get("available") is False
        self._turn_receipt = None

    def _direct_without_pose(self, row):
        """Only a fresh, visible target may follow a physical direction tap."""
        if (not self.pose_missing or row.get("facing") is not None or row.get("travel")
                or row.get("phase") != "combat" or row.get("supply") or row.get("camera_rebuilding")
                or row.get("head_only") or not row.get("position") or row.get("eligible") is not True
                or row.get("side") not in ("left", "right") or row.get("target_dx") is None
                or row.get("action") not in ("attack", "wait") or row.get("prediction")
                or (row.get("inference") or {}).get("evidence") not in (None, "direct")):
            return False
        if row.get("stationary_mode"):
            return row.get("reason") == "stationary_ground" and bool(row.get("target_box"))
        ref = row.get("platform")
        return bool(ref and row.get("reason") in ("direct", "cooldown")
                    and (ref["x"] - ref["left"] if row["side"] == "left"
                         else ref["right"] - ref["x"]) > self.cfg.margin)

    def _can_follow_turn(self, row, at):
        return bool(self._turn_receipt and self._turn_receipt[0] == row.get("side")
                    and 0 < at - self._turn_receipt[1] <= self.cfg.grace
                    and self._direct_without_pose(row))

    def timed_combo(self, row):
        return None

    def attack_form(self, row, at):
        return "jump" if self.jump_combo and not row.get("stationary") else "ground"

    def publish(self, row, channel):
        with self.lock:
            if self._turn_receipt and (
                    not self._direct_without_pose(row) or row["side"] != self._turn_receipt[0]):
                self._turn_receipt = None
            if self.timing_jump:
                reason = _combo_interrupt(row)
                if reason:
                    self._combo_cancel_reason = self._combo_cancel_reason or reason
                    self.cancel.set()
            if not row.get("eligible") or (self.pending and row["side"] != self.pending[0]):
                self.pending = None
            super().publish(row, channel)
            if self.timing_jump:
                self._combo_frame.notify_all()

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

    def key_sequence(self, action):
        if action == "grab":
            return [self.travel["up"], self.travel["jump"]]
        return [self.bindings[action] if action in self.bindings else self.travel[action]]

    def tap(self, action, duration, at):
        row = self.processing
        keys = []
        seq = None
        try:
            with self.lock:
                if not self.check():
                    return self.reason
                if self.latest is not None and self.latest is not row:
                    self.pending = None
                    return "superseded"
                # Resolve the form after all repeat/marked takeoff decisions.
                # Check freshness below, including time spent making the choice.
                form = self.attack_form(row, at) if action == "attack" else None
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
                    if not self._can_follow_turn(row, at):
                        self.ready = now
                        return "face_unconfirmed"
                    row.update(facing_source="turn_receipt", stationary=True)
                    form = "ground"
                self._turn_receipt = None
                if form == "skip":
                    self.last_press = self.pending = None
                    return "predicted_melee"
                # Safety checks and arbitration may have consumed the remaining
                # execution budget since the travel command was admitted.
                if row.get("travel") and row.get("ledge_need_ms") is not None:
                    remaining = min(at+self.cfg.grace, row.get("valid_until", float("inf"))) - now
                    row["ledge_final_rem_ms"] = round(remaining * 1000, 2)
                    if remaining * 1000 < row["ledge_need_ms"]:
                        self.pending = None
                        return "ledge_margin"
                sequence = self.key_sequence(action)
                self.expired = 0
                self.cancel.clear()
                self.active = action
                combo = self.jump_combo if form == "jump" else None
                timed = self.timed_combo(row) if combo else None
                if combo:
                    # The attack was authorized at takeoff. Losing support or
                    # facing mid-jump is expected. Safety interrupts stay live.
                    self.timing_jump = True
                    self.active = None
                    self._combo_cancel_reason = None
                    self.last_press = None
                    seq = JumpSequence(self.keys, self.travel["jump"], sequence[0], clock=self.clock)
                    start = seq.press_jump()
                    row["jump_press_time"] = start
                else:
                    self.last_press = now
                    for key in sequence:
                        keys.append(key)
                        self.keys.key_down(key)
                    if action == "attack" and "throw_choice" in row:
                        row["attack_press_time"] = now
            if combo:
                row["jump_delay_ms"] = sample_jump_delay_ms(timed or combo)
                if timed:
                    limit_sec = timed["timeout_ms"] / 1000
                elif "timeout_ms" in combo:
                    limit_sec = combo["timeout_ms"] / 1000
                else:
                    limit_sec = (combo["delay_ms"] + combo.get("delay_jitter_ms", 0)
                                 + SHORT_COMBO_SLACK_MS) / 1000
                seq.wait_delay(row["jump_delay_ms"], self.cancel.wait)
                duration = combo["hold_ms"] / 1000
                with self.lock:
                    # At the apex the previous decision may just have expired.
                    # Allow one new observation within the original combo limit.
                    previous = self.latest
                    if timed and previous is not None and not self.cancel.is_set():
                        now = self.clock()
                        remaining = min(start + limit_sec, self.deadline,
                                        row.get("valid_until", float("inf"))) - now
                        if remaining > 0 and now - previous["time"] > self.cfg.grace:
                            self._combo_frame.wait_for(
                                lambda: self.latest is not previous or self.cancel.is_set(),
                                timeout=remaining)
                    if not self.check():
                        row["combo_cancel_reason"] = self.reason
                        return self.reason
                    if self.cancel.is_set():
                        row["combo_cancel_reason"] = self._combo_cancel_reason or "cancel"
                        return "discarded"
                    now = self.clock()
                    if now < start:
                        row["combo_cancel_reason"] = "clock"
                        return self.halt("clock")
                    if now - start > limit_sec:
                        row["combo_cancel_reason"] = "timeout"
                        return "discarded"
                    fresh = self.latest
                    if fresh is not None and fresh is not row:
                        interrupt = _combo_interrupt(fresh)
                        if interrupt:
                            row["combo_cancel_reason"] = interrupt
                            return "discarded"
                        if (not timed and fresh.get("eligible") and fresh.get("side") in ("left", "right")
                                and fresh["side"] != row["side"]
                                and row.get("target_species") not in fresh.get("visible_side", ())):
                            row["combo_cancel_reason"] = "target_changed"
                            return "superseded"
                    if timed:
                        if fresh is None:
                            row["combo_cancel_reason"] = "no_frame"
                            return "discarded"
                        if not 0 <= now-fresh["time"] <= self.cfg.grace:
                            row["combo_cancel_reason"] = "stale_frame"
                            return "discarded"
                        if now >= fresh.get("valid_until", float("inf")):
                            row["combo_cancel_reason"] = "phase_end"
                            return "discarded"
                        row["apex_elapsed_ms"] = round((now-start)*1000)
                    elif fresh is not None and now >= fresh.get("valid_until", float("inf")):
                        row["combo_cancel_reason"] = "phase_end"
                        return "discarded"
                    if now >= row.get("valid_until", float("inf")):
                        row["combo_cancel_reason"] = "phase_end"
                        return "discarded"
                    self.active = action
                    self.last_press = now
                    seq.press_attack(now)
                    row["attack_press_time"] = now
            hold_sec = min(duration, max(0, row.get("valid_until", float("inf"))-now))
            if seq is not None:
                seq.hold(hold_sec, self.cancel.wait)
            else:
                self.cancel.wait(hold_sec)
        finally:
            with self.lock:
                self.timing_jump = False
                self._combo_cancel_reason = None
                released = bool(seq.release()) if seq is not None else False
                for key in reversed(keys):
                    self.keys.key_up(key)
                if (keys and action in ("left", "right") and action == row.get("side")
                        and duration == self.turn and self._direct_without_pose(row)
                        and not self.reason and not self.cancel.is_set()):
                    self._turn_receipt = (action, self.clock())
                if (released or keys) and row.get("travel"):
                    self.release_at = self.clock()
                self.active = None
        return self.reason or action


class NameplateUnavailable(ValueError):
    """A valid calibration yielded no unique match on this particular frame."""

    def __init__(self, best, second, motion):
        super().__init__("No unique character nameplate")
        self.details = dict(score=float(best), runner_up=float(second),
                            min_score=motion["plate_score"], min_margin=motion["plate_margin"])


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
    second = float(scores.max())
    if best < motion["plate_score"] and profile.get("stationary_edge_plate"):
        from src.decision.stationary import edge_plate
        side = profile["loadout"]["character"].get("plate_side")
        if side:
            point = edge_plate(glyphs, name, side, motion["plate_margin"])
            if point is not None:
                return point
    if best < motion["plate_score"] or best-second < motion["plate_margin"]:
        raise NameplateUnavailable(best, second, motion)
    return x+w//2, y+h//2
