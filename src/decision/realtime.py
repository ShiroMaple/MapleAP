"""V0.8 frame-to-intent pipeline. No OS input or queue of stale actions."""
from dataclasses import asdict
from time import monotonic

from src.decision.scene_policy import ScenePolicy, Policy
from src.scene.aggregate import DensitySettings
from src.scene.dynamic import DynamicScene, Seed
from src.scene.motion import MotionSettings
from src.scene.tracker import Settings
from src.vision.mob_templates import TemplateProbe
from src.vision.potion_stock import Calibration


class Realtime:
    def __init__(self, profile, plate, warning):
        self.warning = warning
        self.stop_reason = None
        self.profile = profile["profile_name"]
        vision = profile["vision"]
        detection = vision["detection"]
        studio = detection["sample_studio"]
        self.size = tuple(detection["mob_appearance"]["frame_size"])
        self.probe = TemplateProbe.for_live(detection)
        self.motion = MotionSettings(**detection["motion"])
        self.tracker = Settings(**detection["scene"])
        local = profile["navigation"]["local_target"]
        combat = profile["combat"]
        density = DensitySettings(**detection["density"], reach=combat["attack_reach_x"],
                                  up=combat["attack_reach_up"], down=combat["attack_reach_down"],
                                  feet_offset=local["feet_offset_px"], floor_tolerance=local["floor_tolerance_px"])
        self.scene = DynamicScene(self.motion, self.tracker, density, studio,
                                  vision["player_tracker"]["glyph_min_gray"], Seed(plate, auto_floor=True))
        settings = Policy.from_profile(profile, dict(version="0.6", profile=self.profile,
                                                     density_settings=asdict(density)))
        self.policy = ScenePolicy(settings)
        self.age_limit = local["max_age_sec"]
        self.center = plate
        self.radius = round(density.near_multiple*density.reach + self.motion.search_px)
        self.above = max(p[4] for p in self.probe.poses) + self.motion.search_px
        self.below = round(density.floor_tolerance + self.motion.search_px)
        self.minimum = min(self.tracker.partial_fraction, self.probe.settings["min_fraction"])
        self.marker = Calibration.from_profile(self.profile, vision["potion_stock"], ("", "")).layout
        roi = self.marker.region
        self.covers = [rect for rect in studio["ignore_rects"]
                       if rect[0] <= roi.left and rect[1] <= roi.top and
                       rect[2] >= roi.left+roi.width and rect[3] >= roi.top+roi.height]
        self.index = 0
        self.previous = None

    def detect(self, frame):
        x, y = self.center
        l, t = max(0, x-self.radius), max(0, y-self.above)
        crop = frame[t:y+self.below, l:x+self.radius]
        strong, weak = self.probe.detect_with_support(crop, self.minimum)
        for item in strong+weak:
            a, b, c, d = item["box"]
            item["box"] = [a+l, b+t, c+l, d+t]
        return dict(direct=strong, partial_candidates=weak)

    def stop(self, reason):
        self.stop_reason = self.stop_reason or reason
        return dict(action="pause", reason=self.stop_reason, side=None, eligible=False)

    def step(self, frame, captured, clock=monotonic):
        if self.stop_reason:
            return self.stop(self.stop_reason)
        if frame is None or frame.shape != (*self.size[::-1], 3):
            return self.stop("capture")
        start = clock()
        if not 0 <= start-captured <= self.age_limit:
            return self.stop("stale_capture")
        if self.previous is not None and not 0 < captured-self.previous <= self.tracker.max_gap_sec:
            return self.stop("capture_gap")
        self.previous = captured
        try:
            if self.warning.poll(frame)[0]:
                return self.stop("human_required")
            before = clock()
            observations = self.detect(frame)
            after = clock()
            self.index += 1
            row = self.scene.step(frame, dict(seq=self.index, captured=captured,
                                  overlays=self.covers if self.marker.matches(frame) else [],
                                  streams={"external": observations}))
            if not row["registered"]:
                return self.stop("camera_lost")
            player = row["player"]
            if player["screen"]:
                self.center = player["screen"]
            if self.warning.waiting:
                choice = dict(action="pause", reason="warning_startup", side=None, eligible=False)
            else:
                choice = self.policy.step(row, "external")
            end = clock()
            if end-captured > self.age_limit:
                choice = self.stop("stale_result")
            return dict(**choice, position=player["screen"], platform=row["reference"],
                        mobs=len(observations["direct"]), warning_ms=(before-start)*1000,
                        detect_ms=(after-before)*1000, process_ms=(end-start)*1000,
                        age_ms=(end-captured)*1000)
        except Exception:
            self.stop("pipeline_error")
            raise
