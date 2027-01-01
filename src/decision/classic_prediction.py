"""Short, screen-space CN attack predictions. Never proposes movement or a turn."""
from __future__ import annotations

from src.scene.tracker import Observation, SceneTracker, Settings


class ClassicPrediction:
    def __init__(self, profile, *, one_shot):
        self.settings = Settings(**profile["classic_patrol"]["prediction"])
        self.layer = profile["classic_combat"]["layer_tolerance_px"]
        self.deadband = profile["classic_combat"]["center_deadband_px"]
        self.one_shot = one_shot
        self.reset()

    def reset(self):
        self.tracker = SceneTracker(self.settings)
        self.seq = 0
        self.anchor = self.pending = None
        self.attacked = set()
        self.blind = set()

    def choose(self, player, point, hits, facing, combat, at, proposal):
        """A confirmed track may supply one attack during a brief disappearance."""
        action, reason, target = proposal
        if player is None or point is None or action == "stop":
            self.reset()
            return proposal
        x, y = player.x, player.y
        # Do not guess which part of the displacement came from camera motion.
        if self.anchor is not None:
            old_x, old_y, xy, previous = self.anchor
            if (xy != tuple(point.xy) or at <= previous
                    or max(abs(x - old_x), abs(y - old_y)) > self.settings.camera_shift_px):
                self.reset()
        self.anchor = x, y, tuple(point.xy), at
        self.seq += 1
        self.pending = None
        visible = []
        for item in hits:
            try:
                obs = Observation(tuple(item["box"]), item["score"], item["species"])
            except (KeyError, TypeError, ValueError):
                continue
            if abs(obs.box[3] - y) <= self.layer:
                visible.append(obs)
        tracks = self.tracker.step(self.seq, at, visible)["tracks"]
        live = {t["id"] for t in tracks}
        self.attacked.intersection_update(live)
        self.blind.intersection_update(live)
        for track in tracks:
            if track["observed"]:
                self.blind.discard(track["id"])
                if (target and track["box"] == target["box"] and track["species"] == target["species"]):
                    target["track_id"] = track["id"]
                    if action == "attack":
                        self.pending = track["id"], False
        # Direct targets, recovery, missing facing and cooldown all take precedence.
        if (target or action not in ("left", "right") or facing not in ("left", "right")
                or not combat.ready(at) or not reason.startswith(("patrol_", "turn_"))):
            return proposal
        candidates = []
        for track in tracks:
            tid = track["id"]
            if (track["state"] != "predicted" or tid in self.blind
                    or (self.one_shot and tid in self.attacked)):
                continue
            box = track["box"]
            dx, dy = (box[0] + box[2]) / 2 - x, box[3] - y
            if (abs(dy) > self.layer or not self.deadband < abs(dx) <= combat.range_px
                    or (dx > 0) != (facing == "right")):
                continue
            candidates.append(dict(track_id=tid, species=track["species"], box=box,
                                   dx=dx, dy=dy, score=track["strength"], predicted=True,
                                   age_sec=track["age"]))
        if not candidates:
            return proposal
        chosen = min(candidates, key=lambda t: (abs(t["dx"]), t["age_sec"]))
        self.pending = chosen["track_id"], True
        return "attack", "predicted_attack", chosen

    def feedback(self, sent):
        if self.pending is not None and sent == "attack":
            tid, predicted = self.pending
            self.attacked.add(tid)
            if predicted:
                self.blind.add(tid)
        self.pending = None
