"""Read-only attribution on the detections already made by the CN worker."""
from __future__ import annotations

import cv2

from src.scene.tracker import Observation, SceneTracker, Settings
from src.vision.combat_bars import find_bars


class ClassicEvidence:
    def __init__(self, profile):
        self.settings = Settings(**profile["classic_patrol"]["prediction"])
        self.cfg = profile["classic_combat"]["battle_evidence"]
        self.tracker = SceneTracker(self.settings)
        self.anchor = None

    def observe(self, row, frame, hits, at):
        # Never let a reporting error change the action or extend a key hold.
        try:
            return self._measure(row, frame, hits, at)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError, cv2.error):
            self.anchor = None
            return None

    def _measure(self, row, frame, hits, at):
        player, xy = row.get("player"), row.get("xy")
        if not player or not xy or row.get("detected") is None:
            self.anchor = None
            return None
        reset = self.anchor is None or self.anchor[1] != xy or any(
            abs(a-b) > self.settings.camera_shift_px for a, b in zip(self.anchor[0], player))
        self.anchor = player, xy
        # This independent observer has no approach or prediction authority.
        # Keeping the IDs separate also supports players who turn prediction off.
        observations = [Observation(tuple(hit["box"]), hit["score"], hit["species"]) for hit in hits]
        state = self.tracker.step(row["frame"], at, observations, reset=reset)
        info = dict(profile="classic_cn", camera_view="stable", camera_compensated=True,
                    gap_reset=state["reset"], tracks=[])
        target = row.get("target") or {}
        chosen = None
        for view in state["tracks"]:
            l, t, r, b = view["box"]
            track = dict(id=view["id"], observed=view["observed"], species=view["species"],
                         age=view["age"], pos=[(l+r)/2, (t+b)/2], feet=b)
            info["tracks"].append(track)
            if (view["observed"] and not target.get("predicted") and target.get("species") == view["species"]
                    and target.get("box") == view["box"]):
                chosen = track
        if not chosen:
            return info
        info.update(target_track_id=chosen["id"], target_species=chosen["species"],
                    target_pos=chosen["pos"], evidence="direct")
        x, feet = chosen["pos"][0], int(chosen["feet"])
        radius = self.cfg["bar_radius_px"]
        # Restrict the scan to this target's column and the calibrated height band.
        margin = self.cfg["bar_shape"]["width"] + radius
        left, right = max(0, int(x)-margin), int(x)+margin
        bars = find_bars(frame[:, left:right], feet, self.cfg["bar_shape"])
        matches = [hp for center, hp in bars if abs(center+left-x) <= radius and 0 < hp < 1]
        others = [track for track in info["tracks"] if track["id"] != chosen["id"]
                  and abs(track["pos"][0]-x) <= 2*radius
                  and abs(track["feet"]-feet) <= self.cfg["bar_floor_slop_px"]]
        if len(matches) == 1 and not others:
            info.update(target_hp_measured=True, target_hp=matches[0], bars_seen=1)
        return info
