"""Visible, directly connected platforms only. No path or map coordinates."""
from dataclasses import dataclass

import cv2
import numpy as np

from src.decision.v09 import command, template


@dataclass(frozen=True)
class Rope:
    x: int
    top: int
    end: int | None

    def shift(self, dx, dy):
        return Rope(self.x+dx, self.top+dy, self.end+dy if self.end is not None else None)


class RopeVision:
    def __init__(self, cfg):
        self.c = cfg["rope"]
        self.knots = [template(cfg, name) for name in self.c["knots"]]
        self.tails = [template(cfg, name) for name in self.c["tails"]]

    def find(self, image, support, hanging_at=None):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        c = self.c
        scores = np.maximum.reduce([cv2.matchTemplate(gray, knot, cv2.TM_CCOEFF_NORMED)
                                    for knot in self.knots])
        peaks = (scores >= c["knot_score"]) & (scores == cv2.dilate(scores, None))
        ropes = []
        for v, u in zip(*np.nonzero(peaks)):
            x, top = int(u)+c["knot_axis"], int(v)+c["knot_floor"]
            if not support.span(image, x, top) or top+c["min_length"] > len(gray):
                continue
            shaft = gray[top+c["shaft_start"]:top+c["min_length"], x-c["shaft_width"]:x+c["shaft_width"]]
            # A verified back pose occludes most of the shaft near the parking point.
            occupied = (hanging_at and abs(hanging_at[0]-x) <= c["align"]
                        and top < hanging_at[1] <= top+c["max_drop"])
            if not occupied and (not shaft.size or
                                 np.mean(np.ptp(shaft, axis=1) >= c["shaft_contrast"]) < c["shaft_fraction"]):
                continue
            l = x-c["tail_axis"]
            t = top+c["min_length"]-c["tail_end"]
            strip = gray[t:top+c["max_drop"], max(0, l-c["align"]):l+self.tails[0].shape[1]+c["align"]]
            end = None
            if strip.shape[0] >= self.tails[0].shape[0] and strip.shape[1] >= self.tails[0].shape[1]:
                _, score, _, (_, y) = cv2.minMaxLoc(np.maximum.reduce([
                    cv2.matchTemplate(strip, tail, cv2.TM_CCOEFF_NORMED) for tail in self.tails]))
                if score >= c["tail_score"]:
                    end = t+y+c["tail_end"]
            ropes.append(Rope(x, top, end))
        return ropes

    def tail_visible(self, frame, rope):
        """Revalidate only a previously paired endpoint after camera compensation."""
        if frame is None or rope.end is None:
            return False
        c = self.c
        pad = c["align"]
        x, y = rope.x-c["tail_axis"], rope.end-c["tail_end"]
        h, w = self.tails[0].shape
        if x < 0 or y < 0 or x+w > frame.shape[1] or y+h > frame.shape[0]:
            return False
        patch = frame[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        return any(cv2.matchTemplate(gray, tail, cv2.TM_CCOEFF_NORMED).max() >= c["tail_score"]
                   for tail in self.tails)

    def nearest(self, ropes, ref, margin):
        c = self.c
        def attached(r):
            return (ref["left"]+margin < r.x < ref["right"]-margin and
                    (abs(ref["feet"]-r.top) <= c["align"] or
                     (r.end is not None and 0 <= ref["feet"]-r.end <= c["max_grab_gap"]
                      and ref["feet"]-r.top >= c["park_depth"]+c["clearance"])))
        return min(filter(attached, ropes), key=lambda r: abs(r.x-ref["x"]), default=None)

    def destination(self, pipeline, frame, rope, feet):
        """Use observed monster feet to propose a landing, then verify contiguous support."""
        c = self.c
        h = pipeline.cfg["search"]["scan_height"]
        top = max(0, rope.top-h)
        bottom = min(len(frame), rope.top+c["max_drop"])
        hits = pipeline.probe.detect(frame[top:bottom])
        levels = []
        for hit in hits:
            l, _, r, b = hit["box"]
            y = top+b
            if abs(y-rope.top) <= c["align"]:
                y = rope.top
            elif not (feet < y <= rope.top+c["max_drop"] and
                      (rope.end is None or 0 <= y-rope.end <= c["max_grab_gap"])):
                continue
            span = pipeline.scene.support.span(frame, rope.x, y)
            if span and span[0] < (l+r)/2 < span[1]:
                levels.append(y)
        return min(levels, key=lambda y: abs(feet-y), default=None)


class Trip:
    """One departure, one combat window and optional bounded return, without automatic retries on stop."""
    def __init__(self, cfg, start, seconds, depart, park):
        self.vision = RopeVision(cfg) if depart or park else None
        self.c = cfg["rope"]
        self.phase = "depart" if depart else "combat"
        self.seconds, self.park = seconds, park
        self.until = start+(self.c["timeout"] if depart else seconds)
        self.locked = self.destination = self.depart_direction = None
        self.origin = None
        self.seen = self.retry_at = self.scan_at = float("-inf")
        self.stable = self.jumps = 0
        self.since = None
        self.last = None
        self.grab_until = float("-inf")

    def step(self, pipe, row, frame, at):
        if at >= self.until:
            if self.phase != "combat" or not self.park:
                pipe.stop("deadline" if self.phase == "combat" else self.phase+"_timeout")
                return
            self.phase, self.until = "return", at+self.c["timeout"]
            self.origin = self.locked
            self.locked = self.last = None
            self.stable = 0
        row.update(phase=self.phase, valid_until=self.until)
        if self.phase == "combat":
            return
        row.update(command("pause", "observe_rope"), travel=True)
        if not row["position"]:
            self.last, self.stable = None, 0
            return
        c = self.c
        x, y = row["position"]
        feet = y-pipe.scene.support.cfg.plate_offset
        dx, dy = pipe.scene.offset
        ref = row["platform"]
        hanging = row["facing"] == "back"
        if self.phase == "depart" and self.destination is not None and not hanging:
            if (ref and abs(ref["feet"]-dy-self.destination) <= c["align"]
                    and row["facing"] in ("left", "right")):
                self.stable += 1
                if self.stable >= c["stable_frames"]:
                    self.phase, self.until = "combat", at+self.seconds
                    pipe.policy.clear()
                    pipe.policy.ready = at+c["settle_sec"]
                    row.update(command("pause", "landed"))
            else:
                self.stable = 0
            return
        ropes = self.vision.find(frame, pipe.scene.support, (x, feet) if hanging else None)
        rope = self.locked.shift(dx, dy) if self.locked else None
        if rope:
            match = next((r for r in ropes if abs(r.x-rope.x) <= c["align"]
                          and abs(r.top-rope.top) <= c["align"]), None)
            if match:
                self.seen = at
                if rope.end is None and match.end is not None:
                    rope = Rope(rope.x, rope.top, match.end)
                    self.locked = rope.shift(-dx, -dy)
            elif self.vision.tail_visible(frame, rope):
                self.seen = at
                row["rope_evidence"] = "tail"
            if at-self.seen > c["lock_sec"]:
                pipe.stop("rope_lost")
                return
        else:
            if hanging:
                rope = next((r for r in ropes if abs(x-r.x) <= c["align"] and r.top < feet), None)
            elif ref and self.phase == "return":
                if self.origin:
                    origin = self.origin.shift(dx, dy)
                    if self.vision.tail_visible(frame, origin):
                        ropes = [*ropes, origin]
                rope = self.vision.nearest(ropes, ref, pipe.policy.cfg.margin)
            if not rope:
                return
            self.locked, self.seen = rope.shift(-dx, -dy), at
        row["rope"] = [rope.x, rope.top, rope.end]
        if hanging and abs(x-rope.x) <= c["align"]:
            self.grab_until = float("-inf")
            if self.phase == "depart":
                if self.destination is None and at >= self.scan_at:
                    self.scan_at = at+c["settle_sec"]
                    level = self.vision.destination(pipe, frame, rope, feet)
                    if level is not None:
                        self.destination = level-dy
                        self.depart_direction = "up" if level < feet else "down"
                if self.destination is not None:
                    row.update(command(self.depart_direction, "to_platform"))
                return
            distance = feet-rope.top
            target = c["park_depth"]
            if abs(distance-target) > c["align"]:
                self.last, self.stable = None, 0
                row.update(command("up" if distance > target else "down", "to_clearance"))
                return
            if self.last is None or abs(distance-self.last) > c["align"]:
                self.since, self.stable = at, 0
            self.last = distance
            self.stable += 1
            if (not ref and self.stable >= c["stable_frames"] and at-self.since >= c["settle_sec"]
                    and distance >= c["clearance"] and self.seen == at):
                pipe.stop("parked")
            return
        self.last, self.stable = None, 0
        if at < self.grab_until and not hanging and abs(x-rope.x) <= c["align"]:
            row.update(command("up", "catch_rope"))
            return
        if self.phase != "return" or not ref or at < self.retry_at or hanging:
            return
        if not self.vision.nearest([rope], ref, pipe.policy.cfg.margin):
            return
        if abs(x-rope.x) > c["align"]:
            action = "left" if x > rope.x else "right"
            row.update(command(action, "align_rope", action), fast_align=abs(x-rope.x) > c["fast_align_px"])
        elif abs(feet-rope.top) <= c["align"]:
            row.update(command("down", "mount_down"))
        elif self.jumps < c["max_jumps"]:
            self.grab_until = at+c["catch_sec"]
            self.retry_at = at+c["retry_sec"]
            self.jumps += 1
            row.update(command("grab", "mount_up"))
        else:
            pipe.stop("grab_failed")
