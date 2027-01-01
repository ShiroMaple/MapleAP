"""V0.6 read-only replay. The V0.5 trace supplies the exact same raw inputs."""
from dataclasses import asdict, dataclass
import json

from src.core import frame_work
from src.core.config import config
from src.scene.aggregate import DensitySettings, Platform, aggregate
from src.scene.motion import Camera, MotionSettings, Nameplate, PlayerMotion
from src.scene.replay import analyze
from src.scene.support import Support
from src.scene.tracker import Observation, SceneTracker, Settings
from src.vision.mob_samples import write_atomic


@dataclass(frozen=True)
class Seed:
    plate: tuple
    # Left, right and foot height in the initial camera frame. Omit for rope samples.
    floor: tuple | None = None
    auto_floor: bool = False

    def validate(self, size):
        if self.auto_floor and self.floor:
            raise ValueError("Choose automatic or manual platform")
        w, h = size
        x, y = self.plate
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("Invalid nameplate center")
        if self.floor:
            l, r, bottom = self.floor
            if not (0 <= l < x < r <= w and 0 <= bottom < h):
                raise ValueError("Invalid initial span")


class MovingTracker(SceneTracker):
    def advance(self, frame, stream, delta, reset):
        dx, dy = delta
        if not reset and (dx or dy):
            # Move each prior into the new screen before prediction. Last observations
            # are immutable. SceneTracker offsets their boxes from current state.
            for track in self.tracks:
                track.state[:2] += delta
                track.trail = [[x+dx, y+dy] for x, y in track.trail]
                track.cover = None
        def observations(items):
            return [Observation(tuple(t["box"]), t["score"], t.get("species", "mob")) for t in items]
        return self.step(frame["seq"], frame["captured"], observations(stream["direct"]), reset=reset,
                         overlays=() if dx or dy else frame["overlays"],
                         weak=observations(stream.get("partial_candidates", [])))


def relative_density(tracks, cfg, ref, player):
    data = aggregate(tracks, cfg, ref)
    if not ref:
        return data
    floor = data["platform"]
    reliable = player["state"] in ("moving", "still")
    vx = player["velocity"][0] if reliable else None
    # Current reach stays observation-only. Project relative to the future player
    # only while the reference is on the same measured span.
    target = ref.x + vx*cfg.horizon_sec if reliable else None
    forecast_ok = reliable and ref.left < target < ref.right
    for key in ("left", "right", None):
        side = floor[key] if key else floor
        side["closing"] = 0 if reliable else None
        side["entering"] = 0 if forecast_ok else None
    for point in data["projections"]:
        if "zone" not in point:
            continue
        dx = point["x"]-ref.x
        speed = point["vx"]-vx if reliable else None
        point["relative_vx"] = speed
        point["closing"] = dx*speed < 0 if reliable else None
        if not point["observed"] or not point["closing"]:
            continue
        for side in (floor, floor["left" if dx < 0 else "right"]):
            side["closing"] += 1
            if forecast_ok and point["height_ok"] and point["zone"] != "range":
                side["entering"] += abs(point["future_x"]-target) <= cfg.reach
    if forecast_ok:
        future = Platform(ref.left, ref.right, target, ref.feet)
        projected = aggregate(tracks, cfg, future)
        floor["forecast"] = projected["platform"]["forecast"]
        for point, shifted in zip(data["projections"], projected["projections"], strict=True):
            if "zone" in point:
                point["future_zone"] = shifted["future_zone"]
    else:
        floor["forecast"] = None
        for point in data["projections"]:
            point.pop("future_zone", None)
    floor["future_player_x"] = target if forecast_ok else None
    return data


class DynamicScene:
    def __init__(self, cfg, tracker, density, studio, glyph_min, seed):
        self.cfg, self.tracker, self.density = cfg, tracker, density
        self.camera = Camera(cfg, studio)
        self.support = None
        if seed.auto_floor:
            if not cfg.support:
                raise ValueError("Missing platform settings for active profile")
            self.support = Support(cfg.support, self.camera.ignore)
        self.seed, self.glyph_min = seed, glyph_min
        self.player = PlayerMotion(cfg)
        self.plate = self.last = None
        self.offset = (0, 0)
        self.trackers = {}
        self.registered = True

    def step(self, image, frame):
        gray = frame_work.grayscale(image)
        at = frame["captured"]
        first = self.last is None
        gap = not first and at-self.last > self.tracker.max_gap_sec
        self.last = at
        if first:
            self.seed.validate(gray.shape[::-1])
            self.plate = Nameplate(gray, self.seed.plate, self.cfg, self.glyph_min)
        boxes = [obj["box"] for s in frame["streams"].values() for obj in s["direct"]]
        view, delta, confidence = frame_work.timed("camera_ms", self.camera.inspect, gray, boxes, reset=gap)
        reset = first or gap or view == "uncertain"
        if not first and reset:
            self.registered = False
            self.offset = (0, 0)
        self.offset = tuple(a+b for a,b in zip(self.offset, delta))
        position, score = frame_work.timed("plate_ms", self.plate.locate, gray, delta) if self.registered else (None, 0.)
        player = self.player.step(at, position, self.offset)
        player.update(screen=position, score=score, box=self.plate.box() if position else None)
        ref = frame_work.timed("support_ms", self.support.update, image, player, self.offset) if self.support else None
        if position and self.seed.floor:
            left, right, feet = self.seed.floor
            x, y = player["world"]
            if (left < x < right and abs(y-self.seed.plate[1]) <= self.density.floor_tolerance
                    and player["state"] != "abrupt"):
                l, r = max(0, left+self.offset[0]), min(gray.shape[1], right+self.offset[0])
                bottom = feet+self.offset[1]
                if l < position[0] < r and 0 <= bottom < gray.shape[0]:
                    ref = Platform(l, r, position[0], bottom)
        streams = {}
        for name, source in frame["streams"].items():
            if name not in self.trackers:
                self.trackers[name] = MovingTracker(self.tracker)
            snapshot = self.trackers[name].advance(frame, source, delta, reset)
            visible = [t for t in snapshot["tracks"] if 0 <= (t["box"][0]+t["box"][2])/2 < gray.shape[1]
                       and 0 <= t["box"][3] <= gray.shape[0]]
            density = relative_density(visible, self.density, ref, player)
            streams[name] = dict(**snapshot, direct=source["direct"], density=density)
        return dict(seq=frame["seq"], captured=at, view=view, delta=delta, offset=self.offset,
                    confidence=confidence, registered=self.registered, player=player,
                    reference=asdict(ref) if ref else None, streams=streams)


def replay(sequence, seed, templates=None, progress=None, cancelled=None):
    profile = sequence.meta["profile"]
    if config.get("active_profile") != profile:
        raise ValueError("Wrong profile")
    cfg = MotionSettings(**config.get("vision.detection.motion"))
    control = sequence.path/"scene.json"
    if control.exists():
        baseline = json.loads(control.read_text())
    else:
        baseline = analyze(sequence, templates, cancelled=cancelled)
        if baseline is None:
            return None
    if (baseline["version"] != "0.5" or baseline["sequence_sha256"] != sequence.digest
            or baseline["profile"] != profile or len(sequence.frames) != len(baseline["frames"])):
        raise ValueError("Control recording mismatch")
    scene = DynamicScene(cfg, Settings(**baseline["settings"]), DensitySettings(**baseline["density_settings"]),
                         config.get("vision.detection.sample_studio"), config.get("vision.player_tracker.glyph_min_gray"), seed)
    rows = []
    for i, (frame, original) in enumerate(zip(baseline["frames"], sequence.frames)):
        if cancelled is not None and cancelled.is_set():
            return None
        if config.get("active_profile") != profile or any(frame[k] != original[k] for k in ("seq", "captured")):
            raise ValueError("Control timeline mismatch")
        row = scene.step(sequence.read(i), frame)
        rows.append(row)
        if progress:
            progress(i, row)
    stats = {k: dict(resets=sum(r["streams"][k]["reset"] for r in rows[1:]),
                     control_resets=baseline["stats"][k]["resets"]) for k in scene.trackers}
    report = dict(version="0.6", profile=profile, sequence_sha256=sequence.digest, seed=asdict(seed),
                  motion_settings=asdict(cfg), density_settings=baseline["density_settings"],
                  warnings=baseline["warnings"], stats=stats, frames=rows)
    if cancelled is not None and cancelled.is_set():
        return None
    write_atomic(sequence.path/"scene-v06.json", json.dumps(report, allow_nan=False, ensure_ascii=False).encode())
    return report
