"""Explicit CN floor pairs. No inferred rope, drop-through or cross-client calibration."""
from __future__ import annotations

import math

import numpy as np

from src.decision.patrol_bounds import _validate_sample
from src.vision.classic_hud import _normalize_client_frame
from src.vision.classic_player import ClassicPlayerLocator
from tools import native_routes
from tools.paired_setup import PairedSetup, floor_at, parse_pair
from tools.patrol_bounds_editor import EditorCancelled
from tools.route_channel import bind_channel, current_channel


def _settings(profile, options):
    cfg = profile["classic_patrol"].get("transfer")
    if not isinstance(cfg, dict):
        raise ValueError("国服尚未配置绳索换层。")
    for name in ("rope_tolerance_px", "approach_timeout_sec", "travel_timeout_sec"):
        n = cfg.get(name)
        if type(n) not in (int, float) or not math.isfinite(n) or n <= 0:
            raise ValueError(f"国服换层参数无效 ({name})。")
    if (cfg["rope_tolerance_px"] > options["turn_margin_px"]
            or type(cfg.get("stable_frames")) is not int or cfg["stable_frames"] < 2):
        raise ValueError("请核对国服绳索容差和站稳帧数。")
    stale_after = profile["classic_controls"]["timing"]["stale_frame_sec"]
    if type(stale_after) not in (int, float) or not math.isfinite(stale_after) or stale_after <= 0:
        raise ValueError("请核对国服有效画面时限。")
    return dict(cfg, stale_after=stale_after)


def _start(data, setup):
    floors = parse_pair(data, setup.sample, setup.options)
    name = floor_at(floors, setup.sample.xy)
    if name is None:
        raise ValueError("请站在标注的上层或下层平台内，再开始国服双层巡航。")
    return floors, name


def _edit(profile, setup, previous, observer, frame):
    client = _normalize_client_frame(frame, profile)
    player = ClassicPlayerLocator(client, profile).locate(client)
    if player is None:
        raise ValueError("请露出国服角色名牌，确认能唯一定位人物后再标注双层路线。")
    # The editor subtracts the nameplate-to-feet offset. Reconstruct the
    # anchor from the CN locator in the same native client image it measured.
    offset = -profile["vision"]["classic_player"]["feet_offset_y"]
    plate = player.x, player.y + offset
    settings = dict(setup.options, plate_offset=offset)

    def save(data):
        _start(data, setup)
        setup.save(data)

    try:
        with bind_channel(current_channel() or native_routes.LocalEditor()):
            data = native_routes.edit_paired(client, setup.sample, plate, settings, previous, save,
                                              setup.marks, observer.stop_reason)
    except EditorCancelled:
        observer.event("final", stop="cancelled")
        return
    floors, name = _start(data, setup)
    active = floors[name]
    observer.event("final", stop="saved", left=active.patrol_left, right=active.patrol_right)


def prepare(args, profile, key, native, sample, observer, frame):
    """Auto can use a registered pair, never infer two floors from an unbound HUD."""
    from tools.classic_session import _RegisteredRoute, prepare_same

    if (profile.get("game_version") != "classic_cn" or profile.get("profile_name") != "classic_cn"
            or native.options.get("header_reader") != "classic_hud"):
        raise ValueError("国服双层巡航需要对应版本的地图和角色配置。")
    auto = args.floor_strategy == "auto"
    if args.floor_strategy not in ("paired", "auto") or (auto and args.edit):
        raise ValueError("请使用双层模式标注上下平台和连接绳。")
    # Never suppress an error binding the map itself. A damaged or unaligned
    # canvas is not evidence for coordinates in a different reference frame.
    marks = native_routes.lookup("classic_cn", key, native, sample, native.options, "paired")
    if auto and (not marks or not marks.revision):
        return prepare_same(profile, key, native, sample)
    route = _RegisteredRoute(native, marks.map) if marks else native
    setup = PairedSetup("classic_cn", key, route.options, None, reader=route)
    setup.sample = marks.map.sample if marks else sample
    setup.marks = marks
    try:
        settings = _settings(profile, setup.options)
        try:
            data = setup.load()
        except ValueError:
            if not args.edit:
                raise
            # Keep the revision guard, but let an explicit redraw repair bad coordinates.
            data = None
        if args.edit:
            return _edit(profile, setup, data, observer, frame)
        if not data:
            raise ValueError("当前角色和地图尚未标注双层路线，请先绘制上下平台与绳索。")
        floors, name = _start(data, setup)
    except ValueError:
        if not auto:
            raise
        return prepare_same(profile, key, native, sample)
    paired = ClassicFloors(route, setup.sample, floors, name, data["rope_x"], settings)
    source = "paired_library" if marks else "paired_saved"
    return paired, setup.sample, paired.current_bounds, source, marks


class ClassicFloors:
    """Visit both patrol ends, align on the marked rope, then verify the other floor."""

    def __init__(self, route, sample, floors, start, rope, settings):
        self.route, self.reference, self.floors = route, sample, floors
        self.start, self.rope, self.settings = start, rope, settings
        self.reset(sample)

    def __getattr__(self, name):
        return getattr(self.route, name)

    @property
    def current_bounds(self):
        return self.floors[self.floor]

    def reset(self, sample):
        if (not self.route.same_map(self.reference, sample)
                or floor_at(self.floors, sample.xy) != self.start):
            raise ValueError("国服地图或双层起点已变化，请重新启动。")
        self.last_at = -math.inf
        self.stopped = None
        self._bind(self.start)

    def _bind(self, name):
        self.route.reset(self.reference)
        self.floor = name
        self.target = "upper" if name == "lower" else "lower"
        self.ends = set()
        self.deadline = None
        self.riding = False
        self.pending = self.last_xy = None
        self.stable = 0

    def recovery_floor(self, point):
        """A lost transfer may resume only after a new landing on a marked floor."""
        if (not self.route.same_map(self.reference, point)
                or not np.array_equal(self.reference.signature, point.signature)):
            return None
        x, y = point.xy
        tolerance = self.options["start_y_tolerance_px"]
        matches = [name for name, floor in self.floors.items()
                   if floor.left <= x <= floor.right
                   and abs(y - floor.y) <= min(tolerance, floor.height_tolerance)]
        return matches[0] if len(matches) == 1 else None

    def resume_floor(self, point):
        name = self.recovery_floor(point)
        if name is None:
            raise ValueError("无法重新确认原图上的双层平台。")
        self.stopped = None
        self._bind(name)

    def suspend_progress(self):
        self.route.suspend_progress()
        self.pending = self.last_xy = None
        self.stable = 0

    def _stop(self, reason):
        self.stopped = reason
        self.suspend_progress()
        return "stop", reason

    def _steady(self, xy):
        self.stable = self.stable + 1 if self.last_xy == xy else 1
        self.last_xy = xy
        return self.stable >= self.settings["stable_frames"]

    def hold_transfer(self, fix, at):
        """Break consecutive landing evidence on a partial fix, even on one missed frame."""
        if self.deadline is None or fix.can_transfer:
            return None
        self.pending = self.last_xy = None
        self.stable = 0
        if at >= self.deadline:
            return self._stop("transfer_timeout")
        return "wait", "position_recovery"

    def intent(self, point, bounds, at, *, monitor_motion=False):
        self.pending = None
        if self.stopped:
            return "stop", self.stopped
        if type(at) not in (int, float) or not math.isfinite(at):
            return self._stop("invalid_time")
        if at <= self.last_at:
            return self._stop("time_went_backwards")
        if at - self.last_at >= self.settings["stale_after"]:
            # Do not count a pre-gap sample toward stable departure or landing.
            self.stable = 0
        self.last_at = at
        if bounds is None:
            return self._stop("bounds_missing")
        if bounds not in (self.current_bounds, self.floors[self.start]):
            return self._stop("bounds_invalid")
        if self.deadline is not None and at >= self.deadline:
            return self._stop("transfer_timeout")
        if point is None:
            return self._stop("marker_missing")
        try:
            _, _, x, y, signature = _validate_sample(point)
        except ValueError:
            return self._stop("sample_invalid")
        if (not self.route.same_map(self.reference, point)
                or not np.array_equal(self.reference.signature, signature)):
            return self._stop("map_changed")
        near = abs(x - self.rope) <= self.settings["rope_tolerance_px"]
        if self.riding:
            return self._travel(x, y) if near else self._stop("transfer_off_rope")

        # The session's initial bounds never replace the newly confirmed floor.
        active = self.current_bounds
        action, why = self.route.intent(point, active, at, monitor_motion=monitor_motion)
        if action == "stop":
            return self._stop(why)
        if self.deadline is None:
            margin = self.options["turn_margin_px"]
            if x <= active.patrol_left + margin:
                self.ends.add("left")
            if x >= active.patrol_right - margin:
                self.ends.add("right")
            if len(self.ends) < 2:
                return action, why
            self.deadline = at + self.settings["approach_timeout_sec"]
        if not near:
            self.stable = 0
            return ("left" if x > self.rope else "right"), "transfer_align"
        if abs(y - active.y) > self.options["start_y_tolerance_px"]:
            self.stable = 0
            return "wait", "transfer_settle"
        if not self._steady((x, y)):
            return "wait", "transfer_settle"
        command = "rope_jump" if self.target == "upper" else "descend"
        self.pending = command, at
        return command, "transfer_mount" if command == "rope_jump" else "transfer_down"

    def feedback(self, sent, at):
        """Only the matching, accepted command can open the shaft between floors."""
        pending, self.pending = self.pending, None
        if pending is not None and pending == (sent, at):
            self.riding = True
            self.deadline = at + self.settings["travel_timeout_sec"]
            self.best_y = self.last_xy[1]
            self.stable = 0
            self.route.suspend_progress()
        elif pending is not None or sent in ("await_fresh", "wait_ocr"):
            self.stable = 0

    def _travel(self, x, y):
        upper, lower = self.floors["upper"], self.floors["lower"]
        tolerance = self.options["start_y_tolerance_px"]
        top = upper.y - min(tolerance, upper.height_tolerance)
        bottom = lower.y + min(tolerance, lower.height_tolerance)
        if not top <= y <= bottom:
            return self._stop("height_mismatch")
        up = self.target == "upper"
        if (y - self.best_y if up else self.best_y - y) > tolerance:
            return self._stop("transfer_reversed")
        self.best_y = min(y, self.best_y) if up else max(y, self.best_y)
        goal = self.floors[self.target]
        if abs(y - goal.y) <= min(tolerance, goal.height_tolerance):
            if not self._steady((x, y)):
                return "wait", "transfer_landing"
            self._bind(self.target)
            return "wait", "transfer_arrived"
        self.stable = 0
        return ("climb", "transfer_up") if up else ("descend", "transfer_down")
