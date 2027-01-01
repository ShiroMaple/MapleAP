"""Bind an optional user-drawn minimap interval before the input thread exists."""
from dataclasses import asdict, replace
from math import ceil, isfinite


def settings(profile, strategy):
    job = profile.get("loadout", {}).get("job", {})
    cfg = job.get("patrol_bounds")
    if strategy != "same" or cfg is None:
        return None
    if not isinstance(cfg, dict) or type(cfg.get("enabled")) is not bool:
        raise ValueError("Invalid patrol_bounds.enabled")
    if not cfg["enabled"]:
        return None
    options = dict(cfg, pixels_per_minimap_px=profile["vision"]["camera"]["pixels_per_minimap_px"])
    for key in ("start_y_tolerance_px", "min_width_px", "max_tolerance_px", "editor_timeout_sec",
                "recover_timeout_sec", "lost_timeout_sec", "turn_margin_px", "same_layer_y_px",
                "pixels_per_minimap_px", "default_tolerance_px"):
        v = options.get(key)
        if type(v) not in (float, int) or not isfinite(v) or v < 0 or (v == 0 and key != "default_tolerance_px"):
            raise ValueError(f"Invalid patrol_bounds.{key}")
    if (options["default_tolerance_px"] > options["max_tolerance_px"]
            or options["turn_margin_px"] * 2 >= options["min_width_px"]):
        raise ValueError("Invalid patrol bounds margin or tolerance")
    if "patrol_inset_px" in options:
        for key in ("patrol_inset_px", "idle_width_px", "max_height_tolerance_px", "pickup_lock_sec"):
            v = options.get(key)
            if type(v) not in (float, int) or not isfinite(v) or v <= 0:
                raise ValueError(f"Invalid patrol_bounds.{key}")
        if options["max_height_tolerance_px"] < options["same_layer_y_px"]:
            raise ValueError("Invalid height tolerance limit")
    if "minimap_recovery" in options:
        from src.decision.bounded_patrol import validate_minimap_recovery_cfg
        options["minimap_recovery"] = validate_minimap_recovery_cfg(options["minimap_recovery"])
    lift = job.get("throw_cone", {}).get("trajectory", {}).get("apex_lift_px", 0)
    if type(lift) not in (float, int) or not isfinite(lift) or lift < 0:
        raise ValueError("Invalid trajectory.apex_lift_px")
    options["jump_rise_px"] = ceil(lift / options["pixels_per_minimap_px"])
    title = profile["vision"].get("minimap", {}).get("map_title", {})
    if "confirm_sec" in title:
        if not 0 < title["confirm_sec"] <= title["same_title_grace_sec"] < float("inf"):
            raise ValueError("Invalid map review timeout")
        options["map_review"] = dict(title)
    return options


def route_settings(profile, strategy, *, stationary=False):
    """Use identical map calibration when editing and when starting a patrol."""
    paired = strategy == "paired"
    options = None if stationary else settings(profile, "same" if paired else strategy)
    if options and strategy == "same":
        minimap = profile["vision"].get("minimap", {})
        if "terrain_retry_sec" in minimap:
            options["terrain_retry_sec"] = minimap["terrain_retry_sec"]
        scroll = minimap.get("horizontal_scroll")
        if scroll is not None:
            options["horizontal_scroll"] = scroll
    if (options and strategy == "same" and profile.get("game_version") == "mscw"
            and profile.get("profile_name") == "mscw_classic"
            and profile.get("keyboard_layout") == "classic"
            and isinstance(profile.get("patrol_suggestion"), dict)):
        options["editor_suggestion"] = profile["patrol_suggestion"]
    if paired:
        if not options or "paired_knot_score" not in options:
            raise ValueError("双层巡航需要已校准的职业配置，不能与驻点模式共用")
        options["plate_offset"] = profile["vision"]["detection"]["motion"]["support"]["plate_offset"]
    return options


class PatrolSetup:
    def __init__(self, profile, character, options):
        from src.decision.patrol_bounds import MinimapReader
        self.profile, self.character = profile, character
        # Never include editor-only pixels in the runtime authorization or
        # saved calibration. The editor must still explicitly submit a range.
        self.options = dict(options)
        self.suggestion = self.options.pop("editor_suggestion", None)
        self.reader = MinimapReader(profile)
        self.edited = False
        self._patrol = None
        self.terrain = self.marks = None

    def select(self, image, *, redraw=False, check_only=False, cancelled=None, on_edit=None):
        from src.decision.patrol_bounds import load_bounds, resolve_bounds, validate_bounds
        from src.decision.minimap_scroll import TerrainReference
        if cancelled is not None:
            try:
                reason = cancelled()
            except Exception as exc:
                raise RuntimeError(f"巡航边界标定已中止 (callback_error:{exc!r})") from exc
            if reason:
                raise RuntimeError(f"巡航边界标定已中止 ({reason})")
        self.sample = self.reader.read(image)
        if self.sample is None:
            raise ValueError("无法确认小地图或角色黄点，请展开小地图后重试，未发送按键")
        from tools.native_routes import lookup
        from tools.route_channel import current_channel
        self.marks = lookup(self.profile, self.character, self.reader, self.sample, self.options, "same")
        if self.marks:
            self.reader = self.marks.map
            self.sample = self.reader.sample
            self.terrain = None
        else:
            self.terrain = TerrainReference.capture(self.sample, self.options.get("horizontal_scroll"))
        if self.terrain and self.terrain.align(self.sample)["shift_x"] != 0:
            raise ValueError("小地图地形不够清晰，无法核对巡航范围，请待画面稳定后重试。")
        args = self.profile, self.character, self.sample, self.options
        bounds = None if redraw else (self.marks.load() if self.marks else load_bounds(*args))
        if bounds is None:
            if self.terrain and not redraw:
                message = "该地图小地图会横向滚动，原范围缺少可核对的地形参考或已移出画面，请重新标注。"
                if check_only:
                    raise ValueError(message)
                print(message, flush=True)
            if check_only:
                raise ValueError("该平台没有唯一匹配的巡航范围，正式启动时将打开标注页")
            if on_edit is not None:
                on_edit()
            if current_channel() is not None:
                from tools.native_routes import SinglePlan
                bounds = SinglePlan(*args, self.marks, self.suggestion).edit(cancelled)
            else:
                from tools.patrol_bounds_editor import edit_bounds
                if self.suggestion:
                    args = (*args[:3], dict(self.options, editor_suggestion=self.suggestion))
                bounds = edit_bounds(*args) if cancelled is None else edit_bounds(*args, cancelled=cancelled)
            self.edited = True
        if "patrol_inset_px" in self.options:
            bounds = resolve_bounds(bounds, self.options)
        validate_bounds(self.sample, bounds, self.options)
        self.bounds = bounds
        action = "已保存" if self.edited else "已加载"
        print(f"平台{action} {bounds.left:g} – {bounds.right:g}  "
              f"巡航 {bounds.patrol_left if bounds.patrol_left is not None else bounds.left:g} – "
              f"{bounds.patrol_right if bounds.patrol_right is not None else bounds.right:g}  "
              f"高度 {bounds.y:g} ± {bounds.height_tolerance if bounds.height_tolerance is not None else self.options['same_layer_y_px']:g}  "
              f"水平越界容差 {bounds.tolerance:g} 小地图像素", flush=True)
        metadata = dict(profile=self.profile, character=self.character, bounds=asdict(bounds),
                        options=self.options, size=list(self.sample.crop.shape[:2]))
        if self.marks:
            metadata["route_map"] = self.marks.metadata()
        if self.terrain is not None:
            # A recording (especially a short tail) can start in a different
            # viewport. Retain the feature plane, never the whole capture.
            metadata["terrain"] = self.terrain.pack(self.sample)
        return metadata

    def load_reference(self, directory):
        """Sample one recent matching run before warmup. Old logs cannot grant input."""
        import cv2
        from src.core.image_io import read_image
        import json
        from itertools import islice
        from tools.patrol_journal import DEFAULT_BATCH_SIZE, iter_trial_rows
        self.reference = []
        if self.marks or self.terrain is not None:
            return None  # Historical points are from an unknown viewport.
        b = self.bounds
        for folder in sorted(directory.glob("record_*"), reverse=True)[:6]:
            log = folder / "trial.json"
            first = folder / "1.jpg"
            if not first.is_file() or not log.is_file():
                continue
            try:
                image = read_image(first)
                sample = self.reader.read(image) if image is not None else None
                if sample is None or not self.reader.same_map(self.sample, sample):
                    continue
                if log.stat().st_size > 32 * 1024**2:
                    continue
                data = json.loads(log.read_bytes())
                meta = data["patrol_bounds"]
                if (meta["profile"] != self.profile or meta["character"] != self.character
                        or abs(meta["bounds"]["y"] - b.y) > b.height_tolerance):
                    continue
                points = []
                rows = iter_trial_rows(data, base_dir=folder)
                if "row_shards" in data:
                    # Do not turn the next startup into a replay of a long run.
                    rows = islice(rows, 2 * DEFAULT_BATCH_SIZE)
                for row in rows:
                    marker = row.get("patrol_bounds") or {}
                    if (marker.get("state") != "inside" or row.get("travel")
                            or row.get("reason") not in ("explore", "edge_guard", "narrow_support", "await_support")):
                        continue
                    x, y = marker["xy"]
                    if b.left <= x <= b.right and abs(y-b.y) <= b.height_tolerance:
                        points.append((x, y))
                if points:
                    self.reference = points
                    return dict(record=folder.name, samples=len(points))
            except (OSError, ValueError, KeyError, TypeError, AttributeError, cv2.error):
                continue
        return None

    def bind(self, pipeline, first_image):
        from src.decision.bounded_patrol import BoundedPatrol
        from src.decision.minimap_scroll import TerrainReference
        if self.marks:
            self.marks.check_current()
        current = self.reader.read(first_image)
        registered = getattr(self.reader, "is_route_map", False) is True
        self.terrain = None if registered else TerrainReference.capture(self.sample, self.options.get("horizontal_scroll"))
        if self.terrain is not None and current is not None:
            trace = self.terrain.align(current)
            if trace["corrected_x"] is None:
                raise ValueError("启动复核失败，无法确认小地图横向偏移，请确认地形清晰后重试。")
            current = replace(current, xy=(trace["corrected_x"], current.xy[1]))
        b = self.bounds
        if (current is None or not self.reader.same_map(self.sample, current)
                or abs(current.xy[1] - b.y) > (b.height_tolerance if b.height_tolerance is not None else self.options["start_y_tolerance_px"])
                or not b.left <= current.xy[0] <= b.right):
            raise ValueError("启动复核失败，请确认地图、起始平台及黄点位置，未发送按键")
        bp = BoundedPatrol(self.reader, current, b, self.options, terrain=self.terrain)
        if bp.endpoint:
            bp.memory.seed(getattr(self, "reference", ()))
        self._patrol = bp
        pipeline.patrol_bounds = bp
        if bp.endpoint and getattr(pipeline, "search", None) is not None:
            pipeline.search.sweep_target = bp.endpoint
        pipeline.patrol_lease_allowed = bp.allow_lease

    def allow_lease(self, frame, side):
        # Reuse the single unified minimap safety classification.
        if self._patrol is not None:
            return self._patrol.allow_lease(frame, side)
        from src.decision.bounded_patrol import classify_minimap_sample
        b = self.bounds
        return classify_minimap_sample(
            self.reader,
            self.sample,
            frame,
            (b.patrol_left if b.patrol_left is not None else b.left,
             b.patrol_right if b.patrol_right is not None else b.right, b.y, b.tolerance),
            self.options["turn_margin_px"],
            b.height_tolerance if b.height_tolerance is not None else self.options["same_layer_y_px"],
            terrain=self.terrain,
        ).allows(side)
