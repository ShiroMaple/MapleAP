"""Two manually linked floors. Keep this store separate from single-floor edits."""
from dataclasses import replace
import json
import math
import os
from tempfile import NamedTemporaryFile

from src.decision.patrol_bounds import (Bounds, MinimapReader, _decode_signature, _encode_signature,
                                         _record_filename, _storage_dir, validate_bounds)


def parse_pair(data, sample, options):
    if not isinstance(data, dict) or set(data) != {"upper", "lower", "rope_x"}:
        raise ValueError("需要上下层及绳索")
    rope = data["rope_x"]
    if type(rope) not in (float, int) or not math.isfinite(rope):
        raise ValueError("绳索位置无效")
    floors = {}
    for name in ("upper", "lower"):
        raw = data[name]
        if not isinstance(raw, dict) or set(raw) != set(Bounds.__dataclass_fields__) or any(
                type(n) not in (int, float) or not math.isfinite(n) for n in raw.values()):
            raise ValueError("两层均须填写完整的外圈、内圈和高度参数")
        b = floors[name] = Bounds(**raw)
        validate_bounds(replace(sample, xy=(rope, b.y)), b, options)
        if min(rope-b.left, b.right-rope) < options["turn_margin_px"]:
            raise ValueError("绳索须在两层外圈内并留出转向距离")
    u, l = floors.values()
    if u.y + u.height_tolerance >= l.y - l.height_tolerance:
        raise ValueError("上层必须高于下层，且两层高度容差不能重叠")
    return floors


def floor_at(floors, xy):
    x, y = xy
    return next((name for name, b in floors.items()
                 if b.left <= x <= b.right and abs(y-b.y) <= b.height_tolerance), None)


class PairedSetup:
    def __init__(self, profile, character, options, plate, *, reader=None):
        self.reader = MinimapReader(profile) if reader is None else reader
        self.profile, self.character = profile, character
        self.marks = None
        self.directory = _storage_dir(profile, character) / "paired"
        self.options, self.plate = options, plate
        self.edited = False

    def load(self):
        if self.marks:
            data = self.marks.load()
            if data is not None:
                parse_pair(data, self.sample, self.options)
            return data
        h, w = self.sample.crop.shape[:2]
        paths = self.directory.glob(f"map_{w}x{h}_*.json")
        for path in sorted(paths, key=lambda p: p.stat().st_mtime_ns, reverse=True):
            try:
                doc = json.loads(path.read_text(encoding="utf8"))
                sig = _decode_signature(doc["signature"], doc["shape"])
                if self.reader.same_map(self.sample, replace(self.sample, signature=sig)):
                    parse_pair(doc["pair"], self.sample, self.options)
                    return doc["pair"]
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return None

    def start_at(self, floors, rope, xy):
        name = floor_at(floors, xy)
        if name:
            return name
        if (floors["upper"].y < xy[1] < floors["lower"].y
                and abs(xy[0]-rope) <= self.options["turn_margin_px"]):
            return "rope"
        return None

    def save(self, data):
        floors = parse_pair(data, self.sample, self.options)
        if not self.start_at(floors, data["rope_x"], self.sample.xy):
            raise ValueError("角色须在其中一层或连接绳上，请核对高度与范围")
        from tools.route_channel import current_channel
        channel = current_channel()
        if self.marks:
            self.marks.save(data, channel.check_active)
            return
        h, w = self.sample.crop.shape[:2]
        sig = self.sample.signature
        target = self.directory / _record_filename(w, h, sig, 0)
        self.directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=self.directory, delete=False) as tmp:
            json.dump(dict(pair=data, signature=_encode_signature(sig), shape=list(sig.shape)), tmp)
        try:
            if channel:
                channel.check_active()
            os.replace(tmp.name, target)
        finally:
            from pathlib import Path
            Path(tmp.name).unlink(missing_ok=True)

    def select(self, image, *, redraw=False, check_only=False, cancelled=None, on_edit=None):
        if cancelled is not None:
            try:
                reason = cancelled()
            except Exception as exc:
                raise RuntimeError(f"两层平台标注已中止 (callback_error:{exc!r})") from exc
            if reason:
                raise RuntimeError(f"两层平台标注已中止 ({reason})")
        self.sample = self.reader.read(image)
        if self.sample is None:
            raise ValueError("请展开小地图并确保黄点可见")
        from tools.native_routes import lookup
        from tools.route_channel import current_channel
        self.marks = lookup(self.profile, self.character, self.reader, self.sample, self.options, "paired")
        if self.marks:
            self.reader = self.marks.map
            self.sample = self.reader.sample
        elif current_channel() is not None:
            from src.core.config import config
            from src.decision.minimap_scroll import TerrainReference
            scroll = config.profile_data(self.profile)["vision"]["minimap"].get("horizontal_scroll")
            if TerrainReference.capture(self.sample, scroll) is not None:
                raise ValueError("这张地图会滚动，请先开启自动采集并获取画面，建图后再标注双层路线。")
        data = self.load()
        if redraw or data is None:
            if check_only:
                raise ValueError("尚未标注双层路线")
            from tools.paired_editor import edit_pair
            if on_edit is not None:
                on_edit()
            if current_channel() is not None:
                from tools.native_routes import edit_paired
                data = edit_paired(image, self.sample, self.plate, self.options, data, self.save,
                                   self.marks, cancelled)
            elif cancelled is None:
                data = edit_pair(image, self.sample, self.plate, self.options, data, self.save)
            else:
                data = edit_pair(image, self.sample, self.plate, self.options, data, self.save,
                                 cancelled=cancelled)
            self.edited = True
        self.floors = parse_pair(data, self.sample, self.options)
        self.rope = data["rope_x"]
        self.start = self.start_at(self.floors, self.rope, self.sample.xy)
        if not self.start:
            raise ValueError("请站在标注的平台上，或使用 --edit-bounds 重新划定双层路线")
        print(f"双层巡航 起点 {self.start} 绳索 X={self.rope:g} 上下层 Y={self.floors['upper'].y:g} / {self.floors['lower'].y:g}")
        result = dict(pair=data, start=self.start, options=self.options)
        if self.marks:
            result["route_map"] = self.marks.metadata()
        return result

    def bind(self, pipeline, first_image):
        from src.decision.paired_patrol import PairedPatrol
        if self.marks:
            self.marks.check_current()
        current = self.reader.read(first_image)
        if (current is None or not self.reader.same_map(self.sample, current)
                or self.start_at(self.floors, self.rope, current.xy) != self.start):
            raise ValueError("启动复核失败，地图或起始层已变化")
        pipeline.paired = PairedPatrol(self.reader, current, self.floors, self.rope, self.options)
        pipeline.paired.bind(pipeline, "lower" if self.start == "rope" else self.start, current)
        pipeline.paired.rope_start = self.start == "rope"
