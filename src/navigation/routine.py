"""
Routine sequence manager, CSV parser, and climbable rope annotation store.
"""

from __future__ import annotations
import csv
import logging
import os
from typing import Any, Dict, List, Optional
import yaml

from src.navigation.components import Component, Jump, Label, Point, RopeRegion, Setting, Wait
from src.core.context import context
from src.core.paths import resolve_resource_path, resolve_writable_from_path, resolve_writable_path

logger = logging.getLogger("MSAP.Navigation.Routine")


def _parse_kv_options(items: List[str]) -> Dict[str, Any]:
    """Parse optional `key=value` tokens into typed Python values."""
    kwargs: Dict[str, Any] = {}
    for opt in items:
        if "=" not in opt:
            continue
        k, v = opt.split("=", 1)
        k, v = k.strip(), v.strip()
        if v.lower() == "true":
            kwargs[k] = True
        elif v.lower() == "false":
            kwargs[k] = False
        elif v.isdigit():
            kwargs[k] = int(v)
        else:
            kwargs[k] = v
    return kwargs


class Routine:
    """Manages an ordered list of components, rope annotations, and sequential stepping."""

    def __init__(self, name: str = "default") -> None:
        self.name = name
        self.sequence: List[Component] = []
        self.ropes: List[RopeRegion] = []
        self.labels: Dict[str, int] = {}
        self.index: int = 0
        self.dirty: bool = False
        self.source_path: Optional[str] = None

    def __len__(self) -> int:
        return len(self.sequence)

    def __getitem__(self, idx: int) -> Component:
        return self.sequence[idx]

    def clear(self) -> None:
        self.sequence.clear()
        self.ropes.clear()
        self.labels.clear()
        self.index = 0
        context.set_ropes(self.ropes)

    def append(self, component: Component) -> None:
        if isinstance(component, Label):
            self.labels[component.name] = len(self.sequence)
        self.sequence.append(component)

    def add_rope(
        self,
        x: float,
        y_top: float,
        y_bottom: float,
        require_jump: bool = True,
        label: str = "",
    ) -> RopeRegion:
        """Add a vertical rope/ladder segment in minimap coordinates and sync context."""
        rope = RopeRegion(x=x, y_top=y_top, y_bottom=y_bottom, require_jump=require_jump, label=label)
        self.ropes.append(rope)
        self.dirty = True
        context.set_ropes(self.ropes)
        return rope

    def remove_nearest_rope(self, x: float, y: float, max_x_dist: float = 8.0) -> Optional[RopeRegion]:
        """Remove the closest rope covering `y` (within `max_x_dist`), if any."""
        best_idx = -1
        best_dist = max_x_dist
        for idx, r in enumerate(self.ropes):
            if (r.y_top - 6.0) <= y <= (r.y_bottom + 6.0):
                dx = abs(r.x - x)
                if dx <= best_dist:
                    best_dist = dx
                    best_idx = idx
        if best_idx >= 0:
            removed = self.ropes.pop(best_idx)
            self.dirty = True
            context.set_ropes(self.ropes)
            return removed
        return None

    def clear_ropes(self) -> None:
        self.ropes.clear()
        self.dirty = True
        context.set_ropes(self.ropes)

    def find_best_rope(
        self,
        curr_x: float,
        curr_y: float,
        target_y: float,
        target_x: Optional[float] = None,
        reach_tolerance: float = 12.0,
    ) -> Optional[RopeRegion]:
        """Select the nearest suitable rope that bridges ascending from `curr_y` to `target_y`."""
        candidates = [r for r in self.ropes if r.spans_vertical_move(curr_y, target_y, reach_tolerance)]
        if not candidates:
            return None

        def _score(rope: RopeRegion) -> float:
            dist_from_player = abs(rope.x - curr_x)
            dist_to_target = abs(target_x - rope.x) if target_x is not None else 0.0
            return dist_from_player + 0.35 * dist_to_target

        return min(candidates, key=_score)

    def default_ropes_path(self) -> str:
        """Compute writable sidecar `.ropes.yaml` path next to routine CSV (or under resources/routines)."""
        if self.source_path:
            return resolve_writable_from_path(f"{os.path.splitext(self.source_path)[0]}.ropes.yaml")
        safe_name = self.name or "default"
        return resolve_writable_path(os.path.join("resources", "routines", f"{safe_name}.ropes.yaml"))

    def _resolve_ropes_read_path(self, file_path: Optional[str] = None) -> str:
        if file_path:
            return file_path if os.path.exists(file_path) else resolve_resource_path(file_path)
        writable = self.default_ropes_path()
        if os.path.exists(writable):
            return writable
        if self.source_path:
            sidecar = f"{os.path.splitext(self.source_path)[0]}.ropes.yaml"
            if os.path.exists(sidecar):
                return sidecar
        safe_name = self.name or "default"
        return resolve_resource_path(os.path.join("resources", "routines", f"{safe_name}.ropes.yaml"))

    def save_ropes(self, file_path: Optional[str] = None) -> bool:
        """Persist rope annotations cleanly to a portable writable sidecar YAML file."""
        target = resolve_writable_from_path(file_path) if file_path else self.default_ropes_path()
        try:
            os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
            payload = {"ropes": [r.to_dict() for r in self.ropes]}
            with open(target, "w", encoding="utf-8") as f:
                yaml.safe_dump(payload, f, allow_unicode=True, default_flow_style=False)
            self.dirty = False
            logger.info(f"Saved {len(self.ropes)} rope(s) to {target}")
            return True
        except Exception as e:
            logger.error(f"Failed to save ropes to {target}: {e}")
            return False

    def load_ropes(self, file_path: Optional[str] = None) -> bool:
        """Load sidecar `.ropes.yaml` annotations if present (preserving inline ropes if none)."""
        target = self._resolve_ropes_read_path(file_path)
        if not os.path.exists(target):
            return False
        try:
            with open(target, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            loaded = [RopeRegion.from_dict(item) for item in data.get("ropes", [])]
            if loaded:
                self.ropes = loaded
                context.set_ropes(self.ropes)
                logger.info(f"Loaded {len(self.ropes)} rope(s) from {target}")
            return True
        except Exception as e:
            logger.error(f"Failed to load ropes from {target}: {e}")
            return False

    def jump_to(self, label_name: str) -> bool:
        if label_name in self.labels:
            # -1 because step() will increment it
            self.index = self.labels[label_name] - 1
            return True
        logger.warning(f"Label '{label_name}' not found in routine '{self.name}'")
        return False

    def step(self) -> None:
        """Advance sequence index, wrapping around to 0 at the end."""
        if not self.sequence:
            return
        self.index = (self.index + 1) % len(self.sequence)
        context.current_step_index = self.index

    def load_csv(self, file_path: str, command_book: Optional[Any] = None) -> bool:
        """Parse routine from a CSV script file (including inline or sidecar rope definitions)."""
        resolved_path = file_path if os.path.exists(file_path) else resolve_resource_path(file_path)
        if not os.path.exists(resolved_path):
            logger.error(f"Routine file does not exist: {file_path}")
            return False

        self.clear()
        self.source_path = resolved_path
        self.name = os.path.splitext(os.path.basename(resolved_path))[0]

        with open(resolved_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            current_point: Optional[Point] = None

            for _row_idx, raw_row in enumerate(reader, start=1):
                row = [item.strip() for item in raw_row if item.strip()]
                if not row or row[0].startswith("#"):
                    continue

                cmd_type = row[0].lower()

                if cmd_type == "point":
                    if len(row) < 3:
                        continue
                    x, y = float(row[1]), float(row[2])
                    kwargs = _parse_kv_options(row[3:])
                    current_point = Point(x, y, **kwargs)
                    self.append(current_point)

                elif cmd_type == "rope":
                    if len(row) < 4:
                        continue
                    x, y_top, y_bottom = float(row[1]), float(row[2]), float(row[3])
                    kwargs = _parse_kv_options(row[4:])
                    self.ropes.append(RopeRegion(x=x, y_top=y_top, y_bottom=y_bottom, **kwargs))
                    current_point = None

                elif cmd_type == "label":
                    if len(row) >= 2:
                        self.append(Label(row[1]))
                        current_point = None

                elif cmd_type == "jump":
                    if len(row) >= 2:
                        self.append(Jump(row[1]))
                        current_point = None

                elif cmd_type == "setting":
                    if len(row) >= 3:
                        self.append(Setting(row[1], row[2]))
                        current_point = None

                elif cmd_type == "wait":
                    if len(row) >= 2:
                        self.append(Wait(float(row[1])))
                        current_point = None

                else:
                    # Action bound to the preceding Point
                    if current_point and command_book:
                        action_fn = command_book.get_action(cmd_type, row[1:])
                        if action_fn:
                            current_point.commands.append(action_fn)

        context.set_ropes(self.ropes)
        # Sidecar `.ropes.yaml` merges/overrides if manually saved from GUI
        self.load_ropes()
        self.dirty = False

        logger.info(
            f"Loaded routine '{self.name}' with {len(self.sequence)} steps and {len(self.ropes)} rope(s)."
        )
        return True
