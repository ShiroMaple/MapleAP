"""
Routine sequence manager and CSV parser.
"""

from __future__ import annotations
import csv
import logging
import os
from typing import Any, Dict, List, Optional
from src.navigation.components import Component, Jump, Label, Point, Setting, Wait
from src.core.context import context

logger = logging.getLogger("MaplePilot.Navigation.Routine")


class Routine:
    """Manages an ordered list of components and executes them sequentially."""

    def __init__(self, name: str = "default") -> None:
        self.name = name
        self.sequence: List[Component] = []
        self.labels: Dict[str, int] = {}
        self.index: int = 0
        self.dirty: bool = False

    def __len__(self) -> int:
        return len(self.sequence)

    def __getitem__(self, idx: int) -> Component:
        return self.sequence[idx]

    def clear(self) -> None:
        self.sequence.clear()
        self.labels.clear()
        self.index = 0

    def append(self, component: Component) -> None:
        if isinstance(component, Label):
            self.labels[component.name] = len(self.sequence)
        self.sequence.append(component)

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
        """Parse routine from a CSV script file."""
        if not os.path.exists(file_path):
            logger.error(f"Routine file does not exist: {file_path}")
            return False

        self.clear()
        self.name = os.path.splitext(os.path.basename(file_path))[0]

        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            current_point: Optional[Point] = None

            for row_idx, raw_row in enumerate(reader, start=1):
                row = [item.strip() for item in raw_row if item.strip()]
                if not row or row[0].startswith("#"):
                    continue

                cmd_type = row[0].lower()

                if cmd_type == "point":
                    if len(row) < 3:
                        continue
                    x, y = float(row[1]), float(row[2])
                    kwargs: Dict[str, Any] = {}
                    for opt in row[3:]:
                        if "=" in opt:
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

                    current_point = Point(x, y, **kwargs)
                    self.append(current_point)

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

        logger.info(f"Loaded routine '{self.name}' with {len(self.sequence)} steps.")
        return True
