"""
Quadtree spatial partitioning data structure for map layout and graph connectivity.
"""

from __future__ import annotations
import math
from typing import Iterator, List, Optional, Tuple


class Node:
    """Represents a spatial point vertex within the quadtree."""

    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y
        self.up_left: Optional[Node] = None
        self.up_right: Optional[Node] = None
        self.down_left: Optional[Node] = None
        self.down_right: Optional[Node] = None

    def children(self) -> List[Node]:
        """Return non-empty quadrant children."""
        res = []
        if self.up_left:
            res.append(self.up_left)
        if self.up_right:
            res.append(self.up_right)
        if self.down_left:
            res.append(self.down_left)
        if self.down_right:
            res.append(self.down_right)
        return res

    def __iter__(self) -> Iterator[float]:
        yield self.x
        yield self.y

    def __repr__(self) -> str:
        return f"Node({self.x:.1f}, {self.y:.1f})"


class Layout:
    """Manages player topological movement points using a quadtree."""

    def __init__(self, name: str = "default", tolerance: float = 2.0) -> None:
        self.name = name
        self.tolerance = tolerance
        self.root: Optional[Node] = None
        self.nodes: List[Node] = []

    def add(self, x: float, y: float) -> bool:
        """Add a point if no existing node is within tolerance distance."""
        if self.find_nearest(x, y, max_dist=self.tolerance) is not None:
            return False

        new_node = Node(x, y)
        self.nodes.append(new_node)

        if not self.root:
            self.root = new_node
            return True

        def _insert(node: Node) -> None:
            if y >= node.y and x < node.x:
                if node.up_left:
                    _insert(node.up_left)
                else:
                    node.up_left = new_node
            elif y >= node.y and x >= node.x:
                if node.up_right:
                    _insert(node.up_right)
                else:
                    node.up_right = new_node
            elif y < node.y and x < node.x:
                if node.down_left:
                    _insert(node.down_left)
                else:
                    node.down_left = new_node
            else:
                if node.down_right:
                    _insert(node.down_right)
                else:
                    node.down_right = new_node

        _insert(self.root)
        return True

    def find_nearest(self, x: float, y: float, max_dist: float = float("inf")) -> Optional[Node]:
        """Find the closest existing node to (x, y)."""
        if not self.nodes:
            return None

        best_node: Optional[Node] = None
        best_dist = max_dist

        for node in self.nodes:
            d = math.hypot(node.x - x, node.y - y)
            if d < best_dist:
                best_dist = d
                best_node = node

        return best_node

    def get_neighbors(self, node: Node, max_jump_dist: float = 18.0) -> List[Node]:
        """Return reachable neighbor nodes within jump distance."""
        neighbors = []
        for other in self.nodes:
            if other is not node:
                dist = math.hypot(node.x - other.x, node.y - other.y)
                if dist <= max_jump_dist:
                    neighbors.append(other)
        return neighbors
