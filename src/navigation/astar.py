"""
A* pathfinding algorithm over topological map layout nodes.
"""

from __future__ import annotations
from heapq import heappop, heappush
import math
from typing import List, Optional, Tuple
from src.navigation.quadtree import Layout, Node


class AStarPlanner:
    """Calculates shortest waypoint trajectories between player and destination."""

    def __init__(self, layout: Layout) -> None:
        self.layout = layout

    def plan(self, start: Tuple[float, float], goal: Tuple[float, float]) -> List[Tuple[float, float]]:
        """
        Find shortest path from start to goal.
        Returns empty list if direct path is preferred or unreachable.
        """
        start_node = self.layout.find_nearest(start[0], start[1], max_dist=25.0)
        goal_node = self.layout.find_nearest(goal[0], goal[1], max_dist=25.0)

        if not start_node or not goal_node or start_node is goal_node:
            return [goal]

        # Priority queue stores (f_score, counter, current_node, path)
        counter = 0
        open_set = [(0.0, counter, start_node, [start_node])]
        g_scores = {id(start_node): 0.0}
        visited = set()

        while open_set:
            _, _, curr, path = heappop(open_set)

            if curr is goal_node:
                return [(n.x, n.y) for n in path] + [goal]

            curr_id = id(curr)
            if curr_id in visited:
                continue
            visited.add(curr_id)

            neighbors = self.layout.get_neighbors(curr)
            for neighbor in neighbors:
                n_id = id(neighbor)
                edge_cost = math.hypot(curr.x - neighbor.x, curr.y - neighbor.y)
                tentative_g = g_scores[curr_id] + edge_cost

                if n_id not in g_scores or tentative_g < g_scores[n_id]:
                    g_scores[n_id] = tentative_g
                    h_cost = math.hypot(neighbor.x - goal[0], neighbor.y - goal[1])
                    f_score = tentative_g + h_cost
                    counter += 1
                    heappush(open_set, (f_score, counter, neighbor, path + [neighbor]))

        # Fallback to direct goal
        return [goal]
