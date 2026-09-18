"""
Unit tests for Navigation (QuadTree, AStar, Routine) and Combat (CommandBookLoader).
"""

import pytest
from src.navigation.quadtree import Layout, Node
from src.navigation.astar import AStarPlanner
from src.navigation.components import Point, Label, Jump, Wait
from src.navigation.routine import Routine
from src.combat.loader import CommandBookLoader


def test_quadtree_and_layout():
    layout = Layout("test_map", tolerance=2.0)
    assert layout.add(10.0, 10.0) is True
    # Too close point should not be added
    assert layout.add(10.5, 10.5) is False
    assert layout.add(30.0, 30.0) is True

    nearest = layout.find_nearest(11.0, 11.0)
    assert nearest is not None
    assert nearest.x == 10.0 and nearest.y == 10.0


def test_astar_planner():
    layout = Layout("test_map", tolerance=1.0)
    layout.add(0.0, 0.0)
    layout.add(10.0, 0.0)
    layout.add(20.0, 0.0)

    planner = AStarPlanner(layout)
    path = planner.plan((0.0, 0.0), (20.0, 0.0))
    assert len(path) >= 2


def test_routine_components_and_csv():
    routine = Routine("test_routine")
    success = routine.load_csv("resources/routines/sample.csv")
    assert success is True
    assert len(routine) > 0

    # Test stepping
    curr_idx = routine.index
    routine.step()
    assert routine.index == curr_idx + 1


def test_command_book_loader():
    cb = CommandBookLoader.load("resources/command_books/default.py")
    assert cb is not None
    assert "attack" in cb.commands
    assert "skill1" in cb.commands
    assert cb.buffs is not None
