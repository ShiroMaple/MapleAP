"""Read-only adapter checks using measured snapshot-shaped data."""

from src.decision import grinding, movement
from src.decision.battle_map import BattleMapController
from src.decision.resources import PotionRule


def test_preview_requires_matching_confirmed_map_and_recent_capture():
    preview = BattleMapController()
    limits = grinding.Limits(movement.Limits(2, 3, 2, 1, 0.5, 1), PotionRule(50, 2), PotionRule(30, 2))
    scene = {
        "now": 2,
        "captured_at": 2,
        "sequence": 20,
        "profile": "test-profile",
        "observed_map": "expected",
        "approved_map": "expected",
        "map_ready": True,
        "route": object(),
        "waypoint_index": 1,
        "waypoint": (10, 0),
        "position": (5, 0),
        "target": None,
        "health": (80, 80),
        "blocked": False,
        "limits": limits,
    }
    assert preview.evaluate(**scene)["action"] == "move"
    assert preview.evaluate(**{**scene, "approved_map": ""})["reason"] == "battle_map_unconfirmed"
    assert preview.evaluate(**{**scene, "map_ready": False})["action"] == "hold"
    assert preview.evaluate(**{**scene, "now": 6})["reason"] == "waiting_for_observation"
    fresh = preview.evaluate(**{**scene, "now": 7, "captured_at": 7, "sequence": 70, "health": (40, 90)})
    assert fresh["action"] == "potion"
    assert fresh["potion"] == "hp"
    assert fresh["inventory"] is None
