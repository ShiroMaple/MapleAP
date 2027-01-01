"""Single-capture priority and concurrency checks. No window or input adapter."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from src.core import frame_work
from src.decision.loadout import resolve
from src.decision.v09 import ROOT, command
from src.decision.v10 import V10Pipeline
from src.scene import steep_grade
from tools import trial_v14, trial_v15


@pytest.fixture(scope="module")
def profile():
    config = yaml.safe_load((ROOT / "config/profiles/mscw.yaml").read_text(encoding="utf8"))
    return resolve(config, "assassin", attack_key="jump+a")


def test_vitals_never_cross_owner_capture_or_decision(monkeypatch):
    frame = np.zeros((3, 4, 3), np.uint8)
    first, second = object(), object()
    measure = Mock(side_effect=[(None, None), (70., 90.), (60., 80.), (50., 70.), (40., 60.), (30., 50.)])
    monkeypatch.setattr(V10Pipeline, "_measure_vitals", staticmethod(measure))
    read = V10Pipeline.read_vitals
    work = frame_work.FrameWork(frame, {}, None)
    with work:
        assert read(first, frame) == read(first, frame) == (None, None)
        assert read(first, frame.copy()) == (70., 90.)
        assert read(second, frame) == read(second, frame) == (60., 80.)
    # A capture backend may reuse the very same array next time.
    with work:
        assert read(second, frame) == (50., 70.)
    assert read(second, frame) == (40., 60.)
    assert read(second, frame) == (30., 50.)
    assert measure.call_count == 6


def test_patrol_checks_stock_before_discovery_and_keeps_required_masks(profile, monkeypatch):
    before = []
    pipeline = trial_v15.variant()[0](profile, None, Mock(waiting=False), executing=False, floor_strategy="same")
    pipeline.warning.poll = Mock(side_effect=lambda _: (before.append("warning") or False, 0))
    guard = pipeline.supply_guard
    hp = (guard.hp_stop_pct + guard.hp_heal_pct) / 2.
    measure = Mock(return_value=(hp, 100.))
    monkeypatch.setattr(V10Pipeline, "_measure_vitals", staticmethod(measure))
    pipeline.stock_monitor.observe = Mock(side_effect=lambda *a, **kw: before.append("stock"))
    pipeline.detect = Mock(side_effect=lambda _: before.append("masks") or dict(direct=[]))
    pipeline.scene.step = Mock(side_effect=lambda *_: before.append("camera") or
                               dict(registered=True, player=dict(screen=None), reference=None))
    pipeline.policy.step = Mock(return_value=command("wait", "empty"))
    pipeline.pose.read = Mock(return_value=None)
    pipeline.route = Mock(phase="combat")
    pipeline.search.step = Mock()
    image = np.zeros((*pipeline.size[::-1], 3), np.uint8)
    with frame_work.FrameWork(image, {}, None):
        assert pipeline.read_vitals(image) == (hp, 100.)
        row = V10Pipeline.step(pipeline, image, 1., lambda: 1.)
    assert before == ["warning", "stock", "masks", "camera"]
    assert measure.call_count == 1 and pipeline._stock_seq == 1
    assert row["supply"] == "potion_hp" and guard.hp_sent == 0
    pipeline.route.step.assert_called_once()
    pipeline.search.step.assert_not_called()
    # An active warning takes priority even if a potion would be due.
    pipeline.warning.poll = Mock(return_value=(True, 0))
    assert V10Pipeline.step(pipeline, image, 1.01, lambda: 1.01)["reason"] == "human_required"
    assert pipeline._stock_seq == pipeline.detect.call_count == 1


@pytest.mark.parametrize("state", ["potion", "depleted", "normal", "warning", "low"])
def test_stationary_can_skip_target_detection_only_after_safety_checks(profile, state):
    warning = Mock(waiting=state == "warning", poll=Mock(return_value=(False, 0.)))
    pipe = trial_v15.stationary_variant()[0](profile, None, warning, executing=False)
    image = np.zeros((*pipe.size[::-1], 3), np.uint8)
    pipe._locate_plate = Mock(return_value=tuple(i // 2 for i in pipe.size))
    pipe._stationary_facing = Mock(return_value="right")
    guard = pipe.supply_guard
    hp = (guard.hp_stop_pct + guard.hp_heal_pct) / 2.
    pipe.read_vitals = Mock(return_value=(
        100. if state == "normal" else guard.hp_stop_pct if state == "low" else hp, 100.))
    stock = SimpleNamespace(hp=0 if state == "depleted" else 5, mp=5)
    pipe.stock_monitor.observe = Mock(return_value=stock)
    pipe.detect = Mock(return_value=dict(direct=[]))
    result = pipe.step(image, 1., lambda: 1.)
    assert pipe.detect.call_count == (state == "normal")
    assert pipe._locate_plate.call_count == warning.poll.call_count == 1
    assert pipe._stock_seq == pipe.stock_monitor.observe.call_count == (state != "warning")
    if state in ("depleted", "low"):
        assert pipe.stop_reason == ("hp_potion_depleted" if state == "depleted" else "health")
    elif state == "warning":
        assert result["reason"] == "warning_startup" and not result.get("supply")
    else:
        assert result["supply"] == ("potion_hp" if state == "potion" else None)


def test_stationary_yields_before_plate_and_defers_only_optional_pet_pixels(profile):
    from queue import Queue
    order, timing = [], {}
    warning = Mock(waiting=False, poll=Mock(side_effect=lambda _: (order.append("warning") or False, 0)))
    pipe = trial_v15.stationary_variant()[0](profile, None, warning, executing=False)
    image = np.zeros((*pipe.size[::-1], 3), np.uint8)
    pipe._locate_plate = lambda _: order.append("plate") or tuple(i // 2 for i in pipe.size)
    pipe._stationary_facing = lambda *_: order.append("pose") or "right"
    guard = pipe.supply_guard
    hp = (guard.hp_stop_pct + guard.hp_heal_pct) / 2.
    pipe.read_vitals = Mock(return_value=(hp, 100.))
    pipe.stock_monitor.observe = Mock(side_effect=lambda *a, **kw: order.append("stock"))
    pipe.food, pipe.feed_events, pipe.pet = {"radius": [1, 1]}, Queue(), Mock()
    pipe.feed_events.put("consumed")
    with frame_work.FrameWork(image, timing, None) as work:
        work.yield_to_supply = lambda kind, captured: order.append(kind)
        result = pipe.step(image, 1., lambda: 1.)
    assert result["supply"] == "potion_hp" and guard.hp_sent == 0
    assert order == ["warning", "stock", "potion_hp", "plate", "pose"]
    assert timing["supply_yield_ms"] >= 0 and pipe._stock_seq == 1
    pipe.pet.sent.assert_called_once_with("consumed")
    pipe.pet.observe.assert_not_called()


def test_slope_parallel_result_uses_exact_current_image(monkeypatch):
    support = trial_v14.ContourSupport.__new__(trial_v14.ContourSupport)
    support.options, support.ignore = {"tolerance": 1}, []
    support.steep_cfg, support.sweep_buffer, support.contour = {"enabled": True}, 5, {}
    support.level = None
    monkeypatch.setattr(trial_v14.RampSupport, "_surface", lambda *_: ((5, 25), 15))
    monkeypatch.setattr(trial_v14, "rock_span", lambda *_: (2, 28))
    calls = []

    def steep(image, x, y, masks, cfg):
        calls.append(id(image))
        return (1, 29, 18, 12) if image[0, 0] else None

    monkeypatch.setattr(steep_grade, "detect_steep_grade", steep)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for value in (1, 0, 1):
            image = np.full((20, 30), value, dtype=np.uint8)
            results = []
            for workers in (None, pool):
                support.levels = support.steep = None
                timing = {}
                with frame_work.FrameWork(image, timing, workers):
                    surface = support._surface(image, 7, 15, (0, 0))
                assert {"contour_ms", "slope_ms"} <= timing.keys()
                results.append((surface, support.levels, support.steep))
            assert results[0] == results[1]
            assert bool(support.steep) is bool(value)
            assert calls[-2:] == [id(image), id(image)]
    assert len(calls) == 6
