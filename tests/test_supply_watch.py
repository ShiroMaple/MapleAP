"""Early warnings belong to the observer, never the input policy."""
import pytest

from src.telemetry.model import RunModel
from src.telemetry.schema import EVENTS, clean_row
from src.telemetry.supply_watch import NOTICES


def _run(execute=True):
    model = RunModel(run_id="a"*32, console_id="b"*32, segment_id=1,
                     profile="mscw_classic", mode="patrol", execute=execute, started=0.)
    model.accept("running", 0, dict(hp_pct=50, mp_pct=30))
    return model


def _notices(model):
    return [event["kind"] for event in model.events if event["kind"] in NOTICES]


@pytest.mark.parametrize("execute, sent, change, expected", [
    (True, "global_stop", {}, 1), (True, "potion_hp", {}, 1),
    (False, "global_stop", {}, 0), (True, "dry_potion_hp", {}, 0),
    (True, "supply_discarded", {}, 0), (True, "global_stop", {"supply_pressed": "potion_mp"}, 0),
    (True, "global_stop", {"supply_press_time": 1.01}, 0),
    (True, "global_stop", {"supply_press_time": 1.21}, 0),
    (True, "global_stop", {"supply_press_time": None}, 0),
    (True, "global_stop", {"supply_press_time": True}, 0),
])
def test_stop_during_hold_does_not_erase_or_invent_a_supply_press(execute, sent, change, expected):
    from src.decision.scene_loop import _supply_timings
    model = _run(execute)
    row = dict(frame=1, hp=32, time=1., decided=1.02, execute_at=1.03, execute_done=1.2,
               supply="potion_hp", supply_pressed="potion_hp", supply_press_time=1.04, sent=sent,
               timing={"apply_ms": 170})
    row.update(change)
    _supply_timings(row)
    model.accept("decision", 1.02, row)
    model.accept("execution", 1.2, row)
    stats = model.metrics.summary(1.2)
    assert stats["hp_sent"] == expected and stats["mp_sent"] == 0
    assert row["sent"] == model.history[-1]["sent"] == sent
    if expected:
        assert row["press_time"] == 1.04
        assert row["timing"]["supply_press_age_ms"] == 40.
    assert "supply_press_time" not in clean_row(row)
    assert "supply_pressed" not in clean_row(row)


def _read(model, at, hp=40, stock=None):
    model.accept("decision", at+.02, dict(frame=round(at*100), time=at, hp=hp, stock_hp=stock))


def _receipt(model, at, sent="potion_hp", press=True):
    row = dict(frame=round(at*100), time=at, hp=40, stock_hp=8, supply="potion_hp", sent=sent)
    if press:
        row["press_time"] = at+.05
    model.accept("execution", at+.06, row)


@pytest.mark.parametrize("stock,expected", [(8, "supply_stock_unchanged"),
                                             (6, "supply_stock_used"), (None, "supply_no_rise")])
def test_stock_only_classifies_a_real_continuous_followup(stock, expected):
    assert NOTICES <= EVENTS
    model = _run()
    calls = []
    model.notice = lambda kind, **row: calls.append((kind, row))
    _receipt(model, 1)
    _read(model, 1)
    _read(model, 1.8, 38, stock)
    _read(model, 2.8, 39, stock)
    _read(model, 3.1, 39, stock)
    _read(model, 3.4, 39, stock)
    assert _notices(model) == [expected]
    assert calls[0][0] == "supply_notice" and calls[0][1]["code"] == expected
    assert clean_row(calls[0][1])["hp_before"] == 40


@pytest.mark.parametrize("change", ["dry", "cooldown", "missing", "gap", "blur", "late", "rise",
                                     "focus", "edit", "untimed", "replaced"])
def test_insufficient_data_is_never_reported_as_an_ineffective_potion(change):
    model = _run(change != "dry")
    _read(model, 1)
    _receipt(model, 1, "supply_cooldown" if change == "cooldown" else "potion_hp",
             press=change != "untimed")
    if change != "missing":
        _read(model, 1.8, 45 if change == "rise" else None if change == "blur" else 39, 7)
    if change == "replaced":
        _receipt(model, 2)
    if change == "edit":
        model.accept("settings_applied", 2, dict(hp_pct=54))
    if change == "gap":
        model.dropped_observations(2, 2)
    if change == "focus":
        model.accept("manual", 2, dict(focused=False))
    _read(model, 12 if change == "late" else 3.2, 39, 7)
    assert not _notices(model)


def test_real_rejections_are_distinct_from_duplicate_receipts_and_cooldown():
    model = _run()
    for t in [1., 1., 1.4, 1.5, 1.6]:
        _read(model, t)
        _receipt(model, t, "supply_discarded", press=False)
    assert _notices(model) == ["supply_blocked"]
    assert next(x["frame"] for x in model.events if x["kind"] == "supply_blocked") == 140


def test_health_trend_is_an_edge_below_the_actual_threshold():
    model = _run()
    for n, value in enumerate((80, 70, 60, 51, 49, 44, 42, 41, 43, None, 40, 39), 1):
        _read(model, n*.2, value)
    assert _notices(model) == ["health_falling"]
    first = next(x for x in model.events if x["kind"] == "health_falling")
    assert first["hp"] == 49 and first["hp_before"] == 70
