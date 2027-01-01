"""Synthetic accounting curves. No widgets, live frames or file writes."""
import json

import pytest

from src.earnings import ledger
from src.earnings.ledger import EarningsLedger
from src.earnings.report import _points
from src.gui.patrol_efficiency import rate_series


def series(book, at, field="exp_gain"):
    points = book.snapshot(at)["trend"]
    assert _points(points) == points
    return rate_series(points, field)


@pytest.mark.parametrize("extra", [False, True])
def test_long_flat_xp_before_gain_uses_the_last_minute_independent_of_wallet(extra):
    book = EarningsLedger()
    for t in range(0, 123, 2):
        book.observe(t, exp=100 if t >= 120 else 0, exp_percent=1 if t >= 120 else 0,
                     meso=t // 2 if extra else None)
    assert series(book, 122)[-1][-3:] == [(118, 0), (120, 6000), (122, 6000)]
    assert series(book, 122, "exp_percent_gain")[-1][-3:] == [(118, 0), (120, 60), (122, 60)]
    assert book.snapshot(122)["exp_per_hour"] == pytest.approx(360000 / 122)


def test_exp_does_not_extend_or_decay_a_closed_wallet():
    book = EarningsLedger()
    balances = {26: 200, 28: 200, 30: 100, 32: 100}
    for t in range(0, 121, 2):
        book.observe(t, exp=5 * (t // 6), meso=balances.get(t))
    assert series(book, 120, "meso_change") == [[(28, 0), (30, -90000), (32, -60000)]]
    assert all(p["meso_change"] is None and "meso_rate" not in p
               for p in book.snapshot(120)["trend"] if p["t"] not in balances)


def test_local_gap_breaks_only_that_channel_and_never_borrows_a_neighbouring_point():
    book = EarningsLedger(max_gap_sec=3)
    for t in range(12):
        book.observe(t, exp=t, meso=10 if t < 2 else 30 if t >= 8 else None)
    xp = series(book, 11)
    assert len(xp) == 1 and xp[0][-1] == (10, 3600)
    assert series(book, 11, "meso_change") == [[(1, 0)], [(9, 0), (10, 0), (11, 0)]]
    assert book.snapshot(11)["meso_change"] == 0


def test_hourly_curve_drops_unobserved_cross_level_and_retains_percentage():
    book = EarningsLedger()
    for t, level, exp, progress in [(0, 7, 90, 90), (1, 7, 95, 95), (2, 8, 4, 2), (3, 8, 8, 4)]:
        book.observe(t, source="manual", exp=exp, exp_percent=progress, level=level)
    assert series(book, 3) == [[(1, 18000)], [(3, 14400)]]
    assert series(book, 3, "exp_percent_gain") == [[(1, 18000), (2, 21600), (3, 16800)]]


def test_correction_rolls_back_the_minute_window_even_after_resampling(monkeypatch):
    monkeypatch.setattr(ledger, "TREND_LIMIT", 9)
    book = EarningsLedger()
    for t, value in enumerate([100, 100, *([999999] * 24), 115, 115, 120, 120]):
        book.observe(t, exp=value)
    result = book.snapshot(t)
    assert result["exp_gain"] == 20 and result["quality"]["corrections"] == 1
    assert [p["t"] for p in result["trend"]] == [0, 1, 26, 27, 28, 29]
    assert series(book, t)[-1][-1] == (t, pytest.approx(72000 / t))


def test_hourly_chart_samples_complete_intervals_only_and_breaks_across_pause():
    book = EarningsLedger()
    for t, value in [(0, 0), (50, 100), (70, 110), (135, 200), (145, 202)]:
        book.observe(t, exp=value, source="manual")
    book.pause(146)
    book.resume(148)
    book.observe(150, exp=1200, source="manual")
    book.observe(155, exp=1210, source="manual")
    assert series(book, 155) == [[(50, 7200), (70, 1800)], [(145, 720)], [(155, 7200)]]


def test_hourly_curve_remains_exact_and_distributed_during_a_long_run():
    book = EarningsLedger()
    for t in range(10_001):
        kwargs = {"exp": 3 * t}
        if t % 7 == 3:
            kwargs["meso"] = 40000 - t
        book.observe(t, **kwargs)
    result = book.snapshot(t)
    assert len(result["trend"]) <= ledger.TREND_LIMIT
    assert result["exp_per_hour_5m"] == 10800
    xp = series(book, t)[0]
    assert all(y == 10800 for x, y in xp) and xp[-1][0] == 9999
    assert {int(x // 1000) for x, _ in xp} == set(range(10))
    wallet = series(book, t, "meso_change")[0]
    assert all(y == -3600 and x % 7 == 3 for x, y in wallet)
    assert wallet[-1][0] == max(x for x in range(t + 1) if x % 7 == 3) - 7
    for track in book._tracks:
        assert len(track._curve.window) <= ledger._INTERVAL_LIMIT
        assert len(track.trend) <= ledger.TREND_LIMIT
    assert len(json.dumps(result, allow_nan=False)) < 256 * 1024


def test_truncated_minute_does_not_show_a_shorter_interval_as_complete(monkeypatch):
    monkeypatch.setattr(ledger, "_INTERVAL_LIMIT", 3)
    book = EarningsLedger()
    for t in range(10):
        book.observe(t, source="manual", exp=t)
    assert series(book, 9) == [[(1, 3600), (2, 3600), (3, 3600)]]
    book.observe(69, source="manual", exp=69)
    assert series(book, 69)[-1] == [(69, 3600)]


def test_legacy_rows_are_not_augmented_and_do_not_extrapolate_sparse_readings():
    old = [dict(t=t, gap=False, exp_gain=x, exp_percent_gain=None, meso_change=None)
           for t, x in ((0, 0), (10, 10), (100, 90), (120, 100))]
    assert _points(old) == old
    assert rate_series(old, "exp_gain") == [[(10, 3600)], [(120, 1800)]]
    incoming = [dict(old[0], exp_rate="private", meso_rate=-10, percent_rate=-1,
                     exp_gap=True, private="ignore")]
    assert _points(incoming) == [dict(old[0], exp_rate=None, meso_rate=-10, percent_rate=None,
                                      exp_gap=True)]
