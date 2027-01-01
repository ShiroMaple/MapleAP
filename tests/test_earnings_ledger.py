"""Synthetic readings only. No screenshot files, desktop or network."""
import json
import math

import pytest

from src.earnings import ledger
from src.earnings.ledger import EarningsLedger


def checkpoint(book, at, **values):
    assert book.observe(at, source="manual", **values)


def test_no_readings_is_not_a_zero_return():
    b = EarningsLedger()
    assert not b.observe(100)
    view = b.snapshot(110)
    assert not view["trend"] and view["quality"]["missing"] == 1
    for key in ("exp", "exp_gain", "exp_per_hour", "exp_percent_gain", "exp_percent_per_hour",
                "eta_sec", "meso_change", "meso_per_hour", "net_estimate", "net_per_hour",
                "drop_value", "consumption_cost", "exp_max", "exp_remaining"):
        assert view[key] is None
    checkpoint(b, 110, exp=0, meso=0)
    assert b.snapshot(110)["exp_gain"] is None
    checkpoint(b, 120, exp=0, meso=0)
    assert b.snapshot(120)["exp_gain"] == b.snapshot(120)["meso_change"] == 0
    assert b.snapshot(120)["eta_sec"] is None


def test_manual_amounts_rates_remaining_and_detached_snapshots():
    b = EarningsLedger()
    checkpoint(b, 1234.5, exp=200, exp_max=1000, level=7, meso=500)
    checkpoint(b, 1354.5, exp=320, exp_max=1000, level=7, meso=200)
    s = b.snapshot(1354.5)
    assert s["exp_gain"] == 120 and s["exp_per_hour"] == s["exp_per_hour_5m"] == 3600
    assert s["exp_percent_gain"] == 12 and s["exp_percent_per_hour"] == 360
    assert s["exp_percent_remaining"] == 68 and s["exp_remaining"] == s["eta_sec"] == 680
    assert s["eta_basis"] == "exp" and s["level"] == 7 and s["exp_max"] == 1000
    assert s["meso_change"] == -300 and s["meso_per_hour"] == -9000
    assert s["quality"]["manual"] and not s["quality"]["small_sample"]
    assert s["quality"]["exp_coverage_sec"] == s["quality"]["meso_coverage_sec"] == 120
    assert s["elapsed_sec"] == s["active_sec"] == 120
    assert [p["t"] for p in s["trend"]] == [0, 120]
    s["trend"][0]["t"] = 99
    s["quality"]["manual"] = False
    assert b.snapshot(1354.5)["trend"][0]["t"] == 0
    assert b.snapshot(1354.5)["quality"]["manual"]


def test_percentage_only_rate_never_infers_absolute_xp_or_a_level_table():
    b = EarningsLedger()
    checkpoint(b, 0, level=4, exp_percent=20)
    checkpoint(b, 120, level=4, exp_percent=40)
    s = b.snapshot(120)
    assert s["exp_percent_gain"] == 20 and s["exp_percent_per_hour_5m"] == 600
    assert s["exp"] is s["exp_gain"] is s["exp_max"] is s["exp_remaining"] is None
    assert s["eta_sec"] == 360 and s["eta_basis"] == "percent"
    b.set_manual(0, 120, start=dict(exp=20, exp_percent=20), end=dict(exp=40, exp_percent=40))
    assert b.snapshot(120)["eta_basis"] == "percent"
    assert b.snapshot(120)["exp_max"] is None


@pytest.mark.parametrize("before,after,absolute,percent", [
    (dict(level=2, exp=990, exp_max=1000), dict(level=3, exp=60, exp_max=2000), 70, 4),
    (dict(level=2, exp=990, exp_percent=99), dict(level=3, exp=60, exp_percent=3), None, 4),
    (dict(level=2, exp=990, exp_max=1000), dict(level=4, exp=60, exp_max=2000), None, None),
    (dict(exp=990, exp_percent=99), dict(exp=60, exp_percent=3), None, None),
    (dict(level=2, exp=990), dict(exp=1200), None, None),
    (dict(level=2, exp=990), dict(level=2, exp=100), None, None),
])
def test_cross_level_requires_enough_evidence_for_each_unit(before, after, absolute, percent):
    b = EarningsLedger()
    b.set_manual(0, 60, start=before, end=after)
    s = b.snapshot(60)
    assert s["exp_gain"] == absolute and s["exp_percent_gain"] == percent
    assert bool(s["quality"]["gaps"]) == (absolute is None)
    if absolute is None:
        assert s["exp_per_hour"] is None


def test_coverage_uses_only_measured_intervals_after_pause_and_disconnect():
    b = EarningsLedger()
    checkpoint(b, 0, exp=10, meso=100)
    checkpoint(b, 10, exp=20, meso=120)
    b.pause(12)
    b.pause(13)
    assert not b.observe(14, source="manual", exp=999999, meso=999999)
    assert b.snapshot(15)["active_sec"] == 12 and b.snapshot(15)["paused"]
    b.resume(20)
    b.resume(21)
    checkpoint(b, 22, exp=200, meso=300)
    checkpoint(b, 32, exp=220, meso=350)
    b.set_valuation(drop_value=0, consumables=[])
    s = b.snapshot(32)
    assert s["exp_gain"] == 30 and s["meso_change"] == 70
    assert s["exp_per_hour"] == 5400 and s["meso_per_hour"] == 12600
    assert s["elapsed_sec"] == 32 and s["active_sec"] == 24
    assert s["quality"]["exp_coverage_sec"] == 20 and s["quality"]["pauses"] == 1
    assert s["quality"]["partial"] and s["quality"]["gaps"] == 1
    assert s["net_estimate"] is None
    assert [t["t"] for t in s["trend"] if t["gap"]] == [22]


def test_five_minute_window_does_not_interpolate_unseen_fractional_xp():
    b = EarningsLedger()
    for at, exp in [(0, 0), (100, 100), (200, 120), (300, 200), (400, 240)]:
        checkpoint(b, at, exp=exp)
    full = b.snapshot(400)
    assert full["exp_gain"] == 240 and full["exp_per_hour"] == 2160
    assert full["exp_per_hour_5m"] == 1680 and full["quality"]["recent_coverage_sec"] == 300
    shorter = b.snapshot(401)
    assert shorter["exp_per_hour_5m"] == 2160 and shorter["quality"]["recent_coverage_sec"] == 200
    assert b.snapshot(710)["exp_per_hour_5m"] is None
    b.set_manual(100, 410, start={"exp": 100}, end={"exp": 110})
    assert b.snapshot(410)["exp_per_hour_5m"] is None


def test_automatic_sampling_requires_independent_evidence_and_rejects_older_rows():
    b = EarningsLedger()
    assert not b.observe(1, exp=100)
    assert not b.observe(1, exp=100)
    assert b.snapshot(2)["exp"] is None
    assert b.observe(2, exp=100)
    assert not b.observe(1, exp=999999)
    assert not b.observe(3, exp=200000)
    assert b.snapshot(4)["exp"] == 100  # A poll cannot confirm tentative input.
    b.observe(4, exp=110)
    b.observe(5, exp=110)
    s = b.snapshot(5)
    assert s["exp_gain"] == 10 and s["quality"]["rejected"] >= 2
    assert s["quality"]["small_sample"] and not s["quality"]["pending"]


@pytest.mark.parametrize("bad", [1, 9999999])
@pytest.mark.parametrize("tail,expected", [([115, 115], 15), ([115, 117, 118], 17)])
def test_stable_ocr_misread_can_be_retracted_including_trend_and_window(bad, tail, expected):
    b = EarningsLedger()
    for at, value in enumerate([100, 100, bad, bad, *tail]):
        b.observe(at, exp=value)
    s = b.snapshot(at)
    assert s["exp_gain"] == expected and s["quality"]["corrections"] == 1
    assert s["exp_per_hour_5m"] == s["exp_per_hour"]
    assert max(p["exp_gain"] for p in s["trend"]) == expected


def test_continuous_ocr_advances_with_one_sample_lag_and_does_not_bridge_stale_data():
    b = EarningsLedger(max_gap_sec=3)
    for t in range(6):
        b.observe(t, exp=100+t)
    s = b.snapshot(5)
    assert s["exp_gain"] == 4 and s["quality"]["pending"] == 1
    assert b.snapshot(10)["quality"]["stale"]
    for t in range(15, 18):
        b.observe(t, exp=200+t)
    s = b.snapshot(18)
    assert s["exp_gain"] == 5 and s["quality"]["exp_coverage_sec"] == 5
    assert s["quality"]["gaps"] == 1


def test_values_already_in_wallet_never_count_twice_and_missing_prices_stay_unknown():
    b = EarningsLedger()
    b.set_manual(0, 60, start={"meso": 1000}, end={"meso": 1300})
    assert b.snapshot(60)["net_estimate"] is None
    prices = [{"quantity": 3, "unit_price": 50}, {"quantity": 2, "unit_price": 40, "in_wallet": True}]
    b.set_valuation(drop_value=100, consumables=prices)
    prices[0]["quantity"] = 1000
    s = b.snapshot(60)
    assert s["drop_value"] == s["added_drop_value"] == 100
    assert s["consumption_quantity"] == 5 and s["consumption_cost"] == 230
    assert s["deducted_cost"] == 150 and s["net_estimate"] == 250 and s["net_per_hour"] == 15000
    b.set_valuation(drop_value=100, drops_in_wallet=True, consumables=[dict(quantity=3, unit_price=50)])
    assert b.snapshot(60)["net_estimate"] == 150
    b.set_valuation(drop_value=0, consumables=[dict(quantity=2)])
    s = b.snapshot(60)
    assert s["net_estimate"] is s["consumption_cost"] is s["deducted_cost"] is None
    assert s["unpriced_quantity"] == 2
    b.set_valuation(drop_value=0, consumables=[dict(quantity=2, in_wallet=True)])
    assert b.snapshot(60)["net_estimate"] == 300 and b.snapshot(60)["consumption_cost"] is None
    b.set_valuation(drop_value=0, consumables=[])
    assert b.snapshot(60)["net_estimate"] == 300


def test_manual_override_is_replaceable_and_does_not_disturb_live_period():
    b = EarningsLedger()
    checkpoint(b, 20, exp=50)
    b.set_manual(1, 60, start={"exp": 5}, end={"exp": 90})
    checkpoint(b, 70, exp=100)
    assert b.snapshot(70)["exp_gain"] == 85
    with pytest.raises(ValueError):
        b.set_manual(5, 5, start={"exp": 0}, end={"exp": 10})
    assert b.snapshot(70)["active_sec"] == 59
    b.clear_manual()
    assert b.snapshot(70)["exp_gain"] == 50


@pytest.mark.parametrize("invalid", [True, -1, math.inf, math.nan, 2**80, "player-private"])
def test_invalid_inputs_cannot_become_evidence_or_corrupt_known_prices(invalid):
    b = EarningsLedger()
    b.set_valuation(drop_value=12, consumables=[])
    with pytest.raises(ValueError):
        b.set_valuation(drop_value=invalid, consumables=[])
    assert not b.observe(invalid, source="manual", exp=9000)
    assert not b.observe(0, exp=invalid, exp_percent=invalid, meso=invalid, source="manual")
    checkpoint(b, 1, meso=20, exp=2000, exp_max=10)
    checkpoint(b, 2, meso=30, exp=100, exp_percent=99, exp_max=1000)
    s = b.snapshot(3)
    assert s["meso_change"] == 10 and s["exp"] is s["exp_percent"] is None
    assert s["drop_value"] == 12 and s["net_estimate"] == 22
    assert "player-private" not in json.dumps(s, allow_nan=False)


def test_unlimited_run_is_bounded_and_reports_truncation(monkeypatch):
    monkeypatch.setattr(ledger, "_INTERVAL_LIMIT", 5)
    monkeypatch.setattr(ledger, "TREND_LIMIT", 12)
    b = EarningsLedger()
    for t in range(100):
        checkpoint(b, t, exp=t, meso=40)
    s = b.snapshot(99)
    assert s["exp_gain"] == 99 and s["meso_change"] == 0
    assert s["quality"]["recent_truncated"] and len(s["trend"]) <= 12
    assert s["trend"][0]["t"] == 0 and s["trend"][-1]["t"] == 99
    assert s["quality"]["meso_coverage_sec"] == 99
    assert not b.snapshot(500)["quality"]["recent_truncated"]
    for track in b._tracks:
        assert len(track.checks) <= 5 and len(track.intervals) <= 5 and len(track.trend) <= 12


def test_omitted_trend_point_cannot_hide_interruption(monkeypatch):
    monkeypatch.setattr(ledger, "TREND_LIMIT", 5)
    b = EarningsLedger()
    checkpoint(b, 0, exp=10)
    b.pause(1)
    b.resume(2)
    for t in range(2, 80):
        checkpoint(b, t, exp=100+t)
    s = b.snapshot(79)
    assert len(s["trend"]) <= 5 and s["trend"][0]["t"] == 0
    assert s["trend"][1]["gap"] and s["exp_gain"] == 77


def test_correction_exposing_long_unobserved_interval_does_not_bridge_it():
    b = EarningsLedger(max_gap_sec=3)
    for t, value in enumerate([100, 100, *([9900]*6), 115, 115, 120, 120]):
        b.observe(t, exp=value)
    s = b.snapshot(11)
    assert s["quality"]["corrections"] == 1 and s["quality"]["gaps"] == 1
    assert s["exp_gain"] == 5 and s["quality"]["exp_coverage_sec"] == 4


def test_incompatible_level_does_not_reuse_stale_percentage():
    b = EarningsLedger()
    checkpoint(b, 0, exp_percent=95)
    checkpoint(b, 1, level=4, exp=12)
    s = b.snapshot(1)
    assert s["exp_percent"] is None and s["exp_percent_remaining"] is None


@pytest.mark.parametrize("start,end,duration,partial", [
    (26, 32, 60, True),   # Small mid-run glimpse, both ends missing.
    (3, 57, 60, False),   # Exactly 90% coverage.
    (4, 57, 60, True),
    (15, 585, 600, False),
    (16, 585, 600, True),  # Long run, total missing time exceeds the cap.
])
def test_automatic_wallet_requires_both_run_ends(start, end, duration, partial):
    b = EarningsLedger()
    b.resume(0)
    b.set_valuation(drop_value=20, consumables=[])
    for t in range(start, end + 1):
        b.observe(t, meso=100 if t < end - 1 else 200)
    result = b.snapshot(duration)
    quality = result["quality"]
    assert quality["meso_coverage_sec"] == end - start and quality["meso_partial"] is partial
    assert result["meso_change"] == 100
    assert result["meso_per_hour"] == pytest.approx(360000 / (end - start))
    if partial:
        assert quality["partial"] and result["net_estimate"] is result["net_per_hour"] is None
    else:
        assert result["net_estimate"] == 120
        assert result["net_per_hour"] == 120 * 3600 / duration


def test_wallet_observations_use_active_time_after_initial_wait():
    b = EarningsLedger()
    b.pause(0)
    b.resume(90)
    for t in (90, 92, 94, 96):
        b.observe(t, meso=10 if t <= 92 else 20)
    b.set_valuation(drop_value=0, consumables=[])
    result = b.snapshot(96)
    assert result["elapsed_sec"] == 96 and result["active_sec"] == 6
    assert result["net_per_hour"] == 6000 and not result["quality"]["meso_partial"]


@pytest.mark.parametrize("channel", ["exp", "exp_percent"])
def test_late_first_sample_marks_coverage_even_when_observations_are_fresh(channel):
    b = EarningsLedger()
    b.resume(0)
    for t in range(3500, 3601, 2):
        b.observe(t, **{channel: (t - 3500) // 5})
    s = b.snapshot(3600)
    q = s["quality"]
    assert q["partial"] and not q["stale"] and not q["gaps"]
    assert q["exp_coverage_sec" if channel == "exp" else "percent_coverage_sec"] == 98
    assert s[channel + "_gain"] == 19


@pytest.mark.parametrize("next_reading,missing", [({"exp": 800}, "exp_percent"),
                                                  ({"exp_percent": 8}, "exp")])
def test_last_known_pair_stays_visible_until_new_segment_observes_a_channel(next_reading, missing):
    b = EarningsLedger()
    for t, exp in enumerate((700, 700, 719, 719)):
        b.observe(t, level=7, exp=exp, exp_percent=exp/100)
    assert b.snapshot(3)["eta_sec"] is not None
    b.pause(4)
    b.resume(8)
    s = b.snapshot(9)
    assert s["exp"] == 719 and s["exp_percent"] == 7.19 and s["quality"]["stale"]
    assert s["eta_sec"] is None
    for t in (10, 11):
        b.observe(t, level=7, **next_reading)
    s = b.snapshot(11)
    assert s[missing] is None and s["eta_sec"] is s["eta_basis"] is None
    assert all(s[k] == value for k, value in next_reading.items())
    assert s["exp_gain"] == 19 and s["exp_percent_gain"] == .19
    b.pause(12)
    assert b.snapshot(13)[missing] is None


def test_aged_reading_alone_is_retained_but_cannot_fuel_new_eta():
    b = EarningsLedger(max_gap_sec=5)
    for t, value in enumerate((10, 10, 20, 20)):
        b.observe(t, exp=value, exp_percent=value)
    old = b.snapshot(20)
    assert old["quality"]["stale"] and old["eta_sec"] is None
    assert old["exp"] == old["exp_percent"] == 20
    for t in (21, 22):
        b.observe(t, exp_percent=40)
    restarted = b.snapshot(22)
    assert restarted["exp"] is None and restarted["exp_percent"] == 40
    assert restarted["exp_percent_gain"] == 10 and restarted["eta_sec"] is None
    for t in (23, 24):
        b.observe(t, exp_percent=41)
    measured = b.snapshot(24)
    assert measured["exp_percent_gain"] == 11
    assert measured["eta_basis"] == "percent" and measured["eta_sec"] == 177


@pytest.mark.parametrize("break_kind", ["pause", "decrease", "missing_level"])
def test_eta_after_pause_or_unmeasured_reset_only_uses_the_new_segment(break_kind):
    b = EarningsLedger()
    checkpoint(b, 0, level=7, exp=10, exp_max=100)
    checkpoint(b, 10, level=7, exp=50, exp_max=100)
    assert b.snapshot(10)["eta_sec"] == 12.5
    if break_kind == "pause":
        b.pause(11)
        b.resume(19)
    level = 9 if break_kind == "missing_level" else 7
    checkpoint(b, 20, level=level, exp=20, exp_max=100)
    assert b.snapshot(20)["eta_sec"] is None
    checkpoint(b, 30, level=level, exp=25, exp_max=100)
    measured = b.snapshot(30)
    assert measured["exp_gain"] == 45 and measured["exp_per_hour"] == 8100
    assert measured["eta_basis"] == "exp" and measured["eta_sec"] == 150


def test_recent_window_exhaustion_is_per_channel_and_expires(monkeypatch):
    monkeypatch.setattr(ledger, "_INTERVAL_LIMIT", 5)
    b = EarningsLedger()
    for t in range(40):
        checkpoint(b, t, exp=t, meso=2*t if t % 10 == 0 else None)
    s = b.snapshot(39)
    assert s["exp_per_hour"] == 3600 and s["exp_per_hour_5m"] is None
    assert s["quality"]["recent_truncated"] and s["meso_per_hour_5m"] == 7200
    checkpoint(b, 400, exp=400)
    checkpoint(b, 401, exp=401)
    latest = b.snapshot(401)
    assert latest["exp_per_hour_5m"] == 3600 and not latest["quality"]["recent_truncated"]
