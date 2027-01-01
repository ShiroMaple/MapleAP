"""Finished-run accounting, detached from live observations."""
import json

import pytest

from src.earnings.ledger import EarningsLedger
from src.earnings.settlement import MAX_ITEMS, SettlementError, apply_settlement, normalize_settlement


def line(price=3, quantity=2, paid=False, name="Fixture"):
    return dict(name=name, quantity=quantity, unit_price=price, in_wallet=paid)


def sample():
    ledger = EarningsLedger()
    ledger.observe(10, exp=250, level=7, exp_max=1000, meso=1200, source="manual")
    ledger.observe(610, exp=500, level=7, exp_max=1000, meso=1400, source="manual")
    return ledger.snapshot(610)


def test_range_overrides_wallet_only_and_never_counts_sales_twice():
    observed = sample()
    saved = json.dumps(observed)
    raw = dict(meso_start=1200, meso_end=1800,
               drops=[line(100, 4, True), line(90, 2)],
               consumables=[line(15, 2, True), line(5, 4)])
    result = apply_settlement(observed, raw)
    assert result["wallet_source"] == "manual_range" and result["meso"] == 1800
    assert result["meso_change"] == 600 and result["meso_per_hour"] == 3600
    assert result["meso_per_hour_5m"] is None
    assert result["drop_value"] == 580 and result["added_drop_value"] == 180
    assert result["drops_in_wallet"] is None and result["drop_quantity"] == 6
    assert result["consumption_cost"] == 50 and result["deducted_cost"] == 20
    assert result["net_estimate"] == 760 and result["net_per_hour"] == 4560
    assert result["settlement_status"] == "complete"
    for key in ("exp", "exp_gain", "exp_per_hour", "exp_percent_gain", "active_sec", "quality", "trend"):
        assert result[key] == observed[key]
    result["quality"].clear()
    result["trend"].clear()
    assert json.dumps(observed) == saved
    assert apply_settlement(observed, raw)["net_estimate"] == 760
    assert apply_settlement(observed, {}) == apply_settlement(observed, None) == observed


@pytest.mark.parametrize("change", [40, 0, -5])
def test_wallet_only_allows_explicit_loss_zero_or_gain(change):
    result = apply_settlement({"active_sec": 1800}, {"meso_change": change})
    assert result["meso_change"] == result["net_estimate"] == change
    assert result["meso_per_hour"] == result["net_per_hour"] == change*2
    assert result["wallet_source"] == "manual_change"
    assert result["settlement_status"] == "wallet_only"
    assert result["meso"] is None
    assert apply_settlement({"active_sec": 0}, {"meso_change": change})["net_per_hour"] is None


@pytest.mark.parametrize("paid", [False, True])
def test_unknown_prices_distinguish_wallet_included_and_unobserved(paid):
    observed = sample()
    result = apply_settlement(observed, dict(
        drops=[line(None, 3, paid), line(30, 2)], consumables=[line(10, 2), line(None, 8, paid)]))
    assert result["drop_value"] is None and result["consumption_cost"] is None
    assert result["unpriced_quantity"] == 8 and result["unpriced_drop_quantity"] == 3
    assert result["wallet_source"] == "automatic" and result["meso_change"] == 200
    if paid:
        assert result["added_drop_value"] == 60 and result["deducted_cost"] == 20
        assert result["net_estimate"] == 240 and result["net_per_hour"] == 1440
    else:
        assert result["added_drop_value"] is None and result["deducted_cost"] is None
        assert result["settlement_status"] == "unpriced"
        assert result["net_estimate"] is None and result["net_per_hour"] is None


def test_zero_price_and_unknown_or_partial_automatic_balance():
    items = dict(drops=[line(0, 3)], consumables=[line(5, 1)])
    s = apply_settlement({}, items)
    assert s["settlement_status"] == "wallet_missing" and s["net_estimate"] is None
    assert s["drop_value"] == 0 and s["consumption_cost"] == 5
    ledger = EarningsLedger()
    for at, value in ((0, 20), (1, 20), (60, 100), (61, 100), (65, 125), (67, 125)):
        ledger.observe(at, meso=value)
    observed = ledger.snapshot(67)
    assert observed["quality"]["meso_gaps"] == 1
    s = apply_settlement(observed, items)
    assert s["settlement_status"] == "wallet_gap" and s["net_estimate"] is None
    assert apply_settlement(observed, dict(items, meso_change=105))["net_estimate"] == 100
    observed = sample()
    observed["quality"].update(gaps=2, stale=True)
    assert apply_settlement(observed, items)["net_estimate"] == 195


def test_normalized_records_are_safe_to_roundtrip():
    raw = dict(meso_start=0, meso_end=0, drops=[dict(name=" 项目 ", quantity=3)])
    clean = normalize_settlement(raw)
    assert clean["drops"] == [line(None, 3, False, "项目")]
    assert clean["consumables"] == [] and clean["version"] == 1
    assert normalize_settlement(json.loads(json.dumps(clean))) == clean
    clean["drops"][0]["quantity"] = 1
    assert raw["drops"][0]["quantity"] == 3
    assert normalize_settlement({"drops": [], "consumables": []}) == {}


@pytest.mark.parametrize("raw", [
    [], False, "x", dict(version=True), dict(version=2), dict(arbitrary_field=1),
    dict(meso_start=3), dict(meso_end=10), dict(meso_change=-1, meso_start=2, meso_end=1),
    dict(meso_start=-2, meso_end=0), dict(meso_change=True), dict(meso_change=1.25),
    dict(meso_change=2**53), dict(drops={}), dict(drops=[None]),
    dict(drops=[line(quantity=0)]), dict(drops=[line(quantity=False)]),
    dict(drops=[line(price=-1)]), dict(drops=[line(paid=1)]),
    dict(drops=[line(price=float("nan"))]), dict(drops=[line(name=" x\n")]),
    dict(drops=[line(name=" ")]), dict(drops=[line(name="x"*65)]),
    dict(drops=[dict(line(), path="not supported")]), dict(drops=[line(2**52)]),
    dict(consumables=[line()]*MAX_ITEMS, drops=[line()]),
])
def test_reject_invalid_import_without_coercion(raw):
    with pytest.raises(SettlementError):
        apply_settlement(sample(), raw)


def test_combined_net_and_invalid_snapshot_checked_separately():
    with pytest.raises(SettlementError, match="overflow"):
        apply_settlement({}, dict(meso_change=2**53-1, drops=[line()]))
    with pytest.raises(SettlementError, match="snapshot"):
        apply_settlement(dict(meso_change=False), {"drops": [line()]})


def test_late_open_and_focus_break_never_extrapolate_unobserved_wallet_changes():
    b = EarningsLedger(max_gap_sec=5)
    b.resume(0)
    b.set_valuation(drop_value=1, consumables=[])
    for at, value in ((40, 150), (41, 150), (44, 180), (45, 180)):
        b.observe(at, meso=value)
    snapshot = b.snapshot(45)
    assert snapshot["quality"]["meso_partial"] and not snapshot["quality"]["meso_stale"]
    assert snapshot["meso_change"] == 30 and snapshot["meso_per_hour"] == 21600
    assert snapshot["net_estimate"] is None
    assert apply_settlement(snapshot, {"drops": [line()]})["settlement_status"] == "wallet_gap"
    b.pause(46)
    b.resume(60)
    for at, value in ((61, 990), (62, 990), (64, 1010), (66, 1010)):
        b.observe(at, meso=value)
    snapshot = b.snapshot(66)
    assert snapshot["meso_change"] == 50 and snapshot["meso_per_hour"] == 18000
    assert snapshot["quality"]["meso_coverage_sec"] == 10 and snapshot["quality"]["meso_gaps"] == 1
    assert apply_settlement(snapshot, {"drops": [line()]})["net_per_hour"] is None
    assert apply_settlement(snapshot, {"meso_change": 60})["net_estimate"] == 60


def test_mid_run_glimpse_cannot_fund_full_run_even_in_legacy_reports():
    b = EarningsLedger()
    b.resume(0)
    for t, balance in ((26, 100), (28, 100), (30, 200), (32, 200)):
        b.observe(t, meso=balance)
    snapshot = b.snapshot(60)
    # A previous release had all three flags off for this recording.
    snapshot["quality"].update(partial=False, meso_partial=False, stale=False)
    receipt = {"drops": [line(20, 1)]}
    result = apply_settlement(snapshot, receipt)
    assert result["settlement_status"] == "wallet_gap"
    assert result["net_estimate"] is result["net_per_hour"] is None
    assert result["meso_change"] == 100 and result["meso_per_hour"] == 60000
    manual = apply_settlement(snapshot, dict(receipt, meso_change=100))
    assert manual["net_estimate"] == 120 and manual["net_per_hour"] == 7200


def test_verified_wallet_uses_same_full_run_duration_in_ledger_and_settlement():
    b = EarningsLedger()
    b.resume(0)
    for t in range(3, 58):
        b.observe(t, meso=200 if t < 28 else 130)
    b.set_valuation(drop_value=20, consumables=[])
    snapshot = b.snapshot(60)
    result = apply_settlement(snapshot, {"drops": [line(20, 1)]})
    assert snapshot["net_per_hour"] == result["net_per_hour"] == -3000
    assert snapshot["meso_per_hour"] == result["meso_per_hour"] == pytest.approx(-70 * 3600 / 54)
