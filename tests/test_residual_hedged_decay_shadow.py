from scripts.residual_hedged_decay_shadow import quantities_at, cash_at, net_delta, missing_expected_funding, sell_opening, opening_coverage_missing, has_later_frozen_event


def freeze_row():
    return {
        "freeze_type": "residual_hedged_decay_shadow_v0_1",
        "freeze_sha256": "h",
        "frozen_utc": "1970-01-01T00:00:00+00:00",
        "openings": [
            {"pair": "QQQ", "status": "frozen", "legs": {"bull": {"symbol": "B", "quantity": -10.0, "vwap": 10.0, "fee_usd": 0.1}, "bear": {"symbol": "S", "quantity": -20.0, "vwap": 5.0, "fee_usd": 0.1}}}
        ],
    }


def test_initial_quantities_are_independent_per_arm():
    quantities = quantities_at(freeze_row(), [], 1)
    assert quantities[("daily_hedged", "QQQ", "B")] == -10.0
    assert quantities[("threshold10_hedged", "QQQ", "S")] == -20.0


def test_cash_accounting_includes_entry_and_signed_hedge_trade():
    event = {"event_type": "residual_hedged_decay_hedge_v0_1", "freeze_sha256": "h", "status": "frozen", "arm": "daily_hedged", "pair": "QQQ", "symbol": "U", "trade_quantity": 2.0, "vwap": 50.0, "fee_usd": 0.04, "executed_utc": "1970-01-01T00:01:00+00:00"}
    cash = cash_at(freeze_row(), [event], {}, 120_000)
    assert abs(cash[("daily_hedged", "QQQ")] - (200.0 - 0.2 - 100.0 - 0.04)) < 1e-9
    assert abs(cash[("threshold10_hedged", "QQQ")] - (200.0 - 0.2)) < 1e-9


def test_funding_uses_quantity_before_boundary():
    event = {"event_type": "residual_hedged_decay_hedge_v0_1", "freeze_sha256": "h", "status": "frozen", "arm": "daily_hedged", "pair": "QQQ", "symbol": "U", "trade_quantity": 2.0, "vwap": 50.0, "fee_usd": 0.0, "executed_utc": "1970-01-01T00:01:00+00:00"}
    funding = {"U": [{"boundary_ms": 30_000, "ms": 29_000, "price": 50.0, "rate": 0.001}]}
    cash_before = cash_at(freeze_row(), [event], funding, 29_999)
    assert cash_before[("daily_hedged", "QQQ")] == cash_at(freeze_row(), [event], {}, 29_999)[("daily_hedged", "QQQ")]
    cash_after = cash_at(freeze_row(), [event], funding, 30_001)
    assert abs(cash_after[("daily_hedged", "QQQ")] - cash_before[("daily_hedged", "QQQ")]) < 1e-9


def depth_row(price):
    return {"data": {"b": [[price, 1.0]], "a": [[price, 1.0]]}}


def test_net_delta_includes_open_underlying_hedge():
    opening = {"pair": "QQQ"}
    quantities = {("daily_hedged", "QQQ", "TQQQUSDT"): -1.0, ("daily_hedged", "QQQ", "SQQQUSDT"): -1.0, ("daily_hedged", "QQQ", "QQQUSDT"): 0.2}
    rows = {"TQQQUSDT": depth_row(10.0), "SQQQUSDT": depth_row(10.0), "QQQUSDT": depth_row(50.0)}
    assert net_delta(opening, quantities, "daily_hedged", rows) == 10.0


def test_funding_coverage_uses_exposure_at_each_boundary():
    freeze = freeze_row()
    freeze["frozen_utc"] = "1970-01-01T00:00:00+00:00"
    late_hedge = {"event_type": "residual_hedged_decay_hedge_v0_1", "freeze_sha256": "h", "status": "frozen", "arm": "daily_hedged", "pair": "QQQ", "symbol": "U", "trade_quantity": 2.0, "vwap": 50.0, "fee_usd": 0.0, "executed_utc": "1970-01-01T08:01:00+00:00"}
    missing = missing_expected_funding(freeze, [late_hedge], {"B": [{"boundary_ms": 28_800_000, "ms": 28_799_000}], "S": [{"boundary_ms": 28_800_000, "ms": 28_799_000}]}, 0, 32_400_000)
    assert not any(row.get("symbol") == "U" for row in missing)
    early_hedge = dict(late_hedge, executed_utc="1970-01-01T07:59:00+00:00")
    missing = missing_expected_funding(freeze, [early_hedge], {"B": [{"boundary_ms": 28_800_000, "ms": 28_799_000}], "S": [{"boundary_ms": 28_800_000, "ms": 28_799_000}]}, 0, 32_400_000)
    assert any(row.get("symbol") == "U" and row.get("missing_exact_funding_boundary_ms") == 28_800_000 for row in missing)


def test_opening_sweep_targets_exact_dollar_notional_across_levels():
    depth = {"data": {"b": [[100.0, 1.0], [90.0, 2.0]], "a": [[101.0, 10.0]]}}
    opening = sell_opening("X", depth, 150.0)
    assert opening["complete"]
    assert abs(sum(level["notional_usd"] for level in opening["sweep"]["levels"]) - 150.0) < 1e-9
    assert abs(opening["sweep"]["filled_notional_usd"] - 150.0) < 1e-9


def test_opening_coverage_flags_empty_freeze():
    row = dict(freeze_row(), openings=[], missing=[{"pair": "QQQ"}])
    missing = opening_coverage_missing(row)
    assert any(item.get("no_frozen_openings") for item in missing)
    assert any(item.get("opening_missing") for item in missing)


def test_total_exposure_implies_trade_needed_to_neutralize():
    opening = {"pair": "QQQ"}
    quantities = {("daily_hedged", "QQQ", "TQQQUSDT"): -1.0, ("daily_hedged", "QQQ", "SQQQUSDT"): -1.0, ("daily_hedged", "QQQ", "QQQUSDT"): 0.2}
    rows = {"TQQQUSDT": depth_row(10.0), "SQQQUSDT": depth_row(10.0), "QQQUSDT": depth_row(50.0)}
    delta = net_delta(opening, quantities, "daily_hedged", rows)
    trade_qty = -delta / 50.0
    assert abs((quantities[("daily_hedged", "QQQ", "QQQUSDT")] + trade_qty) * 50.0) < 1e-9


def test_empty_bid_opening_fails_closed_without_raising():
    opening = sell_opening("X", {"data": {"b": [], "a": [[101.0, 1.0]]}}, 150.0)
    assert not opening["complete"]
    assert opening["quantity"] == 0.0
    assert opening["vwap"] == 0.0


def test_later_frozen_event_blocks_nonmonotonic_backfill():
    event = {"freeze_sha256": "h", "arm": "daily_hedged", "pair": "QQQ", "status": "frozen", "executed_utc": "1970-01-01T22:30:00+00:00"}
    assert has_later_frozen_event([event], "h", "daily_hedged", "QQQ", 1)
    assert not has_later_frozen_event([event], "h", "threshold10_hedged", "QQQ", 1)
