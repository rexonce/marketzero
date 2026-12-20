import pandas as pd

from scripts.reconstruct_leveraged_distribution_event import close_at_or_before, exact_event_ratio, funding_rows_in_window, reconstruct_event


def frame(rows):
    return pd.DataFrame(rows)


def test_reconstruct_event_separates_multiplier_basis_and_funding():
    minute_ms = 60_000
    base_ms = 1_800_000_000_000 - (1_800_000_000_000 % minute_ms)
    entry_ms = base_ms + 30_000
    exit_ms = base_ms + 180_000
    spot = frame([
        {"open_time": entry_ms - minute_ms, "close": 100.0},
        {"open_time": exit_ms - minute_ms, "close": 90.0},
    ])
    perp = frame([
        {"open_time": entry_ms - minute_ms, "close": 99.0},
        {"open_time": base_ms + 75_000, "close": 89.0},
        {"open_time": exit_ms - minute_ms, "close": 89.0},
    ])
    funding = frame([
        {"calc_time": base_ms + 60_000, "funding_interval_hours": 8, "last_funding_rate": 0.001},
    ])
    result = reconstruct_event("TEST", spot, perp, funding, entry_ms, exit_ms, 0.01, 1000.0)
    assert result["spot_qty_ui"] == 10.0
    assert abs(result["perp_qty"] - 1000.0 / 99.0) < 1e-12
    assert result["spot_no_multiplier_usd"] == -100.0
    assert abs(result["spot_exact_multiplier_usd"] - (-91.0)) < 1e-12
    assert abs(result["perp_hedge_usd"] - (1000.0 / 99.0) * 10.0) < 1e-12
    assert abs(result["funding_cash_usd"] - (1000.0 / 99.0) * 99.0 * 0.001) < 1e-12
    assert abs(result["basis_entry_bp"] - (-100.0)) < 1e-12
    assert abs(result["basis_exit_bp"] - ((89.0 / 90.0 - 1.0) * 10_000.0)) < 1e-12


def test_exact_event_ratio_requires_effective_time_inside_holding_window():
    row = {"event_type": "bstock_multiplier_exact_event", "symbol": "SQQQ", "effective_at_unix": 10, "old_multiplier": 1.0, "new_multiplier": 1.01}
    ratio, event = exact_event_ratio([row], "SQQQ", 5_000, 15_000)
    assert abs(ratio - 0.01) < 1e-12
    assert event["effective_ms"] == 10_000
    assert exact_event_ratio([row], "SQQQ", 10_000, 15_000) == (None, None)


def test_funding_rows_exclude_entry_and_include_exit():
    funding = frame([
        {"calc_time": 10_000, "last_funding_rate": 1.0},
        {"calc_time": 15_000, "last_funding_rate": 2.0},
        {"calc_time": 20_000, "last_funding_rate": 3.0},
    ])
    rows = funding_rows_in_window(funding, 10_000, 20_000)
    assert [row["funding_rate"] for row in rows] == [2.0, 3.0]


def test_close_at_or_before_never_uses_unclosed_current_candle():
    candles = frame([
        {"open_time": 0, "close": 100.0},
        {"open_time": 60_000, "close": 110.0},
    ])
    assert close_at_or_before(candles, 60_000)["close"] == 100.0
    assert close_at_or_before(candles, 119_999)["close"] == 100.0
    assert close_at_or_before(candles, 120_000)["close"] == 110.0
