from scripts.validate_paired_leveraged_decay_history import parse_klines_csv, rebalance_due, simulate_pair


def test_parse_klines_csv_archive_schema():
    rows = parse_klines_csv("open_time,open,high,low,close\n1000,1,2,0.5,1.5\n")
    assert rows == [(3601000, 1.5)]


def test_rebalance_none_never_fires():
    assert rebalance_due(1797462000000, "none", None) is False


def test_simulate_pair_captures_both_legs_decay_and_funding():
    times = [0, 3_600_000, 7_200_000, 10_800_000]
    bull = [(ms, price) for ms, price in zip(times, [100.0, 99.0, 98.0, 97.0])]
    bear = [(ms, price) for ms, price in zip(times, [100.0, 99.0, 98.0, 97.0])]
    # Positive funding is income to both short legs.
    funding = [(7_200_000, 0.001, 8.0)]
    row = simulate_pair(bull, bear, funding, funding, "none", per_leg_notional=100.0, fee_rate=0.0)
    assert row["status"] == "ok"
    assert row["gross_price_pnl_bp"] > 0.0
    assert row["funding_income_bp"] > 0.0

from scripts.validate_paired_leveraged_decay_history import row_months


def test_row_months_use_candle_open_month_for_coverage():
    assert row_months([(1793577600000, 1.0)]) == {"2026-11"}
    assert row_months([(1796083200000, 1.0)]) == {"2026-11"}


def test_terminal_funding_is_conservatively_excluded():
    bull_rows = [(3_600_000, 10.0), (7_200_000, 10.0), (10_800_000, 10.0)]
    bear_rows = [(3_600_000, 10.0), (7_200_000, 10.0), (10_800_000, 10.0)]
    funding = [(10_800_000, 0.001, 8.0)]
    row = simulate_pair(bull_rows, bear_rows, funding, funding, "none", per_leg_notional=100.0, fee_rate=0.0)
    assert row["funding_income_bp"] == 0.0
    assert row["funding_events"] == 0
