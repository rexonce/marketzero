import numpy as np
import pandas as pd

from scripts.validate_xstock_basis_carry import replay_fixed_quantity_basis_carry


def test_positive_funding_is_received_by_short_perp_hedge():
    idx = pd.date_range("2026-01-01", periods=5, freq="4h")
    pair = pd.DataFrame({
        "close": [100.0] * 5,
        "close_spot": [100.0] * 5,
        "funding": [0.0, 0.0, 0.001, 0.0, 0.001],
    }, index=idx)
    desired = pd.Series([0.0, 1.0, 1.0, 1.0, 1.0], index=idx)
    out = replay_fixed_quantity_basis_carry(pair, desired, cost_bps_per_leg=0.0)
    assert out["funding_pnl"] == 0.002
    assert out["price_pnl"] == 0.0
    assert out["total_return_on_pair_notional"] == 0.002


def test_fixed_quantity_episode_captures_basis_convergence():
    idx = pd.date_range("2026-01-01", periods=4, freq="4h")
    pair = pd.DataFrame({
        "close": [110.0, 110.0, 100.0, 100.0],
        "close_spot": [100.0, 100.0, 100.0, 100.0],
        "funding": [0.0] * 4,
    }, index=idx)
    desired = pd.Series([0.0, 1.0, 1.0, 1.0], index=idx)
    out = replay_fixed_quantity_basis_carry(pair, desired, cost_bps_per_leg=0.0)
    assert out["price_pnl"] > 0.09
    assert out["total_return_on_pair_notional"] == out["price_pnl"]


def test_candle_gap_does_not_backfill_new_entry_pnl():
    idx = pd.to_datetime([
        "2026-01-01 00:00", "2026-01-01 04:00",
        "2026-01-01 16:00", "2026-01-01 20:00",
    ])
    pair = pd.DataFrame({
        "close": [100.0, 100.0, 200.0, 200.0],
        "close_spot": [100.0, 100.0, 220.0, 220.0],
        "funding": [0.0] * 4,
    }, index=idx)
    desired = pd.Series(1.0, index=idx)
    out = replay_fixed_quantity_basis_carry(pair, desired, cost_bps_per_leg=0.0)
    assert out["price_pnl"] == 0.0


def test_intrabar_funding_is_aggregated_at_next_boundary():
    from scripts.validate_xstock_basis_carry import align_funding_to_candle_grid
    idx = pd.date_range("2026-01-01 00:00", periods=3, freq="4h")
    funding = pd.Series([0.001], index=pd.to_datetime(["2026-01-01 06:00"]))
    aligned = align_funding_to_candle_grid(funding, idx)
    assert aligned.iloc[1] == 0.0
    assert aligned.iloc[2] == 0.001

    pair = pd.DataFrame({
        "close": [100.0] * 3,
        "close_spot": [100.0] * 3,
        "funding": aligned,
    }, index=idx)
    desired = pd.Series([0.0, 1.0, 1.0], index=idx)
    out = replay_fixed_quantity_basis_carry(pair, desired, cost_bps_per_leg=0.0)
    assert out["funding_pnl"] == 0.001


def test_trailing_event_mean_counts_settlements_not_candle_bars():
    from scripts.validate_xstock_basis_carry import causal_trailing_event_mean
    idx = pd.date_range("2026-01-01", periods=9, freq="4h")
    funding = pd.Series(0.0, index=idx)
    event = pd.Series(False, index=idx)
    funding.iloc[2] = 0.001
    funding.iloc[4] = 0.003
    event.iloc[[2, 4]] = True
    out = causal_trailing_event_mean(funding, 2, event)
    assert out.iloc[4] == 0.002
    assert out.iloc[5] == 0.002


def test_trailing_event_mean_counts_merged_settlements_individually():
    from scripts.validate_xstock_basis_carry import causal_trailing_event_mean
    idx = pd.date_range("2026-01-01", periods=4, freq="4h")
    funding = pd.Series([0.0, 0.004, 0.001, 0.0], index=idx)
    event = pd.Series([False, True, True, False], index=idx)
    counts = pd.Series([0, 2, 1, 0], index=idx)
    out = causal_trailing_event_mean(funding, 3, event, counts)
    assert abs(out.iloc[2] - (0.002 + 0.002 + 0.001) / 3) < 1e-12


def test_replay_credits_net_spot_dividend_without_derivative_pass_through():
    idx = pd.date_range("2026-12-06 20:00", periods=3, freq="4h")
    pair = pd.DataFrame({"close": [100.0, 100.0, 100.0], "close_spot": [100.0, 100.0, 100.0], "funding": [0.0, 0.0, 0.0]}, index=idx)
    desired = pd.Series([0.0, 1.0, 1.0], index=idx)
    dividends = np.array([0.0, 0.0, 0.25])
    out = replay_fixed_quantity_basis_carry(
        pair, desired, cost_bps_per_leg=0.0, dividend_amounts=dividends,
    )
    assert np.isclose(out["dividend_pnl"], 0.7 * 0.25 / 100.0)
    assert np.isclose(out["total_return_on_pair_notional"], out["dividend_pnl"])


def test_dividend_belongs_to_pre_boundary_position_not_new_fill():
    idx = pd.date_range("2026-12-06 20:00", periods=4, freq="4h")
    pair = pd.DataFrame({"close": [100.0] * 4, "close_spot": [100.0] * 4, "funding": [0.0] * 4}, index=idx)
    dividend = 0.7 * 0.25 / 100.0

    entering = pd.Series([0.0, 1.0, 1.0, 1.0], index=idx)
    entering_amounts = np.array([0.0, 0.25, 0.0, 0.0])
    out = replay_fixed_quantity_basis_carry(pair, entering, cost_bps_per_leg=0.0, dividend_amounts=entering_amounts)
    assert out["dividend_pnl"] == 0.0

    exiting = pd.Series([1.0, 1.0, 0.0, 0.0], index=idx)
    exiting_amounts = np.array([0.0, 0.0, 0.25, 0.0])
    out = replay_fixed_quantity_basis_carry(pair, exiting, cost_bps_per_leg=0.0, dividend_amounts=exiting_amounts)
    assert np.isclose(out["dividend_pnl"], dividend)


def test_announced_split_halt_flattens_without_using_future_prices():
    idx = pd.date_range("2026-01-01", periods=6, freq="4h")
    pair = pd.DataFrame({
        "close": [100.0, 100.0, 12.5, 12.5, 12.5, 12.5],
        "close_spot": [100.0, 100.0, 12.5, 12.5, 12.5, 12.5],
        "funding": [0.0, 0.0, 0.001, 0.0, 0.0, 0.0],
    }, index=idx)
    desired = pd.Series(1.0, index=idx)
    out = replay_fixed_quantity_basis_carry(
        pair, desired, cost_bps_per_leg=10.0,
        halt_intervals=[(pd.Timestamp("2026-01-01 08:00"), pd.Timestamp("2026-01-01 16:00"))],
    )
    assert out["price_pnl"] == 0.0
    # Funding at the halt-start boundary belongs to the pre-halt position.
    assert out["funding_pnl"] == 0.001
    # One initial entry, halt close, and post-halt re-entry.
    assert np.isclose(out["cost_pnl"], -3 * (10.0 + 10.0) / 10_000.0)
