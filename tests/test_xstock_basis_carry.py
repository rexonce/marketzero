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
