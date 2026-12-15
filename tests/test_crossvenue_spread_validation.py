import numpy as np
import pandas as pd
import pytest

from scripts.validate_binance_hl_crossvenue_spread import (
    binance_funding_hourly,
    simulate_spread_pair,
)


def test_binance_funding_hourly_allocates_event_over_prior_eight_hours():
    idx = pd.date_range("2026-01-01 00:00", periods=10, freq="h")
    events = pd.DataFrame({"time": [pd.Timestamp("2026-01-01 08:00")], "last_funding_rate": [0.0008]})
    hourly = binance_funding_hourly(events, idx)
    assert pd.isna(hourly.iloc[0])
    assert hourly.loc[pd.Timestamp("2026-01-01 01:00"):pd.Timestamp("2026-01-01 08:00")].eq(0.0001).all()
    assert pd.isna(hourly.loc[pd.Timestamp("2026-01-01 09:00")])


def test_crossvenue_spread_replay_signs_funding_and_charges_roundtrip_cost():
    idx = pd.date_range("2026-01-01 01:00", periods=3, freq="h")
    panel = pd.DataFrame({
        "binance_close": 100.0,
        "hl_close": 100.0,
        "binance_rate": 0.0,
        "hl_rate": 0.001,
    }, index=idx)
    long_binance = simulate_spread_pair(
        panel, binance_sign=1.0, hl_sign=-1.0,
        binance_cost_bps=4.0, hl_cost_bps=4.5, financing_annual_rate=0.0,
    )
    reverse = simulate_spread_pair(
        panel, binance_sign=-1.0, hl_sign=1.0,
        binance_cost_bps=4.0, hl_cost_bps=4.5, financing_annual_rate=0.0,
    )
    assert long_binance["price_pnl"] == pytest.approx(0.0)
    assert long_binance["funding_pnl"] == pytest.approx(0.002)
    assert long_binance["cost_pnl"] == pytest.approx(-0.0017)
    assert long_binance["total_return"] == pytest.approx(0.0003)
    assert reverse["funding_pnl"] == pytest.approx(-0.002)
    assert reverse["total_return"] < 0.0


def test_crossvenue_window_uses_common_train_boundary_for_late_listings():
    from scripts.validate_binance_hl_crossvenue_spread import evaluate_window

    early_idx = pd.date_range("2026-01-01", periods=24 * 20, freq="h")
    late_idx = pd.date_range("2026-01-15", periods=24 * 6, freq="h")
    def panel(idx):
        return pd.DataFrame({
            "binance_close": 100.0,
            "hl_close": 100.0,
            "binance_rate": 0.0,
            "hl_rate": 0.001,
        }, index=idx)
    result = evaluate_window({"EARLY": panel(early_idx), "LATE": panel(late_idx)}, train_days=7)
    assert [row["base"] for row in result["pairs"]] == ["EARLY"]
