import numpy as np
import pandas as pd
import pytest

from scripts.validate_binance_basis_carry_ml import (
    build_symbol_rows,
    predict_linear_baseline,
)
from scripts.validate_binance_samevenue_carry import LEVERAGED_OR_INVERSE_SYMBOLS


def synthetic_panel() -> pd.DataFrame:
    idx = pd.date_range("2026-10-01", periods=40, freq="h")
    panel = pd.DataFrame(index=idx)
    panel["spot"] = 100.0
    panel["perp"] = 100.0
    panel["spot_open"] = 100.0
    panel["perp_open"] = 100.0
    panel["fund"] = 0.0
    panel["fund_event"] = np.nan
    for ts in idx:
        if ts.hour in {0, 8, 16}:
            panel.loc[ts, "fund_event"] = 0.0
    # At the first 08:00 boundary, the causal price is the 07:00 candle close.
    panel.loc[pd.Timestamp("2026-10-01 07:00"), "perp"] = 101.0
    panel.loc[pd.Timestamp("2026-10-01 08:00"), "perp"] = 200.0
    # The corresponding exit boundary is 16:00 and uses the 15:00 candle close.
    panel.loc[pd.Timestamp("2026-10-01 15:00"), "perp"] = 100.0
    return panel


def test_boundary_basis_uses_previous_completed_hour_not_boundary_candle(tmp_path):
    rows = build_symbol_rows(tmp_path, "AAA", synthetic_panel(), {})
    first = rows.loc[rows["boundary"] == pd.Timestamp("2026-10-01 08:00")].iloc[0]
    assert first["basis_level_bp"] == pytest.approx(100.0)
    assert first["exit_basis_bp"] == pytest.approx(0.0)
    assert first["dbasis8_bp"] == pytest.approx(-100.0)
    assert first["carry8_bp"] == pytest.approx(99.0099009901)


def test_transparent_baseline_rewards_positive_basis_mean_reversion():
    test = pd.DataFrame({"lag_funding_bp": [1.0, 1.0], "basis_z30": [0.0, 2.0]})
    pred = predict_linear_baseline(test)
    assert pred.iloc[1] > pred.iloc[0]


def test_leveraged_universe_includes_new_distribution_candidates():
    for symbol in ["MUU", "TMF", "UVXY", "INTW", "SKUU", "SKDD"]:
        assert symbol in LEVERAGED_OR_INVERSE_SYMBOLS
