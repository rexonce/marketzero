import numpy as np
import pandas as pd
import pytest

from scripts.validate_binance_portfolio_margin_carry import (
    basis_diagnostics,
    negative_balance_diagnostics,
    portfolio_margin_path,
)
from scripts.validate_binance_samevenue_carry import fixed_quantity_step_returns


def synthetic_panel(perp_prices, spot_prices=None, start="2026-01-01"):
    idx = pd.date_range(start, periods=len(perp_prices), freq="h")
    if spot_prices is None:
        spot_prices = [100.0] * len(perp_prices)
    return pd.DataFrame({
        "spot": spot_prices,
        "perp": perp_prices,
        "fund": np.zeros(len(perp_prices)),
    }, index=idx)


def test_negative_balance_interest_only_when_short_perp_loses_cash():
    panel = synthetic_panel([100.0 + 0.2 * i for i in range(72)])
    steps = fixed_quantity_step_returns(panel)
    interest, detail = negative_balance_diagnostics(
        steps, annual_interest_rate=0.0365, cash_buffer=0.0, negative_threshold=0.0
    )
    assert detail["max_chargeable_negative_balance"] > 0.0
    assert detail["interest_drag_total"] > 0.0
    assert interest.sum() == pytest.approx(detail["interest_drag_total"])

    buffered_interest, buffered = negative_balance_diagnostics(
        steps, annual_interest_rate=0.0365, cash_buffer=1.0, negative_threshold=0.0
    )
    assert buffered["interest_drag_total"] == 0.0
    assert buffered_interest.abs().sum() == 0.0


def test_positive_funding_reduces_chargeable_negative_balance():
    panel = synthetic_panel([100.0 + 0.2 * i for i in range(72)])
    panel.loc[panel.index[8], "fund"] = 0.01
    steps = fixed_quantity_step_returns(panel)
    _interest, detail = negative_balance_diagnostics(steps, annual_interest_rate=0.0365)
    assert detail["mean_chargeable_negative_balance"] < 0.05


def test_collateral_haircut_makes_upward_moves_reduce_adjusted_equity():
    panel = synthetic_panel(
        [100.0, 110.0], spot_prices=[100.0, 110.0], start="2026-01-01 00:00"
    )
    steps = fixed_quantity_step_returns(panel)
    haircutfull = portfolio_margin_path(steps, collateral_rate=0.6, mmr=0.05)
    full = portfolio_margin_path(steps, collateral_rate=1.0, mmr=0.05)
    assert haircutfull["adjusted_equity"].iloc[-1] < haircutfull["adjusted_equity"].iloc[0]
    assert full["adjusted_equity"].iloc[-1] == pytest.approx(full["adjusted_equity"].iloc[0])
    assert haircutfull["unimmr"].iloc[-1] > 1.05


def test_basis_diagnostics_reports_adverse_perp_rise():
    panel = synthetic_panel([100.0, 101.0, 101.0], spot_prices=[100.0, 100.0, 100.0])
    out = basis_diagnostics(panel)
    assert out["adverse_1h_max_bps"] == pytest.approx(100.0)
    assert out["end_bps"] == pytest.approx(100.0)


def test_upward_liquidation_threshold_depends_on_haircut_and_mmr():
    from scripts.validate_binance_portfolio_margin_carry import upward_liquidation_return

    assert upward_liquidation_return(0.6, 0.05) == pytest.approx(0.55 / 0.45)
    assert upward_liquidation_return(1.0, 0.05) == pytest.approx(0.95 / 0.05)
    assert upward_liquidation_return(0.4, 0.10) == pytest.approx(0.30 / 0.70)


def test_midnight_interest_uses_balance_at_start_of_midnight_candle():
    perp = [100.0] * 24 + [200.0] * 48
    panel = synthetic_panel(perp)
    steps = fixed_quantity_step_returns(panel)
    interest, _detail = negative_balance_diagnostics(steps, annual_interest_rate=0.0365)
    assert interest.iloc[24] == 0.0
    assert interest.iloc[48] > 0.0


def test_funding_coverage_trim_drops_price_only_tail():
    from scripts.validate_binance_samevenue_carry import trim_panel_to_funding_coverage

    idx = pd.date_range("2026-12-15 03:00", periods=4, freq="h")
    panel = pd.DataFrame({"spot": 100.0, "perp": 100.0, "fund": 0.0}, index=idx)
    funding = pd.DataFrame({"time": [pd.Timestamp("2026-12-15 04:00:00.053")]})
    assert list(trim_panel_to_funding_coverage(panel, funding).index) == list(idx[:2])


def test_basis_horizons_require_exact_elapsed_hours_across_gaps():
    idx = pd.to_datetime(["2026-01-01 00:00", "2026-01-01 01:00", "2026-01-01 03:00"])
    panel = pd.DataFrame({
        "spot": 100.0,
        "perp": [100.0, 101.0, 105.0],
        "fund": 0.0,
    }, index=idx)
    out = basis_diagnostics(panel)
    assert out["adverse_1h_max_bps"] == pytest.approx(100.0)


def test_midnight_interest_uses_midnight_open_when_prior_candle_is_missing():
    idx = pd.to_datetime(["2026-01-01 22:00", "2026-01-02 00:00"])
    panel = pd.DataFrame({
        "spot": 100.0,
        "perp": [100.0, 200.0],
        "perp_open": [100.0, 200.0],
        "fund": 0.0,
    }, index=idx)
    steps = fixed_quantity_step_returns(panel)
    interest, _detail = negative_balance_diagnostics(steps, annual_interest_rate=0.0365)
    assert interest.iloc[1] > 0.0


def test_midnight_interest_uses_conservative_boundary_mark_not_stale_close():
    idx = pd.to_datetime(["2026-01-01 21:00", "2026-01-01 22:00", "2026-01-02 00:00"])
    panel = pd.DataFrame({
        "spot": 100.0,
        "perp": [100.0, 150.0, 120.0],
        "perp_open": [100.0, 150.0, 120.0],
        "fund": 0.0,
    }, index=idx)
    steps = fixed_quantity_step_returns(panel)
    interest, _detail = negative_balance_diagnostics(steps, annual_interest_rate=0.0365)
    assert interest.iloc[2] > 0.0


def test_unbounded_upward_liquidation_is_strict_json_safe():
    import json
    from scripts.validate_binance_portfolio_margin_carry import evaluate_symbol

    idx = pd.date_range("2026-01-01", periods=30, freq="h")
    panel = pd.DataFrame({
        "spot": 100.0,
        "perp": 95.0,
        "fund": 0.0,
    }, index=idx)
    out = evaluate_symbol(panel, idx[0], None, 0.035, 0.0, 0.0, symbol="NVDA")
    value = out["portfolio_margin"]["pmpro_first_tier_100_collateral"]["approx_upward_liquidation_return"]
    assert value is None
    json.dumps(out, allow_nan=False)


def test_gapped_symbol_output_is_strict_json_safe_after_sanitizing():
    import json
    from scripts.validate_binance_portfolio_margin_carry import evaluate_symbol, json_safe

    idx = pd.date_range("2026-01-01 01:00", periods=25, freq="5min")
    panel = pd.DataFrame({
        "spot": 100.0,
        "perp": 95.0,
        "fund": 0.0,
    }, index=idx)
    out = evaluate_symbol(panel, idx[0], None, 0.035, 0.0, 0.0, symbol="NVDA")
    json.dumps(json_safe(out), allow_nan=False)


def test_margin_accounting_scales_short_exposure_by_equal_unit_quantity():
    idx = pd.to_datetime(["2026-01-01 00:00", "2026-01-02 00:00"])
    panel = pd.DataFrame({
        "spot": [100.0, 100.0],
        "perp": [200.0, 400.0],
        "perp_open": [200.0, 400.0],
        "fund": 0.0,
    }, index=idx)
    steps = fixed_quantity_step_returns(panel)

    _interest, detail = negative_balance_diagnostics(steps, annual_interest_rate=0.0365)
    assert detail["max_chargeable_negative_balance"] == pytest.approx(2.0)

    path = portfolio_margin_path(steps, collateral_rate=0.6, mmr=0.05)
    assert path["futures_cash"].iloc[-1] == pytest.approx(-2.0)
    assert path["maintenance_margin"].iloc[-1] == pytest.approx(0.20)
