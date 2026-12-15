import numpy as np
import pandas as pd
import pytest

from scripts.validate_binance_portfolio_margin_carry import (
    basis_diagnostics,
    aggregate_negative_balance_diagnostics,
    negative_balance_diagnostics,
    portfolio_margin_account_path,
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


def test_negative_balance_interest_comes_from_realized_cashflows_not_unrealized_price_loss():
    panel = synthetic_panel([100.0 + 0.2 * i for i in range(72)])
    steps = fixed_quantity_step_returns(panel)
    interest, detail = negative_balance_diagnostics(
        steps, annual_interest_rate=0.0365, cash_buffer=0.0, negative_threshold=0.0
    )
    assert detail["interest_drag_total"] == 0.0
    assert interest.abs().sum() == 0.0

    steps.loc[steps.index[8], "realized_cash_ret"] = -0.02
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


def test_negative_funding_and_dividend_cashflows_can_create_negative_balance():
    panel = synthetic_panel([100.0] * 72)
    panel.loc[panel.index[8], "fund"] = -0.01
    steps = fixed_quantity_step_returns(panel)
    interest, detail = negative_balance_diagnostics(steps, annual_interest_rate=0.0365)
    assert detail["interest_drag_total"] > 0.0

    steps.loc[steps.index[16], "dividend_cash_ret"] = -0.01
    _interest, dividend_detail = negative_balance_diagnostics(steps, annual_interest_rate=0.0365)
    assert dividend_detail["max_chargeable_negative_balance"] > detail["max_chargeable_negative_balance"]


def test_positive_funding_offsets_negative_realized_cashflows():
    panel = synthetic_panel([100.0] * 72)
    panel.loc[panel.index[8], "fund"] = 0.01
    steps = fixed_quantity_step_returns(panel)
    steps.loc[steps.index[9], "realized_cash_ret"] = -0.005
    interest, detail = negative_balance_diagnostics(steps, annual_interest_rate=0.0365)
    assert detail["interest_drag_total"] == 0.0
    assert interest.abs().sum() == 0.0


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


def test_portfolio_negative_balance_offsets_cash_across_positions():
    idx = pd.date_range("2026-01-01", periods=49, freq="h")
    adverse = pd.Series(np.linspace(0.0, -0.10, len(idx)), index=idx)
    cash_paths = pd.DataFrame({"A": adverse, "B": -adverse}, index=idx)
    interest, detail = aggregate_negative_balance_diagnostics(cash_paths, annual_interest_rate=0.0365)
    assert detail["interest_drag_total"] == 0.0
    assert interest.abs().sum() == 0.0

    one_sided, one_detail = aggregate_negative_balance_diagnostics(
        cash_paths[["A"]], annual_interest_rate=0.0365
    )
    assert one_detail["interest_drag_total"] > 0.0
    assert one_sided.sum() > 0.0


def test_portfolio_margin_account_offsets_opposing_fixed_quantity_legs():
    idx = pd.date_range("2026-01-01", periods=3, freq="h")
    up = synthetic_panel([100.0, 110.0, 121.0], spot_prices=[100.0, 110.0, 121.0])
    down = synthetic_panel([100.0, 90.909091, 82.644628], spot_prices=[100.0, 90.909091, 82.644628])
    steps = {
        "UP": fixed_quantity_step_returns(up),
        "DOWN": fixed_quantity_step_returns(down),
    }
    path = portfolio_margin_account_path(
        steps,
        {"UP": 0.5, "DOWN": 0.5},
        collateral_rates={"UP": 1.0, "DOWN": 1.0},
        mmr=0.05,
    )
    assert path["adjusted_equity"].iloc[-1] == pytest.approx(path["adjusted_equity"].iloc[0])
    assert path["unimmr"].min() > 1.05


def test_portfolio_margin_account_uses_entry_open_for_first_hour_move():
    idx = pd.date_range("2026-01-01", periods=2, freq="h")
    panel = pd.DataFrame({
        "spot": [110.0, 121.0],
        "perp": [110.0, 121.0],
        "spot_open": [100.0, 110.0],
        "perp_open": [100.0, 110.0],
        "fund": 0.0,
    }, index=idx)
    steps = {"A": fixed_quantity_step_returns(panel)}
    path = portfolio_margin_account_path(
        steps, {"A": 1.0}, collateral_rates={"A": 1.0}, mmr=0.05
    )
    assert path["maintenance_margin"].iloc[0] == pytest.approx(0.05 * 1.1)
    assert path["adjusted_equity"].iloc[0] == pytest.approx(1.0)


def test_aggregate_negative_balance_inserts_missing_midnight_assessment():
    idx = pd.date_range("2026-01-01 22:00", periods=5, freq="h")
    midnight = pd.Timestamp("2026-01-02 00:00")
    idx = idx.delete(idx.get_loc(midnight))
    cash_paths = pd.DataFrame({"A": -0.01}, index=idx)
    interest, detail = aggregate_negative_balance_diagnostics(cash_paths, annual_interest_rate=0.0365)
    assert midnight in interest.index
    assert interest.loc[midnight] > 0.0
    assert detail["interest_drag_total"] > 0.0
