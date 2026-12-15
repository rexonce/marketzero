import pandas as pd
import pytest

from scripts.validate_crossvenue_funding_carry import select_symbols, summarize_series, trailing_metrics


def test_positive_funding_means_long_okx_short_hl_receives():
    idx = pd.date_range("2026-01-01", periods=20, freq="4h")
    history = pd.DataFrame({"funding_return": [0.0001] * 20}, index=idx)
    metrics = trailing_metrics(history, 2)
    assert metrics["annualized_funding"] > 0
    assert metrics["positive_fraction"] == pytest.approx(1.0)


def test_selection_uses_only_prior_rows():
    idx = pd.date_range("2026-01-01", periods=100, freq="4h")
    boundary = idx[60]
    old = pd.DataFrame({"funding_return": [0.0001] * 100}, index=idx)
    old.loc[idx[60:], "funding_return"] = -1.0
    panel = {"AAA": old, "BBB": pd.DataFrame({"funding_return": [-0.0001] * 100}, index=idx)}
    selected, _diagnostics = select_symbols(panel, boundary, trailing_days=7, max_positions=1, min_positive_fraction=0.5)
    assert selected == ["AAA"]


def test_summary_reports_negative_cost_adjusted_returns():
    idx = pd.date_range("2026-01-01", periods=10, freq="4h")
    summary = summarize_series(pd.Series([-0.001] * 10, index=idx))
    assert summary["total_return"] == pytest.approx(-0.01)
    assert summary["annualized_simple"] < 0
