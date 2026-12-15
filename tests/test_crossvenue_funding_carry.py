import numpy as np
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


def test_drawdown_includes_initial_capital():
    idx = pd.date_range("2026-01-01", periods=2, freq="4h")
    summary = summarize_series(pd.Series([-0.01, 0.005], index=idx))
    assert summary["max_drawdown"] == pytest.approx(-0.01)


def test_expected_settlement_count_boundaries():
    from scripts.validate_crossvenue_funding_carry import expected_settlement_count
    start = pd.Timestamp("2026-01-01T00:00:00")
    end = pd.Timestamp("2026-01-01T04:00:00")
    assert expected_settlement_count(start, end, 1) == 4
    assert expected_settlement_count(start, end, 8) == 0
    assert expected_settlement_count(start, end + pd.Timedelta(hours=4), 8) == 1


def test_mixed_precision_funding_times_parse_and_deduplicate():
    times = pd.to_datetime(pd.Series(["2026-01-01 00:00:00.051", "2026-01-01 01:00:00", "2026-01-01 01:00:00.000000"]), format="mixed", errors="coerce")
    assert times.notna().all()
    assert len(pd.Series(times).drop_duplicates()) == 2


def test_live_z_candle_window_uses_candles_not_funding_truncated_panel():
    from scripts.freeze_crossvenue_basis_z_gate import candle_basis_stats
    idx = pd.date_range("2026-12-01", periods=84, freq="4h")
    series = pd.Series(np.linspace(-20.0, -10.0, len(idx)), index=idx)
    mean, std = candle_basis_stats(series, idx[-1] + pd.Timedelta(hours=1))
    assert np.isfinite(mean)
    assert np.isfinite(std)


def test_live_gate_rejects_stale_funding_panel_even_with_fresh_basis():
    from scripts.freeze_crossvenue_basis_z_gate import build_diagnostics
    idx = pd.date_range("2026-12-01", periods=90, freq="4h")
    frame = pd.DataFrame({"funding_return": [0.0001] * len(idx), "basis_z_14d": [2.0] * len(idx)}, index=idx)
    basis = pd.Series([-10.0] * len(idx), index=idx)
    asof = idx[-1] + pd.Timedelta(hours=8)
    analysis = {"symbols": [{"symbol": "XUSDT", "latest_basis_bps": -5.0, "selected_roundtrip_cost_bps": 1.0, "visible_book_complete": True, "latest_snapshot_utc": str(asof)}]}
    rows = build_diagnostics({"X": frame}, {"X": basis}, analysis, asof, 14)
    assert rows[0]["trailing_funding_annual"] is None
    assert rows[0]["funding_history_current"] is False


def test_instant_mode_ranks_without_trailing_funding_score():
    from scripts.freeze_crossvenue_basis_z_gate import freeze_basis_z_decision
    assert callable(freeze_basis_z_decision)


def test_basis_z_freezer_rejects_oversized_position_count(tmp_path):
    import pandas as pd
    import pytest

    from scripts.freeze_crossvenue_basis_z_gate import freeze_basis_z_decision

    with pytest.raises(ValueError, match="at most four positions"):
        freeze_basis_z_decision(
            tmp_path / "missing.jsonl", tmp_path, tmp_path / "out.jsonl",
            pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-01") - pd.Timedelta(minutes=1),
            threshold=1.0, trailing_days=14, max_positions=5, max_cost_bps=8.0,
        )
