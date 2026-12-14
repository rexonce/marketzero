import pandas as pd

from scripts.validate_funding_forecasts import forecast_settlement_errors, summarize_forecast_errors


def test_forecast_settlement_errors_uses_latest_observation_before_cutoff():
    recon = pd.DataFrame({
        "calc_time": pd.date_range("2026-01-01 06:00", periods=5, freq="h"),
        "funding_rate": [0.001, 0.002, 0.003, 0.004, 0.005],
        "coverage": [1.0] * 5,
    })
    funding = pd.DataFrame({
        "calc_time": [pd.Timestamp("2026-01-01 10:00")],
        "funding_rate": [0.006],
    })
    out = forecast_settlement_errors(recon, funding, offsets_hours=(1.0,))
    assert len(out) == 1
    assert out.iloc[0]["forecast"] == 0.004
    assert out.iloc[0]["actual"] == 0.006


def test_summarize_forecast_errors_filters_low_coverage():
    errors = pd.DataFrame({
        "offset_hours": [1.0, 1.0, 1.0],
        "forecast": [0.001, 0.002, 0.003],
        "actual": [0.0015, 0.002, 0.003],
        "coverage": [1.0, 1.0, 0.5],
    })
    out = summarize_forecast_errors(errors, min_coverage=0.95)
    assert len(out) == 1
    assert out[0]["n"] == 2
    assert out[0]["mae_bps"] == 2.5



def test_forecast_settlement_errors_empty_result_has_schema():
    recon = pd.DataFrame({"calc_time": [], "funding_rate": [], "coverage": []})
    funding = pd.DataFrame({"calc_time": [pd.Timestamp("2026-01-01")], "funding_rate": [0.0]})
    out = forecast_settlement_errors(recon, funding)
    assert list(out.columns) == ["settle_time", "offset_hours", "forecast", "actual", "coverage"]
    assert out.empty



def test_summarize_forecast_errors_constant_series_corr_is_null():
    errors = pd.DataFrame({
        "offset_hours": [1.0, 1.0, 1.0],
        "forecast": [0.001, 0.001, 0.001],
        "actual": [0.001, 0.002, 0.003],
        "coverage": [1.0, 1.0, 1.0],
    })
    assert summarize_forecast_errors(errors)[0]["corr"] is None
