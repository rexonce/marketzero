from scripts.impact_premium_forecast_tailer import forecast_from_minutes, funding_rate_from_average, horizon_window_open


def test_funding_rate_clamp_matches_zero_deadband():
    assert funding_rate_from_average(0.0001) == 0.0
    assert funding_rate_from_average(-0.0001) == 0.0
    assert abs(funding_rate_from_average(0.001) - 0.0005) < 1e-12
    assert abs(funding_rate_from_average(-0.001) + 0.0005) < 1e-12


def test_forecast_uses_position_weights_and_future_extrapolation():
    start = 1_000_000_000
    boundary = start + 480 * 60_000
    cutoff = start + 59 * 60_000
    rows = {start + i * 60_000: {"premium": 0.001, "sample_count": 100} for i in range(60)}
    fc = forecast_from_minutes(rows, start, boundary, cutoff)
    assert fc["coverage_ratio"] == 1.0
    assert fc["valid_positions"] == 60
    assert fc["estimates"]["zero_future"]["avg_premium"] < 0.0001
    assert abs(fc["estimates"]["interval_mean"]["avg_premium"] - 0.001) < 1e-12


def test_gap_positions_are_extrapolated_except_zero_future():
    start = 1_000_000_000
    boundary = start + 480 * 60_000
    cutoff = start + 9 * 60_000
    rows = {start: {"premium": 0.001, "sample_count": 100}}
    fc = forecast_from_minutes(rows, start, boundary, cutoff)
    assert fc["coverage_ratio"] == 0.1
    assert fc["estimates"]["zero_future"]["avg_premium"] < fc["estimates"]["last1"]["avg_premium"]



def test_weekend_minute_premiums_use_half_offhours_coefficient():
    import pandas as pd

    start = int(pd.Timestamp("2026-12-13 08:00:00").timestamp() * 1000)
    boundary = start + 480 * 60_000
    cutoff = start + 59 * 60_000
    rows = {start + i * 60_000: {"premium": 0.001, "sample_count": 100} for i in range(60)}
    fc = forecast_from_minutes(rows, start, boundary, cutoff)
    assert fc["tradfi_offhours_adjusted"] is True
    assert abs(fc["estimates"]["interval_mean"]["avg_premium"] - 0.0005) < 1e-12



def test_late_startup_does_not_backfill_missed_horizons():
    boundary = 10_000_000
    assert horizon_window_open(boundary - 300 * 60_000, boundary, 300)
    assert horizon_window_open(boundary - 300 * 60_000 + 89_999, boundary, 300)
    assert not horizon_window_open(boundary - 15 * 60_000, boundary, 300)
    assert horizon_window_open(boundary - 15 * 60_000, boundary, 15)


def test_orderbook_ewma_projection_decays_toward_spread_equilibrium():
    start = 1_000_000_000
    boundary = start + 480 * 60_000
    cutoff = start + 59 * 60_000
    rows = {
        start + i * 60_000: {
            "premium": 0.002,
            "sample_count": 100,
            "mean_impact_bid": 99.9,
            "mean_impact_ask": 100.1,
            "mean_index": 100.0,
        }
        for i in range(60)
    }
    fc = forecast_from_minutes(rows, start, boundary, cutoff, ewma_alpha=0.5)
    assert fc["estimates"]["ewma_orderbook"]["avg_premium"] < fc["estimates"]["last1"]["avg_premium"]
    assert fc["estimates"]["ewma_orderbook"]["equilibrium_premium"] < 0


def test_orderbook_piecewise_projection_enters_zero_band():
    start = 1_000_000_000
    boundary = start + 480 * 60_000
    cutoff = start + 59 * 60_000
    rows = {
        start + i * 60_000: {
            "premium": -0.002,
            "sample_count": 100,
            "mean_impact_bid": 99.9,
            "mean_impact_ask": 100.1,
            "mean_index": 100.2,
        }
        for i in range(60)
    }
    fc = forecast_from_minutes(rows, start, boundary, cutoff, ewma_alpha=0.5)
    estimate = fc["estimates"]["ewma_orderbook_piecewise"]
    assert estimate["future_value"] == 0.0
    assert estimate["projected_zero_crossing_minutes"] is not None
    assert abs(estimate["avg_premium"]) < abs(fc["estimates"]["last1"]["avg_premium"])


def test_orderbook_piecewise_projection_is_zero_when_index_inside_band():
    start = 1_000_000_000
    boundary = start + 480 * 60_000
    cutoff = start + 59 * 60_000
    rows = {
        start + i * 60_000: {
            "premium": 0.0,
            "sample_count": 100,
            "mean_impact_bid": 99.9,
            "mean_impact_ask": 100.1,
            "mean_index": 100.0,
        }
        for i in range(60)
    }
    fc = forecast_from_minutes(rows, start, boundary, cutoff, ewma_alpha=0.5)
    assert fc["estimates"]["ewma_orderbook_piecewise"]["future_value"] == 0.0
    assert fc["estimates"]["ewma_orderbook_piecewise"]["avg_premium"] == 0.0


def test_orderbook_momentum_piecewise_differs_in_direction_of_mid_movement():
    start = 1_000_000_000
    boundary = start + 480 * 60_000
    cutoff = start + 59 * 60_000
    rows = {}
    for i in range(60):
        mid = 100.0 + i * 0.01
        rows[start + i * 60_000] = {
            "premium": -0.002,
            "sample_count": 100,
            "mean_impact_bid": mid - 0.1,
            "mean_impact_ask": mid + 0.1,
            "mean_index": 100.75,
        }
    fc = forecast_from_minutes(rows, start, boundary, cutoff, ewma_alpha=0.05)
    momentum = fc["estimates"]["ewma_momentum_piecewise"]
    static = fc["estimates"]["ewma_orderbook_piecewise"]
    assert momentum["current_momentum"] > 0.0
    assert momentum["momentum_return_count"] > 20
    assert momentum["avg_premium"] != static["avg_premium"]
