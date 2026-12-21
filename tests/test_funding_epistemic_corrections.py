import json

import numpy as np
import pandas as pd


def test_premium_reconstruction_preserves_true_positions_across_missing_minutes():
    from scripts.download_binance_premium_index import reconstruct_funding_from_premium

    idx = pd.date_range("2026-10-01 00:00", periods=8 * 60, freq="min")
    values = np.linspace(0.0, 0.001, len(idx))
    premium = pd.DataFrame({"open": values, "high": values, "low": values, "close": values, "count": 12}, index=idx)
    keep = np.ones(len(idx), dtype=bool)
    keep[120] = False
    keep[470] = False
    gapped = premium.iloc[keep]
    out = reconstruct_funding_from_premium(gapped, interval_hours=8, min_coverage=0.95)
    row = out[out["calc_time"] == int(pd.Timestamp("2026-10-01 08:00").timestamp() * 1000)].iloc[0]
    positions = ((gapped.index - pd.Timestamp("2026-10-01 00:00")).total_seconds() // 60).astype(float).to_numpy() + 1.0
    expected = float(np.dot(values[keep], positions) / positions.sum())
    compressed_positions = np.arange(1, len(gapped) + 1, dtype=float)
    compressed = float(np.dot(values[keep], compressed_positions) / compressed_positions.sum())
    assert np.isclose(row["average_premium_index"], expected)
    assert not np.isclose(row["average_premium_index"], compressed)
    assert row["weighting_scheme"] == "true_minute_positions_gap_preserving_v0_2"
    assert row["epistemic_mode"] == "mechanism_reconstruction"


def test_mark_stream_missing_funding_rate_is_not_zero(tmp_path):
    from scripts.evaluate_funding_forecast_crosscheck import extract_actuals

    path = tmp_path / "binance_execution_stream_20261220_15.jsonl"
    path.write_text(json.dumps({
        "event": "markPriceUpdate",
        "symbol": "SOXLUSDT",
        "recv_unix": 1797782000.0,
        "data": {"E": 1797782390000, "T": 1797782400000},
    }) + "\n")
    assert extract_actuals([path], 1797782400000) == {}


def test_mark_stream_explicit_zero_funding_rate_is_accepted(tmp_path):
    from scripts.evaluate_funding_forecast_crosscheck import extract_actuals

    path = tmp_path / "binance_execution_stream_20261220_15.jsonl"
    rows = [
        {
            "event": "markPriceUpdate",
            "symbol": "SOXLUSDT",
            "recv_unix": 1797782000.0,
            "data": {"E": 1797782390000, "T": 1797782400000, "r": 0.0},
        },
        {
            "event": "markPriceUpdate",
            "symbol": "SOXLUSDT",
            "recv_unix": 1797782410.0,
            "data": {"E": 1797782410000, "T": 1797811200000, "r": 0.0},
        },
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = extract_actuals([path], 1797782400000)
    assert out["SOXL"]["actual_rate"] == 0.0
    assert out["SOXL"]["usable_exact_stream_evidence"] is True


def test_missing_rate_on_rollover_still_confirms_target(tmp_path):
    from scripts.evaluate_funding_forecast_crosscheck import extract_actuals

    path = tmp_path / "binance_execution_stream_20261220_15.jsonl"
    rows = [
        {"event": "markPriceUpdate", "symbol": "SOXLUSDT", "recv_unix": 1797782000.0, "data": {"E": 1797782390000, "T": 1797782400000, "r": 0.001}},
        {"event": "markPriceUpdate", "symbol": "SOXLUSDT", "recv_unix": 1797782410.0, "data": {"E": 1797782410000, "T": 1797811200000}},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = extract_actuals([path], 1797782400000)
    assert out["SOXL"]["usable_exact_stream_evidence"] is True
    assert out["SOXL"]["first_post_target_ms"] == 1797811200000


def test_post_settlement_simple_snapshot_is_not_unknown_future_forecast(tmp_path):
    from scripts.evaluate_funding_forecast_crosscheck import collect_forecasts

    settlement = 1797782400000
    simple = tmp_path / "simple.jsonl"
    mature = tmp_path / "mature.jsonl"
    custom = tmp_path / "custom.jsonl"
    mature.write_text("")
    custom.write_text("")
    simple.write_text(json.dumps({
        "freeze_type": "funding_rate_forecast_v0_1",
        "frozen_utc": "2026-12-20T16:00:01+00:00",
        "rows": [{"symbol": "SOXLUSDT", "rate": 0.001, "next_funding_ms": settlement, "observed_ms": settlement - 60_000}],
    }) + "\n")
    assert collect_forecasts(simple, mature, custom, settlement) == []


def test_pre_settlement_simple_snapshot_uses_snapshot_freeze_time(tmp_path):
    from scripts.evaluate_funding_forecast_crosscheck import collect_forecasts

    settlement = 1797782400000
    simple = tmp_path / "simple.jsonl"
    mature = tmp_path / "mature.jsonl"
    custom = tmp_path / "custom.jsonl"
    mature.write_text("")
    custom.write_text("")
    simple.write_text(json.dumps({
        "freeze_type": "funding_rate_forecast_v0_1",
        "frozen_utc": "2026-12-20T15:59:00+00:00",
        "rows": [{"symbol": "SOXLUSDT", "rate": 0.001, "next_funding_ms": settlement, "observed_ms": settlement - 120_000}],
    }) + "\n")
    rows = collect_forecasts(simple, mature, custom, settlement)
    assert len(rows) == 1
    assert rows[0]["epistemic_mode"] == "unknown_future_forecast"
    assert rows[0]["minutes_before_settlement"] == 1.0
    assert rows[0]["underlying_observed_ms"] == settlement - 120_000
