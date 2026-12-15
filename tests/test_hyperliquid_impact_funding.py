import json

import pandas as pd
import pytest

from scripts.analyze_hyperliquid_impact_funding import evaluate_settlements, load_metric_rows, summarize, xyz_formula


def test_xyz_formula_baseline_and_premium_adjustment():
    assert xyz_formula(0.0) == pytest.approx(0.5 * 0.0001 / 8.0)
    assert xyz_formula(0.0004) == pytest.approx(0.5 * (0.0004 - 0.0003) / 8.0)
    assert xyz_formula(0.001) == pytest.approx(0.5 * (0.001 - 0.0003) / 8.0)


def test_evaluate_settlement_uses_preceding_hour_mean(tmp_path):
    path = tmp_path / "metrics.jsonl"
    settlement = pd.Timestamp("2026-01-01T01:00:00Z")
    rows = []
    for minute in range(60):
        ts = settlement - pd.Timedelta(hours=1) + pd.Timedelta(minutes=minute)
        rows.append({"ts": ts.isoformat(), "assets": [{"coin": "xyz:MU", "premium": 0.0004, "impact_bid": 100.02, "impact_ask": 100.02, "oracle_price": 100.0, "funding_1h": 1e-5}]})
    # A post-boundary row must not affect the causal mean.
    rows.append({"ts": settlement.isoformat(), "assets": [{"coin": "xyz:MU", "premium": 0.01, "impact_bid": 101, "impact_ask": 101, "oracle_price": 100, "funding_1h": 1e-5}]})
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    metrics = load_metric_rows([path], {"xyz:MU"})
    funding = pd.DataFrame([{"settlement_time": settlement, "settlement_hour": settlement, "coin": "xyz:MU", "actual_rate": xyz_formula(0.0004)}])
    result = evaluate_settlements(metrics, funding)[0]
    assert result["status"] == "evaluated"
    assert result["sample_count"] == 60
    assert result["mean_premium"] == pytest.approx(0.0004)
    assert result["prediction_error"] == pytest.approx(0.0)
    summary = summarize([result])
    assert summary["formula_mae"] == pytest.approx(0.0)
    assert summary["last_context_mae"] == pytest.approx(abs(1e-5 - xyz_formula(0.0004)))


def test_impact_fallback_counts_effective_samples_not_rows(tmp_path):
    path = tmp_path / "metrics.jsonl"
    settlement = pd.Timestamp("2026-01-01T01:00:00Z")
    rows = []
    for minute in range(59):
        ts = settlement - pd.Timedelta(hours=1) + pd.Timedelta(minutes=minute)
        rows.append({"ts": ts.isoformat(), "assets": [{"coin": "xyz:MU", "premium": None, "impact_bid": None, "impact_ask": None, "oracle_price": None}]})
    rows.append({"ts": (settlement - pd.Timedelta(minutes=1)).isoformat(), "assets": [{"coin": "xyz:MU", "premium": 0.0004, "impact_bid": 100.02, "impact_ask": 100.02, "oracle_price": 100.0}]})
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    metrics = load_metric_rows([path], {"xyz:MU"})
    assert len(metrics) == 1  # rows with neither premium source are not metric samples
    funding = pd.DataFrame([{"settlement_time": settlement, "settlement_hour": settlement, "coin": "xyz:MU", "actual_rate": 1e-5}])
    result = evaluate_settlements(metrics, funding)[0]
    assert result["status"] == "insufficient_samples"
    assert result["sample_count"] == 1


def test_paired_benchmark_uses_only_common_settlements():
    rows = [
        {"status": "evaluated", "actual_rate": 1.0, "abs_prediction_error": 0.9, "prediction_error": 0.9},
        {"status": "evaluated", "actual_rate": 2.0, "abs_prediction_error": 0.1, "prediction_error": 0.1, "abs_persistence_error": 0.5},
    ]
    summary = summarize(rows)
    assert summary["formula_mae"] == pytest.approx(0.5)
    assert summary["paired_formula_mae"] == pytest.approx(0.1)
    assert summary["paired_persistence_mae"] == pytest.approx(0.5)
    assert summary["paired_count"] == 1
