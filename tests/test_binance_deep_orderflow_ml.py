import json
import subprocess
import sys

import pytest

import numpy as np
import pandas as pd

from scripts.validate_binance_deep_orderflow_ml import signed_feature_columns, thin_observations, walkforward_ml_validation


def synthetic_observations(rows=240):
    rng = np.random.default_rng(7)
    signal = rng.normal(size=rows)
    noise = rng.normal(scale=0.2, size=rows)
    return pd.DataFrame({
        "symbol": ["X"] * rows,
        "observation_ms": np.arange(rows) * 30_000,
        "depth_imbalance": signal,
        "microprice_deviation_bps": signal * 0.5,
        "spread_bps": np.ones(rows),
        "volume_intensity_5s": np.ones(rows),
        "fwd_30s": 0.001 * signal + 0.0001 * noise,
    })


def test_signed_features_exclude_unsigned_regime_proxies():
    cols = signed_feature_columns(synthetic_observations(2))
    assert "depth_imbalance" in cols
    assert "microprice_deviation_bps" in cols
    assert "spread_bps" not in cols
    assert "volume_intensity_5s" not in cols


def test_thinning_enforces_symbol_spacing():
    obs = pd.DataFrame({"symbol": ["X", "X", "Y"], "observation_ms": [0, 1000, 0], "fwd_30s": [0, 0, 0]})
    out = thin_observations(obs, 2.0)
    assert len(out[out.symbol == "X"]) == 1
    assert len(out[out.symbol == "Y"]) == 1


def test_thinning_ignores_incomplete_rows_as_blockers():
    obs = pd.DataFrame({
        "symbol": ["X"] * 4,
        "observation_ms": [0, 1000, 2000, 3000],
        "depth_imbalance": [np.nan, np.nan, 1.0, 1.0],
        "fwd_30s": [0, 0, 0, 0],
    })
    out = thin_observations(obs, 2.0, required_columns=["depth_imbalance", "fwd_30s"])
    assert out["observation_ms"].tolist() == [2000]


def test_thinning_does_not_use_future_label_validity():
    obs = pd.DataFrame({
        "symbol": ["X"] * 3,
        "observation_ms": [0, 1000, 1500],
        "depth_imbalance": [1.0, 1.0, 1.0],
        "fwd_30s": [np.nan, 0.0, 0.0],
    })
    out = thin_observations(obs, 2.0, required_columns=["observation_ms", "symbol", "depth_imbalance"])
    assert out["observation_ms"].tolist() == [0]


def test_walkforward_ml_recovers_simple_causal_signal():
    result = walkforward_ml_validation(
        synthetic_observations(),
        target_column="fwd_30s",
        feature_columns=["depth_imbalance", "microprice_deviation_bps"],
        n_folds=3,
        min_train_rows=50,
        horizon_seconds=30,
    )
    assert result["mean_pooled_spearman_ic"] is not None
    assert result["mean_pooled_spearman_ic"] > 0.3
    assert result["positive_fold_fraction"] == 1.0
    assert all(fold["test_start_ms"] - fold["train_end_ms"] >= 32_000 for fold in result["folds"])


def test_ml_cli_empty_is_strict_json(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    completed = subprocess.run(
        [sys.executable, "scripts/validate_binance_deep_orderflow_ml.py", str(path)],
        check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["research_only"] is True


def test_execution_adjusted_summary_uses_half_spread_and_trailing_quantile():
    from scripts.analyze_binance_execution_adjusted_orderflow import summarize_execution_adjustment
    rows = 260
    signal = np.linspace(-1.0, 1.0, rows)
    obs = pd.DataFrame({
        "symbol": ["X"] * rows,
        "observation_ms": np.arange(rows) * 30_000,
        "depth_imbalance": signal,
        "spread_bps": np.ones(rows) * 2.0,
        "fwd_30s": np.sign(signal) * 0.0002,
        "fwd_30s_spread_bps": np.ones(rows) * 2.0,
    })
    result = summarize_execution_adjustment(obs, ["depth_imbalance"], (30,), (0.8,), rolling_window=100, rolling_min_periods=50)
    unconditional = next(row for row in result if row["cohort"] == "all")
    assert unconditional["mean_signed_forward_bps"] == pytest.approx(2.0, abs=0.05)
    assert unconditional["mean_taker_net_bps"] == pytest.approx(0.0, abs=0.05)
    assert any(row["cohort"] == "trailing_abs_q0.8" for row in result)


def test_execution_adjusted_neutral_signal_pays_no_spread():
    from scripts.analyze_binance_execution_adjusted_orderflow import summarize_execution_adjustment
    rows = 260
    obs = pd.DataFrame({
        "symbol": ["X"] * rows,
        "observation_ms": np.arange(rows) * 30_000,
        "depth_imbalance": np.zeros(rows),
        "spread_bps": np.ones(rows) * 2.0,
        "fwd_30s": np.ones(rows) * 0.0002,
        "fwd_30s_spread_bps": np.ones(rows) * 2.0,
    })
    result = summarize_execution_adjustment(obs, ["depth_imbalance"], (30,), (0.8,), rolling_window=100, rolling_min_periods=50)
    unconditional = next(row for row in result if row["cohort"] == "all")
    assert unconditional["mean_taker_net_bps"] == pytest.approx(0.0)


def test_execution_adjusted_reports_constant_one_sided_flow():
    from scripts.analyze_binance_execution_adjusted_orderflow import summarize_execution_adjustment
    rows = 260
    obs = pd.DataFrame({
        "symbol": ["X"] * rows,
        "observation_ms": np.arange(rows) * 30_000,
        "obi_60s": np.ones(rows),
        "spread_bps": np.ones(rows) * 2.0,
        "fwd_30s": np.ones(rows) * 0.0002,
        "fwd_30s_spread_bps": np.ones(rows) * 2.0,
    })
    result = summarize_execution_adjustment(obs, ["obi_60s"], (30,), (0.8,), rolling_window=100, rolling_min_periods=50)
    unconditional = next(row for row in result if row["cohort"] == "all")
    assert unconditional["mean_signed_forward_bps"] == pytest.approx(2.0)


def test_predictability_ignores_horizon_spread_columns():
    from scripts.analyze_binance_order_flow import summarize_order_flow_predictability
    obs = pd.DataFrame({
        "symbol": ["X"] * 30,
        "depth_imbalance": np.linspace(-1, 1, 30),
        "fwd_30s": np.linspace(-0.001, 0.001, 30),
        "fwd_30s_spread_bps": np.ones(30),
    })
    rows = summarize_order_flow_predictability(obs, ["depth_imbalance"])
    assert rows and rows[0]["horizon"] == "fwd_30s"


def test_neutral_signals_do_not_enter_extreme_cohort():
    from scripts.analyze_binance_execution_adjusted_orderflow import summarize_execution_adjustment
    rows_count = 260
    obs = pd.DataFrame({
        "symbol": ["X"] * rows_count,
        "observation_ms": np.arange(rows_count) * 30_000,
        "depth_imbalance": np.zeros(rows_count),
        "spread_bps": np.ones(rows_count) * 2.0,
        "fwd_30s": np.ones(rows_count) * 0.0002,
        "fwd_30s_spread_bps": np.ones(rows_count) * 2.0,
    })
    result = summarize_execution_adjustment(obs, ["depth_imbalance"], (30,), (0.8,), rolling_window=100, rolling_min_periods=50)
    assert not any(row["cohort"] == "trailing_abs_q0.8" for row in result)
