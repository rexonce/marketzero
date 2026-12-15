"""Execution-adjusted diagnostics for causal order-book imbalance signals.

Research-only measurement. The half-spread charge is a midpoint-referenced taker
cost approximation; it omits visible depth beyond top-of-book, fees, latency,
queue position, cancellations, inventory, and market impact.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_binance_deep_order_flow import build_deep_order_flow_observations, load_depth_rows
from scripts.analyze_binance_execution_stream import load_stream_rows
from scripts.validate_binance_deep_orderflow_ml import thin_observations

DEFAULT_FEATURES = (
    "depth_imbalance",
    "microprice_deviation_bps",
    "cumulative_depth_imbalance_5",
    "count_imbalance_60s",
    "obi_60s",
)


def add_causal_abs_quantiles(observations: pd.DataFrame, feature_columns: list[str], quantiles: tuple[float, ...], window: int, min_periods: int) -> pd.DataFrame:
    out = observations.sort_values(["symbol", "observation_ms"]).copy()
    for feature in feature_columns:
        absolute = out.groupby("symbol", sort=False)[feature].transform(lambda series: series.abs())
        for quantile in quantiles:
            column = f"{feature}_abs_q{quantile:g}"
            out[column] = absolute.groupby(out["symbol"], sort=False).transform(
                lambda series: series.rolling(window, min_periods=min_periods).quantile(float(quantile)).shift(1)
            )
    return out


def summarize_execution_adjustment(observations: pd.DataFrame, feature_columns: list[str], horizons: tuple[int, ...], quantiles: tuple[float, ...], rolling_window: int = 1000, rolling_min_periods: int = 200) -> list[dict]:
    if observations.empty:
        return []
    observations = add_causal_abs_quantiles(observations, feature_columns, quantiles, rolling_window, rolling_min_periods)
    rows = []
    for horizon in horizons:
        target = f"fwd_{int(horizon)}s"
        if target not in observations.columns:
            continue
        for feature in feature_columns:
            future_spread_column = f"{target}_spread_bps"
            required = ["symbol", feature, target, "spread_bps", future_spread_column]
            data = observations[required + [f"{feature}_abs_q{q:g}" for q in quantiles]].replace([np.inf, -np.inf], np.nan).dropna(subset=required).copy()
            if data.empty:
                continue
            signed = np.sign(data[feature].to_numpy(dtype=float)) * data[target].to_numpy(dtype=float) * 10_000.0
            data["signed_forward_bps"] = signed
            roundtrip_spread = (data["spread_bps"].to_numpy(dtype=float) + data[future_spread_column].to_numpy(dtype=float)) / 2.0
            data["taker_net_bps"] = data["signed_forward_bps"] - np.where(data[feature].to_numpy(dtype=float) == 0.0, 0.0, roundtrip_spread)
            cohorts = [("all", data)]
            for quantile in quantiles:
                threshold_column = f"{feature}_abs_q{quantile:g}"
                triggered = (data[feature].abs() >= data[threshold_column]) & (data[feature] != 0.0)
                cohorts.append((f"trailing_abs_q{quantile:g}", data.loc[triggered]))
            for cohort, group in cohorts:
                if len(group) < 20:
                    continue
                rows.append({
                    "feature": feature,
                    "horizon_seconds": int(horizon),
                    "cohort": cohort,
                    "rows": int(len(group)),
                    "mean_signed_forward_bps": float(group["signed_forward_bps"].mean()),
                    "mean_taker_net_bps": float(group["taker_net_bps"].mean()),
                    "median_taker_net_bps": float(group["taker_net_bps"].median()),
                    "positive_taker_fraction": float((group["taker_net_bps"] > 0.0).mean()),
                    "symbols": int(group["symbol"].nunique()),
                })
    return rows


def analyze_execution_adjusted_orderflow(paths: list[Path], horizon: int, quantiles: tuple[float, ...]) -> dict:
    _, trades = load_stream_rows(paths)
    depth = load_depth_rows(paths)
    observations = build_deep_order_flow_observations(depth, trades, (5, 10, 30, 60), (int(horizon),))
    features = [feature for feature in DEFAULT_FEATURES if feature in observations.columns]
    book_features = [feature for feature in ("depth_imbalance", "microprice_deviation_bps", "cumulative_depth_imbalance_5") if feature in observations.columns]
    causal_required = ["observation_ms", "symbol"] + book_features
    thinned = thin_observations(observations, float(horizon), required_columns=causal_required)
    return {
        "research_only": True,
        "live_trading_authorized": False,
        "depth_rows": int(len(depth)),
        "trade_rows": int(len(trades)),
        "observation_rows": int(len(observations)),
        "thinned_observation_rows": int(len(thinned)),
        "method": "receipt-time-causal features; observations thinned without using future labels; extreme-signal cohorts use trailing per-symbol absolute-feature quantiles shifted by one observation; labels overlap far less but statistics are still short-sample diagnostics, not executable PnL",
        "cost_note": "taker_net_bps charges half the contemporaneous plus half the horizon top-of-book spread against signed future midpoint movement; it omits fees, visible depth impact, latency, queue/adverse-selection effects, inventory, and liquidation/margin costs",
        "results": summarize_execution_adjustment(thinned, features, (int(horizon),), quantiles),
    }


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(float(value)) else None
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--quantiles", default="0.8,0.95")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    quantiles = tuple(float(x) for x in args.quantiles.split(",") if x.strip())
    result = analyze_execution_adjusted_orderflow(args.paths, args.horizon, quantiles)
    text = json.dumps(json_safe(result), indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
