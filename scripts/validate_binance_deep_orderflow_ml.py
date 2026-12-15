"""Walk-forward validation of causal deep order-flow prediction models.

Research-only measurement. Rank IC out of sample is not executable PnL and does
not account for spread crossing, queue position, cancellation, inventory, or
latency.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_binance_deep_order_flow import analyze_deep_order_flow, build_deep_order_flow_observations, load_depth_rows
from scripts.analyze_binance_execution_stream import load_stream_rows

SIGNED_FEATURE_PREFIXES = (
    "obi_",
    "count_imbalance_",
    "cumulative_depth_imbalance_",
    "price_weighted_depth_imbalance_",
)
SIGNED_FEATURE_EXACT = {"depth_imbalance", "microprice_deviation_bps"}
LABEL_DELAY_TOLERANCE_SECONDS = 2.0


def signed_feature_columns(observations: pd.DataFrame) -> list[str]:
    return sorted([
        column for column in observations.columns
        if column.startswith(SIGNED_FEATURE_PREFIXES) or column in SIGNED_FEATURE_EXACT
    ])


def thin_observations(observations: pd.DataFrame, min_spacing_seconds: float, required_columns: list[str] | None = None) -> pd.DataFrame:
    """Greedily space usable observations per symbol so labels overlap far less."""
    if required_columns:
        missing = [column for column in required_columns if column not in observations.columns]
        if missing:
            return observations.iloc[0:0].copy()
        observations = observations.replace([np.inf, -np.inf], np.nan).dropna(subset=required_columns)
    if observations.empty or min_spacing_seconds <= 0.0:
        return observations.copy()
    keep_frames = []
    spacing_ms = int(float(min_spacing_seconds) * 1000.0)
    for _, group in observations.sort_values(["symbol", "observation_ms"]).groupby("symbol"):
        times = group["observation_ms"].to_numpy(dtype=np.int64)
        keep = np.zeros(len(group), dtype=bool)
        last = None
        for idx, ts in enumerate(times):
            if last is None or int(ts) - int(last) >= spacing_ms:
                keep[idx] = True
                last = int(ts)
        keep_frames.append(group.loc[keep])
    return pd.concat(keep_frames, ignore_index=True) if keep_frames else observations.iloc[0:0].copy()


def walkforward_ml_validation(
    observations: pd.DataFrame,
    *,
    target_column: str,
    feature_columns: list[str],
    n_folds: int = 3,
    min_train_rows: int = 200,
    horizon_seconds: int = 30,
    model_type: str = "ridge",
) -> dict:
    """Expanding chronological validation with a target-horizon purge."""
    if observations.empty or not feature_columns or target_column not in observations.columns:
        return {"target": target_column, "folds": [], "error": "insufficient complete observations"}
    present_features = [column for column in feature_columns if column in observations.columns]
    if not present_features:
        return {"target": target_column, "folds": [], "error": "insufficient complete observations"}
    required = ["observation_ms", "symbol", target_column] + present_features
    data = observations[required].replace([np.inf, -np.inf], np.nan).dropna().sort_values("observation_ms").copy()
    feature_columns = present_features
    if data.empty:
        return {"target": target_column, "folds": [], "error": "insufficient complete observations"}
    start = int(data["observation_ms"].min())
    end = int(data["observation_ms"].max())
    if end <= start:
        return {"target": target_column, "folds": [], "error": "insufficient time span"}
    horizon_ms = int(horizon_seconds) * 1000
    folds = []
    for fold in range(1, int(n_folds) + 1):
        boundary = start + (end - start) * fold / (int(n_folds) + 1)
        next_boundary = start + (end - start) * (fold + 1) / (int(n_folds) + 1)
        train_end = boundary - horizon_ms - int(LABEL_DELAY_TOLERANCE_SECONDS * 1000.0)
        train = data[data["observation_ms"] < train_end].copy()
        test = data[(data["observation_ms"] >= boundary) & (data["observation_ms"] < next_boundary)].copy()
        if len(train) < int(min_train_rows) or len(test) < 20:
            continue
        if model_type == "ridge":
            from sklearn.linear_model import RidgeCV
            model = RidgeCV(alphas=np.logspace(-4.0, 4.0, 17))
        elif model_type == "mlp":
            from sklearn.neural_network import MLPRegressor
            model = MLPRegressor(hidden_layer_sizes=(32, 16), activation="relu", alpha=1e-3, learning_rate_init=1e-3, max_iter=300, random_state=fold)
        else:
            raise ValueError("model_type must be 'ridge' or 'mlp'")
        x_train = train[feature_columns].to_numpy(dtype=float)
        x_test = test[feature_columns].to_numpy(dtype=float)
        mean = x_train.mean(axis=0)
        std = x_train.std(axis=0)
        std[std == 0.0] = 1.0
        model.fit((x_train - mean) / std, train[target_column].to_numpy(dtype=float))
        pred = model.predict((x_test - mean) / std)
        test["prediction"] = pred
        pooled_ic = spearmanr(pred, test[target_column]).statistic if len(test) > 2 else np.nan
        by_symbol = []
        for symbol, group in test.groupby("symbol"):
            if len(group) < 5 or group["prediction"].nunique() < 2 or group[target_column].nunique() < 2:
                continue
            ic = spearmanr(group["prediction"], group[target_column]).statistic
            if np.isfinite(ic):
                by_symbol.append({"symbol": str(symbol), "rows": int(len(group)), "spearman_ic": float(ic)})
        baselines = []
        for feature in feature_columns:
            if test[feature].nunique() < 2:
                continue
            ic = spearmanr(test[feature], test[target_column]).statistic
            if np.isfinite(ic):
                baselines.append({"feature": feature, "spearman_ic": float(ic)})
        folds.append({
            "fold": int(fold),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_end_ms": int(train_end),
            "test_start_ms": int(boundary),
            "test_end_ms": int(next_boundary),
            "pooled_spearman_ic": float(pooled_ic) if np.isfinite(pooled_ic) else None,
            "by_symbol": by_symbol,
            "baseline_feature_ic": sorted(baselines, key=lambda row: abs(row["spearman_ic"]), reverse=True)[:10],
        })
    valid_ics = [fold["pooled_spearman_ic"] for fold in folds if fold.get("pooled_spearman_ic") is not None]
    return {
        "target": target_column,
        "model_type": model_type,
        "feature_columns": feature_columns,
        "folds": folds,
        "mean_pooled_spearman_ic": float(np.mean(valid_ics)) if valid_ics else None,
        "positive_fold_fraction": float(np.mean([ic > 0.0 for ic in valid_ics])) if valid_ics else None,
        "method": "expanding chronological split with target-horizon plus label-delay purge; scaler/model fitted only on pre-boundary rows",
    }


def analyze_deep_orderflow_ml(paths: list[Path], horizon: int, feature_windows: tuple[int, ...], model_type: str) -> dict:
    _, trades = load_stream_rows(paths)
    depth = load_depth_rows(paths)
    observations = build_deep_order_flow_observations(depth, trades, feature_windows, (horizon,))
    target = f"fwd_{int(horizon)}s"
    features = signed_feature_columns(observations)
    # Labels are future outcomes used only for evaluation. Thinning must not
    # depend on label validity, or sample spacing would use information unknown
    # at prediction time; walkforward validation drops unscored rows afterward.
    causal_required = ["observation_ms", "symbol"] + features
    thinned = thin_observations(observations, float(horizon), required_columns=causal_required)
    result = walkforward_ml_validation(
        thinned,
        target_column=target,
        feature_columns=features,
        horizon_seconds=int(horizon),
        model_type=model_type,
    )
    result.update({
        "research_only": True,
        "depth_rows": int(len(depth)),
        "trade_rows": int(len(trades)),
        "observation_rows": int(len(observations)),
        "thinned_observation_rows": int(len(thinned)),
        "feature_note": "unsigned spread and raw volume-intensity features are excluded from the directional baseline because they can encode volatility/regime rather than signed demand",
    })
    return result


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
    parser.add_argument("--feature-windows", default="5,10,30,60")
    parser.add_argument("--model", choices=["ridge", "mlp"], default="ridge")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    feature_windows = tuple(int(x) for x in args.feature_windows.split(",") if x.strip())
    result = analyze_deep_orderflow_ml(args.paths, args.horizon, feature_windows, args.model)
    text = json.dumps(json_safe(result), indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
