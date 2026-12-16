"""Validate causal prediction of conservative passive fill probability and value.

Research-only measurement. Fill probabilities are conservative end-of-visible-queue
lower bounds; predictions are not executable alpha before commissions, latency,
cancellation behavior, hidden queue size, inventory, and adverse-selection risk.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_binance_deep_order_flow import load_depth_rows
from scripts.analyze_binance_execution_stream import load_stream_rows
from scripts.validate_binance_queue_execution import simulate_queue_execution

FEATURE_PREFIXES = (
    "microprice_deviation",
    "log_queue_ahead",
    "queue_ahead_notional",
    "top_depth_imbalance",
    "cumulative_depth_imbalance_",
    "mid_return_",
    "same_side_aggression_",
    "opposite_side_aggression_",
    "aggression_imbalance_",
    "queue_per_same_side_aggression_",
)
STATIC_FEATURES = ("initial_spread_bps",)


class FillMLP(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(), nn.Dropout(0.10),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class ValueMLP(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(), nn.Dropout(0.10),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def feature_columns(episodes: pd.DataFrame) -> list[str]:
    columns = [c for c in episodes.columns if c.startswith(FEATURE_PREFIXES) or c in STATIC_FEATURES]
    return sorted(columns)


def prepare_frame(episodes: pd.DataFrame, horizon_seconds: int) -> tuple[pd.DataFrame, list[str]]:
    if episodes.empty:
        return episodes, []
    key = f"net_markout_{int(horizon_seconds)}s_bps"
    frame = episodes.copy()
    frame["passive_value_bps"] = np.where(frame["filled"], frame[key], 0.0)
    frame = frame.copy()
    frame["side_buy"] = (frame["side"] == "buy").astype(float)
    frame = pd.concat([frame, pd.get_dummies(frame["symbol"], prefix="symbol", dtype=float)], axis=1)
    columns = feature_columns(frame) + ["side_buy"] + sorted(c for c in frame.columns if c.startswith("symbol_"))
    frame[columns] = frame[columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    delay_key = f"quote_delay_{int(horizon_seconds)}s_ms"
    quote_delay = frame[delay_key].fillna(0.0) if delay_key in frame else pd.Series(0.0, index=frame.index)
    value_end = frame["event_ms"] + int(horizon_seconds) * 1000 + quote_delay.astype(np.int64)
    frame["label_end_ms"] = np.where(frame["filled"], value_end, frame["event_ms"]).astype(np.int64)
    frame["value_label_available"] = (~frame["filled"]) | frame[key].notna()
    return frame.sort_values(["start_ms", "symbol", "side"]).reset_index(drop=True), columns


def chronological_masks(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if frame.empty:
        empty = np.zeros(0, dtype=bool)
        return empty, empty, empty
    order = np.argsort(frame["start_ms"].to_numpy(dtype=np.int64), kind="stable")
    n = len(order)
    b1 = order[int(n * 0.60)]
    b2 = order[int(n * 0.80)]
    boundary1 = int(frame["start_ms"].iloc[b1])
    boundary2 = int(frame["start_ms"].iloc[b2])
    starts = frame["start_ms"].to_numpy(dtype=np.int64)
    ends = frame["label_end_ms"].to_numpy(dtype=np.int64)
    train = ends < boundary1
    val = (starts >= boundary1) & (ends < boundary2)
    test = starts >= boundary2
    return train, val, test


def standardize(x: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x[train].mean(axis=0)
    std = x[train].std(axis=0) + 1e-8
    return ((x - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def torch_binary_fit(x: np.ndarray, y: np.ndarray, train: np.ndarray, val: np.ndarray, max_epochs: int = 40) -> tuple[np.ndarray, dict]:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(17)
    model = FillMLP(x.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    lossfn = nn.BCEWithLogitsLoss()
    xt = torch.tensor(x[train], dtype=torch.float32).to(dev)
    yt = torch.tensor(y[train], dtype=torch.float32).to(dev)
    xv = torch.tensor(x[val], dtype=torch.float32).to(dev)
    yv = torch.tensor(y[val], dtype=torch.float32).to(dev)
    best_loss = float("inf")
    best_state = None
    stale = 0
    for _epoch in range(int(max_epochs)):
        model.train()
        opt.zero_grad()
        loss = lossfn(model(xt), yt)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vloss = float(lossfn(model(xv), yv).detach().cpu())
        if vloss + 1e-7 < best_loss:
            best_loss = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 8:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {"validation_logloss": best_loss, "device": dev}


def torch_regression_fit(x: np.ndarray, y: np.ndarray, train: np.ndarray, val: np.ndarray, max_epochs: int = 50) -> tuple[np.ndarray, dict]:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(19)
    scale = float(np.std(y[train])) + 1e-9
    model = ValueMLP(x.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    lossfn = nn.MSELoss()
    xt = torch.tensor(x[train], dtype=torch.float32).to(dev)
    yt = torch.tensor(y[train] / scale, dtype=torch.float32).to(dev)
    xv = torch.tensor(x[val], dtype=torch.float32).to(dev)
    yv = torch.tensor(y[val] / scale, dtype=torch.float32).to(dev)
    best_loss = float("inf")
    best_state = None
    stale = 0
    for _epoch in range(int(max_epochs)):
        model.train()
        opt.zero_grad()
        loss = lossfn(model(xt), yt)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vloss = float(lossfn(model(xv), yv).detach().cpu())
        if vloss + 1e-7 < best_loss:
            best_loss = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 8:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return (model, scale), {"validation_mse_scaled": best_loss, "device": dev}


def predict_torch(model, x: np.ndarray, binary: bool) -> np.ndarray:
    dev = next(model.parameters()).device
    outs = []
    with torch.no_grad():
        for start in range(0, len(x), 8192):
            batch = torch.tensor(x[start:start + 8192], dtype=torch.float32).to(dev)
            raw = model(batch).detach().cpu().numpy()
            outs.append(1.0 / (1.0 + np.exp(-raw)) if binary else raw)
    return np.concatenate(outs) if outs else np.array([])


def safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 and len(y) else None


def safe_ic(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(y) < 3 or np.std(y) <= 0 or np.std(p) <= 0:
        return None
    val = spearmanr(y, p).correlation
    return float(val) if np.isfinite(val) else None


def policy_rows(frame: pd.DataFrame, test: np.ndarray, threshold_source: np.ndarray, scores: dict[str, np.ndarray], realized: np.ndarray) -> list[dict]:
    rows = []
    finite_test = test & np.isfinite(realized)
    test_index = np.flatnonzero(finite_test)
    if not len(test_index):
        return rows
    all_value = realized[finite_test]
    rows.append({
        "policy": "all_episodes",
        "episodes": int(len(test_index)),
        "coverage": float(len(test_index) / max(1, int(test.sum()))),
        "fill_rate": float(frame.iloc[test_index]["filled"].mean()),
        "mean_passive_value_bps": float(np.mean(all_value)),
        "total_value_bp_episodes": float(np.sum(all_value)),
    })
    for name, score in scores.items():
        values = score[finite_test]
        if len(values) < 10 or float(np.std(values)) <= 1e-12:
            continue
        source_values = score[threshold_source]
        if not len(source_values):
            continue
        threshold = float(np.quantile(source_values, 0.90))
        selected_local = values >= threshold
        selected_global = test_index[selected_local]
        if not len(selected_global):
            continue
        outcome = realized[selected_global]
        rows.append({
            "policy": f"top10_{name}",
            "episodes": int(len(selected_global)),
            "coverage": float(len(selected_global) / max(1, int(test.sum()))),
            "fill_rate": float(frame.iloc[selected_global]["filled"].mean()),
            "mean_passive_value_bps": float(np.mean(outcome)),
            "total_value_bp_episodes": float(np.sum(outcome)),
        })
    return rows


def materialize_plain_paths(paths: list[Path]) -> list[Path]:
    """Create stable plaintext copies for gzip stream inputs used by legacy loaders."""
    plain = []
    cache_dir = Path.home() / ".cache" / "marketzero" / "queue_plain_streams"
    cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    for path in paths:
        path = Path(path)
        if path.suffix != ".gz":
            plain.append(path)
            continue
        info = path.stat()
        key = hashlib.sha256(f"{path.resolve()}:{info.st_size}:{info.st_mtime_ns}".encode()).hexdigest()[:20]
        out = cache_dir / f"{path.stem}.{key}.jsonl"
        if not out.exists():
            tmp = out.with_suffix(".tmp")
            with gzip.open(path, "rb") as source, tmp.open("wb") as target:
                shutil.copyfileobj(source, target)
            tmp.replace(out)
        plain.append(out)
    return plain


def simulate_streaming_segments(
    segments: list[tuple[pd.DataFrame, pd.DataFrame]],
    episode_interval_seconds: float,
    timeout_seconds: float,
    horizon_seconds: int,
) -> pd.DataFrame:
    """Simulate hourly segments without making episode outcomes depend on file rollover."""
    episode_parts = []
    pending: tuple[pd.DataFrame, pd.DataFrame] | None = None
    future_ms = int((float(timeout_seconds) + int(horizon_seconds)) * 1000.0) + 5_000
    for depth, trades in segments:
        if depth.empty:
            continue
        if pending is None:
            pending = (depth, trades)
            continue
        pending_depth, pending_trades = pending
        boundary = int(depth["recv_ms"].min())
        head_depth = depth.loc[depth["recv_ms"] <= boundary + future_ms]
        if trades.empty:
            head_trades = trades
        elif "transact_time" in trades:
            head_trades = trades.loc[trades["transact_time"] <= boundary + future_ms]
        else:
            head_trades = trades.loc[trades["recv_ms"] <= boundary + future_ms]
        combined_depth = pd.concat([pending_depth, head_depth], ignore_index=True)
        combined_trades = pd.concat([pending_trades, head_trades], ignore_index=True)
        episodes = simulate_queue_execution(combined_depth, combined_trades, episode_interval_seconds, timeout_seconds, (int(horizon_seconds),))
        if not episodes.empty:
            pending_start = int(pending_depth["recv_ms"].min())
            episodes = episodes.loc[(episodes["start_ms"] >= pending_start) & (episodes["start_ms"] < boundary)]
            if not episodes.empty:
                episode_parts.append(episodes)
        pending = (depth, trades)
    if pending is not None:
        pending_depth, pending_trades = pending
        episodes = simulate_queue_execution(pending_depth, pending_trades, episode_interval_seconds, timeout_seconds, (int(horizon_seconds),))
        if not episodes.empty:
            pending_start = int(pending_depth["recv_ms"].min())
            episodes = episodes.loc[episodes["start_ms"] >= pending_start]
            if not episodes.empty:
                episode_parts.append(episodes)
    if not episode_parts:
        return pd.DataFrame()
    return pd.concat(episode_parts, ignore_index=True).drop_duplicates(["symbol", "side", "start_ms"], keep="first")


def fit_binary_probabilities(x: np.ndarray, y: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, str]:
    train_y = y[train]
    if len(np.unique(train_y)) < 2:
        probability = float(train_y.mean()) if len(train_y) else 0.0
        probability = min(max(probability, 1e-6), 1.0 - 1e-6)
        return np.full(len(y), probability, dtype=float), "constant_single_class_train"
    logistic = LogisticRegression(max_iter=1000)
    logistic.fit(x[train], y[train])
    return logistic.predict_proba(x)[:, 1], "logistic_regression"


def validate_queue_fill_prediction(paths: list[Path], episode_interval_seconds: float, timeout_seconds: float, horizon_seconds: int, max_epochs: int = 40) -> dict:
    plain_paths = materialize_plain_paths(paths)
    depth_rows = 0
    trade_rows = 0

    def load_segments():
        nonlocal depth_rows, trade_rows
        for path in plain_paths:
            _, trades = load_stream_rows([path])
            depth = load_depth_rows([path])
            depth_rows += int(len(depth))
            trade_rows += int(len(trades))
            yield depth, trades

    episodes = simulate_streaming_segments(load_segments(), episode_interval_seconds, timeout_seconds, int(horizon_seconds))
    frame, columns = prepare_frame(episodes, horizon_seconds)
    if frame.empty or len(frame) < 200 or not columns:
        return {"research_only": True, "episode_rows": int(len(episodes)), "error": "insufficient episodes"}
    train, val, test = chronological_masks(frame)
    if int(train.sum()) < 50 or int(val.sum()) < 20 or int(test.sum()) < 20:
        return {"research_only": True, "episode_rows": int(len(episodes)), "error": "horizon purge leaves insufficient train/validation/test rows", "split_counts": {"train": int(train.sum()), "validation": int(val.sum()), "test": int(test.sum())}}
    x_raw = frame[columns].to_numpy(dtype=np.float32)
    x, mean, std = standardize(x_raw, train)
    yfill = frame["filled"].to_numpy(dtype=np.float32)
    realized = frame["passive_value_bps"].to_numpy(dtype=np.float64)

    p_log, logistic_model_type = fit_binary_probabilities(x, yfill, train)
    fill_mlp, fill_train_meta = torch_binary_fit(x, yfill, train, val, max_epochs=max_epochs)
    p_mlp = predict_torch(fill_mlp, x, binary=True)

    filled_mask = frame["filled"].to_numpy(dtype=bool)
    finite_value = np.isfinite(realized)
    train_filled = train & filled_mask & finite_value
    val_filled = val & filled_mask & finite_value
    yvalue = realized.copy()
    value_scores = {}
    value_metrics = {}
    if int(train_filled.sum()) >= 30 and int(val_filled.sum()) >= 10:
        ridge = RidgeCV(alphas=np.logspace(-4, 4, 17)).fit(x[train_filled], yvalue[train_filled])
        p_ridge_value = ridge.predict(x)
        (value_mlp, scale), value_train_meta = torch_regression_fit(x, yvalue, train_filled, val_filled, max_epochs=max_epochs)
        p_mlp_value = predict_torch(value_mlp, x, binary=False) * scale
        value_scores = {"ridge_value": p_ridge_value, "mlp_value": p_mlp_value}
        test_filled = test & filled_mask & finite_value
        value_metrics = {
            "filled_test_rows": int(test_filled.sum()),
            "ridge_filled_ic": safe_ic(yvalue[test_filled], p_ridge_value[test_filled]),
            "mlp_filled_ic": safe_ic(yvalue[test_filled], p_mlp_value[test_filled]),
            "mlp_training": value_train_meta,
        }
    else:
        value_metrics = {"error": "insufficient filled train/validation rows"}

    scores = {"logistic_fill": p_log, "mlp_fill": p_mlp}
    scores["mlp_expected_value"] = p_mlp * value_scores.get("mlp_value", np.zeros_like(p_mlp))
    scores["logistic_ridge_expected_value"] = p_log * value_scores.get("ridge_value", np.zeros_like(p_log))

    test_filled = test & filled_mask & finite_value
    metrics = {
        "fill_rate_test": float(yfill[test].mean()),
        "logistic_fill_auc": safe_auc(yfill[test], p_log[test]),
        "mlp_fill_auc": safe_auc(yfill[test], p_mlp[test]),
        "logistic_logloss": float(log_loss(yfill[test], np.clip(p_log[test], 1e-6, 1 - 1e-6), labels=[0.0, 1.0])),
        "mlp_logloss": float(log_loss(yfill[test], np.clip(p_mlp[test], 1e-6, 1 - 1e-6), labels=[0.0, 1.0])),
        "logistic_fill_ic": safe_ic(yfill[test], p_log[test]),
        "mlp_fill_ic": safe_ic(yfill[test], p_mlp[test]),
        "filled_test_rows": int(test_filled.sum()),
        "logistic_model_type": logistic_model_type,
        "mlp_fill_training": fill_train_meta,
        "missing_value_labels_test": int((test & ~finite_value).sum()),
        "value": value_metrics,
    }
    return {
        "research_only": True,
        "live_trading_authorized": False,
        "method": "causal end-of-visible-queue episode features; chronological split purged by fill/timeout event plus markout horizon; value is gross passive markout before commissions and hidden-queue/latency risk",
        "depth_rows": int(depth_rows),
        "trade_rows": int(trade_rows),
        "episode_rows": int(len(episodes)),
        "model_rows": int(len(frame)),
        "feature_count": int(len(columns)),
        "split_counts": {"train": int(train.sum()), "validation": int(val.sum()), "test": int(test.sum())},
        "metrics": metrics,
        "policy": policy_rows(frame, test, val, scores, realized),
        "episodes_path_note": "episodes are reconstructed in memory and not persisted by this validator",
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--episode-interval-secs", type=float, default=30.0)
    parser.add_argument("--timeout-secs", type=float, default=60.0)
    parser.add_argument("--horizon-secs", type=int, default=60)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    result = validate_queue_fill_prediction(args.paths, args.episode_interval_secs, args.timeout_secs, args.horizon_secs, args.max_epochs)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
