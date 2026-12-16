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
    if "capture_bps" not in frame:
        frame["capture_bps"] = np.nan
    if "cleanup_cost_bps" not in frame:
        frame["cleanup_cost_bps"] = np.nan
    if "immediate_taker_cost_bps" not in frame:
        frame["immediate_taker_cost_bps"] = np.nan
    # Implementation shortfall is separate from optional-entry alpha. A filled
    # passive order saves its capture relative to mid; an unfilled must-execute
    # order pays the aggressive cleanup price at timeout. Post-fill markout is
    # alpha/adverse-selection evidence, not an execution-cost difference once
    # both passive and taker benchmarks hold the same asset.
    frame["required_execution_value_bps"] = np.where(frame["filled"], frame["capture_bps"], -frame["cleanup_cost_bps"])
    frame["execution_savings_vs_taker_bps"] = frame["required_execution_value_bps"] + frame["immediate_taker_cost_bps"]
    frame = frame.copy()
    frame["side_buy"] = (frame["side"] == "buy").astype(float)
    frame = pd.concat([frame, pd.get_dummies(frame["symbol"], prefix="symbol", dtype=float)], axis=1)
    columns = feature_columns(frame) + ["side_buy"] + sorted(c for c in frame.columns if c.startswith("symbol_"))
    frame[columns] = frame[columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    delay_key = f"quote_delay_{int(horizon_seconds)}s_ms"
    quote_delay = frame[delay_key].fillna(0.0) if delay_key in frame else pd.Series(0.0, index=frame.index)
    value_end = frame["event_ms"] + int(horizon_seconds) * 1000 + quote_delay.astype(np.int64)
    # Timeout cleanup quotes are accepted up to a fixed two-second tolerance.
    # Purge through that full causal tolerance rather than the observed quote
    # delay: otherwise the presence or absence of a post-split quote would
    # change split membership even though it cannot change the timeout label.
    timeout_end = frame["event_ms"] + 2_000
    frame["label_end_ms"] = np.where(frame["filled"], value_end, timeout_end).astype(np.int64)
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


def episode_export_rows(frame: pd.DataFrame, columns: list[str], scores: dict[str, np.ndarray], train: np.ndarray, val: np.ndarray, test: np.ndarray, export_split: str, realized: np.ndarray, execution_savings: np.ndarray) -> list[dict]:
    split = np.full(len(frame), "purged_boundary_gap", dtype=object)
    split[train] = "train"
    split[val] = "validation"
    split[test] = "test"
    indices = np.arange(len(frame)) if export_split == "all" else np.flatnonzero(test)
    rows = []
    for idx in indices:
        item = {
            "symbol": frame.iloc[idx]["symbol"],
            "side": frame.iloc[idx]["side"],
            "start_ms": int(frame.iloc[idx]["start_ms"]),
            "event_ms": int(frame.iloc[idx]["event_ms"]),
            "label_end_ms": int(frame.iloc[idx]["label_end_ms"]),
            "split": str(split[idx]),
            "filled": bool(frame.iloc[idx]["filled"]),
            "passive_value_bps": float(realized[idx]) if np.isfinite(realized[idx]) else None,
            "execution_savings_vs_taker_bps": float(execution_savings[idx]) if np.isfinite(execution_savings[idx]) else None,
        }
        item["features"] = {name: float(frame.iloc[idx][name]) for name in columns}
        for score_name, score_values in scores.items():
            item[f"score_{score_name}"] = float(score_values[idx])
        rows.append(item)
    return rows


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


def policy_rows(frame: pd.DataFrame, test: np.ndarray, threshold_source: np.ndarray, scores: dict[str, np.ndarray], realized: np.ndarray, execution_savings: np.ndarray | None = None) -> list[dict]:
    rows = []
    test_index = np.flatnonzero(test)
    if not len(test_index):
        return rows

    def passive_stats(indices: np.ndarray) -> dict:
        values = realized[indices]
        finite = np.isfinite(values)
        if not finite.any():
            return {"value_label_coverage": 0.0}
        return {
            "mean_passive_value_bps": float(np.mean(values[finite])),
            "total_value_bp_episodes": float(np.sum(values[finite])),
            "value_label_coverage": float(finite.mean()),
        }

    def execution_stats(indices: np.ndarray) -> dict:
        if execution_savings is None:
            return {}
        values = execution_savings[indices]
        finite = np.isfinite(values)
        if not finite.any():
            return {"execution_label_coverage": 0.0}
        return {
            "mean_execution_savings_vs_taker_bps": float(np.mean(values[finite])),
            "execution_label_coverage": float(finite.mean()),
        }

    rows.append({
        "policy": "all_episodes",
        "episodes": int(len(test_index)),
        "coverage": float(len(test_index) / max(1, int(test.sum()))),
        "fill_rate": float(frame.iloc[test_index]["filled"].mean()),
        **passive_stats(test_index),
        **execution_stats(test_index),
    })
    for name, score in scores.items():
        values = score[test_index]
        if len(values) < 10 or float(np.std(values)) <= 1e-12:
            continue
        source_values = score[threshold_source]
        if not len(source_values):
            continue
        threshold = float(np.quantile(source_values, 0.90))
        selected_global = test_index[values >= threshold]
        if not len(selected_global):
            continue
        rows.append({
            "policy": f"top10_{name}",
            "validation_threshold": threshold,
            "episodes": int(len(selected_global)),
            "coverage": float(len(selected_global) / max(1, int(test.sum()))),
            "fill_rate": float(frame.iloc[selected_global]["filled"].mean()),
            **passive_stats(selected_global),
            **execution_stats(selected_global),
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


def _tail_rows(frame: pd.DataFrame, before_ms: int, window_ms: int) -> pd.DataFrame:
    if frame.empty:
        return frame
    column = "transact_time" if "transact_time" in frame else "recv_ms"
    return frame.loc[frame[column] >= int(before_ms) - int(window_ms)].copy()


def _episode_subset(episodes: pd.DataFrame, start_min: int, start_max: int | None, drop_warmup: bool) -> pd.DataFrame:
    if episodes.empty:
        return episodes
    warmup_ms = 30_000 if drop_warmup else 0
    mask = episodes["start_ms"] >= int(start_min) + warmup_ms
    if start_max is not None:
        mask &= episodes["start_ms"] < int(start_max)
    return episodes.loc[mask]


def simulate_streaming_segments(
    segments,
    episode_interval_seconds: float,
    timeout_seconds: float,
    horizon_seconds: int,
    max_segment_gap_seconds: float = 10.0,
) -> pd.DataFrame:
    """Simulate ordered capture segments without making outcomes depend on file rollover.

    Each segment owns only episodes starting inside it. A short tail of the prior
    segment supplies causal lookback, and a short head of the next segment supplies
    timeout/markout future. Large capture gaps are treated as tape boundaries rather
    than continuous trading time.
    """
    episode_parts = []
    pending = None
    future_ms = int((float(timeout_seconds) + int(horizon_seconds)) * 1000.0) + 5_000
    history_window_ms = 35_000
    max_gap_ms = int(float(max_segment_gap_seconds) * 1000.0)

    def evaluate_pending(item: dict, next_depth: pd.DataFrame | None, next_trades: pd.DataFrame | None, continuous_to_next: bool) -> None:
        depth_parts = []
        trade_parts = []
        if item["has_history"]:
            depth_parts.append(item["history_depth"])
            trade_parts.append(item["history_trades"])
        depth_parts.append(item["depth"])
        trade_parts.append(item["trades"])
        boundary = None
        if next_depth is not None and not next_depth.empty:
            boundary = int(next_depth["recv_ms"].min())
            if continuous_to_next:
                depth_parts.append(next_depth.loc[next_depth["recv_ms"] <= boundary + future_ms])
                if next_trades is not None and not next_trades.empty:
                    trade_column = "transact_time" if "transact_time" in next_trades else "recv_ms"
                    trade_parts.append(next_trades.loc[next_trades[trade_column] <= boundary + future_ms])
        combined_depth = pd.concat([part for part in depth_parts if part is not None and not part.empty], ignore_index=True)
        if not combined_depth.empty:
            combined_depth = combined_depth.sort_values(["symbol", "time_ms", "recv_ms"]).drop_duplicates(["symbol", "time_ms"], keep="first")
        trade_nonnull = [part for part in trade_parts if part is not None and not part.empty]
        combined_trades = pd.concat(trade_nonnull, ignore_index=True) if trade_nonnull else pd.DataFrame()
        if not combined_trades.empty and "agg_trade_id" in combined_trades:
            combined_trades = combined_trades.sort_values(["symbol", "agg_trade_id", "recv_ms"]).drop_duplicates(["symbol", "agg_trade_id"], keep="first")
        episodes = simulate_queue_execution(combined_depth, combined_trades, episode_interval_seconds, timeout_seconds, (int(horizon_seconds),))
        episodes = _episode_subset(episodes, item["start_ms"], boundary, drop_warmup=not item["has_history"])
        if not episodes.empty:
            episode_parts.append(episodes)

    for depth, trades in segments:
        if depth.empty:
            continue
        start_ms = int(depth["recv_ms"].min())
        end_ms = int(depth["recv_ms"].max())
        if pending is None:
            pending = {
                "depth": depth,
                "trades": trades,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "history_depth": pd.DataFrame(),
                "history_trades": pd.DataFrame(),
                "has_history": False,
            }
            continue
        boundary = start_ms
        gap_ms = boundary - int(pending["end_ms"])
        continuous = gap_ms <= max_gap_ms
        evaluate_pending(pending, depth, trades, continuous)
        if continuous:
            history_depth = _tail_rows(pending["depth"], boundary, history_window_ms)
            history_trades = _tail_rows(pending["trades"], boundary, history_window_ms)
        else:
            history_depth = pd.DataFrame()
            history_trades = pd.DataFrame()
        pending = {
            "depth": depth,
            "trades": trades,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "history_depth": history_depth,
            "history_trades": history_trades,
            "has_history": continuous and not history_depth.empty and int(history_depth["recv_ms"].min()) <= boundary - 30_000,
        }
    if pending is not None:
        evaluate_pending(pending, None, None, False)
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



def path_start_ms(path: Path) -> int:
    try:
        with Path(path).open(encoding="utf-8", errors="ignore") as handle:
            for _ in range(200):
                line = handle.readline()
                if not line:
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("recv_unix") is not None:
                    return int(float(row["recv_unix"]) * 1000.0)
                data = row.get("data") or {}
                if data.get("T") is not None or data.get("E") is not None:
                    return int(data.get("T", data.get("E")))
    except OSError:
        pass
    return 2**62


def validate_queue_fill_prediction(paths: list[Path], episode_interval_seconds: float, timeout_seconds: float, horizon_seconds: int, max_epochs: int = 40, episodes_out: Path | None = None, episodes_split: str = "test") -> dict:
    plain_paths = sorted(materialize_plain_paths(paths), key=path_start_ms)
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

    execution_savings = frame["execution_savings_vs_taker_bps"].to_numpy(dtype=np.float64) if "execution_savings_vs_taker_bps" in frame else np.full(len(frame), np.nan)
    finite_execution = np.isfinite(execution_savings)
    train_execution = train & finite_execution
    val_execution = val & finite_execution
    execution_metrics = {}
    execution_scores = {}
    if int(train_execution.sum()) >= 30 and int(val_execution.sum()) >= 10:
        execution_ridge = RidgeCV(alphas=np.logspace(-4, 4, 17)).fit(x[train_execution], execution_savings[train_execution])
        p_ridge_execution = execution_ridge.predict(x)
        (execution_mlp, execution_scale), execution_train_meta = torch_regression_fit(x, execution_savings, train_execution, val_execution, max_epochs=max_epochs)
        p_mlp_execution = predict_torch(execution_mlp, x, binary=False) * execution_scale
        execution_scores = {"ridge_execution_savings": p_ridge_execution, "mlp_execution_savings": p_mlp_execution}
        test_execution = test & finite_execution
        execution_metrics = {
            "test_rows": int(test_execution.sum()),
            "ridge_execution_savings_ic": safe_ic(execution_savings[test_execution], p_ridge_execution[test_execution]),
            "mlp_execution_savings_ic": safe_ic(execution_savings[test_execution], p_mlp_execution[test_execution]),
            "mlp_training": execution_train_meta,
        }
    else:
        execution_metrics = {"error": "insufficient execution-savings train/validation rows"}

    scores = {"logistic_fill": p_log, "mlp_fill": p_mlp, "initial_spread_bps": frame["initial_spread_bps"].to_numpy(dtype=np.float64)}
    scores.update(execution_scores)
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
        "execution_savings": execution_metrics,
    }
    if episodes_out is not None:
        export_rows = episode_export_rows(frame, columns, scores, train, val, test, episodes_split, realized, execution_savings)
        episodes_out = Path(episodes_out)
        episodes_out.parent.mkdir(parents=True, exist_ok=True)
        opener = gzip.open if episodes_out.suffix == ".gz" else open
        with opener(episodes_out, "wt", encoding="utf-8") as handle:
            for item in export_rows:
                handle.write(json.dumps(item, allow_nan=False) + "\n")

    return {
        "research_only": True,
        "live_trading_authorized": False,
        "method": "causal end-of-visible-queue episode features; chronological split purged by fill/timeout event plus markout horizon; passive value is gross optional-entry markout, while execution savings is implementation shortfall versus immediate taker before commissions and hidden-queue/latency risk",
        "depth_rows": int(depth_rows),
        "trade_rows": int(trade_rows),
        "episode_rows": int(len(episodes)),
        "model_rows": int(len(frame)),
        "feature_count": int(len(columns)),
        "split_counts": {"train": int(train.sum()), "validation": int(val.sum()), "test": int(test.sum())},
        "metrics": metrics,
        "policy": policy_rows(frame, test, val, scores, realized, execution_savings),
        "episodes_path_note": "exported episodes include outcome labels, causal feature values, model scores, and split labels when --episodes-out is provided; --episodes-split all additionally exports train/validation and purged boundary rows for downstream research. Scores are in-sample for train rows and must not be reused as downstream validation evidence",
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--episode-interval-secs", type=float, default=30.0)
    parser.add_argument("--timeout-secs", type=float, default=60.0)
    parser.add_argument("--horizon-secs", type=int, default=60)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--episodes-out", type=Path, default=None)
    parser.add_argument("--episodes-split", choices=("test", "all"), default="test")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    result = validate_queue_fill_prediction(args.paths, args.episode_interval_secs, args.timeout_secs, args.horizon_secs, args.max_epochs, args.episodes_out, args.episodes_split)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
