"""Train and validate the causal LOB tube-mask representation pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import marketzero.lob_ssl as lob_ssl
from scripts.analyze_binance_deep_order_flow import load_depth_rows


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def probe_scores(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray) -> dict:
    if len(np.unique(train_y)) < 2 or len(np.unique(test_y)) < 2:
        raise ValueError("probe labels need both classes in train and test")
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced"))
    probe.fit(train_x, train_y)
    pred = probe.predict(test_x)
    prob = probe.predict_proba(test_x)[:, 1]
    majority = float(np.mean(train_y))
    majority_pred = np.full_like(test_y, int(majority >= 0.5))
    majority_prob = np.full_like(test_y, majority, dtype=float)
    return {
        "accuracy": float(accuracy_score(test_y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(test_y, pred)),
        "macro_f1": float(f1_score(test_y, pred, average="macro")),
        "brier": float(brier_score_loss(test_y, prob)),
        "positive_rate_test": float(np.mean(test_y)),
        "majority_accuracy": float(accuracy_score(test_y, majority_pred)),
        "majority_brier": float(brier_score_loss(test_y, majority_prob)),
    }


def regression_prediction_scores(train_y: np.ndarray, pred: np.ndarray, test_y: np.ndarray) -> dict:
    train_mean = float(np.mean(train_y))
    baseline = np.full_like(test_y, train_mean, dtype=float)
    def corr(a: np.ndarray, b: np.ndarray) -> float:
        if np.std(a) < 1e-15 or np.std(b) < 1e-15:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])
    mse = float(np.mean((pred - test_y) ** 2))
    train_mean_mse = float(np.mean((baseline - test_y) ** 2))
    return {
        "mse": mse,
        "train_mean_mse": train_mean_mse,
        "pearson_ic": corr(pred, test_y),
        "rank_ic": corr(rankdata(pred), rankdata(test_y)),
        "prediction_std": float(np.std(pred)),
        "r2_vs_train_mean": float(1.0 - mse / max(1e-30, train_mean_mse)),
    }


def regression_scores(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray) -> dict:
    probe = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    probe.fit(train_x, train_y)
    pred = probe.predict(test_x)
    return regression_prediction_scores(train_y, pred, test_y)


def temporal_block_bootstrap_delta(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, end_ms: np.ndarray, seed: int, rounds: int = 500) -> dict:
    """Diagnostic bootstrap for delta Pearson IC, using sorted contiguous blocks."""
    if len(y) < 20:
        return {"mean_delta_pearson_ic": None, "p05": None, "p95": None, "rounds": 0, "insufficient_holdout": True}
    order = np.argsort(end_ms)
    y = y[order]
    a = pred_a[order]
    b = pred_b[order]
    block = 64
    starts = np.arange(0, len(y), block)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(rounds):
        picked = []
        for start in rng.choice(starts, size=len(starts), replace=True):
            picked.extend(range(start, min(start + block, len(y))))
        idx = np.asarray(picked[: len(y)])
        if len(idx) < 20:
            continue
        def corr(x: np.ndarray) -> float:
            if np.std(x) < 1e-15 or np.std(y[idx]) < 1e-15:
                return 0.0
            return float(np.corrcoef(x, y[idx])[0, 1])
        deltas.append(corr(a[idx]) - corr(b[idx]))
    arr = np.asarray(deltas)
    if not len(arr):
        return {"mean_delta_pearson_ic": None, "p05": None, "p95": None, "rounds": 0, "insufficient_holdout": True}
    return {"mean_delta_pearson_ic": float(arr.mean()), "p05": float(np.quantile(arr, 0.05)), "p95": float(np.quantile(arr, 0.95)), "rounds": int(len(arr))}


def load_or_build_windows(paths: list[Path], symbols: list[str], cache: Path, config: dict) -> dict:
    if cache.exists():
        try:
            data = np.load(cache, allow_pickle=False)
            if str(data["config_json"].item()) == json.dumps(config, sort_keys=True):
                return {key: data[key] for key in data.files if key != "config_json"}
        except Exception:
            pass
    symbols_set = set(symbols) if symbols else None
    depth = load_depth_rows(paths, symbols=symbols_set)
    available = sorted(depth.symbol.unique())
    if symbols:
        available = [symbol for symbol in symbols if symbol in set(available)]
    data = lob_ssl.build_window_dataset(
        depth,
        available,
        window=int(config["window"]),
        stride=int(config["stride"]),
        horizon=int(config["horizon"]),
        max_levels=int(config["max_levels"]),
        max_window_span_ms=int(config["max_window_span_ms"]),
        max_future_delay_ms=int(config["max_future_delay_ms"]),
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **data, config_json=json.dumps(config, sort_keys=True))
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--symbols", nargs="*", default=[])
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--max-levels", type=int, default=10)
    parser.add_argument("--tube", type=int, default=8)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--mask-ratio", type=float, default=0.4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-window-span-ms", type=int, default=90_000)
    parser.add_argument("--max-future-delay-ms", type=int, default=20_000)
    parser.add_argument("--split-purge-ms", type=int, default=0, help="extra chronological purge; max-future-delay is always enforced")
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("artifacts/lob_ssl_pilot_runs.jsonl"))
    args = parser.parse_args()
    started = time.time()
    paths = sorted(args.paths)
    if not paths:
        raise ValueError("no input paths")
    input_hashes = {str(path): sha256_file(path) for path in paths}
    repo_root = Path(__file__).resolve().parent.parent
    preprocessing_hashes = {
        "lob_ssl_preprocessing.py": hashlib.sha256(lob_ssl.preprocessing_source_text().encode()).hexdigest(),
        "analyze_binance_deep_order_flow.py": sha256_file(repo_root / "scripts" / "analyze_binance_deep_order_flow.py"),
    }
    config = {
        "window": args.window,
        "stride": args.stride,
        "horizon": args.horizon,
        "max_levels": args.max_levels,
        "tube": args.tube,
        "width": args.width,
        "depth": args.depth,
        "heads": args.heads,
        "mask_ratio": args.mask_ratio,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "max_window_span_ms": args.max_window_span_ms,
        "max_future_delay_ms": args.max_future_delay_ms,
        "split_purge_ms": max(args.max_future_delay_ms, args.split_purge_ms),
        "symbols": sorted(args.symbols),
        "input_hashes": input_hashes,
        "preprocessing_source_sha256": preprocessing_hashes,
    }
    cache = args.cache
    if cache is None:
        cache_key = canonical_sha(config)[:16]
        cache = Path("artifacts") / f"lob_ssl_windows_{cache_key}.npz"
    data = load_or_build_windows(paths, sorted(args.symbols), cache, config)
    if len(data["x"]) < 100:
        raise ValueError(f"insufficient causal windows: {len(data['x'])}")
    purge_ms = max(int(args.max_future_delay_ms), int(args.split_purge_ms))
    train_mask, test_mask, boundary = lob_ssl.chronological_masks(data["end_ms"], train_fraction=0.7, purge_ms=purge_ms, start_ms=data.get("start_ms"))
    lob_ssl.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    levels = int(data["x"].shape[2])
    channels = int(data["x"].shape[3])
    initial = lob_ssl.TubeMaskEncoder(args.window, levels, channels, args.tube, width=args.width, depth=args.depth, heads=args.heads)
    initial_state = {key: value.detach().cpu().clone() for key, value in initial.state_dict().items()}
    history = lob_ssl.train_masked_encoder(initial, data["x"][train_mask], args.epochs, args.batch_size, args.lr, args.mask_ratio, device)
    pretrained = initial
    random_encoder = lob_ssl.TubeMaskEncoder(args.window, levels, channels, args.tube, width=args.width, depth=args.depth, heads=args.heads)
    random_encoder.load_state_dict(initial_state)
    random_encoder.to(device)
    reconstruction_control = {
        "seed": args.seed + 10_000,
        "initial_random_train": lob_ssl.evaluate_masked_loss(random_encoder, data["x"][train_mask], args.mask_ratio, device, args.seed + 10_000),
        "initial_random_test": lob_ssl.evaluate_masked_loss(random_encoder, data["x"][test_mask], args.mask_ratio, device, args.seed + 10_000),
        "pretrained_train": lob_ssl.evaluate_masked_loss(pretrained, data["x"][train_mask], args.mask_ratio, device, args.seed + 10_000),
        "pretrained_test": lob_ssl.evaluate_masked_loss(pretrained, data["x"][test_mask], args.mask_ratio, device, args.seed + 10_000),
        "interpolation_train": lob_ssl.interpolation_masked_baseline(data["x"][train_mask], args.mask_ratio, args.seed + 10_000),
        "interpolation_test": lob_ssl.interpolation_masked_baseline(data["x"][test_mask], args.mask_ratio, args.seed + 10_000),
    }
    y = (data["future_log_return"] > 0.0).astype(int)
    results = {}
    encoded_predictions = {}
    continuous = data["future_log_return"].astype(float)
    window_volatility = data["window_realized_volatility"].astype(float)
    future_volatility = data["future_realized_volatility"].astype(float)
    trailing_vol_probe = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    trailing_vol_probe.fit(window_volatility[train_mask, None], future_volatility[train_mask])
    trailing_vol_pred = trailing_vol_probe.predict(window_volatility[test_mask, None])
    simple_baselines = {
        "trailing_window_volatility_ridge": regression_prediction_scores(future_volatility[train_mask], trailing_vol_pred, future_volatility[test_mask]),
    }
    for name, model in (("random_encoder_control", random_encoder), ("pretrained_encoder", pretrained)):
        z = lob_ssl.encode_batches(model, data["x"], device, batch_size=256)
        encoded_predictions[name] = z
        results[name] = {
            "direction_probe": probe_scores(z[train_mask], y[train_mask], z[test_mask], y[test_mask]),
            "return_probe": regression_scores(z[train_mask], continuous[train_mask], z[test_mask], continuous[test_mask]),
            "window_volatility_probe": regression_scores(z[train_mask], window_volatility[train_mask], z[test_mask], window_volatility[test_mask]),
            "future_volatility_probe": regression_scores(z[train_mask], future_volatility[train_mask], z[test_mask], future_volatility[test_mask]),
        }
    delta = {
        key: results["pretrained_encoder"]["direction_probe"][key] - results["random_encoder_control"]["direction_probe"][key]
        for key in ("accuracy", "balanced_accuracy", "macro_f1")
    }
    delta["brier"] = results["pretrained_encoder"]["direction_probe"]["brier"] - results["random_encoder_control"]["direction_probe"]["brier"]
    for key in ("mse", "pearson_ic", "rank_ic"):
        delta[f"return_{key}"] = results["pretrained_encoder"]["return_probe"][key] - results["random_encoder_control"]["return_probe"][key]
    for probe_name in ("window_volatility_probe", "future_volatility_probe"):
        for key in ("mse", "pearson_ic", "rank_ic", "r2_vs_train_mean"):
            delta[f"{probe_name}_{key}"] = results["pretrained_encoder"][probe_name][key] - results["random_encoder_control"][probe_name][key]
    for key in ("mse", "pearson_ic", "rank_ic", "r2_vs_train_mean"):
        delta[f"future_volatility_minus_trailing_baseline_{key}"] = results["pretrained_encoder"]["future_volatility_probe"][key] - simple_baselines["trailing_window_volatility_ridge"][key]
    train_idx = np.flatnonzero(train_mask)
    test_idx = np.flatnonzero(test_mask)
    # Refit probes explicitly so bootstrap compares the exact frozen-test predictions.
    def fit_preds(z: np.ndarray) -> np.ndarray:
        probe = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        probe.fit(z[train_idx], continuous[train_idx])
        return probe.predict(z[test_idx])
    delta["return_ic_bootstrap"] = temporal_block_bootstrap_delta(
        continuous[test_idx], fit_preds(encoded_predictions["pretrained_encoder"]), fit_preds(encoded_predictions["random_encoder_control"]), data["end_ms"][test_idx], args.seed
    )
    fingerprint = {
        "event_type": "lob_ssl_pilot_v0_1",
        "research_only": True,
        "live_trading_authorized": False,
        "config": config,
        "source_sha256": {
            "lob_ssl.py": sha256_file(Path(__file__).resolve().parent.parent / "marketzero" / "lob_ssl.py"),
            "train_lob_ssl_pilot.py": sha256_file(Path(__file__).resolve()),
        },
        "dataset": {
            "windows": int(len(data["x"])),
            "symbols": [str(x) for x in data["symbols"].tolist()],
            "train_windows": int(train_mask.sum()),
            "test_windows": int(test_mask.sum()),
            "split_boundary_ms": int(boundary),
            "split_boundary_utc": iso_ms(boundary),
            "split_purge_ms": int(purge_ms),
            "nonoverlapping_holdout_inputs": True,
            "positive_rate_train": float(y[train_mask].mean()),
            "positive_rate_test": float(y[test_mask].mean()),
        },
        "pretrain_history": history,
        "reconstruction_control": reconstruction_control,
        "probe_results": results,
        "simple_baselines": simple_baselines,
        "pretrained_minus_random": delta,
        "caveats": [
            "weekend Binance equity-perp depth snapshots, not event-level consolidated equity books",
            "direction-probe validation only; no execution cost, queue position, adverse selection, funding, or trading claim",
            "pretraining gain over the identical random encoder is representation evidence, not alpha evidence",
            "volatility probes measure decodability/short-horizon volatility prediction, not directional profitability",
            "the trailing-volatility ridge is a mandatory simple baseline; beating only a random encoder is insufficient",
        ],
    }
    row = dict(fingerprint)
    row["run_sha256"] = canonical_sha(fingerprint)
    row["generated_ms"] = int(time.time() * 1000)
    row["generated_utc"] = iso_ms(row["generated_ms"])
    row["runtime_seconds"] = float(time.time() - started)
    row["device"] = str(device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"run_sha256": row["run_sha256"], "windows": row["dataset"]["windows"], "device": row["device"], "pretrained_minus_random": delta, "runtime_seconds": row["runtime_seconds"]}, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
