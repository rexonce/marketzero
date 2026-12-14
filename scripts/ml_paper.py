"""Forward research-paper tracker for the point-in-time ML alpha baseline.

The historical walk-forward gate still rejects this strategy, so this append-only
log is a prospective falsification experiment only. It is not validated edge and
not a live-trading recommendation; no order execution exists in this repository.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero import metrics as M
from marketzero.config import Config
from marketzero.ml_alpha import (
    build_ml_alpha_features,
    causal_smooth_masked_signal,
    collect_ml_rows,
    fit_ml_alpha,
    forward_residual_returns,
    masked_signal_weights,
    predict_masked_signal,
)
from scripts.crypto_paper import _data_is_fresh, _load_decisions, _pinned_universe_symbols, replay

FROZEN_ML_CONFIG = {
    "train_bars": 4000,
    "max_iter": 80,
    "warmup_bars": 21,
    "signal_smooth_span": 72,
    "label_horizon": 24,
    "rebalance_every": 12,
    "quantile": 0.25,
    "seed": 42,
    "validation_dsr_price_only": 0.1354,
    "validation_dsr_funding_adjusted": 0.0762,
}


def _decisions_path(out_dir: Path) -> Path:
    return out_dir / "ml_paper_decisions.jsonl"


def _status_path(out_dir: Path) -> Path:
    return out_dir / "ml_paper_status.json"


def fit_current_ml_model(universe, cfg: Config):
    cfgd = FROZEN_ML_CONFIG
    features, ages = build_ml_alpha_features(universe)
    labels, label_valid = forward_residual_returns(
        universe, horizon=int(cfgd["label_horizon"])
    )
    end = universe.n_bars
    start = max(0, end - int(cfgd["train_bars"]))
    X, y = collect_ml_rows(
        features, labels, label_valid, ages, start, end,
        warmup_bars=int(cfgd["warmup_bars"]),
        label_horizon=int(cfgd["label_horizon"]),
    )
    model = fit_ml_alpha(
        X, y, seed=int(cfgd["seed"]), max_iter=int(cfgd["max_iter"])
    )
    return model, len(X)


def infer_ml_weights(universe, cfg: Config, model):
    cfgd = FROZEN_ML_CONFIG
    features, ages = build_ml_alpha_features(universe)
    end = universe.n_bars
    active = universe.active if universe.active is not None else np.ones_like(
        universe.close_to_close_ret, dtype=bool
    )
    span = float(cfgd["signal_smooth_span"])
    warm_start = max(0, end - 1 - int(np.ceil(span * 3.0)))
    signal = predict_masked_signal(
        model, features, ages, active,
        warmup_bars=int(cfgd["warmup_bars"]),
        start=warm_start,
        end=end,
    )
    signal = causal_smooth_masked_signal(signal, active, span)
    return masked_signal_weights(
        signal, active,
        max_weight=cfg.env_max_weight,
        max_gross=cfg.env_max_gross_leverage,
        quantile=float(cfgd["quantile"]),
    )


def train_current_ml_policy(universe, cfg: Config):
    model, n_rows = fit_current_ml_model(universe, cfg)
    return model, infer_ml_weights(universe, cfg, model), n_rows


def paper_cycle(cfg: Config, out_dir: Path, verbose: bool = True,
                cache_only: bool = False, model_cache: dict | None = None) -> dict:
    from marketzero.pit_crypto import load_point_in_time_crypto_universe

    if model_cache is None:
        model_cache = {}
    dpath = _decisions_path(out_dir)
    decisions = _load_decisions(dpath)
    pinned = _pinned_universe_symbols(decisions)
    universe = load_point_in_time_crypto_universe(
        symbols=pinned or None,
        interval=cfg.data_crypto_interval,
        start=cfg.data_start,
        cache_dir=cfg.resolved_path(cfg.data_crypto_cache_dir),
        use_proxy=cfg.data_crypto_use_proxy,
        cache_only=cache_only,
    )
    n = universe.n_bars
    decision_bar = n - 1
    decision_date = str(universe.dates[decision_bar])
    fresh = _data_is_fresh(universe, cfg.data_crypto_interval)
    have = any(
        (d.get("date") == decision_date) if d.get("date") else d.get("bar_index") == decision_bar
        for d in decisions
    )

    curve, target_w, state_w = replay(cfg, universe, decisions, return_state=True)
    if not have and fresh:
        first_bar = decision_bar
        if decisions:
            first = decisions[0]
            first_date = first.get("date")
            if first_date:
                loc = universe.dates.get_indexer([np.datetime64(first_date)])
                if len(loc) and loc[0] >= 0:
                    first_bar = int(loc[0])
            else:
                first_bar = int(first["bar_index"])
        scheduled = (decision_bar - first_bar) % int(FROZEN_ML_CONFIG["rebalance_every"]) == 0
        if scheduled:
            # Fitting after the fresh close can exceed the strict execution grace
            # window. Use a model prefit during the prior bar; this remains causal
            # because training labels never extend beyond that earlier boundary.
            if model_cache.get("train_end") == decision_bar:
                model = model_cache["model"]
                n_train_rows = int(model_cache["n_train_rows"])
                all_weights = infer_ml_weights(universe, cfg, model)
                w = all_weights[decision_bar]
            else:
                n_train_rows = None
                w = None
                if verbose:
                    print(f"no prefit causal ML model for {decision_date}; skipping this close")
        else:
            n_train_rows = None
            w = state_w.copy()
        if w is not None:
            rec = {
                "bar_index": int(decision_bar),
                "date": decision_date,
                "symbols": list(universe.symbols),
                "weights": [round(float(x), 6) for x in w],
                "rebalance": bool(scheduled),
                "rebalance_every": int(FROZEN_ML_CONFIG["rebalance_every"]),
                "model": dict(FROZEN_ML_CONFIG),
                "n_train_rows": None if n_train_rows is None else int(n_train_rows),
                "validation_passed": False,
                "research_only": True,
                "caveat": "historical walk-forward rejected this ML alpha; prospective paper evidence only",
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            decisions.append(rec)
            dpath.parent.mkdir(parents=True, exist_ok=True)
            with dpath.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            if verbose:
                gross = float(np.abs(w).sum())
                print(f"new ML paper decision @ {decision_date}: gross={gross:.3f} rebalance={scheduled}")
            curve, target_w, state_w = replay(cfg, universe, decisions, return_state=True)

    # Fit during the current completed bar so the next close can be traded inside
    # the tight freshness window. If this process starts too late to prefit, it
    # skips that close rather than backdating or using a late execution.
    if model_cache.get("train_end") != universe.n_bars:
        model, n_rows = fit_current_ml_model(universe, cfg)
        model_cache.clear()
        model_cache.update({
            "train_end": int(universe.n_bars),
            "model": model,
            "n_train_rows": int(n_rows),
        })
        if verbose:
            print(f"prefit causal ML model through bar end {universe.n_bars} rows={n_rows}")

    rewards = np.asarray([r["reward"] for r in curve], dtype=np.float64)
    stats = M.summary(rewards, periods=cfg.data_bars_per_year) if len(rewards) else {}
    status = {
        "as_of": decision_date,
        "data_fresh": bool(fresh),
        "n_decisions": len(decisions),
        "bars_tracked": len(curve),
        "stats": stats,
        "last_weights": {
            s: round(float(w), 6)
            for s, w in zip(universe.symbols, state_w)
            if abs(w) > 1e-8
        },
        "gross_exposure": round(float(np.abs(state_w).sum()), 6),
        "net_exposure": round(float(state_w.sum()), 6),
        "validation_passed": False,
        "research_only": True,
        "point_in_time": True,
        "frozen_config": dict(FROZEN_ML_CONFIG),
        "updated": datetime.now(timezone.utc).isoformat(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _status_path(out_dir).write_text(json.dumps(status, indent=2), encoding="utf-8")
    if verbose:
        print(json.dumps(status, indent=2))
    return status


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/super_crypto_4h.yaml")
    ap.add_argument("--out-dir", default="artifacts/ml_paper_pit")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--sleep-secs", type=int, default=300)
    args = ap.parse_args()
    cfg = Config.from_yaml(args.config)
    out_dir = cfg.resolved_path(args.out_dir)
    if args.loop:
        model_cache = {}
        while True:
            try:
                paper_cycle(cfg, out_dir, verbose=True, cache_only=args.cache_only, model_cache=model_cache)
            except Exception as exc:  # noqa: BLE001 - daemon survives transient data failures
                print(f"ML paper cycle error: {exc}", flush=True)
            time.sleep(args.sleep_secs)
    else:
        paper_cycle(cfg, out_dir, verbose=True, cache_only=args.cache_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
