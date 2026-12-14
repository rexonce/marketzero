"""Walk-forward validation of the point-in-time ML cross-sectional alpha baseline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero import metrics as M
from marketzero.config import Config
from marketzero.dsr import deflated_sharpe
from marketzero.ml_alpha import (
    active_age,
    build_ml_alpha_features,
    collect_ml_rows,
    build_funding_features,
    evaluate_masked_weights,
    fit_ml_alpha,
    fit_torch_mlp_alpha,
    forward_residual_returns,
    hysteresis_quantile_weights,
    causal_smooth_masked_signal,
    masked_signal_weights,
    predict_masked_signal,
)
from marketzero.pit_crypto import load_point_in_time_crypto_universe
from marketzero.intraday import TF_MINUTES


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/super_crypto_4h.yaml")
    ap.add_argument("--train-bars", type=int, default=4000)
    ap.add_argument("--test-bars", type=int, default=1000)
    ap.add_argument("--step-bars", type=int, default=1000)
    ap.add_argument("--purge-bars", type=int, default=10)
    ap.add_argument("--max-folds", type=int, default=8)
    ap.add_argument("--max-iter", type=int, default=80)
    ap.add_argument("--model", choices=["hgb", "torch_mlp"], default="hgb")
    ap.add_argument("--torch-device", default=None)
    ap.add_argument("--warmup-bars", type=int, default=21)
    ap.add_argument("--signal-smooth-span", type=float, default=6.0)
    ap.add_argument("--label-horizon", type=int, default=1)
    ap.add_argument("--rebalance-every", type=int, default=1)
    ap.add_argument("--oos-trials", type=int, default=1)
    ap.add_argument("--quantile", type=float, default=None,
                    help="optional top/bottom fractile portfolio, e.g. 0.25")
    ap.add_argument("--hysteresis-exit", type=float, default=None,
                    help="optional wider exit fractile for quantile rank hysteresis")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--start", default=None)
    ap.add_argument("--use-positioning-features", action="store_true",
                    help="add causal Binance futures positioning/open-interest metrics")
    ap.add_argument("--positioning-cache-dir", default="data/futures_metrics")
    ap.add_argument("--min-trailing-dollar-volume", type=float, default=0.0)
    ap.add_argument("--liquidity-lookback-days", type=int, default=30)
    ap.add_argument("--out", default="results/walkforward_ml_alpha.json")
    ap.add_argument("--save-weights-dir", default=None,
                    help="optional directory for compressed per-fold weight diagnostics")
    ap.add_argument("--symbols", default=None,
                    help="optional comma-separated point-in-time symbol sensitivity universe")
    ap.add_argument("--futures", action="store_true",
                    help="use sparse USD-M futures klines rather than spot klines")
    ap.add_argument("--futures-cache-dir", default="data/futures_um")
    ap.add_argument("--use-funding", action="store_true",
                    help="include archived USD-M futures funding payments in net returns")
    ap.add_argument("--use-funding-features", action="store_true",
                    help="add lagged realized funding history as causal ML features")
    ap.add_argument("--label-funding", action="store_true",
                    help="subtract forward long-side funding payments from training labels")
    ap.add_argument("--funding-cache-dir", default="data/futures_funding")
    args = ap.parse_args()
    if args.step_bars < args.test_bars:
        raise ValueError("step_bars must be >= test_bars so concatenated out-of-sample folds never overlap")

    cfg = Config.from_yaml(args.config)
    start = args.start or cfg.data_start
    symbols = args.symbols.split(",") if args.symbols else None
    if args.futures:
        from marketzero.futures_data import load_point_in_time_futures_universe
        universe = load_point_in_time_futures_universe(
            symbols=symbols,
            interval=cfg.data_crypto_interval,
            start=start,
            cache_dir=cfg.resolved_path(args.futures_cache_dir),
            use_proxy=cfg.data_crypto_use_proxy,
            cache_only=args.cache_only,
        )
    else:
        universe = load_point_in_time_crypto_universe(
            symbols=symbols,
            interval=cfg.data_crypto_interval,
            start=start,
            cache_dir=cfg.resolved_path(cfg.data_crypto_cache_dir),
            use_proxy=cfg.data_crypto_use_proxy,
            cache_only=args.cache_only,
        )
    funding_rates = None
    funding_coverage_end = None
    if args.use_funding:
        from marketzero.equities import slice_equity_universe
        from marketzero.futures_data import load_funding_panel
        funding_rates, coverage_ms = load_funding_panel(
            list(universe.symbols), universe.dates, cfg.data_crypto_interval,
            start=start,
            cache_dir=cfg.resolved_path(args.funding_cache_dir),
            use_proxy=cfg.data_crypto_use_proxy,
            cache_only=args.cache_only,
            return_coverage=True,
        )
        if not np.any(coverage_ms):
            raise ValueError("--use-funding requested but no archived funding coverage is available")
        close_times = universe.dates + pd.Timedelta(minutes=TF_MINUTES[cfg.data_crypto_interval])
        close_ms = (close_times.astype("int64") // 1_000_000).to_numpy()
        active_mask = universe.active.astype(bool)
        first_uncovered = None
        for t in range(universe.n_bars):
            act = active_mask[t]
            if np.any(act) and np.any(coverage_ms[act] < close_ms[t]):
                first_uncovered = t
                break
        if first_uncovered is not None:
            funding_coverage_end = first_uncovered
            print(
                "truncating validation at first uncovered active funding close "
                f"{universe.dates[max(0, first_uncovered - 1)]}"
            )
            universe = slice_equity_universe(universe, 0, funding_coverage_end)
            funding_rates = funding_rates[:funding_coverage_end]
    active = universe.active.astype(bool)
    bars_per_day = max(1, int(round(24 * 60 / TF_MINUTES[cfg.data_crypto_interval])))
    if args.min_trailing_dollar_volume > 0.0:
        from scripts.validate_funding_carry import causal_trailing_dollar_volume_mask
        active = causal_trailing_dollar_volume_mask(
            universe,
            active,
            bars_per_day=bars_per_day,
            lookback_days=args.liquidity_lookback_days,
            min_dollar_volume=args.min_trailing_dollar_volume,
        )
    features, ages = build_ml_alpha_features(universe)
    if args.use_funding_features:
        if funding_rates is None:
            raise ValueError("--use-funding-features requires --use-funding")
        features = np.concatenate([
            features, build_funding_features(funding_rates, active, bars_per_day=bars_per_day)
        ], axis=2)
    if args.use_positioning_features:
        from marketzero.futures_metrics import build_positioning_features, load_futures_metrics_panel
        metrics_panel = load_futures_metrics_panel(
            list(universe.symbols), universe.dates, cfg.data_crypto_interval,
            start, str(universe.dates[-1].date()),
            cache_dir=args.positioning_cache_dir,
            use_proxy=cfg.data_crypto_use_proxy,
            cache_only=args.cache_only,
        )
        features = np.concatenate([
            features,
            build_positioning_features(metrics_panel, active, bars_per_day=bars_per_day),
        ], axis=2)
    if args.label_funding and funding_rates is None:
        raise ValueError("--label-funding requires --use-funding")
    labels, label_valid = forward_residual_returns(
        universe, horizon=args.label_horizon,
        funding_rates=funding_rates if args.label_funding else None,
    )
    print(f"ML alpha universe {universe.n_assets}x{universe.n_bars}, features={features.shape[2]}")

    purge = max(args.purge_bars, args.label_horizon)
    folds: list[dict] = []
    all_oos: list[np.ndarray] = []
    all_beta: list[np.ndarray] = []
    for fold, train_end in enumerate(range(
        args.train_bars,
        universe.n_bars - purge - args.test_bars + 1,
        args.step_bars,
    )):
        if fold >= args.max_folds:
            break
        train_start = max(0, train_end - args.train_bars)
        test_start = train_end + purge
        test_end = test_start + args.test_bars
        X, y, row_times = collect_ml_rows(
            features, labels, label_valid, ages, train_start, train_end,
            warmup_bars=args.warmup_bars,
            label_horizon=args.label_horizon,
            return_times=True,
        )
        if args.model == "torch_mlp":
            model = fit_torch_mlp_alpha(
                X, y, seed=cfg.train_seed + fold,
                max_epochs=args.max_iter, device=args.torch_device,
                row_times=row_times, label_horizon=args.label_horizon,
            )
        else:
            model = fit_ml_alpha(X, y, seed=cfg.train_seed + fold, max_iter=args.max_iter)
        signal = predict_masked_signal(
            model, features, ages, active,
            warmup_bars=args.warmup_bars,
            start=test_start,
            end=test_end,
        )
        signal = causal_smooth_masked_signal(signal, active, args.signal_smooth_span)
        if args.quantile is not None and args.hysteresis_exit is not None:
            weights = hysteresis_quantile_weights(
                signal, active,
                entry_quantile=args.quantile,
                exit_quantile=args.hysteresis_exit,
                max_weight=cfg.env_max_weight,
                max_gross=cfg.env_max_gross_leverage,
            )
        else:
            weights = masked_signal_weights(
                signal, active,
                max_weight=cfg.env_max_weight,
                max_gross=cfg.env_max_gross_leverage,
                quantile=args.quantile,
            )
        stats, oos_rets = evaluate_masked_weights(
            weights, universe, test_start, test_end,
            fee_rate=cfg.env_fee_rate,
            slippage_rate=cfg.env_slippage_rate,
            short_borrow_rate=0.0 if funding_rates is not None else cfg.env_short_borrow_rate,
            bars_per_year=cfg.data_bars_per_year,
            rebalance_band=cfg.env_rebalance_band,
            rebalance_every=args.rebalance_every,
            funding_rates=funding_rates,
            return_rewards=True,
        )
        gross_stats, _ = evaluate_masked_weights(
            weights, universe, test_start, test_end,
            fee_rate=0.0,
            slippage_rate=0.0,
            short_borrow_rate=0.0,
            bars_per_year=cfg.data_bars_per_year,
            rebalance_band=cfg.env_rebalance_band,
            rebalance_every=args.rebalance_every,
            return_rewards=True,
        )
        beta_rets = universe.close_to_close_ret[test_start + 1:test_end]
        # Constituency must be known at the decision bar, not after the return.
        # Equal-weight portfolio performance is log(1 + mean(simple returns)),
        # not the mean of asset log returns.
        beta_active = active[test_start:test_end - 1]
        beta_bar = []
        for r, a in zip(beta_rets, beta_active):
            if a.any():
                simple_mean = float(np.expm1(r[a]).mean())
                beta_bar.append(float(np.log1p(simple_mean)))
            else:
                beta_bar.append(0.0)
        beta_arr = np.asarray(beta_bar, dtype=np.float64)
        beta_stats = M.summary(beta_arr, periods=cfg.data_bars_per_year)
        valid = np.isfinite(oos_rets) & np.isfinite(beta_arr)
        var_beta = float(np.var(beta_arr[valid])) if valid.any() else 0.0
        alpha_beta = float(np.cov(oos_rets[valid], beta_arr[valid])[0, 1] / var_beta) if var_beta > 1e-12 else 0.0
        folds.append({
            "fold": fold,
            "train_rows": int(len(X)),
            "test_start": int(test_start),
            "test_end": int(test_end),
            "test_dates": [str(universe.dates[test_start]), str(universe.dates[test_end - 1])],
            "stats": stats,
            "gross_stats": gross_stats,
            "beta_stats": beta_stats,
            "alpha_beta": alpha_beta,
        })
        if args.save_weights_dir:
            diag_dir = Path(args.save_weights_dir)
            diag_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                diag_dir / f"fold_{fold}.npz",
                weights=weights[test_start:test_end],
                signal=signal[test_start:test_end],
                active=active[test_start:test_end],
                returns=universe.close_to_close_ret[test_start:test_end],
                dates=np.array([str(x) for x in universe.dates[test_start:test_end]]),
                symbols=np.asarray(universe.symbols),
                test_start=np.array([test_start], dtype=np.int64),
            )
        all_oos.append(oos_rets)
        all_beta.append(beta_arr)
        print(
            f"fold {fold}: ret={stats['total_return']:+.1%} SR={stats['sharpe']:+.2f} "
            f"beta={beta_stats['total_return']:+.1%}/SR{beta_stats['sharpe']:+.2f} "
            f"dd={stats['max_drawdown']:.1%} rows={len(X)}"
        )

    if not folds:
        raise ValueError("no walk-forward folds fit inside the universe")
    positive_frac = float(np.mean([f["stats"]["total_return"] > 0.0 for f in folds]))
    median_fold_sr = float(np.median([f["stats"]["sharpe"] for f in folds]))
    mean_fold_ret = float(np.mean([f["stats"]["total_return"] for f in folds]))
    oos = np.concatenate(all_oos)
    oos_stats = M.summary(oos, periods=cfg.data_bars_per_year)
    dsr = deflated_sharpe(oos, n_trials=max(1, int(args.oos_trials)), periods=cfg.data_bars_per_year)
    beta_concat = np.concatenate(all_beta)
    beta_stats = M.summary(beta_concat, periods=cfg.data_bars_per_year)
    process_passed = bool(
        len(folds) >= 4
        and positive_frac >= 0.60
        and median_fold_sr > 0.0
        and mean_fold_ret > 0.0
        and oos_stats["sharpe"] > beta_stats["sharpe"]
        and dsr.get("dsr", 0.0) >= 0.95
    )
    payload = {
        "config": args.config,
        "train_bars": args.train_bars,
        "test_bars": args.test_bars,
        "step_bars": args.step_bars,
        "purge_bars": max(args.purge_bars, args.label_horizon),
        "requested_purge_bars": args.purge_bars,
        "max_iter": args.max_iter,
        "model": args.model,
        "torch_device": args.torch_device,
        "warmup_bars": args.warmup_bars,
        "signal_smooth_span": args.signal_smooth_span,
        "label_horizon": args.label_horizon,
        "rebalance_every": args.rebalance_every,
        "oos_trials": max(1, int(args.oos_trials)),
        "symbols": args.symbols.split(",") if args.symbols else None,
        "futures": bool(args.futures),
        "use_funding": bool(args.use_funding),
        "use_funding_features": bool(args.use_funding_features),
        "funding_coverage_end": None if funding_coverage_end is None else str(universe.dates[funding_coverage_end - 1]),
        "quantile": args.quantile,
        "hysteresis_exit": args.hysteresis_exit,
        "oos_stats": oos_stats,
        "dsr": dsr,
        "positive_fold_fraction": positive_frac,
        "median_fold_sharpe": median_fold_sr,
        "mean_fold_return": mean_fold_ret,
        "beta_stats": beta_stats,
        "process_validation_passed": process_passed,
        "folds": folds,
        "caveat": "walk-forward diagnostic; not yet a nested promotion gate or full execution-realistic evaluation",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"ML alpha OOS ret={oos_stats['total_return']:+.2%} SR={oos_stats['sharpe']:+.2f} "
        f"positive_folds={positive_frac:.0%} beta_SR={beta_stats['sharpe']:+.2f} "
        f"DSR={dsr.get('dsr', 0.0):.3f} PASS={process_passed}"
    )
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
