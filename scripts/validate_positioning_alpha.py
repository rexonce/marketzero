"""Walk-forward validation of causal futures positioning/crowding hypotheses.

This is exploratory falsification, not a promotion gate. Positioning metrics are
lagged behind each decision close, futures funding is included in performance,
and the portfolio implementation matches the mechanical funding-carry baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero import metrics as M
from marketzero.config import Config
from marketzero.dsr import deflated_sharpe
from marketzero.futures_data import load_funding_panel, load_point_in_time_futures_universe
from marketzero.futures_metrics import (
    POSITIONING_FEATURE_NAMES,
    build_positioning_features,
    load_futures_metrics_panel,
)
from marketzero.intraday import TF_MINUTES
from marketzero.ml_alpha import (
    _masked_z,
    build_funding_features,
    causal_smooth_masked_signal,
    evaluate_masked_weights,
    hysteresis_quantile_weights,
    masked_signal_weights,
)
from scripts.validate_funding_carry import (
    causal_trailing_dollar_volume_mask,
    _truncate_to_funding_coverage,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/super_crypto_4h.yaml")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--symbols")
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--metrics-end", default=None)
    ap.add_argument("--metrics-cache-dir", default="data/futures_metrics")
    ap.add_argument("--train-bars", type=int, default=4000)
    ap.add_argument("--test-bars", type=int, default=1000)
    ap.add_argument("--step-bars", type=int, default=1000)
    ap.add_argument("--max-folds", type=int, default=8)
    ap.add_argument("--purge-bars", type=int, default=24)
    ap.add_argument("--smooth-span", type=float, default=1.0)
    ap.add_argument("--signal", default="crowd_fade",
                    choices=[
                        "crowd_fade", "crowd_top_count_fade", "crowd_top_size_fade",
                        "crowd_all_fade", "crowd_topcount_size_fade",
                        "crowd_topcount_all_fade", "crowd_topsize_all_fade",
                        "taker_fade", "oi_change3d", "crowd_carry",
                    ])
    ap.add_argument("--observation-lag-minutes", type=int, default=5,
                    help="required positioning-metric publication/execution buffer before close")
    ap.add_argument("--rebalance-every", type=int, default=48)
    ap.add_argument("--entry-quantile", type=float, default=0.25)
    ap.add_argument("--exit-quantile", type=float, default=0.45)
    ap.add_argument("--proportional", action="store_true")
    ap.add_argument("--cost-bps", type=float, default=None)
    ap.add_argument("--min-trailing-dollar-volume", type=float, default=0.0)
    ap.add_argument("--liquidity-lookback-days", type=int, default=30)
    ap.add_argument("--oos-trials", type=int, default=20)
    ap.add_argument("--min-signal-bar-coverage", type=float, default=0.8,
                    help="required fraction of scheduled rebalance bars with at least four finite positioning signals")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.step_bars < args.test_bars:
        raise ValueError("step_bars must be >= test_bars so concatenated out-of-sample folds never overlap")
    if args.observation_lag_minutes < 1:
        raise ValueError("observation_lag_minutes must be positive so close-time metrics are never used")

    cfg = Config.from_yaml(args.config)
    symbols = args.symbols.split(",") if args.symbols else None
    interval = cfg.data_crypto_interval
    universe = load_point_in_time_futures_universe(
        symbols=symbols,
        interval=interval,
        start=args.start,
        cache_dir=cfg.resolved_path("data/futures_um"),
        use_proxy=cfg.data_crypto_use_proxy,
        cache_only=args.cache_only,
    )
    funding_rates, coverage_ms = load_funding_panel(
        list(universe.symbols), universe.dates, interval,
        start=args.start,
        cache_dir=cfg.resolved_path("data/futures_funding"),
        use_proxy=cfg.data_crypto_use_proxy,
        cache_only=args.cache_only,
        return_coverage=True,
    )
    if not np.any(coverage_ms):
        raise ValueError("no archived funding coverage is available")
    universe, funding_rates, coverage_end = _truncate_to_funding_coverage(
        universe, funding_rates, coverage_ms, interval
    )
    metrics_end = args.metrics_end
    if metrics_end is None:
        metrics_end = str(universe.dates[-1].date())
    metrics_panel = load_futures_metrics_panel(
        list(universe.symbols), universe.dates, interval,
        args.start, metrics_end,
        cache_dir=args.metrics_cache_dir,
        use_proxy=cfg.data_crypto_use_proxy,
        cache_only=args.cache_only,
        observation_lag_minutes=args.observation_lag_minutes,
    )

    bars_per_day = max(1, int(round(24 * 60 / TF_MINUTES[interval])))
    active = causal_trailing_dollar_volume_mask(
        universe,
        universe.active.astype(bool),
        bars_per_day=bars_per_day,
        lookback_days=args.liquidity_lookback_days,
        min_dollar_volume=args.min_trailing_dollar_volume,
    )
    feats = build_positioning_features(
        metrics_panel, active, bars_per_day=bars_per_day,
    )
    feature_idx = {name: i for i, name in enumerate(POSITIONING_FEATURE_NAMES)}
    def pair_signal(a: str, b: str) -> np.ndarray:
        parts = np.stack([
            feats[:, :, feature_idx[a]].astype(np.float64),
            feats[:, :, feature_idx[b]].astype(np.float64),
        ], axis=2)
        count = np.isfinite(parts).sum(axis=2)
        mean = np.where(count > 0, np.where(np.isfinite(parts), parts, 0.0).sum(axis=2) / np.maximum(count, 1), np.nan)
        valid = active & np.isfinite(mean)
        return _masked_z(np.where(valid, mean, 0.0), valid)

    if args.signal == "crowd_fade":
        signal = -feats[:, :, feature_idx["crowd_composite_z"]].astype(np.float64)
    elif args.signal == "crowd_topcount_size_fade":
        signal = -pair_signal("crowd_toptrader_count_z", "crowd_toptrader_size_z")
    elif args.signal == "crowd_topcount_all_fade":
        signal = -pair_signal("crowd_toptrader_count_z", "crowd_all_count_z")
    elif args.signal == "crowd_topsize_all_fade":
        signal = -pair_signal("crowd_toptrader_size_z", "crowd_all_count_z")
    elif args.signal == "crowd_top_count_fade":
        signal = -feats[:, :, feature_idx["crowd_toptrader_count_z"]].astype(np.float64)
    elif args.signal == "crowd_top_size_fade":
        signal = -feats[:, :, feature_idx["crowd_toptrader_size_z"]].astype(np.float64)
    elif args.signal == "crowd_all_fade":
        signal = -feats[:, :, feature_idx["crowd_all_count_z"]].astype(np.float64)
    elif args.signal == "taker_fade":
        signal = -feats[:, :, feature_idx["taker_flow_z"]].astype(np.float64)
    elif args.signal == "oi_change3d":
        signal = feats[:, :, feature_idx["oi_change_3d_z"]].astype(np.float64)
    else:
        funding_features = build_funding_features(
            funding_rates, active, bars_per_day=bars_per_day,
        )
        crowd = feats[:, :, feature_idx["crowd_composite_z"]].astype(np.float64)
        funding = funding_features[:, :, 2].astype(np.float64)
        raw = -(crowd + funding) / 2.0
        valid = active & np.isfinite(raw)
        signal = _masked_z(np.where(valid, raw, 0.0), valid)
    if args.smooth_span > 1.0:
        signal = causal_smooth_masked_signal(signal, active, args.smooth_span)
    if args.proportional:
        weights = masked_signal_weights(
            signal, active,
            max_weight=cfg.env_max_weight,
            max_gross=cfg.env_max_gross_leverage,
            quantile=None,
        )
    else:
        weights = hysteresis_quantile_weights(
            signal, active,
            entry_quantile=args.entry_quantile,
            exit_quantile=args.exit_quantile,
            max_weight=cfg.env_max_weight,
            max_gross=cfg.env_max_gross_leverage,
        )

    total_cost = cfg.env_fee_rate + cfg.env_slippage_rate
    if args.cost_bps is not None:
        total_cost = float(args.cost_bps) / 10_000.0
    folds = []
    all_oos = []
    all_beta = []
    signal_bar_coverage = []
    for fold, train_end in enumerate(range(
        args.train_bars,
        universe.n_bars - args.purge_bars - args.test_bars + 1,
        args.step_bars,
    )):
        if fold >= args.max_folds:
            break
        test_start = train_end + args.purge_bars
        test_end = test_start + args.test_bars
        eval_end_i = min(test_end - 1, weights.shape[0] - 1, universe.n_bars - 1)
        decision_idx = np.arange(test_start, eval_end_i, max(1, int(args.rebalance_every)))
        finite_signal = active[decision_idx] & np.isfinite(signal[decision_idx])
        bar_coverage = float(np.mean(finite_signal.sum(axis=1) >= 4))
        signal_bar_coverage.append(bar_coverage)
        if bar_coverage < float(args.min_signal_bar_coverage):
            raise ValueError(
                f"insufficient positioning signal coverage in fold {fold}: "
                f"{bar_coverage:.3f} < {float(args.min_signal_bar_coverage):.3f}; "
                "refusing to report cash/zero-weight returns as strategy performance"
            )
        common = dict(
            short_borrow_rate=0.0,
            bars_per_year=cfg.data_bars_per_year,
            rebalance_band=cfg.env_rebalance_band,
            rebalance_every=args.rebalance_every,
            return_rewards=True,
        )
        stats, rewards = evaluate_masked_weights(
            weights, universe, test_start, test_end,
            fee_rate=total_cost, slippage_rate=0.0,
            funding_rates=funding_rates, **common,
        )
        costless_total, _ = evaluate_masked_weights(
            weights, universe, test_start, test_end,
            fee_rate=0.0, slippage_rate=0.0,
            funding_rates=funding_rates, **common,
        )
        price_only, _ = evaluate_masked_weights(
            weights, universe, test_start, test_end,
            fee_rate=0.0, slippage_rate=0.0,
            funding_rates=None, **common,
        )
        funding_cash_only, _ = evaluate_masked_weights(
            weights, universe, test_start, test_end,
            fee_rate=0.0, slippage_rate=0.0,
            funding_rates=funding_rates, include_price=False, **common,
        )
        beta_rets = universe.close_to_close_ret[test_start + 1:test_end]
        beta_act = universe.active[test_start:test_end - 1].astype(bool)
        bench = []
        for k in range(len(beta_rets)):
            simple = np.expm1(beta_rets[k])
            act = beta_act[k]
            bench.append(float(np.mean(simple[act])) if np.any(act) else 0.0)
        bench_log = np.log1p(np.asarray(bench))
        alpha_beta = float(np.linalg.lstsq(
            np.c_[np.ones(len(bench_log)), bench_log], rewards, rcond=None
        )[0][1])
        folds.append({
            "fold": fold,
            "test_start": str(universe.dates[test_start]),
            "test_end": str(universe.dates[test_end - 1]),
            "stats": stats,
            "costless_total": costless_total,
            "price_only_costless": price_only,
            "funding_cash_only": funding_cash_only,
            "alpha_beta": alpha_beta,
        })
        all_oos.append(rewards)
        all_beta.append(bench_log)

    if not all_oos:
        raise ValueError("no validation folds")
    cat = np.concatenate(all_oos)
    beta_cat = np.concatenate(all_beta)
    total_beta = float(np.linalg.lstsq(
        np.c_[np.ones(len(beta_cat)), beta_cat], cat, rcond=None
    )[0][1])
    finite_metrics = np.isfinite(metrics_panel[:, :, 0]) & active
    payload = {
        "strategy": f"{args.signal} positioning/crowding signal, dollar-neutral hysteresis portfolio",
        "signal_kind": args.signal,
        "research_only": True,
        "validation_passed": False,
        "n_assets": universe.n_assets,
        "n_bars": universe.n_bars,
        "funding_coverage_end": None if coverage_end is None else str(universe.dates[coverage_end - 1]),
        "metrics_coverage_fraction_active": float((finite_metrics.sum() / max(1, active.sum()))),
        "mean_signal_bar_coverage": float(np.mean(signal_bar_coverage)),
        "min_signal_bar_coverage": float(args.min_signal_bar_coverage),
        "smooth_span": args.smooth_span,
        "rebalance_every": args.rebalance_every,
        "observation_lag_minutes": args.observation_lag_minutes,
        "entry_quantile": args.entry_quantile,
        "exit_quantile": args.exit_quantile,
        "cost_bps": total_cost * 10_000.0,
        "min_trailing_dollar_volume": float(args.min_trailing_dollar_volume),
        "liquidity_lookback_days": int(args.liquidity_lookback_days),
        "mean_eligible_assets": float(np.mean(active.sum(axis=1))),
        "oos_stats": M.summary(cat, periods=cfg.data_bars_per_year),
        "positive_fold_fraction": float(np.mean([x["stats"]["total_return"] > 0.0 for x in folds])),
        "alpha_beta": total_beta,
        "beta_adjusted_oos_stats": M.summary(cat - total_beta * beta_cat, periods=cfg.data_bars_per_year),
        "dsr": deflated_sharpe(cat, n_trials=args.oos_trials, periods=cfg.data_bars_per_year),
        "folds": folds,
    }
    text = json.dumps(payload, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(json.dumps({
        "net": payload["oos_stats"],
        "positive_folds": payload["positive_fold_fraction"],
        "alpha_beta": payload["alpha_beta"],
        "dsr": payload["dsr"],
        "metrics_coverage_fraction_active": payload["metrics_coverage_fraction_active"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
