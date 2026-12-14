"""Walk-forward validation of the mechanical funding-carry research hypothesis.

This is not a promotion gate and not a live-trading recommendation. It exists so
the funding-aware futures data stack has a simple, economically interpretable
baseline that does not depend on supervised ML training.
"""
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
from marketzero.equities import slice_equity_universe
from marketzero.futures_data import load_funding_panel, load_point_in_time_futures_universe
from marketzero.intraday import TF_MINUTES
from marketzero.ml_alpha import (
    build_funding_features,
    causal_smooth_masked_signal,
    evaluate_masked_weights,
    hysteresis_quantile_weights,
    masked_signal_weights,
)


def _truncate_to_funding_coverage(universe, funding_rates, coverage_ms, interval):
    close_times = universe.dates + pd.Timedelta(minutes=TF_MINUTES[interval])
    close_ms = (close_times.astype("int64") // 1_000_000).to_numpy()
    active = universe.active.astype(bool)
    first_uncovered = None
    for t in range(universe.n_bars):
        act = active[t]
        if np.any(act) and np.any(coverage_ms[act] < close_ms[t]):
            first_uncovered = t
            break
    if first_uncovered is None:
        return universe, funding_rates, None
    return (
        slice_equity_universe(universe, 0, first_uncovered),
        funding_rates[:first_uncovered],
        first_uncovered,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/super_crypto_4h.yaml")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--symbols")
    ap.add_argument("--train-bars", type=int, default=4000)
    ap.add_argument("--test-bars", type=int, default=1000)
    ap.add_argument("--step-bars", type=int, default=1000)
    ap.add_argument("--max-folds", type=int, default=8)
    ap.add_argument("--purge-bars", type=int, default=24)
    ap.add_argument("--smooth-span", type=float, default=1.0)
    ap.add_argument("--rebalance-every", type=int, default=48)
    ap.add_argument("--entry-quantile", type=float, default=0.25)
    ap.add_argument("--exit-quantile", type=float, default=0.45)
    ap.add_argument("--proportional", action="store_true")
    ap.add_argument("--cost-bps", type=float, default=None,
                    help="total per-turnover cost; default uses config fee+slippage")
    ap.add_argument("--oos-trials", type=int, default=20)
    ap.add_argument("--out")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    symbols = args.symbols.split(",") if args.symbols else None
    interval = cfg.data_crypto_interval
    universe = load_point_in_time_futures_universe(
        symbols=symbols,
        interval=interval,
        start=cfg.data_start,
        cache_dir=cfg.resolved_path("data/futures_um"),
        use_proxy=cfg.data_crypto_use_proxy,
        cache_only=args.cache_only,
    )
    funding_rates, coverage_ms = load_funding_panel(
        list(universe.symbols), universe.dates, interval,
        start=cfg.data_start,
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

    active = universe.active.astype(bool)
    bars_per_day = max(1, int(round(24 * 60 / TF_MINUTES[interval])))
    funding_features = build_funding_features(
        funding_rates, active, bars_per_day=bars_per_day
    )
    signal = -funding_features[:, :, 2]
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
    for fold, train_end in enumerate(range(
        args.train_bars,
        universe.n_bars - args.purge_bars - args.test_bars + 1,
        args.step_bars,
    )):
        if fold >= args.max_folds:
            break
        test_start = train_end + args.purge_bars
        test_end = test_start + args.test_bars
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
    payload = {
        "strategy": "lagged three-day funding carry, dollar-neutral hysteresis portfolio",
        "research_only": True,
        "validation_passed": False,
        "n_assets": universe.n_assets,
        "n_bars": universe.n_bars,
        "funding_coverage_end": None if coverage_end is None else str(universe.dates[coverage_end - 1]),
        "smooth_span": args.smooth_span,
        "rebalance_every": args.rebalance_every,
        "entry_quantile": args.entry_quantile,
        "exit_quantile": args.exit_quantile,
        "cost_bps": total_cost * 10_000.0,
        "oos_stats": M.summary(cat, periods=cfg.data_bars_per_year),
        "positive_fold_fraction": float(np.mean([x["stats"]["total_return"] > 0.0 for x in folds])),
        "alpha_beta": total_beta,
        "dsr": deflated_sharpe(cat, n_trials=args.oos_trials, periods=cfg.data_bars_per_year),
        "folds": folds,
    }
    text = json.dumps(payload, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(json.dumps({
        "net": payload["oos_stats"],
        "positive_folds": payload["positive_fold_fraction"],
        "alpha_beta": total_beta,
        "dsr": payload["dsr"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
