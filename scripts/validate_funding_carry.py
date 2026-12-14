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
    _masked_z,
    active_age,
    build_funding_features,
    causal_smooth_masked_signal,
    evaluate_masked_weights,
    hysteresis_quantile_weights,
    masked_signal_weights,
)


def _trailing_return_z(
    universe,
    active: np.ndarray,
    window: int,
    z_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Cross-sectional z of trailing returns, optionally ranked only in `z_mask`.

    `active` proves continuous tradability across the return window. `z_mask`
    can be stricter (for example a current liquidity screen) without resetting
    that return-history warmup every time the screen flickers off and on.
    """
    window = max(1, int(window))
    active = active.astype(bool)
    age = active_age(active)
    valid = active & (age > window)
    trailing = pd.DataFrame(universe.close_to_close_ret).rolling(
        window, min_periods=window
    ).sum().to_numpy(dtype=np.float64)
    ranked = valid if z_mask is None else valid & z_mask.astype(bool)
    return _masked_z(np.where(valid, trailing, 0.0), ranked)


def _cross_sectional_residual_z(y: np.ndarray, x: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Causal per-bar cross-sectional residual of `y` on `x`, then z-scored."""
    out = np.full_like(y, np.nan, dtype=np.float64)
    for t in range(y.shape[0]):
        ok = active[t] & np.isfinite(y[t]) & np.isfinite(x[t])
        if ok.sum() < 4:
            continue
        xv = x[t, ok].astype(np.float64)
        yv = y[t, ok].astype(np.float64)
        xc = xv - xv.mean()
        den = float(np.dot(xc, xc))
        beta = 0.0 if den <= 1e-12 else float(np.dot(xc, yv - yv.mean()) / den)
        resid = yv - yv.mean() - beta * xc
        tmp = np.zeros(y.shape[1], dtype=np.float64)
        tmp[ok] = resid
        out[t] = _masked_z(tmp[None, :], ok[None, :])[0]
    return out


def causal_trailing_dollar_volume_mask(
    universe,
    active: np.ndarray,
    *,
    bars_per_day: int,
    lookback_days: int = 30,
    min_dollar_volume: float = 0.0,
) -> np.ndarray:
    """Causally mask assets below a trailing median dollar-volume threshold.

    The median at decision bar `t` is shifted one bar so the just-closed bar's
    volume is not required to make a same-close execution decision. `volume` is
    base-contract quantity, so `close * volume * bars_per_day` approximates
    traded dollar volume per day.
    """
    active = active.astype(bool)
    if min_dollar_volume <= 0.0:
        return active.copy()
    window = max(1, int(round(float(lookback_days) * int(bars_per_day))))
    min_periods = max(1, int(np.ceil(window * 2.0 / 3.0)))
    dollar_volume = universe.close * universe.volume * int(bars_per_day)
    trailing = pd.DataFrame(dollar_volume).rolling(
        window, min_periods=min_periods
    ).median().shift(1).to_numpy(dtype=np.float64)
    return active & (trailing >= float(min_dollar_volume))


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
    ap.add_argument("--start", default=None)
    ap.add_argument("--train-bars", type=int, default=4000)
    ap.add_argument("--test-bars", type=int, default=1000)
    ap.add_argument("--step-bars", type=int, default=1000)
    ap.add_argument("--max-folds", type=int, default=8)
    ap.add_argument("--purge-bars", type=int, default=24)
    ap.add_argument("--smooth-span", type=float, default=1.0)
    ap.add_argument("--signal", default="funding",
                    choices=["funding", "reversal3d", "momentum3d", "funding_residual_reversal3d"])
    ap.add_argument("--rebalance-every", type=int, default=48)
    ap.add_argument("--entry-quantile", type=float, default=0.25)
    ap.add_argument("--exit-quantile", type=float, default=0.45)
    ap.add_argument("--proportional", action="store_true")
    ap.add_argument("--cost-bps", type=float, default=None,
                    help="total per-turnover cost; default uses config fee+slippage")
    ap.add_argument("--min-trailing-dollar-volume", type=float, default=0.0,
                    help="optional causal trailing median daily dollar-volume floor")
    ap.add_argument("--liquidity-lookback-days", type=int, default=30)
    ap.add_argument("--oos-trials", type=int, default=20)
    ap.add_argument("--out")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    symbols = args.symbols.split(",") if args.symbols else None
    interval = cfg.data_crypto_interval
    universe = load_point_in_time_futures_universe(
        symbols=symbols,
        interval=interval,
        start=args.start or cfg.data_start,
        cache_dir=cfg.resolved_path("data/futures_um"),
        use_proxy=cfg.data_crypto_use_proxy,
        cache_only=args.cache_only,
    )
    funding_rates, coverage_ms = load_funding_panel(
        list(universe.symbols), universe.dates, interval,
        start=args.start or cfg.data_start,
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

    bars_per_day = max(1, int(round(24 * 60 / TF_MINUTES[interval])))
    active = causal_trailing_dollar_volume_mask(
        universe,
        universe.active.astype(bool),
        bars_per_day=bars_per_day,
        lookback_days=args.liquidity_lookback_days,
        min_dollar_volume=args.min_trailing_dollar_volume,
    )
    funding_features = build_funding_features(
        funding_rates, active, bars_per_day=bars_per_day
    )
    reversal_z = _trailing_return_z(
        universe, universe.active.astype(bool), 3 * bars_per_day, z_mask=active
    )
    if args.signal == "funding":
        signal = -funding_features[:, :, 2]
    elif args.signal == "reversal3d":
        signal = -reversal_z
    elif args.signal == "momentum3d":
        signal = reversal_z
    else:
        funding_level = funding_features[:, :, 2]
        resid_active = active & np.isfinite(funding_level) & np.isfinite(reversal_z)
        signal = -_cross_sectional_residual_z(funding_level, reversal_z, resid_active)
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
        funding_cash_net, _ = evaluate_masked_weights(
            weights, universe, test_start, test_end,
            fee_rate=total_cost, slippage_rate=0.0,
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
            "funding_cash_net": funding_cash_net,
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
        "strategy": f"{args.signal} cross-sectional signal, dollar-neutral hysteresis portfolio",
        "signal_kind": args.signal,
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
        "min_trailing_dollar_volume": float(args.min_trailing_dollar_volume),
        "liquidity_lookback_days": int(args.liquidity_lookback_days),
        "mean_eligible_assets": float(np.mean(active.sum(axis=1))),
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
