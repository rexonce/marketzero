"""Walk-forward evaluation of the fast contextual ridge meta-policy.

This is a lower-cost diagnostic for the Level-2 meta-portfolio thesis: can
causal market/sleeve state predict which action book stance will be profitable
after realistic turnover and borrow costs? It does not use future information;
every fold is fitted only on rewards realized before that fold's test window.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero import metrics as M
from marketzero.alpha_search import AlphaPool
from marketzero.config import Config
from marketzero.crypto_universe import DEFAULT_CRYPTO_UNIVERSE, load_crypto_universe
from marketzero.dsr import deflated_sharpe
from marketzero.equities import DEFAULT_US_UNIVERSE, load_equity_universe
from marketzero.meta_portfolio import build_action_book, compute_meta_features
from marketzero.meta_policy import (
    collect_behavior_rows,
    evaluate_contextual_policy,
    fit_contextual_histgb,
    fit_contextual_ridge,
)
from run_super_equities import _eval_static_action, _slice_universe


def _load_universe(cfg: Config, cache_only: bool):
    if cfg.data_asset_class == "crypto":
        symbols = list(cfg.data_universe) if cfg.data_universe else list(DEFAULT_CRYPTO_UNIVERSE)
        return load_crypto_universe(
            symbols=symbols,
            interval=cfg.data_crypto_interval,
            start=cfg.data_start,
            cache_dir=cfg.resolved_path(cfg.data_crypto_cache_dir),
            use_proxy=cfg.data_crypto_use_proxy,
            cache_only=cache_only,
            progress=True,
        )
    symbols = list(cfg.data_universe) if cfg.data_universe else list(DEFAULT_US_UNIVERSE)
    return load_equity_universe(
        symbols=symbols,
        start=cfg.data_start,
        cache_dir=cfg.resolved_path(cfg.data_equities_cache_dir),
        progress=True,
    )


def _alpha_pool_contamination_cutoff(pool: AlphaPool) -> int:
    """Last full-universe bar needed to realize a prefit pool's training labels.

    Alpha-search ranges index decision/signal bars. A close-execution signal at
    the final range bar still consumes the next close-to-close outcome; next-open
    consumes two bars. Walk-forward test rows before this cutoff are therefore
    not out of sample because the fixed symbolic factors/weights were selected
    using information only realized then.
    """
    meta = dict(pool.metadata or {})
    val_range = meta.get("val_range")
    train_range = meta.get("train_range")
    offset = 1 if meta.get("execution") == "close" else 2
    if val_range and len(val_range) >= 2:
        return int(val_range[1]) - 1 + offset
    if train_range and len(train_range) >= 2:
        return int(train_range[1]) - 1 + offset
    raise ValueError(
        "prefit alpha pools need metadata train_range/val_range; "
        "otherwise walk-forward folds cannot be certified out-of-sample"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/super_crypto_4h.yaml")
    ap.add_argument("--alpha-pool", default=None,
                    help="optional validated AlphaPool JSON; default empty pool isolates regime control")
    ap.add_argument("--train-bars", type=int, default=4000)
    ap.add_argument("--test-bars", type=int, default=1000)
    ap.add_argument("--step-bars", type=int, default=1000)
    ap.add_argument("--purge-bars", type=int, default=10)
    ap.add_argument("--max-folds", type=int, default=8)
    ap.add_argument("--ridge-alpha", type=float, default=100.0)
    ap.add_argument("--model", choices=["ridge", "histgb"], default="ridge")
    ap.add_argument("--gb-max-iter", type=int, default=120)
    ap.add_argument("--gb-learning-rate", type=float, default=0.08)
    ap.add_argument("--random-action-prob", type=float, default=0.20)
    ap.add_argument("--value-horizon", type=int, default=1,
                    help="bars of fixed-stance reward used for action-value training")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--point-in-time", action="store_true",
                    help="crypto only: use listing/suspension masks and masked baseline stance book")
    ap.add_argument("--oos-trials", type=int, default=1)
    ap.add_argument("--out", default="results/walkforward_meta_policy.json")
    args = ap.parse_args()

    if args.step_bars < args.test_bars:
        raise ValueError("step_bars must be >= test_bars so concatenated out-of-sample folds never overlap")

    cfg = Config.from_yaml(args.config)
    use_pit = bool(args.point_in_time and cfg.data_asset_class == "crypto")
    if use_pit:
        from marketzero.pit_crypto import (
            build_point_in_time_baseline_book,
            load_point_in_time_crypto_universe,
        )
        # Use the canonical point-in-time list rather than the static config list:
        # including delisted/suspended symbols is the purpose of this mode.
        universe = load_point_in_time_crypto_universe(
            symbols=None,
            interval=cfg.data_crypto_interval,
            start=cfg.data_start,
            cache_dir=cfg.resolved_path(cfg.data_crypto_cache_dir),
            use_proxy=cfg.data_crypto_use_proxy,
            cache_only=args.cache_only,
            progress=True,
        )
        if args.alpha_pool:
            raise ValueError("point-in-time masked alpha pools are not yet implemented; use empty pool")
        pool = AlphaPool()
        book = build_point_in_time_baseline_book(
            universe,
            max_weight=cfg.env_max_weight,
            max_gross_leverage=cfg.env_max_gross_leverage,
            bars_per_day=max(1, round(cfg.data_bars_per_year / 365)),
        )
    else:
        universe = _load_universe(cfg, cache_only=args.cache_only)
        if args.alpha_pool:
            pool = AlphaPool.load_json(args.alpha_pool)
        else:
            pool = AlphaPool()
        book = build_action_book(
            universe, pool,
            long_only=cfg.env_long_only,
            max_weight=cfg.env_max_weight,
            max_gross_leverage=cfg.env_max_gross_leverage,
            smooth_span=cfg.env_book_smooth_span,
            bars_per_day=max(1, round(cfg.data_bars_per_year / 365)),
        )
    cfg.env_n_actions = book.n_actions
    meta, feature_names = compute_meta_features(universe, book, execution=cfg.env_execution)
    print(f"universe {universe.n_assets}x{universe.n_bars}; actions={list(book.action_names)}")

    env_kwargs = dict(
        execution=cfg.env_execution,
        fee_rate=cfg.env_fee_rate,
        slippage_rate=cfg.env_slippage_rate,
        short_borrow_rate=cfg.env_short_borrow_rate,
        bars_per_year=cfg.data_bars_per_year,
        obs_window=cfg.obs_window,
        rebalance_band=cfg.env_rebalance_band,
    )
    action_idx = {name: i for i, name in enumerate(book.action_names)}
    beta_action = action_idx.get("MARKET_BETA", 0)

    alpha_cutoff = _alpha_pool_contamination_cutoff(pool) if args.alpha_pool else None

    folds: list[dict] = []
    all_oos: list[np.ndarray] = []
    all_beta: list[np.ndarray] = []
    for fold, train_end in enumerate(range(
        args.train_bars,
        universe.n_bars - args.purge_bars - args.test_bars + 1,
        args.step_bars,
    )):
        if fold >= args.max_folds:
            break
        train_start = max(0, train_end - args.train_bars)
        test_start = train_end + args.purge_bars
        test_end = test_start + args.test_bars
        if alpha_cutoff is not None and test_start <= alpha_cutoff:
            raise ValueError(
                "prefit alpha pool overlaps this walk-forward test fold "
                f"(test_start={test_start}, alpha_fit_cutoff={alpha_cutoff}); "
                "use a pool fitted strictly before the test window or refit inside each fold"
            )
        rows, cf = collect_behavior_rows(
            meta, universe, book,
            start=train_start,
            end=train_end,
            seed=cfg.train_seed + fold,
            random_action_prob=args.random_action_prob,
            value_horizon=args.value_horizon,
            **env_kwargs,
        )
        if args.model == "histgb":
            policy = fit_contextual_histgb(
                rows, cf,
                n_bar_features=meta.shape[1],
                n_actions=book.n_actions,
                max_iter=args.gb_max_iter,
                learning_rate=args.gb_learning_rate,
                seed=cfg.train_seed + fold,
            )
        else:
            policy = fit_contextual_ridge(
                rows, cf,
                n_bar_features=meta.shape[1],
                n_actions=book.n_actions,
                ridge_alpha=args.ridge_alpha,
            )
        res = evaluate_contextual_policy(
            policy, meta, universe, book,
            start=test_start,
            end=test_end,
            **env_kwargs,
        )
        beta = _eval_static_action(
            meta, universe, book, cfg, test_start, test_end, beta_action, apply_vol_target=False,
        )
        stats = M.summary(res["rewards"], periods=cfg.data_bars_per_year)
        counts = {
            book.action_names[i]: int((res["actions"] == i).sum())
            for i in range(book.n_actions)
        }
        rec = {
            "fold": fold,
            "train_start": int(train_start),
            "train_end": int(train_end),
            "test_start": int(test_start),
            "test_end": int(test_end),
            "test_dates": [str(universe.dates[test_start]), str(universe.dates[test_end - 1])],
            "n_train_rows": int(len(rows)),
            "stats": stats,
            "beta_stats": beta["stats"],
            "mean_turnover": float(np.mean(res["turnovers"])),
            "action_counts": counts,
        }
        folds.append(rec)
        all_oos.append(res["rewards"])
        all_beta.append(beta["rewards"])
        print(
            f"fold {fold}: ret={stats['total_return']:+.1%} SR={stats['sharpe']:+.2f} "
            f"beta={beta['stats']['total_return']:+.1%}/SR{beta['stats']['sharpe']:+.2f} "
            f"dd={stats['max_drawdown']:.1%}"
        )

    if not folds:
        raise ValueError("no walk-forward folds fit inside the universe")
    oos = np.concatenate(all_oos)
    beta_rets = np.concatenate(all_beta)
    dsr = deflated_sharpe(oos, n_trials=max(1, int(args.oos_trials)), periods=cfg.data_bars_per_year)
    positive_frac = float(np.mean([f["stats"]["total_return"] > 0.0 for f in folds]))
    oos_stats = M.summary(oos, periods=cfg.data_bars_per_year)
    beta_stats = M.summary(beta_rets, periods=cfg.data_bars_per_year)
    process_passed = bool(
        len(folds) >= 4
        and positive_frac >= 0.60
        and dsr.get("dsr", 0.0) >= 0.95
        and oos_stats["sharpe"] > 0.0
        and oos_stats["sharpe"] > beta_stats["sharpe"]
        and oos_stats["max_drawdown"] <= 0.50
    )
    payload = {
        "config": args.config,
        "point_in_time": use_pit,
        "alpha_pool": args.alpha_pool,
        "alpha_fit_cutoff": alpha_cutoff,
        "train_bars": args.train_bars,
        "test_bars": args.test_bars,
        "step_bars": args.step_bars,
        "purge_bars": args.purge_bars,
        "model": args.model,
        "ridge_alpha": args.ridge_alpha,
        "gb_max_iter": args.gb_max_iter,
        "gb_learning_rate": args.gb_learning_rate,
        "random_action_prob": args.random_action_prob,
        "value_horizon": args.value_horizon,
        "feature_names": feature_names,
        "oos_stats": oos_stats,
        "beta_stats": beta_stats,
        "positive_fold_fraction": positive_frac,
        "dsr": dsr,
        "process_validation_passed": process_passed,
        "folds": folds,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"concatenated OOS ret={oos_stats['total_return']:+.2%} SR={oos_stats['sharpe']:+.2f} "
        f"beta_SR={beta_stats['sharpe']:+.2f} positive_folds={positive_frac:.0%} "
        f"DSR={dsr.get('dsr', 0.0):.3f} PASS={process_passed}"
    )
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
