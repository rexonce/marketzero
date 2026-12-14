"""Walk-forward process test for symbolic alpha discovery.

Re-runs AlphaSearch strictly on causal prefixes, freezes each resulting pool, then
measures the production LS sleeve on the next unseen segment. This evaluates the
*discovery process* the way it would be redeployed through time, rather than the
in-sample usefulness of one static pool.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero import metrics as M
from marketzero.alpha_search import AlphaSearchEngine, SearchConfig
from marketzero.config import Config
from marketzero.equities import DEFAULT_US_UNIVERSE, load_equity_universe
from marketzero.dsr import deflated_sharpe
from marketzero.meta_portfolio import build_action_book, compute_meta_features
from run_super_equities import _eval_static_action, _slice_universe


def _load_universe(cfg: Config, cache_only: bool):
    if cfg.data_asset_class == "crypto":
        from marketzero.crypto_universe import DEFAULT_CRYPTO_UNIVERSE, load_crypto_universe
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/super_crypto_4h.yaml")
    ap.add_argument("--train-bars", type=int, default=4000)
    ap.add_argument("--test-bars", type=int, default=1000)
    ap.add_argument("--step-bars", type=int, default=1000)
    ap.add_argument("--purge-bars", type=int, default=10)
    ap.add_argument("--max-folds", type=int, default=4)
    ap.add_argument("--alpha-pop", type=int, default=48)
    ap.add_argument("--alpha-gens", type=int, default=16)
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--out", default="results/walkforward_alpha.json")
    ap.add_argument("--oos-trials", type=int, default=1,
                    help="number of pre-registered process variants selected among using this OOS result")
    args = ap.parse_args()

    if args.step_bars < args.test_bars:
        raise ValueError("step_bars must be >= test_bars so concatenated out-of-sample folds never overlap")
    cfg = Config.from_yaml(args.config)
    universe = _load_universe(cfg, cache_only=args.cache_only)
    print(f"universe {universe.n_assets} assets x {universe.n_bars} bars")

    folds = []
    all_oos = []
    all_mkt = []
    for fold, train_end in enumerate(range(
        args.train_bars,
        universe.n_bars - args.purge_bars - args.test_bars + 1,
        args.step_bars,
    )):
        if fold >= args.max_folds:
            break
        test_start = train_end + args.purge_bars
        test_end = test_start + args.test_bars
        print(f"\n[fold {fold}] search <={train_end} ({universe.dates[train_end - 1]}), "
              f"test [{test_start},{test_end}) {universe.dates[test_start]} -> {universe.dates[test_end - 1]}")

        scfg = SearchConfig(
            population_size=args.alpha_pop,
            generations=args.alpha_gens,
            pool_size=6,
            max_corr=0.55,
            w_turnover=2.0,
            fitness_folds=3,
            seed=cfg.train_seed,
            execution=cfg.env_execution,
            warmup_bars=min(60, train_end // 4),
            train_frac=0.75,
            purge_bars=5,
            fee_rate=cfg.env_fee_rate,
            slippage_rate=cfg.env_slippage_rate,
            long_only=cfg.env_long_only,
            bars_per_year=cfg.data_bars_per_year,
            short_borrow_rate=cfg.env_short_borrow_rate,
            signal_smooth_span=cfg.env_book_smooth_span,
            rebalance_band=cfg.env_rebalance_band,
        )
        pool = AlphaSearchEngine(scfg).run(_slice_universe(universe, train_end))
        book = build_action_book(
            universe, pool,
            long_only=cfg.env_long_only,
            max_weight=cfg.env_max_weight,
            max_gross_leverage=cfg.env_max_gross_leverage,
            smooth_span=cfg.env_book_smooth_span,
            bars_per_day=max(1, round(cfg.data_bars_per_year / 365)),
        )
        cfg.env_n_actions = book.n_actions
        meta_feats, _ = compute_meta_features(universe, book, execution=cfg.env_execution)
        action = list(book.action_names).index("LS_FULL") if "LS_FULL" in book.action_names else list(book.action_names).index("LONG_ALPHA_FULL")
        res = _eval_static_action(meta_feats, universe, book, cfg, test_start, test_end, action, apply_vol_target=False)

        ret_src = universe.close_to_close_ret if cfg.env_execution == "close" else universe.open_to_open_ret
        offset = 1 if cfg.env_execution == "close" else 2
        mkt_simple = np.expm1(ret_src[test_start + offset:test_start + offset + len(res["rewards"])]).mean(axis=1)
        mkt = np.log1p(mkt_simple)
        fold_rec = {
            "fold": fold,
            "train_end": int(train_end),
            "test_start": int(test_start),
            "test_end": int(test_end),
            "test_dates": [str(universe.dates[test_start]), str(universe.dates[test_end - 1])],
            "stats": res["stats"],
            "market_stats": M.summary(mkt, periods=cfg.data_bars_per_year),
            "validation_passed": bool(pool.metadata.get("validation_passed")),
            "n_evaluated": int(pool.metadata.get("n_evaluated", 0)),
            "n_validation_screened": int(pool.metadata.get("n_validation_screened", 0)),
            "n_validation_survivors": int(pool.metadata.get("n_validation_survivors", 0)),
            "pool_val_metrics": pool.val_metrics.to_dict() if pool.val_metrics else None,
            "factors": [
                {"formula": f.formula, "weight": f.weight,
                 "train_metrics": f.train_metrics.to_dict(), "val_metrics": f.val_metrics.to_dict()}
                for f in pool.factors
            ],
        }
        folds.append(fold_rec)
        all_oos.append(res["rewards"])
        all_mkt.append(mkt)
        print(f"  OOS ret={res['stats']['total_return']:+.2%} SR={res['stats']['sharpe']:+.2f} "
              f"val_pass={fold_rec['validation_passed']} survivors={len(pool)}")

    if not folds:
        raise ValueError("no walk-forward folds fit inside the universe")
    oos = np.concatenate(all_oos)
    mkt = np.concatenate(all_mkt)
    n_trials = max(1, int(args.oos_trials))
    n_search_evaluated = int(sum(f["n_evaluated"] for f in folds))
    dsr = deflated_sharpe(oos, n_trials=n_trials, periods=cfg.data_bars_per_year)
    positive_frac = float(np.mean([f["stats"]["total_return"] > 0.0 for f in folds]))
    process_passed = bool(
        len(folds) >= 4
        and positive_frac >= 0.60
        and dsr.get("dsr", 0.0) >= 0.95
        and M.summary(oos, periods=cfg.data_bars_per_year)["sharpe"] > 0.0
    )
    summary = {
        "config": args.config,
        "train_bars": args.train_bars,
        "test_bars": args.test_bars,
        "step_bars": args.step_bars,
        "purge_bars": args.purge_bars,
        "n_folds": len(folds),
        "n_trials": n_trials,
        "n_search_evaluated": n_search_evaluated,
        "oos_stats": M.summary(oos, periods=cfg.data_bars_per_year),
        "market_stats": M.summary(mkt, periods=cfg.data_bars_per_year),
        "positive_fold_fraction": positive_frac,
        "dsr": dsr,
        "process_validation_passed": process_passed,
        "folds": folds,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nconcatenated OOS ret={summary['oos_stats']['total_return']:+.2%} "
          f"SR={summary['oos_stats']['sharpe']:+.2f} positive_folds={summary['positive_fold_fraction']:.0%} "
          f"DSR={dsr.get('dsr', 0.0):.3f} PASS={process_passed}")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
