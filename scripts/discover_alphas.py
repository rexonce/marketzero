"""Phase 3 CLI: Discover novel cross-sectional equity alpha factors with purged OOS validation.

Usage:
    python scripts/discover_alphas.py --config configs/equities_us.yaml
    python scripts/discover_alphas.py --synthetic --generations 6 --pop 24
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.alpha_search import (
    AlphaSearchEngine,
    SearchConfig,
    augment_equity_features,
)
from marketzero.config import Config
from marketzero.equities import (
    DEFAULT_US_UNIVERSE,
    PanelFeatureScaler,
    load_equity_universe,
)
from marketzero.portfolio_env import PortfolioEnv


def main() -> None:
    ap = argparse.ArgumentParser(description="MarketZero Phase 3: Automated Novel Alpha Discovery")
    ap.add_argument("--config", default="configs/equities_us.yaml")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic multi-stock data")
    ap.add_argument("--pop", type=int, default=32, help="evolutionary population size")
    ap.add_argument("--generations", type=int, default=8, help="number of generations")
    ap.add_argument("--pool-size", type=int, default=6, help="max diverse factors in AlphaPool")
    ap.add_argument("--max-corr", type=float, default=0.55, help="max pairwise train correlation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--w-turnover", type=float, default=0.25, help="fitness penalty on turnover")
    ap.add_argument("--w-corr", type=float, default=1.0, help="fitness penalty on pool correlation")
    ap.add_argument("--out", default="", help="optional path to save discovered AlphaPool JSON")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        alt = Config().resolved_path(args.config)
        if alt.exists():
            cfg_path = alt
        else:
            raise FileNotFoundError(f"config file not found: {args.config}")
    cfg = Config.from_yaml(cfg_path)
    symbols = list(cfg.data_universe) if cfg.data_universe else list(DEFAULT_US_UNIVERSE)
    universe = load_equity_universe(
        symbols=symbols,
        start=cfg.data_start,
        cache_dir=cfg.resolved_path(cfg.data_equities_cache_dir),
        force_synthetic=args.synthetic or cfg.data_force_synthetic,
        synthetic_days=cfg.data_synthetic_days,
        synthetic_seed=cfg.data_synthetic_seed,
    )
    print(f"Universe: {universe.n_assets} tickers x {universe.n_bars} bars ({universe.source})")

    scfg = SearchConfig(
        population_size=args.pop,
        generations=args.generations,
        pool_size=args.pool_size,
        max_corr=args.max_corr,
        w_corr_penalty=args.w_corr,
        w_turnover=args.w_turnover,
        seed=args.seed,
        execution=cfg.env_execution,
        fee_rate=cfg.env_fee_rate,
        slippage_rate=cfg.env_slippage_rate,
        long_only=cfg.env_long_only,
        bars_per_year=cfg.data_bars_per_year,
    )
    pool = AlphaSearchEngine(scfg).run(universe)

    meta = pool.metadata
    print(
        f"Evaluated {meta['n_evaluated']} unique formulas | "
        f"train={meta['train_range']} | purge={meta['purge_bars']} | val={meta['val_range']}"
    )
    print("\nDiscovered AlphaPool:")
    for idx, f in enumerate(pool.factors):
        print(
            f"  [{idx}] w={f.weight:0.3f} | "
            f"train(IC={f.train_metrics.ic_mean:+.4f}, SR={f.train_metrics.net_sharpe:+.2f}) | "
            f"OOS(IC={f.val_metrics.ic_mean:+.4f}, SR={f.val_metrics.net_sharpe:+.2f}, "
            f"TO={f.val_metrics.turnover:.2f}) | {f.formula}"
        )

    if pool.train_metrics and pool.val_metrics:
        print(
            f"\nComposite Pool -> "
            f"train(IC={pool.train_metrics.ic_mean:+.4f}, SR={pool.train_metrics.net_sharpe:+.2f}) | "
            f"OOS(IC={pool.val_metrics.ic_mean:+.4f}, SR={pool.val_metrics.net_sharpe:+.2f}, "
            f"ret={pool.val_metrics.total_return:+.2%})"
        )

    # Verify seamless wiring into PortfolioEnv
    feats, names = augment_equity_features(universe, pool, feat_window=cfg.feat_window)
    train_end = meta["train_range"][1]
    scaler = PanelFeatureScaler().fit(feats[:train_end])
    env = PortfolioEnv(
        scaler.transform(feats),
        universe.close_to_close_ret,
        open_to_open_ret=universe.open_to_open_ret,
        open_to_close_ret=universe.open_to_close_ret,
        dates=universe.dates,
        symbols=universe.symbols,
        execution=cfg.env_execution,
        fee_rate=cfg.env_fee_rate,
        slippage_rate=cfg.env_slippage_rate,
        long_only=cfg.env_long_only,
        market_neutral=cfg.env_market_neutral,
        max_weight=cfg.env_max_weight,
        max_gross_leverage=cfg.env_max_gross_leverage,
        bars_per_year=cfg.data_bars_per_year,
    )
    obs = env.reset(start=meta["val_range"][0], episode_len=20)
    print(f"PortfolioEnv augmented features: {len(names)} per asset -> obs_dim={obs.shape[0]}")

    if args.out:
        out_p = pool.save_json(cfg.resolved_path(args.out))
        print(f"Saved AlphaPool to {out_p}")


if __name__ == "__main__":
    main()
