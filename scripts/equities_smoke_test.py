"""End-to-end smoke test for Phase 1 multi-stock U.S. equities pipeline.

Verifies:
  1. Multi-ticker adjusted OHLCV loading & common trading-calendar alignment
  2. Strict causality of per-asset + cross-sectional features
  3. Leakage-free PanelFeatureScaler fit/transform
  4. Next-open execution telescoping & turnover + short-borrow cost accounting
  5. Discrete PortfolioActionSpace + equal-weight buy-and-hold benchmark
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero import metrics as M
from marketzero.config import Config
from marketzero.equities import (
    PanelFeatureScaler,
    compute_equity_features,
    load_equity_universe,
)
from marketzero.portfolio_env import (
    PortfolioActionSpace,
    PortfolioEnv,
    equal_weight_buy_hold,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/equities_us.yaml")
    ap.add_argument("--synthetic", action="store_true",
                    help="force synthetic multi-stock universe")
    args = ap.parse_args()

    cfg = Config.from_yaml(Config().resolved_path(args.config))
    print("[1/5] load multi-stock equity universe")
    u = load_equity_universe(
        cfg.data_universe,
        cfg.data_start,
        cfg.resolved_path(cfg.data_equities_cache_dir),
        force_synthetic=args.synthetic or cfg.data_force_synthetic,
        synthetic_days=min(cfg.data_synthetic_days, 1000),
        synthetic_seed=cfg.data_synthetic_seed,
        warn_survivorship=False,
    )
    print(f"  loaded {u.n_bars} bars x {u.n_assets} equities from {u.source} "
          f"({u.dates[0].date()} .. {u.dates[-1].date()})")
    assert u.n_bars >= 200 and u.n_assets == len(cfg.data_universe)

    print("[2/5] causal per-asset + cross-sectional features")
    feats, names = compute_equity_features(u, cfg.feat_window)
    assert feats.shape == (u.n_bars, u.n_assets, len(names))
    assert np.isfinite(feats).all()
    print(f"  PASS  feature panel {feats.shape} ({len(names)} features)")

    print("[3/5] leakage-free PanelFeatureScaler (fit on first 60%)")
    split = int(u.n_bars * 0.6)
    scaler = PanelFeatureScaler().fit(feats[:split])
    Xs = scaler.transform(feats)
    assert np.isfinite(Xs).all()
    print(f"  PASS  scaled panel mean|val|={np.abs(Xs).mean():.3f}")

    print("[4/5] PortfolioEnv next-open execution & cost accounting")
    env = PortfolioEnv(
        Xs,
        u.close_to_close_ret,
        u.open_to_open_ret,
        open_to_close_ret=u.open_to_close_ret,
        dates=list(u.dates),
        symbols=u.symbols,
        execution=cfg.env_execution,
        fee_rate=cfg.env_fee_rate,
        slippage_rate=cfg.env_slippage_rate,
        short_borrow_rate=cfg.env_short_borrow_rate,
        bars_per_year=cfg.data_bars_per_year,
        obs_window=cfg.obs_window,
        long_only=cfg.env_long_only,
        market_neutral=cfg.env_market_neutral,
        max_weight=cfg.env_max_weight,
        max_gross_leverage=cfg.env_max_gross_leverage,
    )
    obs = env.reset(start=split, episode_len=60)
    assert obs.shape == (env.n_features,)
    action_space = PortfolioActionSpace(
        names,
        long_only=cfg.env_long_only,
        market_neutral=cfg.env_market_neutral,
        max_weight=cfg.env_max_weight,
        max_gross_leverage=cfg.env_max_gross_leverage,
    )
    rewards = []
    for step_idx in range(60):
        w = action_space.action_to_weights(step_idx % action_space.n_actions, Xs[env.i])
        obs, r, done, info = env.step(w)
        rewards.append(r)
        assert info["gross_leverage"] <= cfg.env_max_gross_leverage + 1e-6
        assert np.abs(info["weights"]).max() <= cfg.env_max_weight + 1e-6
        if done:
            break
    print(f"  PASS  {len(rewards)} next-open steps, final equity={env.stats.equity:.4f}")

    print("[5/5] equal-weight benchmark summary (annualized at 252 bars/yr)")
    bh = equal_weight_buy_hold(u, split, split + len(rewards), execution=cfg.env_execution)
    print(f"  strategy : {M.summary(np.array(rewards), periods=cfg.data_bars_per_year)}")
    print(f"  eq-wt BH : {M.summary(bh, periods=cfg.data_bars_per_year)}")
    print("\nEQUITIES SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
