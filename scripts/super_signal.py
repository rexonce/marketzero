"""MarketZero Super-Equities Signal CLI: Daily Stock Market Intelligence Dashboard.

Loads one or more trained Level-2 Stochastic MuZero checkpoints + the Stage-1
AlphaPool, refreshes the U.S. equities data tail, runs Stochastic MCTS planning
at today's close, and prints:
  1) Recommended Portfolio Stance + MCTS visit confidence across all stances
  2) Stochastic World Model readout (predicted probabilities over the 8 learned
     exogenous market surprise codes + expected root value)
  3) Live market regime telemetry (breadth, dispersion, avg correlation, drawdown)
  4) Exact stock-by-stock target weights (both full book and long-only view)

Paper-research output only -- no live order execution exists in this repo.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.alpha_search import AlphaPool
from marketzero.config import Config
from marketzero.data import FeatureScaler
from marketzero.equities import DEFAULT_US_UNIVERSE, load_equity_universe
from marketzero.mcts import run_mcts
from marketzero.meta_portfolio import (
    MetaPortfolioEnv,
    build_action_book,
    compute_meta_features,
)
from marketzero.risk import RiskGovernor
from marketzero.trainer import load_checkpoint


def latest_observation(Xs: np.ndarray, universe, book, obs_window: int,
                       current_action: int = 0) -> np.ndarray:
    """Build the exact Markov observation at the latest close.

    The dashboard does not know the user's true brokerage positions. It uses the
    causal target book for `current_action` as the closest reproducible proxy;
    CASH therefore correctly means zero holdings. Omitting the holdings block
    makes the observation incompatible with post-v2 Markov checkpoints.
    """
    last = universe.n_bars - 1
    W = int(obs_window)
    lo = max(0, last - W + 1)
    win = Xs[lo:last + 1]
    if len(win) < W:
        win = np.vstack([np.zeros((W - len(win), Xs.shape[1]), dtype=np.float32), win])
    a = int(np.clip(current_action, 0, book.n_actions - 1))
    sc = float(2.0 * a / max(1, book.n_actions - 1) - 1.0)
    holdings = book.weights_at(last, a).astype(np.float32)
    return np.concatenate([
        win.reshape(-1),
        np.array([sc], dtype=np.float32),
        holdings,
    ]).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoints",
        default="artifacts/super_mz_seed42.pt,artifacts/super_mz_seed101.pt,artifacts/super_mz_seed777.pt",
        help="comma-separated trained Stochastic MuZero checkpoint paths",
    )
    ap.add_argument("--pool", default="artifacts/super_alpha_pool.json")
    ap.add_argument("--config", default="configs/super_equities.yaml")
    ap.add_argument("--top", type=int, default=8, help="stocks shown per side")
    ap.add_argument("--current-action", type=int, default=0,
                    help="index of stance you currently hold (0=CASH)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_cfg = Config.from_yaml(args.config)
    ckpt_list = [base_cfg.resolved_path(p.strip()) for p in args.checkpoints.split(",") if p.strip()]
    existing = [p for p in ckpt_list if p.exists()]
    if not existing:
        raise SystemExit(f"no checkpoints found among: {ckpt_list}")

    nets = []
    cfg = None
    scaler = None
    for p in existing:
        net, ck_cfg, payload = load_checkpoint(p, device)
        nets.append(net)
        if cfg is None:
            cfg = ck_cfg
            scaler = FeatureScaler.from_state(payload["scaler"]) if payload.get("scaler") else None
    assert cfg is not None

    pool = AlphaPool.load_json(cfg.resolved_path(args.pool))
    symbols = list(cfg.data_universe) if cfg.data_universe else list(DEFAULT_US_UNIVERSE)
    if cfg.data_asset_class == "crypto":
        from marketzero.crypto_universe import DEFAULT_CRYPTO_UNIVERSE, load_crypto_universe
        symbols = list(cfg.data_universe) if cfg.data_universe else list(DEFAULT_CRYPTO_UNIVERSE)
        universe = load_crypto_universe(
            symbols=symbols, interval=cfg.data_crypto_interval, start=cfg.data_start,
            cache_dir=cfg.resolved_path(cfg.data_crypto_cache_dir),
            use_proxy=cfg.data_crypto_use_proxy, warn_survivorship=False,
        )
    else:
        universe = load_equity_universe(
            symbols=symbols, start=cfg.data_start,
            cache_dir=cfg.resolved_path(cfg.data_equities_cache_dir),
            warn_survivorship=False,
        )
    book = build_action_book(
        universe, pool,
        long_only=cfg.env_long_only,
        max_weight=cfg.env_max_weight,
        max_gross_leverage=cfg.env_max_gross_leverage,
        smooth_span=cfg.env_book_smooth_span,
        bars_per_day=max(1, round(cfg.data_bars_per_year / 365)),
    )
    meta_feats, meta_names = compute_meta_features(universe, book, execution=cfg.env_execution)
    Xs = scaler.transform(meta_feats) if scaler is not None else meta_feats

    # Build exact Markov observation at latest close
    last = universe.n_bars - 1
    obs = latest_observation(Xs, universe, book, cfg.obs_window, args.current_action)

    # Risk governor vol-target scale (causal)
    gov = RiskGovernor(cfg)
    mkt_mu = universe.close_to_close_ret.mean(axis=1)
    for r in mkt_mu[max(0, last - 120):last + 1]:
        gov.observe_asset_return(float(r))
    scale = gov.position_scale(0.0) if cfg.risk_apply_vol_target else 1.0

    # Ensemble MCTS planning + stochastic chance-code forecast
    pols, rvals, chance_probs_list = [], [], []
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    for net in nets:
        res = run_mcts(net, obs, cfg, training=False)
        pols.append(res["policy"])
        rvals.append(res["root_value"])
        if net.is_stochastic:
            with torch.no_grad():
                _, _, _, s0 = net.initial_inference(obs_t)
                c_l, _, _ = net.afterstate_inference(s0, res["action"])
                chance_probs_list.append(torch.softmax(c_l, dim=-1)[0].cpu().numpy())

    avg_pol = np.mean(pols, axis=0)
    best_a = int(np.argmax(avg_pol))
    best_name = book.action_names[best_a]
    target_w = book.weights_at(last, best_a) * scale

    date_str = str(universe.dates[last].date())
    raw_row = dict(zip(meta_names, meta_feats[last]))

    print("=" * 72)
    print(f"  MARKETZERO SUPER-EQUITIES SIGNAL   [{date_str}]   "
          f"{len(nets)}-model Stochastic MuZero Ensemble")
    print("=" * 72)
    print(f"  >>> RECOMMENDED STANCE : {best_name}  (confidence: {avg_pol[best_a]:.1%}) <<<")
    print(f"  Vol-target scale       : {scale:.2f}x  |  "
          f"Gross exposure: {np.abs(target_w).sum():.2f}x  |  "
          f"Net beta: {target_w.sum():+.2f}x")
    print(f"  MCTS Expected Value    : {float(np.mean(rvals)):+.4f}")

    print("\n  MCTS Vote Distribution across Stances:")
    for a in range(book.n_actions):
        bar = "#" * int(round(avg_pol[a] * 30))
        marker = " <--" if a == best_a else ""
        print(f"    [{a}] {book.action_names[a]:18} : {avg_pol[a]:5.1%} {bar}{marker}")

    if chance_probs_list:
        cp = np.mean(chance_probs_list, axis=0)
        top_c = int(np.argmax(cp))
        print(f"\n  Stochastic World-Model Surprise Forecast ({len(cp)} learned regimes):")
        print("    " + "  ".join(f"C{i}:{cp[i]:.0%}" for i in range(len(cp)))
              + f"   (dominant: C{top_c})")

    print("\n  Live Market Regime Telemetry:")
    print(f"    20d Market Return : {raw_row.get('mkt_ret_20d', 0.0):+.2%}  |  "
          f"60d Drawdown: {raw_row.get('mkt_dd_60d', 0.0):.2%}")
    print(f"    20d Breadth (>0)  : {raw_row.get('cs_breadth_20d', 0.0) + 0.5:.0%}  |  "
          f"Avg Stock Corr: {raw_row.get('cs_avg_corr_20d', 0.0):.2f}  |  "
          f"Vol Ratio 5/20: {raw_row.get('mkt_vol_ratio', 1.0):.2f}")
    if "ls_alpha_ret_40d" in raw_row:
        print(f"    L/S Alpha 40d Ret : {raw_row['ls_alpha_ret_40d']:+.2%}  |  "
              f"L/S 20d Sharpe: {raw_row.get('ls_alpha_sr_20d', 0.0):+.2f}")

    order = np.argsort(-target_w)
    longs = [(symbols[i], target_w[i]) for i in order if target_w[i] > 1e-4]
    shorts = [(symbols[i], target_w[i]) for i in reversed(order) if target_w[i] < -1e-4]
    if longs:
        print(f"\n  TOP {min(args.top, len(longs))} LONG POSITIONS (next-open target weights):")
        for sym, wt in longs[:args.top]:
            print(f"    {sym:6}  {wt:+.3f}  ({wt * 100:5.2f}%)")
    if shorts:
        print(f"\n  TOP {min(args.top, len(shorts))} SHORT / HEDGE POSITIONS:")
        for sym, wt in shorts[:args.top]:
            print(f"    {sym:6}  {wt:+.3f}  ({wt * 100:5.2f}%)")
    if not longs and not shorts:
        print("\n  TARGET BOOK: 100% CASH (defensive shelter)")

    print("\n  PAPER-RESEARCH ONLY. Live order execution is disabled in this repo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
