"""Ablation: what is the meta-planner worth WITHOUT the kill-switch?

The v1/v3 crypto holdout evaluations are dominated by the risk governor:
once drawdown/daily-loss limits trip, MetaPortfolioEnv.force_flat() latches
PERMANENTLY (2572 of 2960 bars = 87% cash). The reported ensemble number is
mostly a kill-switch measurement, not a planner measurement.

Re-evaluates the SAME trained v3 checkpoints on the SAME untouched holdout
under three governor modes (zero retraining, identical bars/costs/band/MCTS):
  full   -- production: latch permanently after breach  [must reproduce the
            reported -4.2%/SR-0.35 -- doubles as harness correctness test]
  off    -- no kill-switch: pure planner intelligence (vol-target sizing kept)
  rearm  -- halt on breach, 30-bar cooldown flat, then re-enter with a fresh
            drawdown reference (models an operator resetting the risk budget)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero import metrics as M
from marketzero.alpha_search import AlphaPool
from marketzero.config import Config
from marketzero.crypto_universe import load_crypto_universe
from marketzero.data import FeatureScaler
from marketzero.mcts import run_mcts
from marketzero.meta_portfolio import (
    MetaPortfolioEnv,
    build_action_book,
    compute_meta_features,
)
from marketzero.risk import RiskGovernor
from marketzero.trainer import load_checkpoint


def evaluate(nets, Xs, universe, book, cfg, start, end, mode, cooldown):
    burn = min(cfg.obs_window - 1, start) if cfg.obs_window > 1 else 0
    lo = start - burn
    env = MetaPortfolioEnv(
        Xs[lo:end], universe, book,
        execution=cfg.env_execution, fee_rate=cfg.env_fee_rate,
        slippage_rate=cfg.env_slippage_rate,
        short_borrow_rate=cfg.env_short_borrow_rate,
        bars_per_year=cfg.data_bars_per_year,
        obs_window=cfg.obs_window, start_offset=lo, burn_in=burn,
        rebalance_band=cfg.env_rebalance_band,
    )
    gov = RiskGovernor(cfg)   # vol-target sizing only; kill-switch logic inline below
    mkt_mu = universe.close_to_close_ret.mean(axis=1)
    for r in mkt_mu[max(0, start - 100):start]:
        gov.observe_asset_return(float(r))

    n_steps = env._max_end - burn
    obs = env.reset(start=burn, episode_len=n_steps)
    rewards, positions, actions, turnovers, confidences = [], [], [], [], []
    halted_steps = 0
    latched = False        # full mode: once True, never trades again
    cool = 0               # rearm mode: cooldown bars remaining
    peak = 1.0             # rearm mode: fresh dd reference after each re-arm
    log_eq = 0.0
    done = False
    while not done:
        pols = [run_mcts(net, obs, cfg, training=False)["policy"] for net in nets]
        avg_pol = np.mean(pols, axis=0)
        act = int(np.argmax(avg_pol))
        scale = gov.position_scale(env.w) if cfg.risk_apply_vol_target else 1.0
        if mode == "full" and latched:
            pass                       # env._forced_flat already latched in env
        obs, r, done, info = env.step(act, size_scale=scale)
        gov.observe_asset_return(info["mu"])
        rewards.append(r)
        positions.append(info["position"])
        actions.append(info["action"])
        turnovers.append(info["turnover"])
        confidences.append(float(avg_pol.max()))

        log_eq += r
        eq = float(np.exp(log_eq))
        peak = max(peak, eq)
        dd = 1.0 - eq / peak
        breach = (dd >= cfg.risk_max_drawdown) or (info.get("daily_loss", 0.0) >= cfg.risk_max_daily_loss)

        if mode == "full":
            if not latched and breach:
                env.force_flat()
                latched = True
            if latched:
                halted_steps += 1
        elif mode == "rearm":
            if env._forced_flat:
                halted_steps += 1
                cool -= 1
                if cool <= 0:
                    env._forced_flat = False     # re-enter with fresh risk budget
                    peak = eq                    # drawdown clock restarts here
            elif breach:
                env.force_flat()
                cool = cooldown
                halted_steps += 1
        # mode == "off": no kill-switch at all

    r_arr = np.asarray(rewards, dtype=np.float64)
    stats = M.summary(r_arr, periods=cfg.data_bars_per_year)
    stats["turnover"] = round(float(np.mean(turnovers)), 4) if turnovers else 0.0
    stats["halted_steps"] = halted_steps
    stats["mean_confidence"] = round(float(np.mean(confidences)), 3) if confidences else 0.0
    counts = {book.action_names[a]: int(np.sum(np.array(actions) == a)) for a in range(book.n_actions)}
    stats["action_counts"] = {k: v for k, v in counts.items() if v > 0}
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/super_crypto_4h.yaml")
    ap.add_argument("--report-dir", default="artifacts/super_crypto_v3")
    ap.add_argument("--modes", default="full,off,rearm")
    ap.add_argument("--cooldown", type=int, default=30)
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    rep = json.load(open(Path(args.report_dir) / "super_equities_report.json"))
    splits = rep["splits"]

    pool = AlphaPool.load_json(rep["pool_path"])
    universe = load_crypto_universe(
        symbols=list(cfg.data_universe), interval=cfg.data_crypto_interval,
        start=cfg.data_start,
        cache_dir=cfg.resolved_path(cfg.data_crypto_cache_dir),
        use_proxy=cfg.data_crypto_use_proxy, warn_survivorship=False,
    )
    book = build_action_book(
        universe, pool, long_only=cfg.env_long_only, max_weight=cfg.env_max_weight,
        max_gross_leverage=cfg.env_max_gross_leverage,
        smooth_span=cfg.env_book_smooth_span,
        bars_per_day=max(1, round(cfg.data_bars_per_year / 365)),
    )
    cfg.env_n_actions = book.n_actions
    meta_feats, meta_names = compute_meta_features(universe, book, execution=cfg.env_execution)
    scaler = FeatureScaler().fit(meta_feats[60:splits["mz_end"]])
    Xs = scaler.transform(meta_feats).astype(np.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = []
    for cp in rep["checkpoints"]:
        net, _c, _m = load_checkpoint(Path(cp), device=device)
        net.eval()
        nets.append(net)

    start, end = splits["test_start"], splits["test_end"]
    out = {}
    for mode in args.modes.split(","):
        mode = mode.strip()
        stats = evaluate(nets, Xs, universe, book, cfg, start, end, mode, args.cooldown)
        out[mode] = stats
        print(f"{mode:6s} ret {stats['total_return']:+7.1%}  SR {stats['sharpe']:+.2f}  "
              f"DD {stats['max_drawdown']:.1%}  halted {stats['halted_steps']}/{stats['n_bars']}  "
              f"TO {stats['turnover']:.4f}  actions {stats['action_counts']}", flush=True)

    out_path = Path(args.report_dir) / "governor_ablation.json"
    with out_path.open("w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(f"saved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
