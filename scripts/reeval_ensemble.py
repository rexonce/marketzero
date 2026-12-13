"""Ablation: majority-vote vs policy-averaging ensemble aggregation.

Loads the already-trained equities checkpoints and re-evaluates the Stage-3
holdout under both aggregation rules -- zero retraining cost, same bars,
same costs. Majority vote: each seed's argmax gets one vote, ties broken by
highest summed policy mass. Parameter-free, so no selection-overfitting risk.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero import metrics as M
from marketzero.alpha_search import AlphaPool
from marketzero.config import Config
from marketzero.data import FeatureScaler
from marketzero.equities import load_equity_universe
from marketzero.mcts import run_mcts
from marketzero.meta_portfolio import (
    MetaPortfolioEnv,
    build_action_book,
    compute_meta_features,
)
from marketzero.risk import RiskGovernor
from marketzero.trainer import load_checkpoint


def evaluate_ensemble(nets, Xs, universe, book, cfg, start, end, mode: str) -> dict:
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
    gov = RiskGovernor(cfg)
    mkt_mu = universe.close_to_close_ret.mean(axis=1)
    for r in mkt_mu[max(0, start - 100):start]:
        gov.observe_asset_return(float(r))

    n_steps = env._max_end - burn
    obs = env.reset(start=burn, episode_len=n_steps)
    rewards, positions, actions = [], [], []
    done = False
    while not done:
        pols = [run_mcts(net, obs, cfg, training=False)["policy"] for net in nets]
        if mode == "avg":
            act = int(np.argmax(np.mean(pols, axis=0)))
        else:  # majority vote, tie -> highest summed policy mass
            votes = np.zeros(len(pols[0]))
            for p in pols:
                votes[int(np.argmax(p))] += 1.0
            top = np.flatnonzero(votes == votes.max())
            if len(top) == 1:
                act = int(top[0])
            else:
                summed = np.sum(pols, axis=0)
                act = int(top[np.argmax(summed[top])])
        scale = gov.position_scale(env.w) if cfg.risk_apply_vol_target else 1.0
        obs, r, done, info = env.step(act, size_scale=scale)
        gov.observe_asset_return(info["mu"])
        ok, _ = gov.check(info)
        if not ok:
            env.force_flat()
        rewards.append(r)
        positions.append(info["position"])
        actions.append(info["action"])

    r_arr = np.asarray(rewards, dtype=np.float64)
    stats = M.summary(r_arr, periods=cfg.data_bars_per_year)
    counts = {book.action_names[a]: int(np.sum(np.array(actions) == a)) for a in range(book.n_actions)}
    return {"stats": stats, "action_counts": {k: v for k, v in counts.items() if v > 0}}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config.from_yaml("configs/super_equities.yaml")
    rep = json.load(open("artifacts/super_equities_report.json"))
    split = rep["seeds"] and json.load(open("artifacts/super_equities_report.json"))
    sp = None
    # recover split indices from report
    sp = json.load(open("artifacts/super_equities_report.json")).get("splits")
    test_start, test_end = sp["test_start"], sp["test_end"]

    nets = []
    scaler = None
    for s in (42, 101, 777):
        net, ck_cfg, payload = load_checkpoint(Path(f"artifacts/super_mz_seed{s}.pt"), device)
        nets.append(net)
        if scaler is None and payload.get("scaler"):
            scaler = FeatureScaler.from_state(payload["scaler"])

    pool = AlphaPool.load_json(Path("artifacts/super_alpha_pool.json"))
    universe = load_equity_universe(
        symbols=list(cfg.data_universe), start=cfg.data_start,
        cache_dir=cfg.resolved_path(cfg.data_equities_cache_dir),
        warn_survivorship=False,
    )
    book = build_action_book(
        universe, pool, long_only=cfg.env_long_only,
        max_weight=cfg.env_max_weight,
        max_gross_leverage=cfg.env_max_gross_leverage,
        smooth_span=cfg.env_book_smooth_span,
        bars_per_day=max(1, round(cfg.data_bars_per_year / 365)),
    )
    meta_feats, _names = compute_meta_features(universe, book, execution=cfg.env_execution)
    Xs = scaler.transform(meta_feats)

    print(f"holdout [{test_start}..{test_end}) — aggregation ablation (same checkpoints, zero retraining)")
    for mode in ("avg", "vote"):
        res = evaluate_ensemble(nets, Xs, universe, book, cfg, test_start, test_end, mode)
        st = res["stats"]
        print(
            f"  {mode:5}: ret {st['total_return']:+.1%} SR {st['sharpe']:+.2f} "
            f"sortino {st['sortino']:+.2f} dd {st['max_drawdown']:.1%} calmar {st['calmar']:+.2f} | {res['action_counts']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
