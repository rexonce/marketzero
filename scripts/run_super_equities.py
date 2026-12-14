"""MarketZero Super-Equities Pipeline: 3-Stage Leak-Free Alpha + Stochastic MuZero Benchmark.

Unifies Phases 1-4 without data leakage:
  Stage 1 [warmup .. alpha_end):
      Evolutionary cross-sectional alpha discovery (institutional OHLC vol,
      Amihud illiquidity, idiosyncratic returns, overnight flow, k-fold purged).
  Purge gap (10 trading days).
  Stage 2 [mz_start .. mz_end):
      The Stage-1 AlphaPool is ALREADY 100% out-of-sample here -- Stochastic
      MuZero (chance_codes=8, Transformer, consistency loss, 9x exact multi-stock
      counterfactual augmentation) trains on realistic OOS sleeve dynamics across
      3 independent seeds (Blueprint multi-seed rule).
  Purge gap (10 trading days).
  Stage 3 [test_start .. end):
      Completely untouched final holdout. Evaluates individual seeds, 3-seed
      MCTS policy ensemble, and EVERY honest baseline (Static AlphaPool L/S & LO,
      130/30, Low-Vol, Equal-Weight, SPY Buy&Hold), followed by Phase 4 CPCV/PBO,
      DSR, Regime Slicing, and the Institutional Promotion Gate.

Usage:
  python -u scripts/run_super_equities.py --config configs/super_equities.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero import metrics as M
from marketzero.actor import play_episode, reanalyze_game
from marketzero.alpha_search import AlphaPool, AlphaSearchEngine, SearchConfig
from marketzero.buffer import ReplayBuffer
from marketzero.config import Config
from marketzero.cpcv import (
    PromotionThresholds,
    evaluate_promotion_gate,
    evaluate_strategy_matrix_cpcv,
)
from marketzero.data import FeatureScaler
from marketzero.equities import DEFAULT_US_UNIVERSE, EquityUniverse, load_equity_universe
from marketzero.mcts import run_mcts
from marketzero.meta_portfolio import (
    MetaPortfolioEnv,
    PortfolioActionBook,
    build_action_book,
    compute_meta_features,
)
from marketzero.models import MuZeroNet
from marketzero.risk import RiskGovernor
from marketzero.trainer import MuZeroTrainer, save_checkpoint


def _slice_universe(u: EquityUniverse, end: int) -> EquityUniverse:
    """Strictly causal prefix view `u[:end]` so AlphaSearch never even sees future bars."""
    return EquityUniverse(
        symbols=list(u.symbols),
        dates=u.dates[:end],
        open=u.open[:end],
        high=u.high[:end],
        low=u.low[:end],
        close=u.close[:end],
        volume=u.volume[:end],
        close_to_close_ret=u.close_to_close_ret[:end],
        open_to_open_ret=u.open_to_open_ret[:end],
        close_to_open_ret=u.close_to_open_ret[:end],
        open_to_close_ret=u.open_to_close_ret[:end],
        source=u.source,
        survivorship_warning=u.survivorship_warning,
    )


def _eval_static_action(
    meta_feats: np.ndarray,
    universe: EquityUniverse,
    book: PortfolioActionBook,
    cfg: Config,
    start: int,
    end: int,
    action: int,
    apply_vol_target: bool = True,
) -> dict:
    """Evaluate a fixed stance over `[start, end)` under exact MetaPortfolioEnv accounting."""
    burn = min(cfg.obs_window - 1, start) if cfg.obs_window > 1 else 0
    lo = start - burn
    env = MetaPortfolioEnv(
        meta_feats[lo:end], universe, book,
        execution=cfg.env_execution,
        fee_rate=cfg.env_fee_rate,
        slippage_rate=cfg.env_slippage_rate,
        short_borrow_rate=cfg.env_short_borrow_rate,
        bars_per_year=cfg.data_bars_per_year,
        obs_window=cfg.obs_window,
        start_offset=lo,
        burn_in=burn,
        rebalance_band=cfg.env_rebalance_band,
    )
    gov = RiskGovernor(cfg)
    mkt_mu = universe.close_to_close_ret.mean(axis=1)
    for r in mkt_mu[max(0, start - 100):start]:
        gov.observe_asset_return(float(r))

    n_steps = env._max_end - burn
    env.reset(start=burn, episode_len=n_steps)
    rewards, positions, turnovers = [], [], []
    done = False
    while not done:
        scale = gov.position_scale(env.w) if (apply_vol_target and cfg.risk_apply_vol_target) else 1.0
        _, r, done, info = env.step(action, size_scale=scale)
        gov.observe_asset_return(info["mu"])
        rewards.append(r)
        positions.append(info["position"])
        turnovers.append(info["turnover"])

    r_arr = np.asarray(rewards, dtype=np.float64)
    stats = M.summary(r_arr, periods=cfg.data_bars_per_year)
    stats["turnover"] = round(float(np.mean(turnovers)), 4) if turnovers else 0.0
    return {"rewards": r_arr, "positions": np.asarray(positions), "stats": stats}


def _eval_spy_buy_hold(universe: EquityUniverse, start: int, end: int, execution: str, periods: int) -> dict:
    offset = 2 if execution == "next_open" else 1
    ret_mat = universe.open_to_open_ret if execution == "next_open" else universe.close_to_close_ret
    n_steps = max(0, (end - start) - offset)
    if "SPY" in universe.symbols:
        col = universe.symbols.index("SPY")
        r = ret_mat[start + offset:start + offset + n_steps, col]
        label = "SPY Buy&Hold"
    else:
        simple_mean = np.expm1(ret_mat[start + offset:start + offset + n_steps]).mean(axis=1)
        r = np.log1p(simple_mean)
        label = "Equal-Weight B&H"
    return {"label": label, "rewards": r.astype(np.float64), "stats": M.summary(r, periods=periods)}


def _eval_muzero_ensemble(
    nets: list[MuZeroNet],
    meta_feats: np.ndarray,
    universe: EquityUniverse,
    book: PortfolioActionBook,
    cfg: Config,
    start: int,
    end: int,
) -> dict:
    """Evaluate 1 or more Stochastic MuZero nets (policy-averaged MCTS ensemble) on `[start, end)`."""
    burn = min(cfg.obs_window - 1, start) if cfg.obs_window > 1 else 0
    lo = start - burn
    env = MetaPortfolioEnv(
        meta_feats[lo:end], universe, book,
        execution=cfg.env_execution,
        fee_rate=cfg.env_fee_rate,
        slippage_rate=cfg.env_slippage_rate,
        short_borrow_rate=cfg.env_short_borrow_rate,
        bars_per_year=cfg.data_bars_per_year,
        obs_window=cfg.obs_window,
        start_offset=lo,
        burn_in=burn,
        rebalance_band=cfg.env_rebalance_band,
    )
    gov = RiskGovernor(cfg)
    mkt_mu = universe.close_to_close_ret.mean(axis=1)
    for r in mkt_mu[max(0, start - 100):start]:
        gov.observe_asset_return(float(r))

    n_steps = env._max_end - burn
    obs = env.reset(start=burn, episode_len=n_steps)
    rewards, positions, actions, turnovers, confidences = [], [], [], [], []
    halted_steps = 0
    done = False
    while not done:
        pols = [run_mcts(net, obs, cfg, training=False)["policy"] for net in nets]
        avg_pol = np.mean(pols, axis=0)
        act = int(np.argmax(avg_pol))
        scale = gov.position_scale(env.w) if cfg.risk_apply_vol_target else 1.0
        obs, r, done, info = env.step(act, size_scale=scale)
        gov.observe_asset_return(info["mu"])
        ok, _reasons = gov.check(info)
        if not ok:
            env.force_flat()
            halted_steps += 1
        rewards.append(r)
        positions.append(info["position"])
        actions.append(info["action"])
        turnovers.append(info["turnover"])
        confidences.append(float(avg_pol.max()))

    r_arr = np.asarray(rewards, dtype=np.float64)
    stats = M.summary(r_arr, periods=cfg.data_bars_per_year)
    stats["turnover"] = round(float(np.mean(turnovers)), 4) if turnovers else 0.0
    stats["halted_steps"] = halted_steps
    stats["mean_confidence"] = round(float(np.mean(confidences)), 3) if confidences else 0.0

    counts = {book.action_names[a]: int(np.sum(np.array(actions) == a)) for a in range(book.n_actions)}
    active_counts = {k: v for k, v in counts.items() if v > 0}
    return {
        "rewards": r_arr,
        "positions": np.asarray(positions),
        "actions": actions,
        "action_counts": active_counts,
        "stats": stats,
    }


def _train_one_seed(
    seed: int,
    Xs: np.ndarray,
    universe: EquityUniverse,
    book: PortfolioActionBook,
    cfg: Config,
    mz_start: int,
    mz_end: int,
    iters: int,
    device: str,
    scaler: FeatureScaler,
    out_ckpt: Path,
    extra_meta: dict,
) -> MuZeroNet:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    burn = min(cfg.obs_window - 1, mz_start) if cfg.obs_window > 1 else 0
    lo = mz_start - burn
    env = MetaPortfolioEnv(
        Xs[lo:mz_end], universe, book,
        execution=cfg.env_execution,
        fee_rate=cfg.env_fee_rate,
        slippage_rate=cfg.env_slippage_rate,
        short_borrow_rate=cfg.env_short_borrow_rate,
        bars_per_year=cfg.data_bars_per_year,
        obs_window=cfg.obs_window,
        start_offset=lo,
        burn_in=burn,
        rebalance_band=cfg.env_rebalance_band,
    )

    net = MuZeroNet(
        obs_dim=env.n_features,
        n_actions=env.n_actions,
        hidden=cfg.model_hidden,
        latent=cfg.model_latent,
        support=cfg.model_support,
        window=cfg.obs_window,
        n_feat=env.n_bar_feat,
        tx_layers=cfg.model_tx_layers,
        reward_scale=cfg.train_reward_scale,
        chance_codes=cfg.model_chance_codes,
        scalar_transform_enabled=getattr(cfg, "train_scalar_transform", False),
    ).to(device)
    trainer = MuZeroTrainer(net, cfg)
    buffer = ReplayBuffer(
        capacity=cfg.buffer_capacity, seed=seed,
        alpha=cfg.buffer_priority_alpha, is_beta=cfg.buffer_is_beta,
    )
    rng = np.random.default_rng(seed)

    t0 = time.time()
    print(f"\n--- Training Stochastic MuZero seed={seed} | params={net.param_count():,} "
          f"| chance_codes={cfg.model_chance_codes} | device={device} ---")
    for it in range(1, iters + 1):
        ep_rets, ep_dds = [], []
        for _ in range(cfg.train_games_per_iter):
            g = play_episode(env, net, cfg, rng, training=True)
            buffer.append(g, trainer.value_scale)
            ep_rets.append(float(np.exp(sum(g.rewards)) - 1.0))
            eq = np.exp(np.cumsum(g.rewards))
            ep_dds.append(float((1.0 - eq / np.maximum.accumulate(eq)).max()))
        losses = trainer.train_epochs(buffer, cfg.train_epochs_per_iter)
        if cfg.train_reanalyze_games > 0 and buffer.games:
            for _ in range(min(cfg.train_reanalyze_games, len(buffer.games))):
                g_old = buffer.games[int(rng.integers(0, len(buffer.games)))]
                reanalyze_game(g_old, net, cfg)
                buffer.refresh_priorities(g_old, trainer.value_scale)

        if it == 1 or it % 5 == 0 or it == iters:
            print(
                f"  seed={seed} it{it:03d}/{iters} "
                f"ep_ret={np.mean(ep_rets):+.2%} ep_dd={np.mean(ep_dds):.1%} "
                f"loss p/v/r/ch/aug="
                f"{losses['policy']:.2f}/{losses['value']:.2f}/{losses['reward']:.2f}/"
                f"{losses.get('chance', 0.0):.2f}/{losses.get('augment', 0.0):.2f} "
                f"[{time.time() - t0:.0f}s]"
            )
            save_checkpoint(out_ckpt, net, cfg, scaler, {
                "seed": seed,
                "iterations": it,
                "meta_portfolio": True,
                "action_names": list(book.action_names),
                **extra_meta,
            })
    return net


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/super_equities.yaml")
    ap.add_argument("--iters", type=int, default=35, help="training iterations per seed")
    ap.add_argument("--seeds", default="42,101,777", help="comma-separated training seeds")
    ap.add_argument("--alpha-pop", type=int, default=48)
    ap.add_argument("--alpha-gens", type=int, default=16)
    ap.add_argument("--alpha-pool-size", type=int, default=6)
    ap.add_argument("--alpha-w-turnover", type=float, default=1.0)
    ap.add_argument("--reuse-pool", default="", help="optional existing AlphaPool JSON (must be fit strictly <= alpha_end)")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out-dir", default="artifacts")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if cfg.train_device == "auto" else cfg.train_device
    out_dir = cfg.resolved_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    symbols = list(cfg.data_universe) if cfg.data_universe else list(DEFAULT_US_UNIVERSE)
    if cfg.data_asset_class == "crypto":
        from marketzero.crypto_universe import DEFAULT_CRYPTO_UNIVERSE, load_crypto_universe
        symbols = list(cfg.data_universe) if cfg.data_universe else list(DEFAULT_CRYPTO_UNIVERSE)
        universe = load_crypto_universe(
            symbols=symbols,
            interval=cfg.data_crypto_interval,
            start=cfg.data_start,
            cache_dir=cfg.resolved_path(cfg.data_crypto_cache_dir),
            use_proxy=cfg.data_crypto_use_proxy,
            progress=True,
        )
    else:
        universe = load_equity_universe(
            symbols=symbols,
            start=cfg.data_start,
            cache_dir=cfg.resolved_path(cfg.data_equities_cache_dir),
            force_synthetic=args.synthetic or cfg.data_force_synthetic,
            synthetic_days=cfg.data_synthetic_days,
            synthetic_seed=cfg.data_synthetic_seed,
        )
    T = universe.n_bars
    purge = 10

    # ---- Strict 3-Stage Purged Temporal Split ----
    # Stage 1: Alpha discovery [0 .. alpha_end)
    # Stage 2: Stochastic MuZero training [mz_start .. mz_end)  (AlphaPool already 100% OOS!)
    # Stage 3: Untouched final holdout [test_start .. T)
    alpha_end = int(T * 0.48)
    mz_start = alpha_end + purge
    mz_end = int(T * 0.78)
    test_start = mz_end + purge
    test_end = T

    print("=" * 72)
    print("  MARKETZERO: HIERARCHICAL ALPHA-META STOCHASTIC MUZERO (U.S. EQUITIES)")
    print("=" * 72)
    print(f"Universe: {universe.n_assets} tickers x {T} bars ({universe.source})")
    print(f"Stage 1 (Alpha Discovery):   [{0:4d}..{alpha_end:4d})  {universe.dates[0].date()} -> {universe.dates[alpha_end - 1].date()}")
    print(f"Stage 2 (Stochastic MuZero): [{mz_start:4d}..{mz_end:4d})  {universe.dates[mz_start].date()} -> {universe.dates[mz_end - 1].date()}  (purge={purge}d)")
    print(f"Stage 3 (UNTOUCHED HOLDOUT): [{test_start:4d}..{test_end:4d})  {universe.dates[test_start].date()} -> {universe.dates[test_end - 1].date()}  (purge={purge}d)")

    # ---- STAGE 1: Discover AlphaPool strictly on prefix universe[:alpha_end] ----
    pool_path = out_dir / "super_alpha_pool.json"
    if args.reuse_pool:
        pool = AlphaPool.load_json(cfg.resolved_path(args.reuse_pool))
        print(f"\nLoaded AlphaPool from {args.reuse_pool} ({len(pool)} factors)")
    else:
        print("\n[Stage 1] Running evolutionary cross-sectional alpha discovery (strictly on Stage 1 prefix)...")
        u_stage1 = _slice_universe(universe, alpha_end)
        scfg = SearchConfig(
            population_size=args.alpha_pop,
            generations=args.alpha_gens,
            pool_size=args.alpha_pool_size,
            max_corr=0.55,
            w_turnover=args.alpha_w_turnover,
            fitness_folds=3,
            w_fold_consistency=0.5,
            seed=cfg.train_seed,
            execution=cfg.env_execution,
            warmup_bars=60,
            train_frac=0.75,            # internal split inside Stage 1 only
            purge_bars=5,
            fee_rate=cfg.env_fee_rate,
            slippage_rate=cfg.env_slippage_rate,
            long_only=cfg.env_long_only,
            bars_per_year=cfg.data_bars_per_year,
            short_borrow_rate=cfg.env_short_borrow_rate,
            signal_smooth_span=cfg.env_book_smooth_span,
            rebalance_band=cfg.env_rebalance_band,
        )
        pool = AlphaSearchEngine(scfg).run(u_stage1)
        pool.save_json(pool_path)
        print(f"Discovered {len(pool)} diverse alpha factors (saved -> {pool_path}):")
        for idx, f in enumerate(pool.factors):
            print(f"  [{idx}] w={f.weight:.3f} | S1_tr(SR={f.train_metrics.net_sharpe:+.2f}) | "
                  f"S1_val(SR={f.val_metrics.net_sharpe:+.2f}, TO={f.val_metrics.turnover:.2f}) | {f.formula}")

    validation_passed = (
        bool(pool.metadata.get("validation_passed"))
        if "validation_passed" in pool.metadata
        else (pool.val_metrics is not None and pool.val_metrics.ic_mean > 0.0
              and pool.val_metrics.net_sharpe > 0.0)
    )
    if pool.val_metrics is not None and not validation_passed:
        print(
            "\nWARNING: AlphaPool failed its internal validation window "
            f"(val IC={pool.val_metrics.ic_mean:+.4f}, val net Sharpe="
            f"{pool.val_metrics.net_sharpe:+.2f}). Continuing for research measurement only; "
            "do not treat downstream results as production validation."
        )

    # ---- Build Causal Action Book & Meta Features across full timeline ----
    book = build_action_book(
        universe, pool,
        long_only=cfg.env_long_only,
        max_weight=cfg.env_max_weight,
        max_gross_leverage=cfg.env_max_gross_leverage,
        smooth_span=cfg.env_book_smooth_span,
        bars_per_day=max(1, round(cfg.data_bars_per_year / 365)),
    )
    cfg.env_n_actions = book.n_actions
    meta_feats, meta_names = compute_meta_features(universe, book, execution=cfg.env_execution)

    # Fit scaler STRICTLY on data <= mz_end (Stage 3 untouched!)
    scaler = FeatureScaler().fit(meta_feats[60:mz_end])
    Xs = scaler.transform(meta_feats)
    print(f"\nMeta-Portfolio Space: {book.n_actions} stances x {len(meta_names)} causal regime/sleeve features")

    # ---- STAGE 2: Train 3-Seed Stochastic MuZero on RTX 4090 GPU ----
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    nets: list[MuZeroNet] = []
    ckpt_paths: list[str] = []
    extra_meta = {
        "pool_path": str(pool_path),
        "meta_feature_names": meta_names,
        "split": {
            "alpha_end": alpha_end,
            "mz_start": mz_start,
            "mz_end": mz_end,
            "test_start": test_start,
            "test_end": test_end,
        },
    }
    for s in seeds:
        ck = out_dir / f"super_mz_seed{s}.pt"
        net = _train_one_seed(
            s, Xs, universe, book, cfg, mz_start, mz_end,
            iters=args.iters, device=device, scaler=scaler,
            out_ckpt=ck, extra_meta=extra_meta,
        )
        nets.append(net)
        ckpt_paths.append(str(ck))

    # ---- STAGE 3: Brutal, Leak-Free Untouched Holdout Evaluation ----
    print("\n" + "=" * 72)
    print(f"  [Stage 3] UNTOUCHED HOLDOUT BENCHMARK: "
          f"{universe.dates[test_start].date()} -> {universe.dates[test_end - 1].date()}")
    print("=" * 72)

    # 1) Individual seeds & 3-seed MCTS ensemble
    seed_results = []
    seed_sharpes = []
    for s, net in zip(seeds, nets):
        res_s = _eval_muzero_ensemble([net], Xs, universe, book, cfg, test_start, test_end)
        seed_results.append((s, res_s))
        seed_sharpes.append(res_s["stats"]["sharpe"])

    ens_res = _eval_muzero_ensemble(nets, Xs, universe, book, cfg, test_start, test_end)

    # 2) Static baselines on the exact same holdout bars & costs
    name_to_a = {nm: i for i, nm in enumerate(book.action_names)}
    baseline_specs = [
        ("Static L/S Alpha (1.0x)", name_to_a.get("LS_FULL"), True),
        ("Static Long-Only Alpha", name_to_a.get("LONG_ALPHA_FULL"), True),
        ("Static Active 130/30", name_to_a.get("ACTIVE_130_30"), True),
        ("Static Defensive Low-Vol", name_to_a.get("DEFENSIVE_LOWVOL"), True),
        ("Equal-Weight (vol-tgt)", name_to_a.get("MARKET_BETA"), True),
        ("Equal-Weight (1.0x raw)", name_to_a.get("MARKET_BETA"), False),
    ]
    baselines: dict[str, dict] = {}
    for label, a_idx, vt in baseline_specs:
        if a_idx is not None:
            baselines[label] = _eval_static_action(
                Xs, universe, book, cfg, test_start, test_end, a_idx, apply_vol_target=vt
            )
    spy_bh = _eval_spy_buy_hold(universe, test_start, test_end, cfg.env_execution, cfg.data_bars_per_year)

    # Print clean comparison table
    print(f"\n{'Strategy':30} {'Ret':>8} {'CAGR':>8} {'Sharpe':>7} {'Sortino':>8} {'MaxDD':>7} {'Calmar':>7} {'Turnov':>7}")
    print("-" * 88)

    def _row(lbl: str, st: dict):
        print(
            f"{lbl:30} {st['total_return']:+7.1%} {st['cagr']:+7.1%} "
            f"{st['sharpe']:+7.2f} {st['sortino']:+8.2f} "
            f"{st['max_drawdown']:6.1%} {st['calmar']:+7.2f} {st.get('turnover', 0.0):7.3f}"
        )

    _row("Stochastic MuZero (Ensemble)", ens_res["stats"])
    for s, res_s in seed_results:
        _row(f"  Stochastic MuZero (seed {s})", res_s["stats"])
    print("-" * 88)
    for label, bres in baselines.items():
        _row(label, bres["stats"])
    _row(spy_bh["label"], spy_bh["stats"])

    print(f"\nEnsemble Stance Distribution on Holdout: {ens_res['action_counts']}")
    print(f"Ensemble Mean MCTS Confidence: {ens_res['stats']['mean_confidence']:.1%} | "
          f"Halted steps: {ens_res['stats']['halted_steps']}")

    # ---- PHASE 4: CPCV + PBO + Institutional Promotion Gate ----
    # Evaluate CPCV/PBO over all candidate strategies on the untouched Stage-3 holdout
    candidate_streams = [ens_res["rewards"]] + [r["rewards"] for _, r in seed_results]
    candidate_streams.extend(b["rewards"] for b in baselines.values())
    min_len = min(len(x) for x in candidate_streams)
    R_mat = np.column_stack([x[:min_len] for x in candidate_streams])
    cpcv_res = evaluate_strategy_matrix_cpcv(
        R_mat, n_groups=6, k_test_groups=2, purge=5, embargo=5,
        periods=cfg.data_bars_per_year,
    )

    alpha_trials = int(pool.metadata.get("n_evaluated", 0) or 0)
    gate = evaluate_promotion_gate(
        oos_returns=ens_res["rewards"],
        benchmark_mu=spy_bh["rewards"],
        # Include the evolutionary search itself in the multiple-testing count.
        # Counting only final dashboard streams would materially understate the
        # selection hurdle (typically 500+ evaluated expressions vs ~10 streams).
        n_trials=max(1, alpha_trials + len(seeds) + len(baselines) + 1),
        periods=cfg.data_bars_per_year,
        positions=ens_res["positions"],
        cpcv_result=cpcv_res,
        seed_sharpes=seed_sharpes,
        thresholds=PromotionThresholds(),
    )

    print("\n" + "=" * 72)
    print(f"  [Phase 4] INSTITUTIONAL PROMOTION GATE: {gate.verdict}")
    print("=" * 72)
    for cname, cinfo in gate.checks.items():
        mark = "PASS" if cinfo["passed"] else "FAIL"
        print(f"  [{mark}] {cname:24} value={cinfo['value']}  (rule: {cinfo['threshold']})")
    print(f"  CPCV PBO={cpcv_res['pbo']:.3f} | mean_logit={cpcv_res['mean_logit']:+.3f} | "
          f"CPCV path Sharpes={cpcv_res['path_sharpes']}")
    print(f"  Regimes: bull={gate.regimes.get('bull', {}).get('sharpe', 'n/a')} "
          f"bear={gate.regimes.get('bear', {}).get('sharpe', 'n/a')} "
          f"chop={gate.regimes.get('chop', {}).get('sharpe', 'n/a')}")

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "config": args.config,
        "universe_size": universe.n_assets,
        "source": universe.source,
        "splits": extra_meta["split"],
        "checkpoints": ckpt_paths,
        "pool_path": str(pool_path),
        "ensemble": {
            "stats": ens_res["stats"],
            "action_counts": ens_res["action_counts"],
        },
        "seeds": {
            str(s): {"stats": r["stats"], "action_counts": r["action_counts"]}
            for s, r in seed_results
        },
        "baselines": {lbl: b["stats"] for lbl, b in baselines.items()},
        "benchmark": {"label": spy_bh["label"], "stats": spy_bh["stats"]},
        "promotion_gate": gate.to_dict(),
        "multiple_testing": {
            "alpha_expressions_evaluated": alpha_trials,
            "n_trials_used_in_dsr": max(1, alpha_trials + len(seeds) + len(baselines) + 1),
        },
    }
    rep_path = out_dir / "super_equities_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nFull report saved -> {rep_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
