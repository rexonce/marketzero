"""Policy evaluation and walk-forward backtesting with purge/embargo.

The iron rule (docs/DEEP_DIVE.md §6): a result that hasn't survived
out-of-sample walk-forward with purge+embargo is a hypothesis, not a result.
Every run appends to artifacts/experiments.jsonl so the number of tried
configurations is always on record (multiple-testing honesty).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .actor import play_episode
from .buffer import ReplayBuffer
from .config import Config
from .environment import TradingEnv, flat_action
from .models import MuZeroNet
from .mcts import run_mcts
from .risk import RiskGovernor
from .trainer import MuZeroTrainer, save_checkpoint


def auto_device(cfg: Config) -> str:
    if cfg.train_device != "auto":
        return cfg.train_device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def obs_dim_for(cfg: Config, n_feat: int) -> int:
    return cfg.obs_window * n_feat + 1 if cfg.obs_window > 1 else n_feat + 1


def build_net(n_feat: int, cfg: Config, device: str, seed: int) -> MuZeroNet:
    torch_seed(n_feat, seed)
    net = MuZeroNet(obs_dim_for(cfg, n_feat), cfg.env_n_actions, cfg.model_hidden,
                    cfg.model_latent, cfg.model_support,
                    window=cfg.obs_window, n_feat=n_feat,
                    tx_layers=cfg.model_tx_layers,
                    reward_scale=getattr(cfg, "train_reward_scale", 1.0),
                    chance_codes=getattr(cfg, "model_chance_codes", 0),
                    scalar_transform_enabled=getattr(cfg, "train_scalar_transform", False))
    return net.to(device)


def torch_seed(_obs_dim: int, seed: int) -> None:
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)


def run_policy(net: MuZeroNet, features: np.ndarray, mu: np.ndarray, dates,
               start: int, end: int, cfg: Config, use_risk: bool = True,
               verbose: bool = False, ohlcv: pd.DataFrame | None = None) -> pd.DataFrame:
    """Greedy (tau=0) replay of [start, end) with the risk governor active.

    `ohlcv` is only needed when `mcts_chance_sampler == "kronos"`: it is the
    raw OHLCV frame the scenario model forecasts from (causally sliced).

    Windowed observations burn in: the slice is extended obs_window-1 bars
    backwards (when available) so the first test decision sees real history
    instead of zero-padding -- all strictly pre-test data."""
    burn = min(cfg.obs_window - 1, start) if cfg.obs_window > 1 else 0
    lo = start - burn
    env = TradingEnv(features[lo:end], mu[lo:end],
                     dates=dates[lo:end] if dates is not None else None,
                     fee_rate=cfg.env_fee_rate, n_actions=cfg.env_n_actions,
                     obs_window=cfg.obs_window,
                     slippage_rate=getattr(cfg, 'env_slippage_rate', 0.0),
                     bars_per_day=max(1, round(getattr(cfg, 'data_bars_per_year', 365) / 365)),
                     long_only=getattr(cfg, 'env_long_only', False))
    gov = RiskGovernor(cfg) if use_risk else None
    if gov is not None:
        # warm the vol estimate with pre-test asset returns (causal)
        warm = mu[max(0, start - 200):start]
        for r in warm[-100:]:
            gov.observe_asset_return(float(r))
    sampler = None
    sampler_kind = cfg.mcts_chance_sampler
    if cfg.mcts_chance_scenarios > 0:
        from .kronos import get_sampler
        if sampler_kind == "kronos":
            if ohlcv is None:
                raise ValueError("kronos scenario sampler needs `ohlcv` df")
            sampler = get_sampler("kronos", model_name=cfg.kronos_model,
                                  device=auto_device(cfg))
        else:
            sampler = get_sampler("bootstrap")
    obs = env.reset(start=burn)   # first decision at global `start`, full history
    rows = []
    done = False
    while not done:
        res = run_mcts(net, obs, cfg, training=False)
        action = res["action"]
        if sampler is not None:
            # Phase-2 hook (expectimax-lite): re-score root actions against
            # sampled market paths and let the scenarios shift visit counts.
            # Context is causal: bars/returns through the current decision bar.
            cut = start + (env.i - burn) + 1
            context = ohlcv.iloc[:cut] if sampler_kind == "kronos" else mu[:cut]
            action = _chance_rerank(net, obs, res, sampler, context, cfg)
        scale = 1.0
        if gov is not None and cfg.risk_apply_vol_target:
            scale = gov.position_scale(env.w)
        obs, reward, done, info = env.step(action, size_scale=scale)
        if gov is not None:
            gov.observe_asset_return(info["mu"])
            ok, reasons = gov.check(info)
            if not ok:
                env.force_flat()
                if verbose:
                    print(f"  [kill-switch] {info['date']}: {'; '.join(reasons)} -> flat")
        rows.append({
            "date": info["date"], "action": action, "position": info["position"],
            "size_scale": scale,
            "reward": reward, "mu": info["mu"], "fee": info["fee"],
            "equity": info["equity"], "drawdown": info["drawdown"],
        })
    return pd.DataFrame(rows)


def _chance_rerank(net: MuZeroNet, obs: np.ndarray, mcts_res: dict, sampler,
                   context, cfg: Config) -> int:
    """Re-score the root's visit counts with scenario-path Q values.

    Each action's scenario Q (averaged discounted reward over sampled market
    paths) is centered and added to its visit count at `mcts_chance_weight`
    of the simulation budget -- bounded, so scenarios can veto a weak visit
    leader but not override a strong one."""
    from .kronos import scenario_q
    q = scenario_q(net, obs, list(range(net.n_actions)), sampler,
                   context, horizon=cfg.mcts_chance_horizon,
                   n_scenarios=cfg.mcts_chance_scenarios, cfg=cfg)
    visits = mcts_res["visits"].astype(np.float64)
    qv = np.array([q[a] for a in range(net.n_actions)])
    q_centered = qv - qv.mean()
    q_norm = q_centered / (np.abs(q_centered).max() + 1e-9)   # in [-1, 1]
    budget = cfg.mcts_chance_weight * visits.sum()
    return int((visits + budget * q_norm).argmax())


def buy_hold(mu: np.ndarray, start: int, end: int) -> np.ndarray:
    return mu[start + 1:end]     # hold 1 unit through the window


# ------------------------------------------------------------------- windows
def walk_forward_windows(T: int, cfg: Config):
    """Yield (train_start, train_end, test_start, test_end) with purge/embargo."""
    tw, te_w, purge, test = (cfg.eval_train_window, cfg.eval_test_window,
                             cfg.eval_purge, cfg.eval_test_window)
    t0 = tw + purge                       # first test needs one train window behind it
    while t0 + test <= T:
        train_end = t0 - purge            # embargo before test
        train_start = 0 if cfg.eval_anchored else max(0, train_end - tw)
        if train_end - train_start >= 252:  # need >= 1y to fit features honestly
            yield train_start, train_end, t0, min(t0 + test, T)
        t0 += test


def fit_on_window(net: MuZeroNet, features, mu, dates, cfg: Config,
                  train_start: int, train_end: int, seed: int,
                  buffer: ReplayBuffer | None = None,
                  trainer: MuZeroTrainer | None = None) -> dict:
    """Self-play + training inside a training window.

    With a shared `buffer`/`trainer` (warm-start mode) experience accumulates
    across windows; otherwise each window trains from scratch."""
    rng = np.random.default_rng(seed)
    if buffer is None:
        buffer = ReplayBuffer(capacity=cfg.buffer_capacity, seed=seed,
                              alpha=cfg.buffer_priority_alpha,
                              is_beta=cfg.buffer_is_beta)
    # burn-in: extend the slice backwards so windowed observations inside the
    # training range carry real history instead of zero-padding
    burn = (cfg.obs_window - 1) if cfg.obs_window > 1 else 0
    lo = max(0, train_start - burn)
    env = TradingEnv(features[lo:train_end], mu[lo:train_end],
                     dates=None, fee_rate=cfg.env_fee_rate,
                     n_actions=cfg.env_n_actions, obs_window=cfg.obs_window,
                     slippage_rate=getattr(cfg, 'env_slippage_rate', 0.0),
                     bars_per_day=max(1, round(getattr(cfg, 'data_bars_per_year', 365) / 365)),
                     long_only=getattr(cfg, 'env_long_only', False))
    if trainer is None:
        trainer = MuZeroTrainer(net, cfg)
    losses = {}
    for g in range(cfg.eval_wf_games):
        game = play_episode(env, net, cfg, rng, training=True)
        buffer.append(game, trainer.value_scale)
        losses = trainer.train_epochs(buffer, cfg.eval_wf_epochs)
    return losses


def walk_forward(features: np.ndarray, mu: np.ndarray, dates, cfg: Config,
                 out_dir: Path, tag: str = "wf",
                 ohlcv: pd.DataFrame | None = None) -> dict:
    """Full walk-forward: fit per window, test out-of-sample, stitch results."""
    out_dir.mkdir(parents=True, exist_ok=True)
    T = len(mu)
    windows = list(walk_forward_windows(T, cfg))
    stitched: list[np.ndarray] = []
    per_window = []
    device = auto_device(cfg)
    net = warm_buf = warm_trainer = None
    for w_i, (ts_, te_, vs, ve) in enumerate(windows):
        # warm start: one persistent net + buffer + trainer across windows --
        # production-style periodic retraining, still strictly causal since
        # each test window was embargoed before its fit began.
        if not cfg.eval_warm_start or net is None:
            net = build_net(features.shape[1], cfg, device,
                            cfg.train_seed + w_i)
        if cfg.eval_warm_start:
            if warm_buf is None:
                warm_buf = ReplayBuffer(
                    capacity=cfg.buffer_capacity, seed=cfg.train_seed,
                    alpha=cfg.buffer_priority_alpha,
                    is_beta=cfg.buffer_is_beta)
                warm_trainer = MuZeroTrainer(net, cfg)
            fit_on_window(net, features, mu, dates, cfg, ts_, te_,
                          seed=cfg.train_seed + w_i, buffer=warm_buf,
                          trainer=warm_trainer)
        else:
            fit_on_window(net, features, mu, dates, cfg, ts_, te_,
                          seed=cfg.train_seed + w_i)
        df = run_policy(net, features, mu, dates, vs, ve, cfg, ohlcv=ohlcv)
        stitched.append(df["reward"].to_numpy())
        bpy = getattr(cfg, "data_bars_per_year", 365)
        stats = M.summary(df["reward"].to_numpy(), periods=bpy,
                          positions=df["position"].to_numpy())
        bh = M.summary(buy_hold(mu, vs, ve), periods=bpy)
        per_window.append({
            "window": w_i,
            "test_range": f"{df['date'].iloc[0]} .. {df['date'].iloc[-1]}",
            "agent": stats, "buy_hold": bh,
        })
        # incremental persistence: a crash at window 40 must not waste 39
        pos = df["position"].to_numpy()
        pos_stats = {
            "mean_exposure": round(float(np.mean(np.abs(pos))), 3),
            "pct_short": round(float((pos < -0.01).mean()), 3),
            "pct_flat": round(float((np.abs(pos) <= 0.01).mean()), 3),
            "pct_long": round(float((pos > 0.01).mean()), 3),
        }
        partial = Path(out_dir) / f"{tag}_partial.jsonl"
        with partial.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"window": w_i,
                                 "test_range": per_window[-1]["test_range"],
                                 "agent": stats, "buy_hold": bh,
                                 "positions": pos_stats}) + "\n")
        print(f"  W{w_i:02d} {df['date'].iloc[0]}..{df['date'].iloc[-1]} "
              f"agent SR {stats['sharpe']:+.2f} ret {stats['total_return']:+.1%} | "
              f"B&H SR {bh['sharpe']:+.2f} ret {bh['total_return']:+.1%}")
    if not stitched:
        raise RuntimeError("no walk-forward windows fit in the data")
    agent_ret = np.concatenate(stitched)
    bh_ret = np.concatenate([buy_hold(mu, vs, ve) for (_a, _b, vs, ve) in windows])
    result = {
        "tag": tag,
        "agent": M.summary(agent_ret, periods=getattr(cfg, "data_bars_per_year", 365)),
        "buy_hold": M.summary(bh_ret, periods=getattr(cfg, "data_bars_per_year", 365)),
        "n_windows": len(windows),
        "per_window": per_window,
    }
    # blueprint anti-overfitting rule: per-regime breakdown of the stitched
    # out-of-sample stream; any regime block with maxDD > 25% fails the run
    from .regime import regime_report
    bh_mu = np.concatenate([buy_hold(mu, vs, ve) for (_a, _b, vs, ve) in windows])
    n = min(len(agent_ret), len(bh_mu))
    result["regimes"] = regime_report(
        agent_ret[:n], bh_mu[:n],
        periods=getattr(cfg, "data_bars_per_year", 365),
        window=min(200, max(20, n // 10)))
    # headline honesty metric: deflate the stitched OOS sharpe by the number
    # of registered experiments -- the blueprint's primary anti-overfit test
    from .dsr import deflated_sharpe
    n_trials = 1
    try:
        ledger = Path(out_dir) / "experiments.jsonl"
        if ledger.exists():
            n_trials = max(1, sum(1 for ln in ledger.read_text().splitlines() if ln.strip()))
    except Exception:
        pass
    result["dsr"] = deflated_sharpe(
        agent_ret[:n], n_trials=n_trials,
        periods=getattr(cfg, "data_bars_per_year", 365))
    # artifacts: equity curve + plot + registry
    eq = pd.DataFrame({
        "agent_equity": M.equity_curve(agent_ret),
        "bh_equity": M.equity_curve(bh_ret),
    })
    eq.to_csv(out_dir / f"{tag}_equity.csv", index=False)
    _plot_equity(out_dir / f"{tag}_equity.png", eq)
    _register(out_dir, cfg, result)
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(result, indent=2, default=str))
    return result


def _plot_equity(path: Path, eq: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=120)
    ax.plot(eq["agent_equity"], label="MarketZero agent (OOS)", lw=1.4)
    ax.plot(eq["bh_equity"], label="Buy & hold", lw=1.4, alpha=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("out-of-sample day")
    ax.set_ylabel("equity (log)")
    ax.set_title("Walk-forward out-of-sample equity — net of fees, kill-switch active")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _register(out_dir: Path, cfg: Config, result: dict) -> None:
    """Append to the experiment registry: multiple-testing honesty ledger."""
    cfg_hash = hashlib.md5(json.dumps(cfg.to_dict(), sort_keys=True).encode()).hexdigest()[:10]
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "cfg_hash": cfg_hash,
        "agent": result["agent"], "buy_hold": result["buy_hold"],
        "n_windows": result["n_windows"],
    }
    reg = out_dir / "experiments.jsonl"
    n_prev = 0
    if reg.exists():
        n_prev = sum(1 for _ in reg.open(encoding="utf-8"))
    with reg.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    result["prior_registered_runs"] = n_prev
