"""Train the MuZero agent by self-play on a slice of history (P1)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.actor import play_episode
from marketzero.buffer import ReplayBuffer
from marketzero.config import Config
from marketzero.data import FeatureScaler
from marketzero.dataset import load_market_data
from marketzero.environment import TradingEnv
from marketzero.models import MuZeroNet
from marketzero.trainer import MuZeroTrainer, save_checkpoint


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--iters", type=int, default=20, help="self-play/training iterations")
    ap.add_argument("--out", default="artifacts/marketzero.pt")
    ap.add_argument("--train-frac", type=float, default=0.7,
                    help="fit only on the first fraction of history (rest is OOS)")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config) if args.config else Config()
    np.random.seed(cfg.train_seed)
    import torch
    torch.manual_seed(cfg.train_seed)
    if cfg.train_device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = cfg.train_device

    df, feats, logret, source = load_market_data(cfg)
    cut = int(len(df) * args.train_frac)
    scaler = FeatureScaler().fit(feats.to_numpy()[:cut])
    Xs = scaler.transform(feats.to_numpy())
    mu = logret.to_numpy()

    env = TradingEnv(Xs[:cut], mu[:cut], dates=list(df.index[:cut]),
                     fee_rate=cfg.env_fee_rate, n_actions=cfg.env_n_actions,
                     obs_window=cfg.obs_window,
                     slippage_rate=getattr(cfg, 'env_slippage_rate', 0.0),
                     bars_per_day=max(1, round(getattr(cfg, 'data_bars_per_year', 365) / 365)),
                     long_only=getattr(cfg, 'env_long_only', False))
    net = MuZeroNet(env.n_features, cfg.env_n_actions, cfg.model_hidden,
                    cfg.model_latent, cfg.model_support,
                    window=cfg.obs_window, n_feat=Xs.shape[1],
                    tx_layers=cfg.model_tx_layers,
                    reward_scale=getattr(cfg, "train_reward_scale", 1.0),
                    chance_codes=getattr(cfg, "model_chance_codes", 0),
                    scalar_transform_enabled=getattr(cfg, "train_scalar_transform", False)).to(device)
    trainer = MuZeroTrainer(net, cfg)
    buffer = ReplayBuffer(capacity=cfg.buffer_capacity, seed=cfg.train_seed,
                          alpha=cfg.buffer_priority_alpha,
                          is_beta=cfg.buffer_is_beta)
    rng = np.random.default_rng(cfg.train_seed)

    out_path = cfg.resolved_path(args.out)
    log_path = out_path.with_suffix(".log.jsonl")
    print(f"data={source} bars={len(df)} train=[0..{cut}) params={net.param_count():,} device={device}")
    t0 = time.time()
    for it in range(1, args.iters + 1):
        ep_ret, ep_dd = [], []
        for _ in range(cfg.train_games_per_iter):
            game = play_episode(env, net, cfg, rng, training=True)
            buffer.append(game, trainer.value_scale)
            ep_ret.append(float(np.exp(sum(game.rewards)) - 1.0))
            eq = np.exp(np.cumsum(game.rewards))
            ep_dd.append(float((1 - eq / np.maximum.accumulate(eq)).max()))
        losses = trainer.train_epochs(buffer, cfg.train_epochs_per_iter)
        reanalysed = 0
        if cfg.train_reanalyze_games > 0 and buffer.games:
            from marketzero.actor import reanalyze_game
            for _ in range(min(cfg.train_reanalyze_games, len(buffer.games))):
                g_old = buffer.games[int(rng.integers(0, len(buffer.games)))]
                reanalyze_game(g_old, net, cfg)
                buffer.refresh_priorities(g_old, trainer.value_scale)
                reanalysed += 1
        rec = {"iter": it, "games": cfg.train_games_per_iter,
               "reanalysed": reanalysed,
               "mean_episode_return": round(float(np.mean(ep_ret)), 4),
               "mean_episode_maxdd": round(float(np.mean(ep_dd)), 4),
               "buffer_steps": buffer.total_steps(), "elapsed_s": round(time.time() - t0, 1),
               **{f"loss_{k}": round(v, 5) for k, v in losses.items()},
               "ts": datetime.now(timezone.utc).isoformat()}
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"  it{it:03d} ep_ret {rec['mean_episode_return']:+.2%} "
              f"ep_maxDD {rec['mean_episode_maxdd']:.1%} "
              f"loss p/v/r {rec['loss_policy']:.3f}/{rec['loss_value']:.3f}/{rec['loss_reward']:.3f} "
              f"[{rec['elapsed_s']}s]")
        if it % 5 == 0 or it == args.iters:
            save_checkpoint(out_path, net, cfg, scaler,
                            {"iterations": it, "source": source})
    print(f"checkpoint -> {out_path}\nlog        -> {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
