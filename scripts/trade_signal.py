"""Live signal: what does the trained agent say RIGHT NOW?

Loads a trained checkpoint, refreshes the data tail, runs MCTS at the latest
bar, and prints an unambiguous BUY / SELL / HOLD decision with the position
size, confidence, search statistics, and risk state. Paper-only by design --
this script never touches an exchange.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.config import Config
from marketzero.dataset import load_market_data
from marketzero.environment import TradingEnv, action_to_position
from marketzero.mcts import run_mcts
from marketzero.risk import RiskGovernor
from marketzero.trainer import load_checkpoint

ACTION_FA = {
    "LONG": ("خرید / لانگ", "BUY"),
    "SHORT": ("فروش / شورت", "SELL"),
    "FLAT": ("خارج از بازار / نقد", "HOLD-OUT"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None,
                    help="optional config override (must match checkpoint dims)")
    ap.add_argument("--position", type=float, default=0.0,
                    help="current effective exposure in [-1, 1] (default 0.0 = flat)")
    args = ap.parse_args()

    net, ckpt_cfg, payload = load_checkpoint(Path(args.checkpoint))
    cfg = Config.from_yaml(args.config) if args.config else ckpt_cfg
    for f in ("env_n_actions", "env_long_only", "feat_window", "model_support",
              "model_chance_codes", "obs_window", "data_timeframe"):
        if getattr(cfg, f, None) != getattr(ckpt_cfg, f, None):
            raise SystemExit(f"config/checkpoint mismatch on {f}; "
                             "run without --config to use the checkpoint's own config")
    scaler_state = payload.get("scaler")
    if scaler_state is None:
        raise SystemExit("checkpoint has no scaler -- cannot reproduce features")
    from marketzero.data import FeatureScaler
    scaler = FeatureScaler.from_state(scaler_state)

    print(f"timeframe={cfg.data_timeframe}  refreshing data tail ...")
    df, feats, logret, source = load_market_data(cfg)
    Xs = scaler.transform(feats.to_numpy())
    mu = logret.to_numpy()

    env = TradingEnv(Xs, mu, dates=list(df.index), fee_rate=cfg.env_fee_rate,
                     n_actions=cfg.env_n_actions, obs_window=cfg.obs_window,
                     slippage_rate=getattr(cfg, 'env_slippage_rate', 0.0),
                     bars_per_day=max(1, round(getattr(cfg, 'data_bars_per_year', 365) / 365)),
                     long_only=getattr(cfg, 'env_long_only', False))
    last = len(df) - 1
    env.reset(start=last, episode_len=1)
    env.w = float(np.clip(args.position, -1.0, 1.0))
    obs = env.obs()
    res = run_mcts(net, obs, cfg, training=False)

    # vol-targeted size from causal history
    gov = RiskGovernor(cfg)
    for r in mu[max(0, last - 100):last]:
        gov.observe_asset_return(float(r))
    scale = gov.position_scale(env.w) if cfg.risk_apply_vol_target else 1.0

    long_only = getattr(cfg, "env_long_only", False)
    action = res["action"]
    target = action_to_position(action, cfg.env_n_actions, long_only)
    eff = target * scale
    side = "LONG" if eff > 0.01 else "SHORT" if eff < -0.01 else "FLAT"
    fa, en = ACTION_FA[side]
    close = df["close"].iloc[-1]
    when = df.index[-1]

    visits = res["visits"] / max(1, res["visits"].sum())
    print()
    print("=" * 64)
    print(f"  SIGNAL  [{cfg.data_timeframe}]  {when} UTC   close={close:,.0f}")
    print("=" * 64)
    print(f"  >>> {en}  ({fa})  size={abs(eff):.2f}x equity <<<")
    print()
    print("  action distribution (MCTS visit share):")
    labels = [action_to_position(a, cfg.env_n_actions, long_only)
              for a in range(cfg.env_n_actions)]
    for a, p in enumerate(visits):
        bar = "#" * int(round(30 * p))
        print(f"    pos {labels[a]:+.1f} : {p:5.1%} {bar}")
    print()
    print(f"  root value (expected discounted reward): {res['root_value']:+.4f}")
    print(f"  vol-target size scale: {scale:.2f}  (ann-vol targeting "
          f"{cfg.risk_vol_target if cfg.risk_vol_target else 'off'})")
    print(f"  confidence (top visit share): {visits.max():.1%}")
    print()
    print("  PAPER-ONLY signal. Not financial advice; live execution does not")
    print("  exist in this repo. Validate against walk-forward before trusting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
