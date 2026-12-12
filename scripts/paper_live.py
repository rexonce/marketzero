"""Live paper trading: forward-test the trained agent on real incoming bars.

This is the blueprint's 6-month forward-test harness. It does NOT execute
orders anywhere -- it paper-tracks decisions against real market data as it
arrives, with exactly the environment's cost/risk semantics:

  decision at close of bar t  ->  pays turnover cost now, earns bar t+1

State persists across restarts in artifacts/paper_state_<tf>.json, every
bar is logged to artifacts/paper_log_<tf>.jsonl. Run it once per bar close
(--once, e.g. from a scheduler) or as a self-timed loop (--loop).

  python scripts/paper_live.py --config configs/intra_1h.yaml \
      --checkpoint artifacts/mz_1h.pt --once

Live trading is not implemented anywhere in this repo, by design.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero.config import Config
from marketzero.data import FeatureScaler
from marketzero.dataset import load_market_data
from marketzero.environment import action_to_position
from marketzero.mcts import run_mcts
from marketzero.risk import RiskGovernor
from marketzero.trainer import load_checkpoint

TF_MINUTES = {"15m": 15, "1h": 60, "4h": 240, "1d": 1440}


def _state_path(out_dir: Path, tf: str) -> Path:
    return out_dir / f"paper_state_{tf}.json"


def _log_path(out_dir: Path, tf: str) -> Path:
    return out_dir / f"paper_log_{tf}.jsonl"


def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {
        "position": 0.0,           # effective exposure currently held
        "equity": 1.0,
        "peak": 1.0,
        "pending": None,           # decision awaiting its accrual bar
        "last_close": None,        # ISO time of last processed bar close
        "halted": False,
        "started": datetime.now(timezone.utc).isoformat(),
    }


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=1))


def paper_cycle(cfg: Config, checkpoint: Path, out_dir: Path,
                device: str = "cpu", verbose: bool = True) -> dict:
    """One paper-trading cycle: settle accrued bars, decide on the newest."""
    tf = cfg.data_timeframe
    spath, lpath = _state_path(out_dir, tf), _log_path(out_dir, tf)
    state = load_state(spath)

    net, ckpt_cfg, payload = load_checkpoint(checkpoint, device)
    if getattr(cfg, "env_long_only", False) != getattr(ckpt_cfg, "env_long_only", False):
        raise ValueError(
            f"config/checkpoint mismatch on env_long_only "
            f"(config={getattr(cfg, 'env_long_only', False)}, "
            f"checkpoint={getattr(ckpt_cfg, 'env_long_only', False)})"
        )
    scaler = FeatureScaler.from_state(payload["scaler"]) if payload.get("scaler") else None
    df, feats, logret, src = load_market_data(cfg)   # loader refreshes the tail
    is_synthetic = src.startswith("synthetic")
    has_history = (
        "is_synthetic" in state
        or state.get("pending") is not None
        or state.get("last_close") is not None
    )
    if has_history and bool(state.get("is_synthetic", False)) != is_synthetic:
        prev_kind = "synthetic" if state.get("is_synthetic", False) else "real"
        raise ValueError(
            f"paper state source mismatch: existing state is {prev_kind} "
            f"but loaded data is {src!r}; use a separate --out-dir or reset {spath}"
        )
    state["is_synthetic"] = is_synthetic
    X = feats.to_numpy()
    if scaler is not None:
        X = scaler.transform(X)
    mu = logret.to_numpy()
    n = len(df)

    cost_rate = cfg.env_fee_rate + getattr(cfg, "env_slippage_rate", 0.0)
    gov = RiskGovernor(cfg)
    for r in mu[max(0, n - 500):n]:           # warm vol estimate causally
        gov.observe_asset_return(float(r))
    if state["halted"]:
        gov.state.halted = True
        gov.state.reasons = ["carried halt"]

    events = []
    # ---- settle the pending decision over every closed bar since then ----
    pend = state["pending"]
    if pend is not None:
        t_dec = pend["bar_index"]
        accrued = False
        # bars t_dec+1 .. n-1 have now closed; the position accrues each
        for j in range(t_dec + 1, n):
            accrued = True
            w = pend["w_new"]
            r_simple = float(np.expm1(mu[j]))
            wealth = max(1.0 + w * r_simple, 1e-8)
            reward = float(np.log(wealth))     # cost was charged at decision
            state["equity"] *= float(np.exp(reward))
            state["peak"] = max(state["peak"], state["equity"])
            events.append({"type": "accrual", "bar": j,
                           "date": str(df.index[j]), "w": w,
                           "mu": round(float(mu[j]), 6),
                           "reward": round(reward, 6),
                           "equity": round(state["equity"], 6)})
            dd = 1.0 - state["equity"] / state["peak"]
            bars_day = max(1, round(getattr(cfg, "data_bars_per_year", 365) / 365))
            recent = [e["reward"] for e in events[-bars_day:] if e["type"] == "accrual"]
            day_loss = max(0.0, -float(np.sum(recent))) if recent else 0.0
            ok, reasons = gov.check({"drawdown": dd, "daily_loss": day_loss})
            if not ok:
                state["halted"] = True
                events.append({"type": "HALT", "bar": j, "reasons": reasons})
                break
        # only settle when at least one accrual bar has actually closed --
        # otherwise the decision stays pending and its first bar is not lost
        if accrued:
            state["position"] = pend["w_new"] if not state["halted"] else 0.0
            state["pending"] = None

    # ---- decide on the newest closed bar (unless halted) ----
    last = n - 1
    already = state.get("last_close") == str(df.index[last])
    if not state["halted"] and not already:
        # windowed observation ending at `last`, real history behind it
        W = cfg.obs_window
        lo = max(0, last - W + 1)
        win = X[lo:last + 1]
        if len(win) < W:
            win = np.vstack([np.zeros((W - len(win), X.shape[1]), dtype=np.float32), win])
        obs = np.concatenate([win.flatten(), [state["position"]]]).astype(np.float32)
        res = run_mcts(net, obs, cfg, training=False)
        action = int(res["action"])
        scale = gov.position_scale(state["position"]) if cfg.risk_apply_vol_target else 1.0
        w_new = float(action_to_position(
            action, cfg.env_n_actions, getattr(cfg, "env_long_only", False)) * scale)
        fee = cost_rate * abs(w_new - state["position"])
        state["equity"] *= float(np.exp(-fee))   # turnover cost hits now
        state["pending"] = {"bar_index": last, "w_new": w_new, "action": action}
        state["last_close"] = str(df.index[last])
        dec = ("SHORT" if w_new < 0 else "LONG" if w_new > 0 else "FLAT")
        events.append({"type": "decision", "bar": last, "date": str(df.index[last]),
                       "decision": dec, "w": round(w_new, 4), "scale": round(scale, 3),
                       "confidence": round(float(res["policy"].max()), 3),
                       "root_value": round(float(res.get("root_value", 0.0)), 4),
                       "fee": round(fee, 6), "equity": round(state["equity"], 6)})
        if verbose:
            print(f"[{tf}] {df.index[last]}  {dec} size={w_new:+.2f} "
                  f"conf={res['policy'].max():.0%} equity={state['equity']:.4f}")
    elif verbose and already:
        print(f"[{tf}] no new closed bar yet (last: {df.index[last]})")

    for e in events:
        e["ts"] = datetime.now(timezone.utc).isoformat()
        with lpath.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(e) + "\n")
    save_state(spath, state)
    return state


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", default="artifacts")
    ap.add_argument("--once", action="store_true", help="single cycle then exit")
    ap.add_argument("--loop", action="store_true", help="self-timed continuous loop")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    out_dir = cfg.resolved_path(args.out_dir)
    ckpt = cfg.resolved_path(args.checkpoint)

    if args.loop:
        minutes = TF_MINUTES.get(cfg.data_timeframe, 60)
        print(f"paper loop [{cfg.data_timeframe}]: cycle every {minutes}min "
              f"(ctrl-C to stop). Live execution does not exist in this repo.")
        while True:
            try:
                paper_cycle(cfg, ckpt, out_dir, args.device)
            except Exception as exc:                       # never die silently
                print(f"cycle error: {exc}")
            time.sleep(minutes * 60)
    else:
        paper_cycle(cfg, ckpt, out_dir, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
