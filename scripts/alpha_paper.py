"""Forward paper-trading tracker for a discovered AlphaPool.

The ultimate validation: paper-tracks the composite factor book against real
incoming market data with exact PortfolioEnv semantics (next-open fills,
drift-aware turnover costs, short-borrow). State is a decision log; every
cycle replays deterministically through PortfolioEnv, so accounting can never
drift from the environment's own math.

  python scripts/alpha_paper.py --pool artifacts/alpha_pool_wide_v1.json --once
  python scripts/alpha_paper.py --pool artifacts/alpha_pool_wide_v1.json --loop

Paper only -- no order execution exists anywhere in this repo.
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

from marketzero.alpha_search import AlphaPool, extract_base_panels, signal_to_weights
from marketzero.alpha_search.search import augment_equity_features
from marketzero.config import Config
from marketzero.equities import PanelFeatureScaler, load_equity_universe
from marketzero.portfolio_env import PortfolioEnv


def _decisions_path(out_dir: Path) -> Path:
    return out_dir / "alpha_paper_decisions.jsonl"


def _status_path(out_dir: Path) -> Path:
    return out_dir / "alpha_paper_status.json"


def _load_decisions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def replay(cfg: Config, universe, decisions: list[dict],
           end_bar: int) -> tuple[PortfolioEnv, list[dict]]:
    """Deterministically replay logged decisions through PortfolioEnv.

    Returns the env (with exact equity/positions) and per-bar equity curve.
    """
    panels = extract_base_panels(universe)
    zeros = np.zeros((universe.n_bars, universe.n_assets, 1), dtype=np.float32)
    env = PortfolioEnv(
        zeros,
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
    if not decisions or end_bar <= decisions[0]["bar_index"] + 1:
        return env, []

    first = decisions[0]["bar_index"]
    env.reset(start=first, episode_len=end_bar - first - 1)
    curve = []
    di = 0
    cur_w = np.zeros(universe.n_assets)
    for step_bar in range(first, end_bar - 1):
        while di < len(decisions) and decisions[di]["bar_index"] == step_bar:
            cur_w = np.asarray(decisions[di]["weights"], dtype=np.float64)
            di += 1
        _obs, reward, done, info = env.step(cur_w)
        curve.append({"bar": info["index"], "date": str(info["date"]),
                      "reward": round(reward, 6), "equity": round(info["equity"], 6)})
        if done:
            break
    return env, curve


def paper_cycle(cfg: Config, pool_path: Path, out_dir: Path, verbose: bool = True) -> dict:
    pool = AlphaPool.load_json(pool_path)
    symbols = list(cfg.data_universe)
    universe = load_equity_universe(
        symbols=symbols, start=cfg.data_start,
        cache_dir=cfg.resolved_path(cfg.data_equities_cache_dir),
        warn_survivorship=False,
    )
    dpath = _decisions_path(out_dir)
    decisions = _load_decisions(dpath)
    n = universe.n_bars
    last_close_bar = n - 1

    # decide at the newest close if not yet decided
    have = any(d["bar_index"] == last_close_bar for d in decisions)
    if not have:
        panels = extract_base_panels(universe)
        comp = pool.composite_signal(panels)
        w = signal_to_weights(comp[last_close_bar], long_only=cfg.env_long_only)
        rec = {"bar_index": int(last_close_bar), "date": str(universe.dates[last_close_bar]),
               "weights": [round(float(x), 6) for x in w],
               "ts": datetime.now(timezone.utc).isoformat()}
        decisions.append(rec)
        dpath.parent.mkdir(parents=True, exist_ok=True)
        with dpath.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if verbose:
            print(f"new decision at close {rec['date']}: "
                  f"gross={np.abs(w).sum():.2f} long={w[w>0].sum():+.2f} short={w[w<0].sum():+.2f}")

    # replay everything through the exact env semantics
    env, curve = replay(cfg, universe, decisions, last_close_bar + 1)
    equity = curve[-1]["equity"] if curve else 1.0
    status = {
        "as_of": str(universe.dates[last_close_bar]),
        "equity": round(float(equity), 6),
        "n_decisions": len(decisions),
        "bars_tracked": len(curve),
        "updated": datetime.now(timezone.utc).isoformat(),
    }
    if curve:
        rets = np.array([c["reward"] for c in curve])
        if len(rets) > 5 and rets.std() > 1e-12:
            status["sharpe"] = round(float(rets.mean() / rets.std() * np.sqrt(cfg.data_bars_per_year)), 3)
        status["total_return"] = round(float(np.expm1(rets.sum()) - 1.0), 4)
    _status_path(out_dir).write_text(json.dumps(status, indent=1))

    if verbose:
        print(f"paper equity: {status['equity']:.4f} over {status['bars_tracked']} tracked bars"
              + (f" | sharpe {status.get('sharpe')}" if "sharpe" in status else ""))
    return status


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--config", default="configs/equities_us_wide.yaml")
    ap.add_argument("--out-dir", default="artifacts")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    out_dir = cfg.resolved_path(args.out_dir)
    pool_path = cfg.resolved_path(args.pool)

    if args.loop:
        print("alpha paper loop: daily cycle (ctrl-C to stop). Paper only.")
        while True:
            try:
                paper_cycle(cfg, pool_path, out_dir)
            except Exception as exc:
                print(f"cycle error: {exc}")
            time.sleep(6 * 3600)      # check twice a day; decisions are daily
    else:
        paper_cycle(cfg, pool_path, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
