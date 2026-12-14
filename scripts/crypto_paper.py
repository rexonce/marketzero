"""Forward paper-trading tracker for the crypto cross-sectional L/S alpha book.

THE forward validation clock for MarketZero's strongest research candidate:
the dollar-neutral crypto sleeve (vol-structure + momentum persistence factors)
with production execution economics (smoothed signal, no-trade band, 15bps
taker cost model). Every newly closed 4h bar is a permanent, timestamped,
out-of-sample decision -- the record cannot be rewritten by later research.

  python scripts/crypto_paper.py --once          # process new bars once
  python scripts/crypto_paper.py --loop          # persistent daemon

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

from marketzero import metrics as M
from marketzero.alpha_search import AlphaPool
from marketzero.config import Config
from marketzero.crypto_universe import DEFAULT_CRYPTO_UNIVERSE, load_crypto_universe
from marketzero.meta_portfolio import build_action_book
from marketzero.portfolio_env import PortfolioEnv


def _decisions_path(out_dir: Path) -> Path:
    return out_dir / "crypto_paper_decisions.jsonl"


def _status_path(out_dir: Path) -> Path:
    return out_dir / "crypto_paper_status.json"


def _load_decisions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def replay(cfg: Config, universe, decisions: list[dict]) -> tuple[list[dict], np.ndarray]:
    """Deterministically replay the decision log through PortfolioEnv with exact
    cost/band semantics. Returns per-bar curve rows and final weights."""
    feats = np.zeros((universe.n_bars, universe.n_assets, 1), dtype=np.float32)
    env = PortfolioEnv(
        feats, universe.close_to_close_ret,
        open_to_open_ret=universe.open_to_open_ret,
        dates=universe.dates, symbols=universe.symbols,
        execution="close",
        fee_rate=cfg.env_fee_rate, slippage_rate=cfg.env_slippage_rate,
        short_borrow_rate=cfg.env_short_borrow_rate,
        bars_per_year=cfg.data_bars_per_year,
        long_only=False, market_neutral=False,
        max_weight=cfg.env_max_weight,
        max_gross_leverage=cfg.env_max_gross_leverage,
        rebalance_band=cfg.env_rebalance_band,
    )
    if not decisions:
        return [], np.zeros(universe.n_assets)
    first = decisions[0]["bar_index"]
    end_bar = universe.n_bars
    if end_bar - first < 3:
        return [], np.asarray(decisions[-1]["weights"], dtype=np.float64)

    env.reset(start=first, episode_len=end_bar - first - 2)
    curve: list[dict] = []
    di = 0
    cur_w = np.zeros(universe.n_assets)
    for step_bar in range(first, end_bar - 1):
        while di < len(decisions) and decisions[di]["bar_index"] == step_bar:
            cur_w = np.asarray(decisions[di]["weights"], dtype=np.float64)
            di += 1
        try:
            _, reward, done, info = env.step(cur_w)
        except IndexError:
            break
        curve.append({
            "bar": int(step_bar),
            "date": str(info["date"]),
            "reward": round(float(reward), 7),
            "equity": round(float(info["equity"]), 6),
            "turnover": round(float(info["turnover"]), 5),
        })
        if done:
            break
    return curve, cur_w


def paper_cycle(cfg: Config, pool_path: Path, out_dir: Path, verbose: bool = True) -> dict:
    pool = AlphaPool.load_json(pool_path)
    universe = load_crypto_universe(
        symbols=list(cfg.data_universe) if cfg.data_universe else list(DEFAULT_CRYPTO_UNIVERSE),
        interval=cfg.data_crypto_interval, start=cfg.data_start,
        cache_dir=cfg.resolved_path(cfg.data_crypto_cache_dir),
        use_proxy=cfg.data_crypto_use_proxy, warn_survivorship=False,
    )
    book = build_action_book(
        universe, pool, long_only=cfg.env_long_only,
        max_weight=cfg.env_max_weight,
        max_gross_leverage=cfg.env_max_gross_leverage,
        smooth_span=cfg.env_book_smooth_span,
        bars_per_day=max(1, round(cfg.data_bars_per_year / 365)),
    )
    a_ls = list(book.action_names).index("LS_FULL")

    dpath = _decisions_path(out_dir)
    decisions = _load_decisions(dpath)
    n = universe.n_bars
    last_close_bar = n - 1

    have = any(d["bar_index"] == last_close_bar for d in decisions)
    if not have:
        w = book.weights_at(last_close_bar, a_ls)
        rec = {
            "bar_index": int(last_close_bar),
            "date": str(universe.dates[last_close_bar]),
            "weights": [round(float(x), 6) for x in w],
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        decisions.append(rec)
        dpath.parent.mkdir(parents=True, exist_ok=True)
        with dpath.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if verbose:
            top_long = sorted(zip(universe.symbols, w), key=lambda kv: -kv[1])[:4]
            top_short = sorted(zip(universe.symbols, w), key=lambda kv: kv[1])[:4]
            print(f"new decision @ {rec['date']}: long {[(s, round(x,3)) for s,x in top_long]} "
                  f"short {[(s, round(x,3)) for s,x in top_short]}")

    curve, last_w = replay(cfg, universe, decisions)
    status: dict = {
        "as_of": str(universe.dates[last_close_bar]),
        "n_decisions": len(decisions),
        "bars_tracked": len(curve),
        "updated": datetime.now(timezone.utc).isoformat(),
    }
    if curve:
        rets = np.array([c["reward"] for c in curve])
        status["equity"] = round(float(curve[-1]["equity"]), 6)
        status["total_return"] = round(float(np.expm1(rets.sum())), 4)
        status["avg_turnover"] = round(float(np.mean([c["turnover"] for c in curve])), 5)
        if len(rets) > 12 and rets.std() > 1e-12:
            status["sharpe"] = round(float(rets.mean() / rets.std() * np.sqrt(cfg.data_bars_per_year)), 3)
        # benchmark: equal-weight crypto basket over the same bars
        first_bar = curve[0]["bar"]
        btc_idx = universe.symbols.index("BTCUSDT") if "BTCUSDT" in universe.symbols else 0
        bench = universe.close_to_close_ret[first_bar + 1:first_bar + 1 + len(rets), btc_idx][:len(rets)]
        if len(bench) == len(rets):
            status["btc_benchmark_ret"] = round(float(np.expm1(bench.sum())), 4)
    _status_path(out_dir).write_text(json.dumps(status, indent=1))

    if verbose:
        print(f"crypto paper: {status.get('bars_tracked', 0)} bars tracked | "
              f"equity {status.get('equity', 1.0):.4f} | "
              f"btc {status.get('btc_benchmark_ret', 0.0):+.1%} | "
              f"sharpe {status.get('sharpe', 'n/a')}")
    return status


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/super_crypto_4h.yaml")
    ap.add_argument("--pool", default="artifacts/super_crypto/super_alpha_pool.json")
    ap.add_argument("--out-dir", default="artifacts/crypto_paper")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    out_dir = cfg.resolved_path(args.out_dir)
    pool_path = cfg.resolved_path(args.pool)

    if args.loop:
        print("crypto paper loop: 4h decision cycle (ctrl-C to stop). Paper only.")
        while True:
            try:
                paper_cycle(cfg, pool_path, out_dir)
            except Exception as exc:
                print(f"cycle error: {exc}")
            time.sleep(3600)      # check hourly; decisions are per-4h-bar
    else:
        paper_cycle(cfg, pool_path, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
