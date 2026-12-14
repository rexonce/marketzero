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
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marketzero import metrics as M
from marketzero.alpha_search import AlphaPool
from marketzero.config import Config
from marketzero.crypto_universe import DEFAULT_CRYPTO_UNIVERSE, load_crypto_universe
from marketzero.intraday import TF_MINUTES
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




def _data_is_fresh(universe, interval: str, now: datetime | None = None) -> bool:
    """Whether the latest cached bar was already closed recently enough to trade.

    Binance kline indices are bar OPEN times. A decision may only be written after
    that bar's close; allowing arbitrarily old cache tails would backdate a new
    decision and credit already-known returns to it. Permit one interval plus a
    small operational grace period, but never into the next completed bar.
    """
    mins = TF_MINUTES[interval]
    close_ts = pd.Timestamp(universe.dates[-1]) + pd.Timedelta(minutes=mins)
    now_naive = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(tzinfo=None)
    age_min = (now_naive - close_ts).total_seconds() / 60.0
    # A closed-bar decision is operationally valid only in a short grace window
    # after that close. Waiting a substantial fraction of the next bar would make
    # the close-execution assumption untenable; waiting into/after the next close
    # would credit an already-known return.
    grace_min = min(30.0, mins * 0.25)
    return -1e-9 <= age_min <= grace_min + 1e-9




def _decision_bar(rec: dict, universe) -> int | None:
    """Map an append-only decision to the current calendar by timestamp.

    Bar indices are unstable when universe membership changes the aligned calendar;
    timestamps are the durable key. Missing timestamps mean the historical bar is
    unavailable in the current rectangular panel and must not be silently remapped.
    """
    if rec.get("date"):
        ts = pd.Timestamp(rec["date"])
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
        loc = universe.dates.get_indexer([ts])
        return int(loc[0]) if len(loc) and loc[0] >= 0 else None
    return int(rec["bar_index"])


def _pinned_universe_symbols(decisions: list[dict]) -> list[str] | None:
    """Freeze the experiment universe to the first symbol-aware decision.

    A paper-trading experiment is defined by its universe. Adding a coin later
    must start a new experiment/out-dir, not rewrite the aligned calendar under
    an existing append-only decision log.
    """
    for rec in decisions:
        if rec.get("symbols"):
            return list(rec["symbols"])
    return None


def _weights_from_record(rec: dict, universe) -> np.ndarray:
    """Decode a decision record into current universe order.

    New records carry an explicit symbol list; legacy records are positionally
    aligned to the universe that produced them. Explicit symbols make the
    append-only log auditable even if the configured universe changes later.
    """
    raw = np.asarray(rec["weights"], dtype=np.float64)
    syms = rec.get("symbols")
    if not syms:
        if raw.shape != (universe.n_assets,):
            raise ValueError(f"legacy weight width {raw.shape} != universe {universe.n_assets}")
        return raw
    out = np.zeros(universe.n_assets, dtype=np.float64)
    loc = {s: i for i, s in enumerate(universe.symbols)}
    if len(syms) != len(raw):
        raise ValueError("decision symbols/weights length mismatch")
    for sym, w in zip(syms, raw):
        if sym not in loc:
            raise ValueError(f"decision symbol {sym} absent from current universe")
        out[loc[sym]] = w
    return out


def replay(cfg: Config, universe, decisions: list[dict], return_state: bool = False):
    """Deterministically replay the decision log through PortfolioEnv with exact
    cost/band semantics. Returns per-bar curve rows and final weights."""
    feats = np.zeros((universe.n_bars, universe.n_assets, 1), dtype=np.float32)
    env = PortfolioEnv(
        feats, universe.close_to_close_ret,
        open_to_open_ret=universe.open_to_open_ret,
        open_to_close_ret=universe.open_to_close_ret,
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
    indexed: list[tuple[int, dict]] = []
    for rec in decisions:
        bar = _decision_bar(rec, universe)
        if bar is not None:
            indexed.append((bar, rec))
    if not indexed:
        out = ([], np.zeros(universe.n_assets))
        return out + (np.zeros(universe.n_assets),) if return_state else out
    first = indexed[0][0]
    end_bar = universe.n_bars
    if end_bar - first < 2:
        cur = _weights_from_record(indexed[-1][1], universe)
        out = ([], cur)
        return out + (cur.copy(),) if return_state else out

    # close execution at decision bar t earns c2c[t+1]. With n bars, the last
    # executable decision is n-2, so exactly n-first-1 decisions have outcomes.
    env.reset(start=first, episode_len=end_bar - first - 1)
    curve: list[dict] = []
    di = 0
    cur_w = np.zeros(universe.n_assets)
    rebalance_every = max(1, int(indexed[-1][1].get("rebalance_every", 1) or 1))
    for step_bar in range(first, end_bar - 1):
        while di < len(indexed) and indexed[di][0] == step_bar:
            if (step_bar - first) % rebalance_every == 0:
                cur_w = _weights_from_record(indexed[di][1], universe)
            di += 1
        if rebalance_every > 1 and (step_bar - first) % rebalance_every != 0:
            # A scheduled-rebalance experiment holds drifted positions between
            # decision bars rather than silently rebalancing back every bar.
            cur_w = env.w.copy()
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
    if return_state:
        return curve, cur_w, env.w.copy()
    return curve, cur_w


def _validation_state(pool: AlphaPool) -> dict:
    """Honest validation gate metadata carried into every paper decision."""
    vm = pool.val_metrics
    passed = bool(pool.metadata.get("validation_passed")) if "validation_passed" in pool.metadata else bool(
        vm is not None and vm.ic_mean > 0.0 and vm.net_sharpe > 0.0
    )
    return {
        "validation_passed": passed,
        "validation_ic": round(float(vm.ic_mean), 5) if vm is not None else None,
        "validation_net_sharpe": round(float(vm.net_sharpe), 4) if vm is not None else None,
    }


def paper_cycle(cfg: Config, pool_path: Path, out_dir: Path, verbose: bool = True,
                cache_only: bool = False) -> dict:
    pool = AlphaPool.load_json(pool_path)
    validation = _validation_state(pool)
    dpath = _decisions_path(out_dir)
    decisions = _load_decisions(dpath)
    pinned = _pinned_universe_symbols(decisions)
    universe_symbols = pinned or (
        list(cfg.data_universe) if cfg.data_universe else list(DEFAULT_CRYPTO_UNIVERSE)
    )
    universe = load_crypto_universe(
        symbols=universe_symbols,
        interval=cfg.data_crypto_interval, start=cfg.data_start,
        cache_dir=cfg.resolved_path(cfg.data_crypto_cache_dir),
        use_proxy=cfg.data_crypto_use_proxy, warn_survivorship=False,
        cache_only=cache_only,
    )
    book = build_action_book(
        universe, pool, long_only=cfg.env_long_only,
        max_weight=cfg.env_max_weight,
        max_gross_leverage=cfg.env_max_gross_leverage,
        smooth_span=cfg.env_book_smooth_span,
        bars_per_day=max(1, round(cfg.data_bars_per_year / 365)),
    )
    a_ls = list(book.action_names).index("LS_FULL")

    n = universe.n_bars
    last_close_bar = n - 1

    fresh = _data_is_fresh(universe, cfg.data_crypto_interval)
    last_close_date = str(universe.dates[last_close_bar])
    have = any(
        (d.get("date") == last_close_date) if d.get("date") else d["bar_index"] == last_close_bar
        for d in decisions
    )
    if not fresh and verbose:
        close_est = pd.Timestamp(universe.dates[last_close_bar]) + pd.Timedelta(
            minutes=TF_MINUTES[cfg.data_crypto_interval]
        )
        print(f"WARNING: cached data is stale (latest bar close ~{close_est}); no new decision written")
    if not have and fresh:
        w = book.weights_at(last_close_bar, a_ls)
        rec = {
            "bar_index": int(last_close_bar),
            "date": str(universe.dates[last_close_bar]),
            "symbols": list(universe.symbols),
            "weights": [round(float(x), 6) for x in w],
            "ts": datetime.now(timezone.utc).isoformat(),
            **validation,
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
        "data_fresh": bool(fresh),
        "universe_pinned": pinned is not None,
        "calendar_missing_decisions": int(sum(_decision_bar(d, universe) is None for d in decisions)),
        "n_decisions": len(decisions),
        "bars_tracked": len(curve),
        "updated": datetime.now(timezone.utc).isoformat(),
        **validation,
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

    if verbose and not validation["validation_passed"]:
        print("WARNING: alpha pool failed validation; paper record is research evidence, not a tradable signal")
    if verbose:
        print(f"crypto paper: {status.get('bars_tracked', 0)} bars tracked | "
              f"equity {status.get('equity', 1.0):.4f} | "
              f"btc {status.get('btc_benchmark_ret', 0.0):+.1%} | "
              f"sharpe {status.get('sharpe', 'n/a')}")
    return status


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/super_crypto_4h.yaml")
    ap.add_argument("--pool", default="results/alpha_pool_crypto.json")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--cache-only", action="store_true",
                    help="use committed/local CSV caches without contacting Binance")
    ap.add_argument("--sleep-secs", type=int, default=300,
                    help="loop poll interval; must fit inside the post-close freshness window")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    out_dir = cfg.resolved_path(args.out_dir)
    pool_path = cfg.resolved_path(args.pool)

    if args.loop:
        print("crypto paper loop: 4h decision cycle (ctrl-C to stop). Paper only.")
        while True:
            try:
                paper_cycle(cfg, pool_path, out_dir, cache_only=args.cache_only)
            except Exception as exc:
                print(f"cycle error: {exc}")
            time.sleep(max(5, args.sleep_secs))
    else:
        paper_cycle(cfg, pool_path, out_dir, cache_only=args.cache_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
