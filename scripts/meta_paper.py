"""Forward paper tracker for the contextual meta-policy.

This freezes the best-effort research configuration and appends one immutable
decision per newly closed 4h bar. It is research-only: the historical
walk-forward gate currently rejects this policy, so the paper log is a
prospective falsification/validation experiment, not evidence of edge and not
a live-trading recommendation.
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
from marketzero.meta_portfolio import build_action_book, compute_meta_features
from marketzero.meta_policy import (
    collect_behavior_rows,
    context_vector,
    evaluate_contextual_policy,
    fit_contextual_ridge,
)
from crypto_paper import (
    _data_is_fresh,
    _load_decisions,
    _pinned_universe_symbols,
    replay,
)


def _decisions_path(out_dir: Path) -> Path:
    return out_dir / "meta_paper_decisions.jsonl"


def _status_path(out_dir: Path) -> Path:
    return out_dir / "meta_paper_status.json"

# Frozen before starting the prospective experiment. These are deliberately the
# least-bad simple baseline settings, not a claim of historical validation.
FROZEN_CONFIG = {
    "train_bars": 4000,
    "random_action_prob": 0.20,
    "value_horizon": 1,
    "ridge_alpha": 100.0,
    "seed": 42,
}


def train_current_policy(cfg: Config, universe, book, meta):
    end = universe.n_bars
    train_bars = int(FROZEN_CONFIG["train_bars"])
    start = max(0, end - train_bars)
    kwargs = dict(
        execution=cfg.env_execution,
        fee_rate=cfg.env_fee_rate,
        slippage_rate=cfg.env_slippage_rate,
        short_borrow_rate=cfg.env_short_borrow_rate,
        bars_per_year=cfg.data_bars_per_year,
        obs_window=cfg.obs_window,
        rebalance_band=cfg.env_rebalance_band,
    )
    rows, cf = collect_behavior_rows(
        meta, universe, book,
        start=start,
        end=end,
        seed=int(FROZEN_CONFIG["seed"]),
        random_action_prob=float(FROZEN_CONFIG["random_action_prob"]),
        value_horizon=int(FROZEN_CONFIG["value_horizon"]),
        **kwargs,
    )
    return fit_contextual_ridge(
        rows, cf,
        n_bar_features=meta.shape[1],
        n_actions=book.n_actions,
        ridge_alpha=float(FROZEN_CONFIG["ridge_alpha"]),
    ), len(rows)


def paper_cycle(cfg: Config, out_dir: Path, verbose: bool = True,
                cache_only: bool = False, point_in_time: bool = False) -> dict:
    dpath = _decisions_path(out_dir)
    decisions = _load_decisions(dpath)
    pinned = _pinned_universe_symbols(decisions)
    symbols = pinned or (list(cfg.data_universe) if cfg.data_universe else list(DEFAULT_CRYPTO_UNIVERSE))
    use_pit = bool(point_in_time)
    if use_pit:
        from marketzero.pit_crypto import (
            build_point_in_time_baseline_book,
            load_point_in_time_crypto_universe,
        )
        universe = load_point_in_time_crypto_universe(
            symbols=pinned or None,
            interval=cfg.data_crypto_interval,
            start=cfg.data_start,
            cache_dir=cfg.resolved_path(cfg.data_crypto_cache_dir),
            use_proxy=cfg.data_crypto_use_proxy,
            cache_only=cache_only,
        )
        book = build_point_in_time_baseline_book(
            universe,
            max_weight=cfg.env_max_weight,
            max_gross_leverage=cfg.env_max_gross_leverage,
            bars_per_day=max(1, round(cfg.data_bars_per_year / 365)),
        )
    else:
        universe = load_crypto_universe(
            symbols=symbols,
            interval=cfg.data_crypto_interval,
            start=cfg.data_start,
            cache_dir=cfg.resolved_path(cfg.data_crypto_cache_dir),
            use_proxy=cfg.data_crypto_use_proxy,
            warn_survivorship=False,
            cache_only=cache_only,
        )
        # Empty pool: the experiment isolates regime control using CASH/beta/hedge/
        # low-volatility stances; no unvalidated symbolic alpha is traded.
        pool = AlphaPool()
        book = build_action_book(
            universe, pool,
            long_only=cfg.env_long_only,
            max_weight=cfg.env_max_weight,
            max_gross_leverage=cfg.env_max_gross_leverage,
            smooth_span=cfg.env_book_smooth_span,
            bars_per_day=max(1, round(cfg.data_bars_per_year / 365)),
        )
    meta, _ = compute_meta_features(universe, book, execution=cfg.env_execution)
    n = universe.n_bars
    decision_bar = n - 1
    decision_date = str(universe.dates[decision_bar])
    fresh = _data_is_fresh(universe, cfg.data_crypto_interval)
    have = any(
        (d.get("date") == decision_date) if d.get("date") else d.get("bar_index") == decision_bar
        for d in decisions
    )

    curve, target_w, state_w = replay(cfg, universe, decisions, return_state=True)
    if not have and fresh:
        policy, n_train_rows = train_current_policy(cfg, universe, book, meta)
        last_action = 0
        for rec in reversed(decisions):
            if rec.get("action_index") is not None:
                last_action = int(rec["action_index"])
                break
        x = context_vector(meta[decision_bar], last_action, state_w, book.n_actions)
        q = policy.predict(x)
        action = int(np.argmax(q))
        w = book.weights_at(decision_bar, action)
        rec = {
            "bar_index": int(decision_bar),
            "date": decision_date,
            "symbols": list(universe.symbols),
            "weights": [round(float(x), 6) for x in w],
            "action_index": action,
            "action": str(book.action_names[action]),
            "q_values_bp": [round(float(v * 1e4), 4) for v in q],
            "model": dict(FROZEN_CONFIG),
            "n_train_rows": int(n_train_rows),
            "validation_passed": False,
            "research_only": True,
            "caveat": "historical walk-forward rejected this meta-policy; prospective paper evidence only",
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        decisions.append(rec)
        dpath.parent.mkdir(parents=True, exist_ok=True)
        with dpath.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if verbose:
            print(f"new meta decision @ {rec['date']}: {rec['action']} q_bp={rec['q_values_bp']}")
        curve, target_w, state_w = replay(cfg, universe, decisions, return_state=True)

    rewards = np.asarray([r["reward"] for r in curve], dtype=np.float64)
    stats = M.summary(rewards, periods=cfg.data_bars_per_year) if len(rewards) else {}
    status = {
        "as_of": decision_date,
        "data_fresh": bool(fresh),
        "n_decisions": len(decisions),
        "bars_tracked": len(curve),
        "stats": stats,
        "last_action": decisions[-1].get("action") if decisions else None,
        "last_weights": {s: round(float(w), 6) for s, w in zip(universe.symbols, target_w) if abs(w) > 1e-8},
        "validation_passed": False,
        "research_only": True,
        "point_in_time": bool(use_pit),
        "frozen_config": dict(FROZEN_CONFIG),
        "updated": datetime.now(timezone.utc).isoformat(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _status_path(out_dir).write_text(json.dumps(status, indent=2), encoding="utf-8")
    if verbose:
        print(json.dumps(status, indent=2))
    return status


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/super_crypto_4h.yaml")
    ap.add_argument("--out-dir", default="artifacts/meta_paper")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--point-in-time", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--sleep-secs", type=int, default=300)
    args = ap.parse_args()
    cfg = Config.from_yaml(args.config)
    out_dir = cfg.resolved_path(args.out_dir)
    if args.loop:
        while True:
            try:
                paper_cycle(cfg, out_dir, verbose=True, cache_only=args.cache_only,
                            point_in_time=args.point_in_time)
            except Exception as exc:  # noqa: BLE001 - daemon must survive transient data failures
                print(f"meta paper cycle error: {exc}", flush=True)
            time.sleep(args.sleep_secs)
    else:
        paper_cycle(cfg, out_dir, verbose=True, cache_only=args.cache_only,
                    point_in_time=args.point_in_time)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
