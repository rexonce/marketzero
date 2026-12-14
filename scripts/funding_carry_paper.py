"""Cross-exchange forward paper tracker for the funding-carry hypothesis.

This is a research-only falsification experiment. Historical validation is weak
and parameter-sensitive, OKX is not Binance, and no order execution exists here.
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
from marketzero.config import Config
from marketzero.futures_data import align_funding_events_panel
from marketzero.ml_alpha import (
    build_funding_features,
    evaluate_masked_weights,
    hysteresis_quantile_weights,
)
from marketzero.okx_data import (
    estimate_book_cost,
    fetch_order_book,
    fetch_swap_instrument,
    update_okx_funding_cache,
    update_okx_klines_cache,
)
from marketzero.pit_crypto import build_point_in_time_universe_from_frames
from scripts.crypto_paper import _data_is_fresh, _decision_bar, _load_decisions

LIQUID_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "SOLUSDT",
    "DOGEUSDT", "TRXUSDT", "LINKUSDT", "LTCUSDT", "ATOMUSDT", "ETCUSDT",
    "XLMUSDT", "NEOUSDT", "AVAXUSDT", "DOTUSDT", "UNIUSDT", "AAVEUSDT",
]

FROZEN_CARRY_CONFIG = {
    "entry_quantile": 0.25,
    "exit_quantile": 0.45,
    "rebalance_every": 48,
    "lookback_days": 3,
    "paper_equity_usdt": 100000.0,
    "validation_dsr_liquid18": 0.1125,
    "validation_note": "weak, parameter-sensitive, research-only",
}


def _decisions_path(out_dir: Path) -> Path:
    return out_dir / "funding_carry_decisions.jsonl"


def _status_path(out_dir: Path) -> Path:
    return out_dir / "funding_carry_status.json"


def load_okx_universe(cfg: Config, data_dir: Path, symbols: list[str]):
    frames = {}
    for sym in symbols:
        frames[sym] = update_okx_klines_cache(sym, data_dir / "klines", bar="4H")
    return build_point_in_time_universe_from_frames(
        frames, cfg.data_crypto_interval, source="okx-usdt-swap-paper"
    )


def load_okx_funding_panel(universe, data_dir: Path):
    frames = [
        update_okx_funding_cache(sym, data_dir / "funding")
        for sym in universe.symbols
    ]
    return align_funding_events_panel(
        frames, list(universe.symbols), universe.dates, "4h"
    )


def _book_depth_notional(levels, mid: float, contract_value: float, limit_bps: float = 10.0) -> float:
    total = 0.0
    for row in levels:
        price, contracts = float(row[0]), float(row[1])
        if abs(price / mid - 1.0) * 10_000.0 <= limit_bps:
            total += price * contracts * float(contract_value)
    return float(total)


def capture_liquidity_snapshot(universe, out_dir: Path) -> dict:
    """Capture public spread/depth at a fresh close for execution research."""
    path = out_dir / "liquidity_snapshots.jsonl"
    decision_date = str(universe.dates[universe.n_bars - 1])
    if path.exists():
        for line in reversed(path.read_text(encoding="utf-8").splitlines()[-20:]):
            try:
                if json.loads(line).get("date") == decision_date:
                    return {"date": decision_date, "already_captured": True, "assets": []}
            except json.JSONDecodeError:
                continue
    assets = []
    for sym in universe.symbols:
        try:
            inst = fetch_swap_instrument(sym)
            book = fetch_order_book(sym, depth=20)
            bid = float(book["bids"][0][0])
            ask = float(book["asks"][0][0])
            mid = (bid + ask) / 2.0
            ctval = float(inst["ctVal"])
            assets.append({
                "symbol": sym,
                "mid": mid,
                "spread_bps": round((ask / bid - 1.0) * 10_000.0, 5),
                "bid_depth_10bps_usdt": round(_book_depth_notional(book["bids"], mid, ctval), 2),
                "ask_depth_10bps_usdt": round(_book_depth_notional(book["asks"], mid, ctval), 2),
                "book_ts": int(book.get("ts", 0)),
            })
        except Exception as exc:  # noqa: BLE001 - supplemental diagnostic must not block decisions
            assets.append({"symbol": sym, "error": str(exc)})
        time.sleep(0.03)
    rec = {
        "date": decision_date,
        "ts": datetime.now(timezone.utc).isoformat(),
        "caveat": "20-level public snapshot; depth within +/-10bps excludes hidden liquidity, latency, queue position, and adverse selection",
        "assets": assets,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def apply_rebalance_band(target: np.ndarray, state: np.ndarray, band: float) -> np.ndarray:
    """Match evaluator no-trade-band semantics for nonzero target weights."""
    target = np.asarray(target, dtype=np.float64)
    state = np.asarray(state, dtype=np.float64)
    if band <= 0.0:
        return target.copy()
    skip = (np.abs(target - state) <= float(band)) & (target != 0.0)
    return np.where(skip, state, target)


def stored_weight_vector(weights: np.ndarray, digits: int = 6) -> np.ndarray:
    """Quantize decision targets exactly as the immutable JSON log stores them."""
    return np.asarray([round(float(x), int(digits)) for x in weights], dtype=np.float64)


def estimate_execution_costs(universe, old_w: np.ndarray, new_w: np.ndarray,
                             paper_equity: float) -> dict:
    """Supplemental public-depth taker-impact estimate for a target rebalance."""
    delta = np.asarray(new_w, dtype=np.float64) - np.asarray(old_w, dtype=np.float64)
    turnover = float(np.abs(delta).sum())
    out = {
        "paper_equity_usdt": float(paper_equity),
        "turnover": round(turnover, 6),
        "impact_bps_ex_fees": None,
        "complete": True,
        "assets": [],
        "caveat": "displayed-depth crossing estimate only; excludes fees, latency, queue position, and adverse selection",
    }
    if turnover <= 1e-12:
        out["impact_bps_ex_fees"] = 0.0
        return out
    weighted = 0.0
    total_notional = 0.0
    for j, sym in enumerate(universe.symbols):
        change = float(delta[j])
        if abs(change) <= 1e-12:
            continue
        notional = abs(change) * float(paper_equity)
        side = "buy" if change > 0.0 else "sell"
        try:
            inst = fetch_swap_instrument(sym)
            book = fetch_order_book(sym, depth=20)
            est = estimate_book_cost(book, side, notional, float(inst["ctVal"]))
            est.update({"symbol": sym, "side": side, "target_notional": notional})
            filled_notional = float(est.get("filled_notional", 0.0))
            weighted += float(est["cost_bps"]) * filled_notional
            total_notional += filled_notional
            out["complete"] = bool(out["complete"] and est.get("complete", False))
        except Exception as exc:  # noqa: BLE001 - supplemental diagnostic must not block decisions
            est = {"symbol": sym, "side": side, "target_notional": notional, "error": str(exc)}
            out["complete"] = False
        out["assets"].append(est)
        time.sleep(0.03)
    if total_notional > 0.0:
        out["impact_bps_ex_fees"] = round(weighted / total_notional, 5)
    return out


def current_carry_weights(universe, funding_rates, cfg: Config, initial_bar: int):
    active = universe.active.astype(bool)
    feats = build_funding_features(funding_rates, active, bars_per_day=6)
    signal = -feats[:, :, 2]
    return hysteresis_quantile_weights(
        signal, active,
        entry_quantile=float(FROZEN_CARRY_CONFIG["entry_quantile"]),
        exit_quantile=float(FROZEN_CARRY_CONFIG["exit_quantile"]),
        max_weight=cfg.env_max_weight,
        max_gross=cfg.env_max_gross_leverage,
        initial_bar=initial_bar,
    )


def target_weighted_impact_bps(est: dict, fallback_bps: float) -> float | None:
    """Weight measured asset impact by target notional, flooring unfilled depth.

    Partial fills still contribute their measured cost; the unfilled remainder
    is charged at least the fixed-slippage floor rather than treated as free.
    """
    assets = est.get("assets") or []
    weighted = 0.0
    target_total = 0.0
    for asset in assets:
        try:
            target = float(asset.get("target_notional"))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(target) or target <= 0.0:
            continue
        try:
            filled = float(asset.get("filled_notional", 0.0))
        except (TypeError, ValueError):
            filled = 0.0
        try:
            cost_bps = float(asset.get("cost_bps"))
        except (TypeError, ValueError):
            cost_bps = float(fallback_bps)
        if not np.isfinite(filled):
            filled = 0.0
        if not np.isfinite(cost_bps):
            cost_bps = float(fallback_bps)
        filled = min(max(filled, 0.0), target)
        weighted += max(cost_bps, 0.0) * filled + float(fallback_bps) * (target - filled)
        target_total += target
    if target_total > 0.0:
        return weighted / target_total
    try:
        impact = float(est.get("impact_bps_ex_fees"))
    except (TypeError, ValueError):
        return None
    return impact if np.isfinite(impact) else None


def decision_cost_rate_overrides(cfg: Config, decisions: list[dict], universe) -> dict[int, float]:
    """Conservative per-decision taker cost fractions from captured public depth.

    Displayed impact replaces only the fixed slippage assumption and is floored
    at that assumption; fees are always charged. Partial fills retain their
    measured cost, while unfilled target notional is charged at least the fixed floor.
    """
    overrides: dict[int, float] = {}
    for rec in decisions:
        bar = _decision_bar(rec, universe)
        est = rec.get("execution_estimate") or {}
        try:
            turnover = float(est.get("turnover"))
        except (TypeError, ValueError):
            continue
        fallback_bps = float(cfg.env_slippage_rate) * 10_000.0
        impact_bps = target_weighted_impact_bps(est, fallback_bps)
        if (bar is None or not np.isfinite(turnover) or turnover < 0.0
                or impact_bps is None or not np.isfinite(impact_bps)):
            continue
        impact_rate = max(float(cfg.env_slippage_rate), float(impact_bps) / 10_000.0)
        overrides[int(bar)] = float(cfg.env_fee_rate) + impact_rate
    return overrides


def replay_carry(cfg: Config, universe, funding_rates, decisions, rebalance_every: int | None = None):
    """Replay sparse immutable decisions with futures funding and zero borrow."""
    if not decisions:
        return [], {}, np.zeros(universe.n_assets)
    weight_panel = np.full((universe.n_bars, universe.n_assets), np.nan, dtype=np.float64)
    indexed = []
    for rec in decisions:
        bar = _decision_bar(rec, universe)
        if bar is not None:
            indexed.append((bar, rec))
            weight_panel[bar] = np.asarray(rec["weights"], dtype=np.float64)
    if not indexed:
        return [], {}, np.zeros(universe.n_assets)
    first = min(bar for bar, _ in indexed)
    end = universe.n_bars
    if end - first < 4:
        return [], {}, weight_panel[indexed[-1][0]].copy()
    common = dict(
        short_borrow_rate=0.0,
        bars_per_year=cfg.data_bars_per_year,
        rebalance_band=cfg.env_rebalance_band,
        rebalance_every=int(rebalance_every or FROZEN_CARRY_CONFIG["rebalance_every"]),
        return_rewards=True,
    )
    stats, rewards, state_w = evaluate_masked_weights(
        weight_panel, universe, first, end,
        fee_rate=cfg.env_fee_rate,
        slippage_rate=cfg.env_slippage_rate,
        funding_rates=funding_rates,
        return_state=True,
        cost_rate_overrides=decision_cost_rate_overrides(cfg, decisions, universe),
        **common,
    )
    funding_cash, _ = evaluate_masked_weights(
        weight_panel, universe, first, end,
        fee_rate=0.0, slippage_rate=0.0,
        funding_rates=funding_rates, include_price=False,
        **common,
    )
    price_costless, _ = evaluate_masked_weights(
        weight_panel, universe, first, end,
        fee_rate=0.0, slippage_rate=0.0,
        funding_rates=None,
        **common,
    )
    stats = dict(stats)
    stats["funding_cash_only"] = funding_cash
    stats["price_only_costless"] = price_costless
    equity = np.exp(np.cumsum(rewards))
    curve = [
        {
            "bar": int(first + k + 1),
            "date": str(universe.dates[first + k + 1]),
            "reward": round(float(r), 7),
            "equity": round(float(eq), 6),
        }
        for k, (r, eq) in enumerate(zip(rewards, equity))
    ]
    return curve, stats, state_w.copy()


def paper_cycle(cfg: Config, out_dir: Path, verbose: bool = True) -> dict:
    data_dir = out_dir / "okx_cache"
    decisions = _load_decisions(_decisions_path(out_dir))
    universe = load_okx_universe(cfg, data_dir, LIQUID_SYMBOLS)
    funding_rates = load_okx_funding_panel(universe, data_dir)
    decision_bar = universe.n_bars - 1
    decision_date = str(universe.dates[decision_bar])
    fresh = _data_is_fresh(universe, cfg.data_crypto_interval)
    have = any(
        (d.get("date") == decision_date) if d.get("date") else d.get("bar_index") == decision_bar
        for d in decisions
    )

    liquidity_snapshot = None
    if fresh:
        liquidity_snapshot = capture_liquidity_snapshot(universe, out_dir)

    if not have and fresh:
        if decisions:
            first_date = decisions[0].get("date")
            loc = universe.dates.get_indexer([np.datetime64(first_date)]) if first_date else np.array([-1])
            first_bar = int(loc[0]) if len(loc) and loc[0] >= 0 else int(decisions[0]["bar_index"])
        else:
            first_bar = decision_bar
        scheduled = (decision_bar - first_bar) % int(FROZEN_CARRY_CONFIG["rebalance_every"]) == 0
        if scheduled:
            all_weights = current_carry_weights(universe, funding_rates, cfg, first_bar)
            w = all_weights[decision_bar]
            if decisions:
                _, _, state_w = replay_carry(cfg, universe, funding_rates, decisions)
                old_w = state_w.copy()
            else:
                old_w = np.zeros_like(w)
            stored_w = stored_weight_vector(w)
            executable_w = apply_rebalance_band(stored_w, old_w, cfg.env_rebalance_band)
            execution_estimate = estimate_execution_costs(
                universe, old_w, executable_w, float(FROZEN_CARRY_CONFIG["paper_equity_usdt"])
            )
            rec = {
                "bar_index": int(decision_bar),
                "date": decision_date,
                "exchange": "OKX",
                "instrument_type": "USDT perpetual swap",
                "symbols": list(universe.symbols),
                "weights": [float(x) for x in stored_w],
                "rebalance": True,
                "rebalance_every": int(FROZEN_CARRY_CONFIG["rebalance_every"]),
                "execution_estimate": execution_estimate,
                "model": dict(FROZEN_CARRY_CONFIG),
                "validation_passed": False,
                "research_only": True,
                "caveat": "weak parameter-sensitive historical validation; cross-exchange forward falsification only",
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            if not _data_is_fresh(universe, cfg.data_crypto_interval):
                if verbose:
                    print(f"funding-carry decision skipped @ {decision_date}: freshness expired during execution estimation")
            else:
                decisions.append(rec)
                _decisions_path(out_dir).parent.mkdir(parents=True, exist_ok=True)
                with _decisions_path(out_dir).open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                if verbose:
                    print(
                        f"new funding-carry paper decision @ {decision_date}: "
                        f"gross={float(np.abs(w).sum()):.3f}"
                    )

    curve, stats, last_w = replay_carry(cfg, universe, funding_rates, decisions)
    status = {
        "as_of": decision_date,
        "exchange": "OKX",
        "data_fresh": bool(fresh),
        "n_decisions": len(decisions),
        "bars_tracked": len(curve),
        "stats": stats,
        "last_weights": {
            s: round(float(x), 6)
            for s, x in zip(universe.symbols, last_w)
            if abs(x) > 1e-8
        },
        "gross_exposure": round(float(np.abs(last_w).sum()), 6),
        "net_exposure": round(float(last_w.sum()), 6),
        "validation_passed": False,
        "research_only": True,
        "cross_exchange": True,
        "liquidity_snapshot_captured": bool(liquidity_snapshot),
        "frozen_config": dict(FROZEN_CARRY_CONFIG),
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
    ap.add_argument("--out-dir", default="artifacts/funding_carry_paper")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--sleep-secs", type=int, default=180)
    args = ap.parse_args()
    cfg = Config.from_yaml(args.config)
    out_dir = cfg.resolved_path(args.out_dir)
    if args.loop:
        while True:
            try:
                paper_cycle(cfg, out_dir, verbose=True)
            except Exception as exc:  # noqa: BLE001 - daemon survives transient public-data failures
                print(f"funding-carry paper cycle error: {exc}", flush=True)
            time.sleep(args.sleep_secs)
    else:
        paper_cycle(cfg, out_dir, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
