"""Validate conservative end-of-queue passive execution in forward depth captures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_binance_deep_order_flow import load_depth_rows
from scripts.analyze_binance_execution_stream import load_stream_rows

SIDE_COLUMNS = {
    "buy": {"side": 1.0, "book": "bids", "trade_maker": True},
    "sell": {"side": -1.0, "book": "asks", "trade_maker": False},
}


def _depth_top(row) -> tuple[float, float, float, float, float]:
    bid_price, bid_qty = row.bids[0]
    ask_price, ask_qty = row.asks[0]
    return float(bid_price), float(bid_qty), float(ask_price), float(ask_qty), (float(bid_price) + float(ask_price)) / 2.0


def simulate_passive_episode(
    depth_group: pd.DataFrame,
    trade_group: pd.DataFrame,
    start_index: int,
    side_name: str,
    timeout_seconds: float,
    markout_horizons_seconds: tuple[int, ...],
    episode_start_ms: int | None = None,
) -> dict | None:
    """Simulate joining the visible best-touch queue behind all displayed size.

    This is intentionally conservative: visible size ahead is consumed only by
    aggressive trades through the level. Cancellations ahead would improve the
    real queue position, so fill probabilities here are lower bounds, not exact
    queue reconstruction. A trade through the price implies a fill because the
    simulated order is never canceled before the timeout.
    """
    spec = SIDE_COLUMNS[side_name]
    start = depth_group.iloc[int(start_index)]
    bid_price, bid_qty, ask_price, ask_qty, mid0 = _depth_top(start)
    if side_name == "buy":
        order_price, queue_ahead = bid_price, bid_qty
    else:
        order_price, queue_ahead = ask_price, ask_qty
    if not np.isfinite(order_price) or not np.isfinite(queue_ahead) or queue_ahead <= 0.0 or mid0 <= 0.0:
        return None
    start_ms = int(episode_start_ms) if episode_start_ms is not None else int(start["recv_ms"])
    timeout_ms = int(float(timeout_seconds) * 1000.0)
    end_ms = start_ms + timeout_ms
    symbol = start["symbol"]

    filled = False
    fill_ms = None
    consumed = 0.0
    if not trade_group.empty:
        trade_event_ms = trade_group["transact_time"] if "transact_time" in trade_group else trade_group["recv_ms"]
        future_trades = trade_group.loc[
            (trade_group["recv_ms"] > start_ms)
            & (trade_event_ms > start_ms)
            & (trade_group["recv_ms"] <= end_ms)
            & (trade_group["is_buyer_maker"] == bool(spec["trade_maker"]))
        ]
        for trade in future_trades.itertuples(index=False):
            price = float(trade.price)
            through_level = price < order_price if side_name == "buy" else price > order_price
            at_level = price == order_price
            if through_level:
                filled = True
                fill_ms = int(trade.recv_ms)
                break
            if at_level:
                consumed += float(trade.quantity)
                if consumed > queue_ahead:
                    filled = True
                    fill_ms = int(trade.recv_ms)
                    break

    event_ms = int(fill_ms) if filled and fill_ms is not None else end_ms
    out = {
        "symbol": symbol,
        "side": side_name,
        "start_ms": start_ms,
        "event_ms": event_ms,
        "outcome": "filled" if filled else "timeout",
        "filled": bool(filled),
        "fill_delay_seconds": ((event_ms - start_ms) / 1000.0) if filled else np.nan,
        "order_price": float(order_price),
        "queue_ahead": float(queue_ahead),
        "initial_spread_bps": (ask_price - bid_price) / mid0 * 10_000.0,
        "mid0": float(mid0),
    }

    bids = np.asarray(start["bids"], dtype=float)
    asks = np.asarray(start["asks"], dtype=float)
    microprice = (bid_price * ask_qty + ask_price * bid_qty) / (bid_qty + ask_qty) if bid_qty + ask_qty > 0.0 else mid0
    out["microprice_deviation_bps"] = float((microprice - mid0) / mid0 * 10_000.0)
    out["log_queue_ahead"] = float(np.log1p(queue_ahead))
    out["queue_ahead_notional"] = float(queue_ahead * order_price)
    out["top_depth_imbalance"] = float((bid_qty - ask_qty) / (bid_qty + ask_qty)) if bid_qty + ask_qty > 0.0 else 0.0
    for levels in (5, 10, 20):
        count = min(int(levels), len(bids), len(asks))
        if count:
            bid_depth = float(np.sum(bids[:count, 1]))
            ask_depth = float(np.sum(asks[:count, 1]))
            out[f"cumulative_depth_imbalance_{levels}"] = float((bid_depth - ask_depth) / (bid_depth + ask_depth)) if bid_depth + ask_depth > 0.0 else 0.0
        else:
            out[f"cumulative_depth_imbalance_{levels}"] = 0.0

    depth_times = depth_group["recv_ms"].to_numpy(dtype=np.int64)
    for lookback in (2, 5, 10, 30):
        target = start_ms - int(lookback) * 1000
        past_mid = np.nan
        pos = int(start_index) - 1
        while pos >= 0:
            past = depth_group.iloc[pos]
            past_ms = int(past["recv_ms"])
            if past_ms <= target:
                _pbid, _pqty, _pask, _aqty, past_mid = _depth_top(past)
                break
            pos -= 1
        out[f"mid_return_{lookback}s_bps"] = float((mid0 / past_mid - 1.0) * 10_000.0) if np.isfinite(past_mid) and past_mid > 0.0 else 0.0

    for window in (2, 5, 10, 30):
        out[f"same_side_aggression_{window}s"] = 0.0
        out[f"opposite_side_aggression_{window}s"] = 0.0
        out[f"aggression_imbalance_{window}s"] = 0.0
        out[f"queue_per_same_side_aggression_{window}s"] = 0.0
    if not trade_group.empty:
        trade_event_ms_all = trade_group["transact_time"] if "transact_time" in trade_group else trade_group["recv_ms"]
        causal = trade_group.loc[(trade_group["recv_ms"] <= start_ms) & (trade_event_ms_all <= start_ms)]
        if not causal.empty:
            causal_event_ms = causal["transact_time"] if "transact_time" in causal else causal["recv_ms"]
            for window in (2, 5, 10, 30):
                recent = causal.loc[causal_event_ms > start_ms - int(window) * 1000]
                if recent.empty:
                    continue
                buy_aggression = float(recent.loc[~recent["is_buyer_maker"], "quantity"].sum())
                sell_aggression = float(recent.loc[recent["is_buyer_maker"], "quantity"].sum())
                same = sell_aggression if side_name == "buy" else buy_aggression
                opposite = buy_aggression if side_name == "buy" else sell_aggression
                total = same + opposite
                out[f"same_side_aggression_{window}s"] = same
                out[f"opposite_side_aggression_{window}s"] = opposite
                out[f"aggression_imbalance_{window}s"] = float((same - opposite) / total) if total > 0.0 else 0.0
                out[f"queue_per_same_side_aggression_{window}s"] = float(queue_ahead / same) if same > 0.0 else 0.0

    depth_times = depth_group["recv_ms"].to_numpy(dtype=np.int64)
    depth_rows = depth_group.reset_index(drop=True)
    side_sign = float(spec["side"])
    capture = side_sign * (mid0 - order_price) / mid0 * 10_000.0
    out["capture_bps"] = float(capture)
    immediate_taker_cost = (ask_price - mid0) / mid0 * 10_000.0 if side_name == "buy" else (mid0 - bid_price) / mid0 * 10_000.0
    out["immediate_taker_cost_bps"] = float(immediate_taker_cost)
    out["cleanup_cost_bps"] = np.nan
    out["cleanup_quote_delay_ms"] = np.nan
    if not filled:
        pos = int(np.searchsorted(depth_times, event_ms, side="left"))
        if pos < len(depth_rows):
            future = depth_rows.iloc[pos]
            delay = int(future["recv_ms"]) - event_ms
            if delay <= 2_000:
                fb_price, _fb_qty, fa_price, _fa_qty, _fmid = _depth_top(future)
                aggressive_price = fa_price if side_name == "buy" else fb_price
                cleanup_cost = (aggressive_price - mid0) / mid0 * 10_000.0 if side_name == "buy" else (mid0 - aggressive_price) / mid0 * 10_000.0
                out["cleanup_cost_bps"] = float(cleanup_cost)
                out["cleanup_quote_delay_ms"] = int(delay)
    for horizon in markout_horizons_seconds:
        target = event_ms + int(horizon) * 1000
        pos = int(np.searchsorted(depth_times, target, side="left"))
        key = f"net_markout_{int(horizon)}s_bps"
        adverse_key = f"adverse_{int(horizon)}s_bps"
        delay_key = f"quote_delay_{int(horizon)}s_ms"
        out[key] = np.nan
        out[adverse_key] = np.nan
        out[delay_key] = np.nan
        if pos >= len(depth_rows):
            continue
        future = depth_rows.iloc[pos]
        delay = int(future["recv_ms"]) - target
        if delay > 2_000:
            continue
        _, _, _, _, mid_tau = _depth_top(future)
        adverse = side_sign * (mid_tau - mid0) / mid0 * 10_000.0
        out[adverse_key] = float(adverse)
        out[key] = float(capture + adverse)
        out[delay_key] = int(delay)
    return out


def simulate_queue_execution(
    depth: pd.DataFrame,
    trades: pd.DataFrame,
    episode_interval_seconds: float = 30.0,
    timeout_seconds: float = 60.0,
    markout_horizons_seconds: tuple[int, ...] = (5, 30, 60, 300),
    max_depth_gap_seconds: float = 2.5,
) -> pd.DataFrame:
    rows = []
    if depth.empty:
        return pd.DataFrame()
    for symbol, unsorted_depth in depth.groupby("symbol"):
        depth_group = unsorted_depth.sort_values(["recv_ms", "time_ms"]).reset_index(drop=True)
        if len(depth_group) < 2:
            continue
        if trades.empty or symbol not in set(trades["symbol"]):
            trade_group = pd.DataFrame(columns=["recv_ms", "price", "quantity", "is_buyer_maker"])
        else:
            trade_group = trades.loc[trades["symbol"] == symbol].sort_values(["recv_ms", "transact_time", "agg_trade_id"]).reset_index(drop=True)
        last_ms = int(depth_group["recv_ms"].iloc[-1])
        timeout_ms = int(float(timeout_seconds) * 1000.0)
        interval_ms = int(float(episode_interval_seconds) * 1000.0)
        first_ms = int(depth_group["recv_ms"].iloc[0])
        first_probe_ms = ((first_ms + interval_ms - 1) // interval_ms) * interval_ms
        last_probe_ms = last_ms - timeout_ms
        recv_times = depth_group["recv_ms"].to_numpy(dtype=np.int64)
        max_gap_ms = int(float(max_depth_gap_seconds) * 1000.0)
        deltas = np.diff(recv_times)
        gap_positions = np.flatnonzero(deltas > max_gap_ms)
        gap_starts = recv_times[gap_positions]
        gap_ends = recv_times[gap_positions + 1]
        for probe_ms in range(int(first_probe_ms), int(last_probe_ms) + 1, interval_ms):
            idx = int(np.searchsorted(recv_times, probe_ms, side="right")) - 1
            if idx < 0:
                continue
            timeout_end_ms = probe_ms + timeout_ms
            gap_index = int(np.searchsorted(gap_ends, probe_ms, side="right"))
            # Complete-case censoring: if any part of the potential timeout window is
            # unobserved, drop both fills and timeouts. Keeping only observed fills
            # would condition sample inclusion on the outcome and inflate fill rates.
            if gap_index < len(gap_starts) and int(gap_starts[gap_index]) < timeout_end_ms:
                continue
            for side_name in SIDE_COLUMNS:
                episode = simulate_passive_episode(depth_group, trade_group, idx, side_name, timeout_seconds, markout_horizons_seconds, episode_start_ms=probe_ms)
                if episode is not None:
                    rows.append(episode)
    return pd.DataFrame(rows)


def finite_mean_or_none(series: pd.Series) -> float | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.mean()) if len(values) else None


def summarize_queue_execution(episodes: pd.DataFrame, horizon_seconds: int = 60) -> dict:
    if episodes.empty:
        return {"symbols": [], "episodes": 0, "horizons": {}}
    horizon_columns = []
    for column in episodes.columns:
        if column.startswith("net_markout_") and column.endswith("s_bps"):
            try:
                horizon_columns.append(int(column.removeprefix("net_markout_").removesuffix("s_bps")))
            except ValueError:
                pass
    horizon_columns = sorted(set(horizon_columns)) or [int(horizon_seconds)]

    def rows_for_horizon(horizon: int) -> list[dict]:
        key = f"net_markout_{int(horizon)}s_bps"
        adverse_key = f"adverse_{int(horizon)}s_bps"
        rows = []
        for (symbol, side), group in episodes.groupby(["symbol", "side"]):
            valid = group.loc[group[key].notna(), key] if key in group else pd.Series(dtype=float)
            timeouts = group.loc[~group["filled"]]
            timeout_adverse = timeouts.loc[timeouts[adverse_key].notna(), adverse_key] if adverse_key in group else pd.Series(dtype=float)
            filled_net = group.loc[group["filled"] & group[key].notna(), key] if key in group else pd.Series(dtype=float)
            rows.append({
                "symbol": symbol,
                "side": side,
                "episodes": int(len(group)),
                "fill_rate": float(group["filled"].mean()),
                "median_fill_delay_seconds": float(group["fill_delay_seconds"].median()) if group["filled"].any() else None,
                "median_queue_ahead": float(group["queue_ahead"].median()),
                "mean_initial_spread_bps": float(group["initial_spread_bps"].mean()),
                "filled_mean_net_markout_bps": finite_mean_or_none(filled_net),
                "timeout_mean_adverse_bps": finite_mean_or_none(timeout_adverse),
            })
        return rows

    horizons = {str(horizon): rows_for_horizon(horizon) for horizon in horizon_columns}
    primary = str(int(horizon_seconds)) if int(horizon_seconds) in horizon_columns else str(horizon_columns[0])
    return {
        "episodes": int(len(episodes)),
        "fill_rate": float(episodes["filled"].mean()),
        "horizon_seconds": int(primary),
        "symbols": horizons[primary],
        "horizons": horizons,
        "method": "conservative end-of-visible-queue simulation; fill rates are lower bounds because cancellations ahead are not credited, while hidden queue size can make them further pessimistic",
    }


def analyze_queue_execution(paths: list[Path], episode_interval_seconds: float, timeout_seconds: float, horizons: tuple[int, ...]) -> dict:
    _, trades = load_stream_rows(paths)
    depth = load_depth_rows(paths)
    episodes = simulate_queue_execution(depth, trades, episode_interval_seconds, timeout_seconds, horizons)
    return {
        "research_only": True,
        "depth_rows": int(len(depth)),
        "trade_rows": int(len(trades)),
        "episode_rows": int(len(episodes)),
        "summary": summarize_queue_execution(episodes, horizons[0] if horizons else 60),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--episode-interval-secs", type=float, default=30.0)
    parser.add_argument("--timeout-secs", type=float, default=60.0)
    parser.add_argument("--horizons", default="30,60,300")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    horizons = tuple(int(x) for x in args.horizons.split(",") if x.strip())
    result = analyze_queue_execution(args.paths, args.episode_interval_secs, args.timeout_secs, horizons)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
