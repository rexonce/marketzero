"""Validate conservative end-of-queue passive execution for Binance bStock spot tapes."""
from __future__ import annotations

import argparse
import bisect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_spot_stream_rows(paths: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flatten aggregated spot book-ticker and aggregate-trade rows."""
    quote_rows = []
    trade_rows = []
    trade_coverage_symbols = set()
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("type") == "spot_book_ticker":
                    recv_ms = int(row.get("recv_ms") or 0)
                    for symbol, quote in (row.get("symbols") or {}).items():
                        try:
                            bid = float(quote["bid"])
                            ask = float(quote["ask"])
                            bid_qty = float(quote.get("bid_qty") or 0.0)
                            ask_qty = float(quote.get("ask_qty") or 0.0)
                        except (KeyError, TypeError, ValueError):
                            continue
                        if bid <= 0.0 or ask <= 0.0 or ask < bid:
                            continue
                        quote_rows.append({
                            "symbol": symbol, "recv_ms": recv_ms, "bid": bid, "ask": ask,
                            "bid_qty": bid_qty, "ask_qty": ask_qty, "mid": (bid + ask) / 2.0,
                        })
                elif row.get("type") == "spot_depth20" and row.get("symbol"):
                    trade_coverage_symbols.add(str(row["symbol"]))
                elif row.get("type") == "spot_agg_trades":
                    recv_ms = int(row.get("recv_ms") or 0)
                    symbol = str(row.get("symbol") or "")
                    if symbol:
                        trade_coverage_symbols.add(symbol)
                    for trade in row.get("trades") or []:
                        try:
                            trade_rows.append({
                                "symbol": symbol,
                                "recv_ms": recv_ms,
                                "trade_time_ms": int(trade["trade_time_ms"]),
                                "agg_id": int(trade.get("agg_id") or 0),
                                "price": float(trade["price"]),
                                "quantity": float(trade["quantity"]),
                                "buyer_maker": bool(trade["buyer_maker"]),
                            })
                        except (KeyError, TypeError, ValueError):
                            continue
    quotes = pd.DataFrame(quote_rows)
    trades = pd.DataFrame(trade_rows)
    if not quotes.empty:
        quotes = quotes.sort_values(["symbol", "recv_ms"]).reset_index(drop=True)
    if not trades.empty:
        trades = trades.sort_values(["symbol", "trade_time_ms", "recv_ms", "agg_id"]).reset_index(drop=True)
    if not trades.empty:
        trades = trades.drop_duplicates(subset=["symbol", "agg_id", "trade_time_ms", "price", "quantity", "buyer_maker"], keep="first").reset_index(drop=True)
    return quotes, trades, trade_coverage_symbols


def simulate_spot_passive_episode(
    quote_group: pd.DataFrame,
    trade_group: pd.DataFrame,
    start_index: int,
    side_name: str,
    timeout_seconds: float,
    markout_horizons_seconds: tuple[int, ...],
) -> dict | None:
    """Join the visible best-touch queue behind all displayed size.

    This is deliberately conservative: cancellations ahead do not improve the
    simulated queue position, so fill probabilities are lower bounds. Hidden or
    non-displayed liquidity can make them further pessimistic.
    """
    start = quote_group.iloc[int(start_index)]
    bid = float(start["bid"])
    ask = float(start["ask"])
    mid0 = float(start["mid"])
    if side_name == "buy":
        order_price = bid
        queue_ahead = float(start["bid_qty"])
        aggressive_mask_value = True  # buyer-maker means seller-initiated aggressive trades hit bids
        side_sign = 1.0
    else:
        order_price = ask
        queue_ahead = float(start["ask_qty"])
        aggressive_mask_value = False  # buyer-taker aggressive trades lift asks
        side_sign = -1.0
    if mid0 <= 0.0 or queue_ahead <= 0.0:
        return None
    start_ms = int(start["recv_ms"])
    end_ms = start_ms + int(float(timeout_seconds) * 1000.0)
    filled = False
    fill_ms = None
    consumed = 0.0
    if not trade_group.empty:
        future = trade_group.loc[
            (trade_group["trade_time_ms"] > start_ms)
            & (trade_group["trade_time_ms"] <= end_ms)
            & (trade_group["buyer_maker"] == aggressive_mask_value)
        ]
        for trade in future.itertuples(index=False):
            price = float(trade.price)
            through = price < order_price if side_name == "buy" else price > order_price
            if through:
                filled = True
                fill_ms = int(trade.trade_time_ms)
                break
            if price == order_price:
                consumed += float(trade.quantity)
                if consumed - queue_ahead > max(1e-12, queue_ahead * 1e-12):
                    filled = True
                    fill_ms = int(trade.trade_time_ms)
                    break
    event_ms = int(fill_ms) if filled and fill_ms is not None else end_ms
    capture = side_sign * (mid0 - order_price) / mid0 * 10_000.0
    out = {
        "symbol": start["symbol"], "side": side_name, "start_ms": start_ms, "event_ms": event_ms,
        "outcome": "filled" if filled else "timeout", "filled": bool(filled),
        "fill_delay_seconds": (event_ms - start_ms) / 1000.0 if filled else np.nan,
        "order_price": order_price, "queue_ahead": queue_ahead,
        "initial_spread_bps": (ask - bid) / mid0 * 10_000.0, "mid0": mid0,
        "capture_bps": capture,
    }
    times = quote_group["recv_ms"].to_numpy(dtype=np.int64)
    rows = quote_group.reset_index(drop=True)
    for horizon in markout_horizons_seconds:
        target = event_ms + int(horizon) * 1000
        pos = int(np.searchsorted(times, target, side="left"))
        key = f"net_markout_{int(horizon)}s_bps"
        adverse_key = f"adverse_{int(horizon)}s_bps"
        delay_key = f"quote_delay_{int(horizon)}s_ms"
        out[key] = np.nan
        out[adverse_key] = np.nan
        out[delay_key] = np.nan
        if pos >= len(rows):
            continue
        future = rows.iloc[pos]
        delay = int(future["recv_ms"]) - target
        if delay > 2_000:
            continue
        adverse = side_sign * (float(future["mid"]) - mid0) / mid0 * 10_000.0
        out[adverse_key] = float(adverse)
        out[key] = float(capture + adverse)
        out[delay_key] = int(delay)
    return out


def simulate_spot_queue_execution(
    quotes: pd.DataFrame,
    trades: pd.DataFrame,
    episode_interval_seconds: float = 30.0,
    timeout_seconds: float = 60.0,
    markout_horizons_seconds: tuple[int, ...] = (30, 60, 300),
) -> pd.DataFrame:
    rows = []
    if quotes.empty:
        return pd.DataFrame()
    for symbol, unsorted_quotes in quotes.groupby("symbol"):
        quote_group = unsorted_quotes.sort_values("recv_ms").reset_index(drop=True)
        if len(quote_group) < 2:
            continue
        if trades.empty:
            trade_group = pd.DataFrame(columns=["trade_time_ms", "price", "quantity", "buyer_maker"])
        else:
            trade_group = trades.loc[trades["symbol"] == symbol].sort_values(["trade_time_ms", "recv_ms", "agg_id"]).reset_index(drop=True)
        last_ms = int(quote_group["recv_ms"].iloc[-1])
        timeout_ms = int(float(timeout_seconds) * 1000.0)
        interval_ms = int(float(episode_interval_seconds) * 1000.0)
        next_ms = int(quote_group["recv_ms"].iloc[0])
        for idx, row in quote_group.iterrows():
            recv_ms = int(row["recv_ms"])
            if recv_ms < next_ms or recv_ms + timeout_ms > last_ms:
                continue
            for side_name in ("buy", "sell"):
                episode = simulate_spot_passive_episode(quote_group, trade_group, idx, side_name, timeout_seconds, markout_horizons_seconds)
                if episode is not None:
                    rows.append(episode)
            next_ms = recv_ms + interval_ms
    return pd.DataFrame(rows)


def finite_mean(series: pd.Series) -> float | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.mean()) if len(values) else None


def summarize_spot_queue_execution(episodes: pd.DataFrame, horizon_seconds: int = 30) -> dict:
    if episodes.empty:
        return {"episodes": 0, "symbols": [], "horizons": {}}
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
            filled_net = group.loc[group["filled"] & group[key].notna(), key] if key in group else pd.Series(dtype=float)
            timeout_adverse = group.loc[(~group["filled"]) & group[adverse_key].notna(), adverse_key] if adverse_key in group else pd.Series(dtype=float)
            rows.append({
                "symbol": symbol,
                "side": side,
                "episodes": int(len(group)),
                "fill_rate": float(group["filled"].mean()),
                "median_fill_delay_seconds": float(group.loc[group["filled"], "fill_delay_seconds"].median()) if group["filled"].any() else None,
                "median_queue_ahead": float(group["queue_ahead"].median()),
                "mean_initial_spread_bps": float(group["initial_spread_bps"].mean()),
                "filled_mean_net_markout_bps": finite_mean(filled_net),
                "timeout_mean_adverse_bps": finite_mean(timeout_adverse),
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
        "method": "conservative end-of-visible-queue simulation on bStock spot bookTicker plus aggregate-trade tape; cancellations ahead are not credited",
    }


def analyze_spot_queue_execution(paths: list[Path], episode_interval_seconds: float, timeout_seconds: float, horizons: tuple[int, ...]) -> dict:
    quotes, trades, trade_coverage_symbols = load_spot_stream_rows(paths)
    if trade_coverage_symbols and not quotes.empty:
        quotes = quotes.loc[quotes["symbol"].isin(sorted(trade_coverage_symbols))].reset_index(drop=True)
        trades = trades.loc[trades["symbol"].isin(sorted(trade_coverage_symbols))].reset_index(drop=True) if not trades.empty else trades
    elif not quotes.empty:
        # Quote-only tapes do not prove that the trade cursor was polled for any
        # symbol. Treating their empty trade frame as complete coverage would
        # fabricate zero fill rates from missing evidence.
        quotes = quotes.iloc[0:0].reset_index(drop=True)
    episodes = simulate_spot_queue_execution(quotes, trades, episode_interval_seconds, timeout_seconds, horizons)
    return {
        "research_only": True,
        "quote_rows": int(len(quotes)),
        "trade_rows": int(len(trades)),
        "trade_coverage_symbols": sorted(trade_coverage_symbols),
        "episode_rows": int(len(episodes)),
        "summary": summarize_spot_queue_execution(episodes, horizons[0] if horizons else 30),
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
    result = analyze_spot_queue_execution(args.paths, args.episode_interval_secs, args.timeout_secs, horizons)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
