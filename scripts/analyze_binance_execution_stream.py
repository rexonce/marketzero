"""Analyze forward-recorded Binance execution streams with exact best-touch quotes."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.validate_binance_maker_execution import passive_side, summarize_markouts


def load_stream_rows(paths: list[Path], symbols: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    quotes = []
    trades = []
    for path in paths:
        handle_cm = gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") else open(path, encoding="utf-8")
        with handle_cm as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                data = row.get("data", {})
                symbol = row.get("symbol") or data.get("s")
                if symbols is not None and symbol not in symbols:
                    continue
                if row.get("event") == "bookTicker":
                    try:
                        event_ms = int(data.get("T", data.get("E")))
                        quotes.append({
                            "symbol": symbol,
                            "time_ms": event_ms,
                            "recv_ms": int(float(row.get("recv_unix", event_ms / 1000.0)) * 1000.0),
                            "bid": float(data["b"]),
                            "ask": float(data["a"]),
                            "bid_qty": float(data.get("B", 0.0)),
                            "ask_qty": float(data.get("A", 0.0)),
                        })
                    except (TypeError, ValueError, KeyError):
                        continue
                elif row.get("event") == "aggTrade":
                    try:
                        transact_ms = int(data["T"])
                        trades.append({
                            "symbol": symbol,
                            "recv_ms": int(float(row.get("recv_unix", transact_ms / 1000.0)) * 1000.0),
                            "agg_trade_id": int(data["a"]),
                            "price": float(data["p"]),
                            "quantity": float(data["q"]),
                            "transact_time": int(data["T"]),
                            "is_buyer_maker": bool(data["m"]),
                        })
                    except (TypeError, ValueError, KeyError):
                        continue
    quote_frame = pd.DataFrame(quotes)
    trade_frame = pd.DataFrame(trades)
    if len(quote_frame):
        quote_frame["mid"] = (quote_frame["bid"] + quote_frame["ask"]) / 2.0
        quote_frame = quote_frame.sort_values(["symbol", "time_ms"]).reset_index(drop=True)
    if len(trade_frame):
        trade_frame = trade_frame.sort_values(["symbol", "transact_time", "agg_trade_id"]).reset_index(drop=True)
    return quote_frame, trade_frame


def exact_best_touch_markouts(
    trades: pd.DataFrame,
    quotes: pd.DataFrame,
    horizons_seconds: tuple[int, ...] = (30, 60, 300),
    max_prequote_age_seconds: float = 10.0,
    max_future_delay_seconds: float = 10.0,
) -> pd.DataFrame:
    """Capture/adverse/net markouts using the standard mid-relative decomposition."""
    rows = []
    if trades.empty or quotes.empty:
        return pd.DataFrame()
    quotes_by_symbol = {
        symbol: group.sort_values("time_ms")
        for symbol, group in quotes.groupby("symbol")
    }
    for symbol, trade_group in trades.groupby("symbol"):
        if symbol not in quotes_by_symbol:
            continue
        quote_group = quotes_by_symbol[symbol]
        quote_times = quote_group["time_ms"].to_numpy(dtype=np.int64)
        mids = quote_group["mid"].to_numpy(dtype=float)
        times = trade_group["transact_time"].to_numpy(dtype=np.int64)
        prices = trade_group["price"].to_numpy(dtype=float)
        quantities = trade_group["quantity"].to_numpy(dtype=float)
        sides = passive_side(trade_group["is_buyer_maker"])
        pre_positions = np.searchsorted(quote_times, times, side="left") - 1
        pre_valid = pre_positions >= 0
        pre_age_ms = np.full(len(trade_group), np.nan)
        pre_age_ms[pre_valid] = times[pre_valid] - quote_times[pre_positions[pre_valid]]
        pre_valid = pre_valid & (pre_age_ms <= float(max_prequote_age_seconds) * 1000.0)
        for horizon in horizons_seconds:
            targets = times + int(horizon) * 1000
            future_positions = np.searchsorted(quote_times, targets, side="left")
            valid = pre_valid & (future_positions < len(quote_times))
            delay_ms = np.full(len(trade_group), np.nan)
            valid_pos = future_positions[valid]
            delay_ms[valid] = quote_times[valid_pos] - targets[valid]
            valid = valid & (delay_ms <= float(max_future_delay_seconds) * 1000.0)
            if not valid.any():
                continue
            idx = np.flatnonzero(valid)
            pre_pos = pre_positions[idx]
            fut_pos = future_positions[idx]
            mid0 = mids[pre_pos]
            midtau = mids[fut_pos]
            side = sides[idx]
            fill = prices[idx]
            capture = side * (mid0 - fill) / mid0 * 10_000.0
            adverse = side * (midtau - mid0) / mid0 * 10_000.0
            net = capture + adverse
            rows.append(pd.DataFrame({
                "symbol": symbol,
                "horizon_seconds": int(horizon),
                "capture_bps": capture,
                "adverse_bps": adverse,
                "markout_bps": net,
                "passive_side": side,
                "notional": fill * quantities[idx],
                "prequote_age_seconds": pre_age_ms[idx] / 1000.0,
                "snapshot_delay_seconds": delay_ms[idx] / 1000.0,
            }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarize_exact_markouts(markouts: pd.DataFrame) -> list[dict]:
    summaries = summarize_markouts(markouts)
    by_horizon = {}
    for horizon, group in markouts.groupby("horizon_seconds"):
        by_horizon[int(horizon)] = {
            "capture_mean_bps": float(group["capture_bps"].mean()),
            "adverse_mean_bps": float(group["adverse_bps"].mean()),
            "median_prequote_age_seconds": float(group["prequote_age_seconds"].median()),
        }
    for row in summaries:
        row.update(by_horizon.get(int(row["horizon_seconds"]), {}))
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--horizons", default="30,60,300")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    quotes, trades = load_stream_rows(args.paths)
    horizons = tuple(int(x) for x in args.horizons.split(",") if x.strip())
    markouts = exact_best_touch_markouts(trades, quotes, horizons)
    results = []
    if not markouts.empty:
        for symbol, group in markouts.groupby("symbol"):
            results.append({"symbol": symbol, "markouts": summarize_exact_markouts(group)})
    result = {
        "research_only": True,
        "quote_rows": int(len(quotes)),
        "trade_rows": int(len(trades)),
        "method": "exact best-touch capture/adverse/net markout decomposition; conditional on observed aggressor-signed trades, not a queue simulator",
        "results": results,
    }
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
