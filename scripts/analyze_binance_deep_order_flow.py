"""Validate stationary multi-level order-book features in forward depth captures."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_binance_execution_stream import load_stream_rows
from scripts.analyze_binance_order_flow import build_order_flow_observations, summarize_order_flow_predictability

DEPTH_LEVELS = (1, 5, 10, 20)


def load_depth_rows(paths: list[Path], symbols: set[str] | None = None) -> pd.DataFrame:
    rows = []
    for path in paths:
        handle_cm = gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") else open(path, encoding="utf-8")
        with handle_cm as handle:
            for line in handle:
                if "depthUpdate" not in line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("event") != "depthUpdate":
                    continue
                data = row.get("data", {})
                symbol = row.get("symbol") or data.get("s")
                if symbols is not None and symbol not in symbols:
                    continue
                try:
                    bids = [[float(price), float(qty)] for price, qty in data["b"]]
                    asks = [[float(price), float(qty)] for price, qty in data["a"]]
                    event_ms = int(data.get("T", data.get("E")))
                    rows.append({
                        "symbol": symbol,
                        "time_ms": event_ms,
                        "recv_ms": int(float(row.get("recv_unix", event_ms / 1000.0)) * 1000.0),
                        "bids": bids,
                        "asks": asks,
                    })
                except (TypeError, ValueError, KeyError):
                    continue
    frame = pd.DataFrame(rows)
    if len(frame):
        frame = frame.drop_duplicates(["symbol", "time_ms"], keep="last").sort_values(["symbol", "recv_ms", "time_ms"]).reset_index(drop=True)
    return frame


def depth_top_quote_frame(depth: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in depth.itertuples(index=False):
        if not row.bids or not row.asks:
            continue
        bid_price, bid_qty = row.bids[0]
        ask_price, ask_qty = row.asks[0]
        rows.append({
            "symbol": row.symbol,
            "time_ms": row.time_ms,
            "recv_ms": row.recv_ms,
            "bid": bid_price,
            "ask": ask_price,
            "bid_qty": bid_qty,
            "ask_qty": ask_qty,
            "mid": (bid_price + ask_price) / 2.0,
        })
    return pd.DataFrame(rows)


def stationary_depth_features(depth: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in depth.itertuples(index=False):
        if not row.bids or not row.asks:
            continue
        bids = np.asarray(row.bids, dtype=float)
        asks = np.asarray(row.asks, dtype=float)
        bid_price, ask_price = bids[0, 0], asks[0, 0]
        bid_qty, ask_qty = bids[0, 1], asks[0, 1]
        mid = (bid_price + ask_price) / 2.0
        microprice = (bid_price * ask_qty + ask_price * bid_qty) / (bid_qty + ask_qty) if bid_qty + ask_qty > 0.0 else np.nan
        out = {
            "symbol": row.symbol,
            "time_ms": row.time_ms,
            "recv_ms": row.recv_ms,
            "mid": mid,
            "spread_bps": (ask_price - bid_price) / mid * 10_000.0,
            "microprice_deviation_bps": (microprice - mid) / mid * 10_000.0,
        }
        bid_cum = np.cumsum(bids[:, 1])
        ask_cum = np.cumsum(asks[:, 1])
        for levels in DEPTH_LEVELS:
            count = min(int(levels), len(bid_cum), len(ask_cum))
            if count <= 0:
                out[f"cumulative_depth_imbalance_{levels}"] = np.nan
                continue
            bv = bid_cum[count - 1]
            av = ask_cum[count - 1]
            out[f"cumulative_depth_imbalance_{levels}"] = (bv - av) / (bv + av) if bv + av > 0.0 else np.nan
            bid_cost = np.sum((bids[:count, 0] / mid - 1.0) * bids[:count, 1])
            ask_cost = np.sum((asks[:count, 0] / mid - 1.0) * asks[:count, 1])
            denom = abs(bid_cost) + abs(ask_cost)
            out[f"price_weighted_depth_imbalance_{levels}"] = (ask_cost + bid_cost) / denom if denom > 0.0 else np.nan
        rows.append(out)
    return pd.DataFrame(rows)


def build_deep_order_flow_observations(
    depth: pd.DataFrame,
    trades: pd.DataFrame,
    feature_windows_seconds: tuple[int, ...] = (5, 10, 30, 60),
    horizons_seconds: tuple[int, ...] = (5, 30, 60, 300),
) -> pd.DataFrame:
    quotes = depth_top_quote_frame(depth)
    if quotes.empty:
        return pd.DataFrame()
    observations = build_order_flow_observations(
        quotes,
        trades,
        feature_windows_seconds=feature_windows_seconds,
        horizons_seconds=horizons_seconds,
        max_future_delay_seconds=2.0,
    )
    features = stationary_depth_features(depth)
    if observations.empty or features.empty:
        return pd.DataFrame()
    merge_columns = ["symbol", "time_ms", "recv_ms", "spread_bps", "microprice_deviation_bps"]
    merge_columns += [c for c in features.columns if c.startswith(("cumulative_depth_imbalance_", "price_weighted_depth_imbalance_"))]
    merged = observations.merge(features[merge_columns], left_on=["symbol", "time_ms", "observation_ms"], right_on=["symbol", "time_ms", "recv_ms"], how="left", suffixes=("", "_depth"))
    if "recv_ms" in merged:
        merged = merged.drop(columns=["recv_ms"])
    if "spread_bps_depth" in merged:
        merged["spread_bps"] = merged["spread_bps"].fillna(merged["spread_bps_depth"])
        merged = merged.drop(columns=["spread_bps_depth"])
    return merged


def analyze_deep_order_flow(paths: list[Path], feature_windows: tuple[int, ...], horizons: tuple[int, ...], symbols: set[str] | None = None) -> dict:
    _, trades = load_stream_rows(paths, symbols=symbols)
    depth = load_depth_rows(paths, symbols=symbols)
    observations = build_deep_order_flow_observations(depth, trades, feature_windows, horizons)
    if observations.empty:
        feature_columns = []
    else:
        prefixes = ("obi_", "count_imbalance_", "volume_intensity_", "cumulative_depth_imbalance_", "price_weighted_depth_imbalance_")
        feature_columns = sorted([c for c in observations.columns if c.startswith(prefixes)] + ["depth_imbalance", "microprice_deviation_bps", "spread_bps"])
    return {
        "research_only": True,
        "depth_rows": int(len(depth)),
        "trade_rows": int(len(trades)),
        "observation_rows": int(len(observations)),
        "method": "stationary multi-level depth and receipt-time-causal aggressor-flow features with strict future midpoint labels; rank IC is not net executable PnL",
        "results": summarize_order_flow_predictability(observations, feature_columns) if feature_columns else [],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--feature-windows", default="5,10,30,60")
    parser.add_argument("--horizons", default="5,30,60,300")
    parser.add_argument("--symbols", default="", help="optional comma-separated futures symbols; base symbols are normalized to USDT")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    feature_windows = tuple(int(x) for x in args.feature_windows.split(",") if x.strip())
    horizons = tuple(int(x) for x in args.horizons.split(",") if x.strip())
    symbols = {x.strip().upper() for x in args.symbols.split(",") if x.strip()}
    symbols = {x if x.endswith("USDT") else x + "USDT" for x in symbols} or None
    result = analyze_deep_order_flow(args.paths, feature_windows, horizons, symbols=symbols)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
