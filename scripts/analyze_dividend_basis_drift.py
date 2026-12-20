"""Measure peer-adjusted bStock/Hyperliquid basis drift around dividend events."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd


def iter_jsonl(paths: list[Path]):
    for path in paths:
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def minute_bucket(ts: pd.Timestamp) -> pd.Timestamp:
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC").floor("min")


def load_spot_minutes(paths: list[Path], symbols: set[str]) -> pd.DataFrame:
    buckets = {}
    for row in iter_jsonl(paths):
        if row.get("type") != "spot_book_ticker":
            continue
        try:
            minute = minute_bucket(pd.Timestamp(row.get("ts") or pd.to_datetime(int(row["recv_ms"]), unit="ms", utc=True)))
        except (TypeError, ValueError, KeyError):
            continue
        target = buckets.setdefault(minute, {})
        for symbol, quote in (row.get("symbols") or {}).items():
            if symbol not in symbols:
                continue
            try:
                mid = float(quote["mid"])
            except (KeyError, TypeError, ValueError):
                continue
            total, count = target.get(symbol, (0.0, 0))
            target[symbol] = (total + mid, count + 1)
    rows = []
    for minute, values in buckets.items():
        row = {"minute": minute}
        for symbol, (total, count) in values.items():
            if count:
                row[symbol] = total / count
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("minute")


def load_hl_minutes(paths: list[Path], symbols: set[str]) -> pd.DataFrame:
    wanted = {"xyz:" + symbol for symbol in symbols}
    rows = []
    for snap in iter_jsonl(paths):
        try:
            minute = minute_bucket(pd.Timestamp(snap["ts"]))
        except (KeyError, TypeError, ValueError):
            continue
        row = {"minute": minute}
        for asset in snap.get("assets") or []:
            coin = str(asset.get("coin") or "")
            if coin not in wanted:
                continue
            symbol = coin.removeprefix("xyz:")
            try:
                row[symbol] = float(asset["mid_price"])
            except (KeyError, TypeError, ValueError):
                continue
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["minute"])
    # The recorder emits one row per minute; keep the last if restarted writers overlap.
    return pd.DataFrame(rows).drop_duplicates("minute", keep="last").sort_values("minute")


def basis_frame(spot: pd.DataFrame, hl: pd.DataFrame) -> pd.DataFrame:
    if spot.empty or hl.empty:
        return pd.DataFrame()
    merged = pd.merge(spot, hl, on="minute", how="inner", suffixes=("_spot", "_hl"))
    symbols = sorted({col[:-5] for col in merged.columns if col.endswith("_spot")} & {col[:-3] for col in merged.columns if col.endswith("_hl")})
    out = merged[["minute"]].copy()
    for symbol in symbols:
        valid = merged[f"{symbol}_spot"].notna() & merged[f"{symbol}_hl"].notna()
        out.loc[valid, symbol] = (merged.loc[valid, f"{symbol}_hl"] / merged.loc[valid, f"{symbol}_spot"] - 1.0) * 10_000.0
    return out


def summarize_adjusted(frame: pd.DataFrame, symbol: str, peers: list[str]) -> tuple[pd.DataFrame, dict]:
    if frame.empty or symbol not in frame:
        return frame, {"status": "missing_event_basis"}
    rows = frame.copy()
    peer_values = rows[[peer for peer in peers if peer in rows.columns]]
    if peer_values.shape[1] == 0:
        return rows, {"status": "missing_peer_basis"}
    rows["peer_median_basis_bps"] = peer_values.median(axis=1, skipna=True)
    rows["peer_count"] = peer_values.notna().sum(axis=1)
    rows["peer_adjusted_basis_bps"] = rows[symbol] - rows["peer_median_basis_bps"]
    valid = rows.dropna(subset=["peer_adjusted_basis_bps"])
    valid = valid[valid["peer_count"] >= max(2, min(3, len(peers)))]
    if valid.empty:
        return rows, {"status": "insufficient_overlap"}
    latest = valid.iloc[-1]
    return rows, {
        "status": "ok",
        "minutes": int(len(valid)),
        "first_minute": str(valid.iloc[0]["minute"]),
        "latest_minute": str(latest["minute"]),
        "latest_event_basis_bps": float(latest[symbol]),
        "latest_peer_median_basis_bps": float(latest["peer_median_basis_bps"]),
        "latest_peer_adjusted_basis_bps": float(latest["peer_adjusted_basis_bps"]),
        "mean_peer_adjusted_basis_bps": float(valid["peer_adjusted_basis_bps"].mean()),
        "min_peer_adjusted_basis_bps": float(valid["peer_adjusted_basis_bps"].min()),
        "max_peer_adjusted_basis_bps": float(valid["peer_adjusted_basis_bps"].max()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spot-paths", nargs="+", required=True)
    parser.add_argument("--hl-metrics-paths", nargs="+", required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--peers", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    symbol = args.symbol.upper()
    peers = [x.upper() for x in args.peers]
    symbols = {symbol, *peers}
    spot = load_spot_minutes([Path(x) for x in args.spot_paths], symbols)
    hl = load_hl_minutes([Path(x) for x in args.hl_metrics_paths], symbols)
    frame = basis_frame(spot, hl)
    rows, summary = summarize_adjusted(frame, symbol, peers)
    clean_rows = rows.astype(object).where(pd.notna(rows), None).to_dict("records")
    payload = {"research_only": True, "live_trading_authorized": False, "symbol": symbol, "peers": peers, "summary": summary, "rows": clean_rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, default=str))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
