"""Download public Binance bStock spot 1h candles through the market-data mirror."""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

BINANCE_SPOT_MIRROR = "https://data-api.binance.vision/api/v3"
DEFAULT_BASES = [
    "AMD", "CRCL", "GOOGL", "INTC", "LITE", "MRVL", "MSTR", "MU",
    "NVDA", "SKHY", "SNDK", "SOXL", "SOXS", "SPCX", "TSLA", "QQQ",
]
COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_base", "taker_quote", "ignore",
]


def download_bstock(base: str, start_ms: int, end_ms: int, out_dir: Path) -> tuple[str, int, str, str]:
    symbol = f"{base.upper()}BUSDT"
    rows = []
    cursor = int(start_ms)
    while cursor < end_ms:
        response = requests.get(
            f"{BINANCE_SPOT_MIRROR}/klines",
            params={
                "symbol": symbol, "interval": "1h", "startTime": cursor,
                "endTime": end_ms, "limit": 1000,
            },
            timeout=20,
        )
        response.raise_for_status()
        batch = response.json()
        if not isinstance(batch, list) or not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1][0])
        if len(batch) < 1000 or last_open <= cursor:
            break
        cursor = last_open + 3_600_000
        time.sleep(0.1)
    if not rows:
        return base, 0, "", ""
    df = pd.DataFrame(rows, columns=COLUMNS)
    for col in ["open_time", "close_time"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["open", "high", "low", "close", "volume", "quote_volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Do not persist a candle unless it was already complete when this download
    # began; otherwise a response captured just before the close can be frozen
    # as though it were final.
    df = df[df["close_time"] < end_ms].copy()
    df["date"] = pd.to_datetime(df["open_time"], unit="ms")
    df = df.drop_duplicates("date").sort_values("date")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{symbol.lower()}_1h.csv", index=False)
    return base, len(df), str(df["date"].min()), str(df["date"].max())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="artifacts/binance_bstock_candles")
    ap.add_argument("--start", default="2026-06-01")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--symbols", default=",".join(DEFAULT_BASES))
    args = ap.parse_args()
    start_ms = int(pd.Timestamp(args.start, tz="UTC").timestamp() * 1000)
    end_ms = int(time.time() * 1000)
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(download_bstock, base, start_ms, end_ms, out_dir) for base in symbols]
        for future in as_completed(futures):
            print(future.result(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
