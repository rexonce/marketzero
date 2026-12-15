"""Append public daily Binance equity-perpetual klines to monthly research caches."""
from __future__ import annotations

import argparse
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

DATA_VISION = "https://data.binance.vision/data/futures/um/daily"
DEFAULT_BASES = [
    "AMD", "CRCL", "GOOGL", "INTC", "LITE", "MRVL", "MSTR", "MU",
    "NVDA", "SKHY", "SNDK", "SOXL", "SOXS", "SPCX", "TSLA", "QQQ",
]


def fetch_daily_klines(symbol: str, day: pd.Timestamp) -> pd.DataFrame | None:
    day_s = pd.Timestamp(day).strftime("%Y-%m-%d")
    url = f"{DATA_VISION}/klines/{symbol}/1h/{symbol}-1h-{day_s}.zip"
    response = requests.get(url, timeout=30)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        with archive.open(archive.namelist()[0]) as fh:
            return pd.read_csv(fh)


def append_symbol(base: str, start: pd.Timestamp, end: pd.Timestamp, out_dir: Path) -> tuple[str, int]:
    symbol = f"{base.upper()}USDT"
    frames = []
    for day in pd.date_range(start, end, freq="D"):
        frame = fetch_daily_klines(symbol, day)
        if frame is not None and len(frame):
            frames.append(frame)
    if not frames:
        return symbol, 0
    add = pd.concat(frames, ignore_index=True)
    path = out_dir / f"{symbol.lower()}_1h.csv"
    if path.exists():
        existing = pd.read_csv(path)
        df = pd.concat([existing, add], ignore_index=True)
    else:
        df = add
    first_col = df.columns[0]
    df = df.drop_duplicates(first_col).sort_values(first_col)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return symbol, len(df)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="artifacts/binance_equity_futures")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--symbols", default=",".join(DEFAULT_BASES))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [
            pool.submit(append_symbol, base, pd.Timestamp(args.start), pd.Timestamp(args.end), Path(args.out_dir))
            for base in symbols
        ]
        for future in as_completed(futures):
            print(future.result(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
