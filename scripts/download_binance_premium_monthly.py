"""Download public monthly Binance premium-index klines for mechanism-aware research.

Monthly archives are delayed public research data. They do not bypass Binance's
region-restricted realtime futures API and must not be treated as production
market data.
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

MONTHLY_ARCHIVE = "https://data.binance.vision/data/futures/um/monthly/premiumIndexKlines"


def normalize_usdt_symbol(symbol: str) -> str:
    symbol = str(symbol).strip().upper()
    return symbol if symbol.endswith(("USDT", "USDC")) else f"{symbol}USDT"


def download_monthly_premium(symbol: str, month: pd.Timestamp, interval: str = "1h", timeout: float = 20.0) -> pd.DataFrame | None:
    month_s = pd.Timestamp(month).strftime("%Y-%m")
    symbol = normalize_usdt_symbol(symbol)
    url = f"{MONTHLY_ARCHIVE}/{symbol}/{interval}/{symbol}-{interval}-{month_s}.zip"
    response = requests.get(url, timeout=timeout)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        name = zf.namelist()[0]
        df = pd.read_csv(zf.open(name))
    for col in ["open_time", "close_time", "open", "high", "low", "close", "count"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = pd.to_datetime(df["open_time"], unit="ms")
    df["month"] = month_s
    return df[["date", "month", "open_time", "close_time", "open", "high", "low", "close", "count"]]


def update_monthly_premium_cache(
    symbol: str,
    out_dir: Path,
    start_month: pd.Timestamp,
    end_month: pd.Timestamp,
    interval: str = "1h",
) -> tuple[str, int, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    symbol = normalize_usdt_symbol(symbol)
    path = out_dir / f"{symbol.lower()}_premium_{interval}.parquet"
    existing = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    have_months = set(existing["month"].astype(str)) if len(existing) and "month" in existing else set()
    months = [m for m in pd.date_range(start_month, end_month, freq="MS") if m.strftime("%Y-%m") not in have_months]
    frames = []
    for month in months:
        df = download_monthly_premium(symbol, month, interval)
        if df is not None and len(df):
            frames.append(df)
    if frames:
        existing = pd.concat([existing] + frames, ignore_index=True) if len(existing) else pd.concat(frames, ignore_index=True)
    if not len(existing):
        return symbol.upper(), 0, "no archive rows"
    existing = existing.drop_duplicates("open_time").sort_values("open_time")
    existing.to_parquet(path, index=False)
    return symbol.upper(), int(len(existing)), f"{existing['date'].min()}..{existing['date'].max()}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="artifacts/binance_premium_index_monthly")
    ap.add_argument("--start-month", default="2026-06")
    ap.add_argument("--end-month", default="2026-11")
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--symbols", default="")
    ap.add_argument("--universe", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.universe:
        symbols = json.loads(Path(args.universe).read_text())["overlap_symbols"]
    else:
        symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    if not symbols:
        raise ValueError("provide --symbols or --universe")
    start = pd.Timestamp(args.start_month + "-01")
    end = pd.Timestamp(args.end_month + "-01")
    rows = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [
            pool.submit(update_monthly_premium_cache, symbol, Path(args.out_dir), start, end, args.interval)
            for symbol in symbols
        ]
        for future in as_completed(futures):
            symbol, count, span = future.result()
            rows.append({"symbol": symbol, "rows": count, "span": span})
            print(json.dumps(rows[-1]), flush=True)
    print(json.dumps({"symbols": len(symbols), "downloaded": sum(1 for x in rows if x["rows"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
