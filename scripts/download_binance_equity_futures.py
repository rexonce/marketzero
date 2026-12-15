"""Download public Binance USDⓈ-M equity-perpetual monthly candles and funding archives."""
from __future__ import annotations

import argparse
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

DATA_VISION = "https://data.binance.vision/data/futures/um/monthly"
DEFAULT_BASES = [
    "AMD", "CRCL", "GOOGL", "INTC", "LITE", "MRVL", "MSTR", "MU",
    "NVDA", "SKHY", "SNDK", "SOXL", "SOXS", "SPCX", "TSLA", "QQQ",
]


def fetch_zip_csv(url: str) -> pd.DataFrame | None:
    response = requests.get(url, timeout=30)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    with archive.open(archive.namelist()[0]) as fh:
        return pd.read_csv(fh)


def merge_existing_archive(existing: pd.DataFrame | None, downloaded: pd.DataFrame) -> pd.DataFrame:
    """Refresh downloaded rows while preserving append-only rows outside the month range."""
    first_col = downloaded.columns[0]
    if existing is None or not len(existing):
        out = downloaded.copy()
    else:
        out = pd.concat([existing, downloaded], ignore_index=True)
    return out.drop_duplicates(first_col, keep="last").sort_values(first_col).reset_index(drop=True)


def download_symbol(base: str, months: list[str], out_dir: Path) -> tuple[str, dict[str, int]]:
    symbol = f"{base.upper()}USDT"
    result = {}
    for kind in ["klines", "fundingRate"]:
        frames = []
        for month in months:
            if kind == "klines":
                url = f"{DATA_VISION}/klines/{symbol}/1h/{symbol}-1h-{month}.zip"
            else:
                url = f"{DATA_VISION}/fundingRate/{symbol}/{symbol}-fundingRate-{month}.zip"
            frame = fetch_zip_csv(url)
            if frame is not None:
                frames.append(frame)
        if not frames:
            result[kind] = 0
            continue
        df = pd.concat(frames, ignore_index=True)
        suffix = "1h" if kind == "klines" else "funding"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{symbol.lower()}_{suffix}.csv"
        existing = pd.read_csv(path) if path.exists() else None
        df = merge_existing_archive(existing, df)
        df.to_csv(path, index=False)
        result[kind] = len(df)
    return symbol, result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="artifacts/binance_equity_futures")
    ap.add_argument("--months", default="2026-10,2026-11")
    ap.add_argument("--symbols", default=",".join(DEFAULT_BASES))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    months = [x.strip() for x in args.months.split(",") if x.strip()]
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(download_symbol, base, months, out_dir) for base in symbols]
        for future in as_completed(futures):
            print(future.result(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
