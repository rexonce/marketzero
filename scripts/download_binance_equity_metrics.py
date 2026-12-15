"""Download public Binance equity-perp positioning metrics archives."""
from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

ARCHIVE = "https://data.binance.vision/data/futures/um/daily/metrics"
COLUMNS = [
    "create_time", "symbol", "sum_open_interest", "sum_open_interest_value",
    "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
    "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
]


def parse_metrics_csv(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise RuntimeError(f"metrics archive missing columns {missing}")
    df["create_time"] = pd.to_datetime(df["create_time"])
    for col in COLUMNS[2:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[COLUMNS]


def download_daily_metrics(symbol: str, day: pd.Timestamp, timeout: float = 20.0) -> pd.DataFrame | None:
    day = pd.Timestamp(day).normalize()
    name = f"{symbol.upper()}-metrics-{day.date()}"
    url = f"{ARCHIVE}/{symbol.upper()}/{name}.zip"
    response = requests.get(url, timeout=timeout)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        inner = zf.namelist()[0]
        return parse_metrics_csv(zf.open(inner))


def update_metrics_cache(symbol: str, out_dir: Path, start: pd.Timestamp, end: pd.Timestamp,
                         workers: int = 8, pause: float = 0.02) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{symbol.lower()}_metrics.parquet"
    existing = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    if len(existing):
        existing["create_time"] = pd.to_datetime(existing["create_time"])
    have = set(pd.to_datetime(existing["create_time"]).dt.normalize().unique()) if len(existing) else set()
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D")
    missing = [d for d in days if d not in have]
    rows = []
    if missing:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            futures = {pool.submit(download_daily_metrics, symbol, day): day for day in missing}
            for fut in as_completed(futures):
                day = futures[fut]
                try:
                    df = fut.result()
                except requests.HTTPError as exc:
                    if exc.response is not None and exc.response.status_code == 404:
                        df = None
                    else:
                        raise
                if df is not None and len(df):
                    rows.append(df)
                time.sleep(float(pause))
    if rows:
        existing = pd.concat([existing] + rows, ignore_index=True) if len(existing) else pd.concat(rows, ignore_index=True)
    if not len(existing):
        raise RuntimeError(f"no metrics archive rows for {symbol}")
    existing = existing.drop_duplicates("create_time").sort_values("create_time")
    existing.to_parquet(path, index=False)
    return existing.set_index("create_time").sort_index()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("symbols", nargs="+")
    ap.add_argument("--start", default="2026-10-01")
    ap.add_argument("--end", default=None, help="inclusive UTC day; default yesterday")
    ap.add_argument("--out-dir", default="artifacts/binance_equity_metrics")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.utcnow().normalize() - pd.Timedelta(days=1)
    if end.tzinfo is not None:
        end = end.tz_localize(None)
    summary = {}
    failures = {}
    for symbol in args.symbols:
        try:
            df = update_metrics_cache(symbol, Path(args.out_dir), pd.Timestamp(args.start), end, workers=args.workers)
        except Exception as exc:  # noqa: BLE001 - one unavailable contract must not stop later symbols
            failures[symbol] = str(exc)[:300]
            print(json.dumps({symbol: {"error": failures[symbol]}}), flush=True)
            continue
        summary[symbol] = {"rows": int(len(df)), "first": str(df.index.min()), "last": str(df.index.max())}
        print(json.dumps({symbol: summary[symbol]}), flush=True)
    return 0 if summary or not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
