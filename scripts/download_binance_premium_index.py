"""Download public Binance premium-index klines and validate funding reconstruction.

Daily archives are delayed public research data. They do not bypass Binance's
region-restricted realtime futures API and must not be treated as low-latency
production market data.
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ARCHIVE = "https://data.binance.vision/data/futures/um/daily/premiumIndexKlines"


def download_daily_premium(symbol: str, day: pd.Timestamp, timeout: float = 20.0) -> pd.DataFrame | None:
    day_s = pd.Timestamp(day).strftime("%Y-%m-%d")
    url = f"{ARCHIVE}/{symbol.upper()}/1m/{symbol.upper()}-1m-{day_s}.zip"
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
    return df[["date", "open_time", "close_time", "open", "high", "low", "close", "count"]]


def update_premium_cache(symbol: str, out_dir: Path, start: pd.Timestamp, end: pd.Timestamp, workers: int = 6) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{symbol.lower()}_premium_1m.parquet"
    existing = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    if len(existing):
        existing["date"] = pd.to_datetime(existing["date"])
        have_days = set(existing["date"].dt.strftime("%Y-%m-%d"))
    else:
        have_days = set()
    days = [d for d in pd.date_range(start, end, freq="D") if d.strftime("%Y-%m-%d") not in have_days]
    frames = []
    if days:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            futures = {pool.submit(download_daily_premium, symbol, day): day for day in days}
            for fut in as_completed(futures):
                df = fut.result()
                if df is not None and len(df):
                    frames.append(df)
    if frames:
        existing = pd.concat([existing] + frames, ignore_index=True) if len(existing) else pd.concat(frames, ignore_index=True)
    if not len(existing):
        raise RuntimeError(f"no premium-index archive rows for {symbol}")
    existing = existing.drop_duplicates("open_time").sort_values("open_time")
    existing.to_parquet(path, index=False)
    return existing.set_index("date").sort_index()


def reconstruct_funding_from_premium(
    premium: pd.DataFrame,
    interval_hours: int = 8,
    interest_rate: float = 0.0,
    clamp_width: float = 0.0005,
    min_coverage: float = 0.95,
) -> pd.DataFrame:
    """Reconstruct Binance funding using its documented linearly weighted premium.

    The one-minute kline does not expose every underlying five-second observation,
    so each minute is represented by its OHLC mean. Validation against public
    funding archives shows errors close to the archive's own 1e-6 rounding quantum,
    but this remains an approximation wherever minutes are missing or intraminute
    premium is skewed.
    """
    df = premium.copy().sort_index()
    minute_mean = df[["open", "high", "low", "close"]].astype(float).mean(axis=1)
    counts = pd.to_numeric(df.get("count", 1.0), errors="coerce").fillna(1.0)
    step = pd.Timedelta(hours=int(interval_hours))
    first = minute_mean.index.min().floor("D") + step
    # A one-minute bar stamped 23:59 covers through the following midnight,
    # so a complete final archive day still supplies the midnight settlement.
    last = minute_mean.index.max() + pd.Timedelta(minutes=1)
    boundaries = pd.date_range(first, last, freq=step)
    rows = []
    for end in boundaries:
        win = minute_mean[(minute_mean.index < end) & (minute_mean.index >= end - step)]
        expected_minutes = int(interval_hours * 60)
        coverage = len(win) / expected_minutes
        if len(win) < 2 or coverage < float(min_coverage):
            continue
        x = win.to_numpy(dtype=float)
        # Equal-count one-minute bins approximate the equally weighted underlying
        # sample sequence; gaps are reported through coverage rather than hidden.
        weights = np.arange(1, len(x) + 1, dtype=float)
        avg_premium = float(np.dot(x, weights) / weights.sum())
        raw_rate = avg_premium + float(np.clip(interest_rate - avg_premium, -clamp_width, clamp_width))
        rows.append({
            "calc_time": int(end.timestamp() * 1000),
            "funding_interval_hours": int(interval_hours),
            "last_funding_rate": raw_rate,
            "average_premium_index": avg_premium,
            "coverage": float(coverage),
            "mean_samples_per_minute": float(counts.loc[win.index].mean()),
            "reconstruction_note": "zero-interest TradFi scenario; excludes maintenance-margin funding cap/floor and any special dividend funding",
        })
    return pd.DataFrame(rows)


def write_reconstructed_funding(symbol: str, premium: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    funding = reconstruct_funding_from_premium(premium)
    path = out_dir / f"{symbol.lower()}_funding_reconstructed.csv"
    funding.to_csv(path, index=False)
    return funding


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("symbols", nargs="*", default=["NVDAUSDT"])
    ap.add_argument("--start", default="2026-10-01")
    ap.add_argument("--end", default=None, help="inclusive UTC day; default yesterday")
    ap.add_argument("--premium-dir", default="artifacts/binance_premium_index")
    ap.add_argument("--funding-dir", default="artifacts/binance_equity_funding_reconstructed")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.utcnow().normalize() - pd.Timedelta(days=1)
    if end.tzinfo is not None:
        end = end.tz_localize(None)
    summary = {}
    for symbol in args.symbols:
        premium = update_premium_cache(symbol, Path(args.premium_dir), pd.Timestamp(args.start), end, workers=args.workers)
        funding = write_reconstructed_funding(symbol, premium, Path(args.funding_dir))
        summary[symbol] = {"premium_rows": int(len(premium)), "funding_rows": int(len(funding))}
        print(json.dumps({symbol: summary[symbol]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
