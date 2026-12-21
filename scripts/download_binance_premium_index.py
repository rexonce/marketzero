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
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from zoneinfo import ZoneInfo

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

US_EQUITY_TRADFI_SYMBOLS = {
    "AMDUSDT", "CRCLUSDT", "GOOGLUSDT", "INTCUSDT", "LITEUSDT",
    "MRVLUSDT", "MSTRUSDT", "MUUSDT", "NVDAUSDT", "QQQUSDT",
    "SKHYUSDT", "SNDKUSDT", "SOXLUSDT", "SOXSUSDT", "SPCXUSDT",
    "TSLAUSDT",
}


def default_us_equity_tradfi(symbol: str) -> bool:
    return symbol.upper() in US_EQUITY_TRADFI_SYMBOLS


def fetch_binance_rwa_symbols(timeout: float = 20.0) -> set[str]:
    """Classify Binance traditional-asset perpetuals through CoinGecko's public tape.

    CoinGecko exposes `rwa_id` for stock/ETF/commodity contracts and null for
    native crypto. The downloader already requires network access, so using the
    live classification avoids maintaining an incomplete hard-coded contract list.
    """
    response = requests.get(
        "https://api.coingecko.com/api/v3/derivatives/exchanges/binance_futures",
        params={"include_tickers": "all"}, timeout=timeout,
    )
    response.raise_for_status()
    return {
        str(x["symbol"]).upper()
        for x in response.json().get("tickers", [])
        if x.get("rwa_id") and x.get("symbol")
    }




def us_equity_weekend_transition_times(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    """UTC Friday-20:00-ET/Sunday-20:00-ET session transitions near an interval.

    This is the exact transition schedule represented by ``us_equity_offhours_mask``;
    it intentionally does not add holidays or intraweek closures because the mask
    does not model them either.
    """
    ny = ZoneInfo("America/New_York")
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    start_ny = start_ts.tz_convert(ny) if start_ts.tzinfo is not None else start_ts.tz_localize("UTC").tz_convert(ny)
    end_ny = end_ts.tz_convert(ny) if end_ts.tzinfo is not None else end_ts.tz_localize("UTC").tz_convert(ny)
    first_date = (start_ny - pd.Timedelta(days=3)).date()
    last_date = (end_ny + pd.Timedelta(days=3)).date()
    transitions = []
    day = first_date
    while day <= last_date:
        if day.weekday() in (4, 6):  # Friday open of off-hours, Sunday close
            local = pd.Timestamp(day.year, day.month, day.day, 20, tz=ny)
            transitions.append(local.tz_convert("UTC"))
        day += timedelta(days=1)
    return sorted(transitions)


def us_equity_offhours_mask(index: pd.DatetimeIndex, effective_start: pd.Timestamp | None = None) -> pd.Series:
    """Approximate Binance's US-equity weekend Orderbook-EWMA off-hours window.

    US equities trade in a Sunday 20:00 ET to Friday 20:00 ET weekly cycle.
    Holidays and exchange-specific emergency closures are not included here;
    those require Binance's point-in-time contract calendar.
    """
    effective_start = pd.Timestamp(effective_start or "2026-12-03 03:30:00")
    utc = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    ny = utc.tz_convert(ZoneInfo("America/New_York"))
    weekday = pd.Series(ny.weekday, index=index)
    minutes = pd.Series(ny.hour * 60 + ny.minute, index=index)
    off = ((weekday == 4) & (minutes >= 20 * 60)) | (weekday == 5) | ((weekday == 6) & (minutes < 20 * 60))
    active = pd.Series(index >= effective_start, index=index)
    return off & active


def reconstruct_funding_from_premium(
    premium: pd.DataFrame,
    interval_hours: int = 8,
    interest_rate: float = 0.0,
    clamp_width: float = 0.0005,
    min_coverage: float = 0.95,
    apply_tradfi_offhours_coefficient: bool = False,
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
    if apply_tradfi_offhours_coefficient:
        # Binance's 2026-12-03 clearing-rule update halves every raw Premium
        # Index sample during TradFi underlying weekends/holidays/closures.
        # The public minute archive stores the raw premium tape, so the
        # coefficient must be applied here rather than being visible in the input.
        offhours = us_equity_offhours_mask(minute_mean.index)
        minute_mean = minute_mean.mask(offhours, minute_mean * 0.5)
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
        # Preserve each minute's true position in the funding interval.  Renumbering
        # only the surviving minutes would compress gaps and overweight later holes.
        # Equal-count one-minute bins still approximate the underlying five-second
        # sample sequence, so this correction is necessary but not sufficient for
        # exact archival reproduction.
        minute_positions = ((win.index - (end - step)).total_seconds() // 60).astype(float) + 1.0
        weights = minute_positions.to_numpy(dtype=float)
        avg_premium = float(np.dot(x, weights) / weights.sum())
        raw_rate = avg_premium + float(np.clip(interest_rate - avg_premium, -clamp_width, clamp_width))
        rows.append({
            "calc_time": int(end.timestamp() * 1000),
            "funding_interval_hours": int(interval_hours),
            "last_funding_rate": raw_rate,
            "average_premium_index": avg_premium,
            "coverage": float(coverage),
            "mean_samples_per_minute": float(counts.loc[win.index].mean()),
            "epistemic_mode": "mechanism_reconstruction",
            "weighting_scheme": "true_minute_positions_gap_preserving_v0_2",
            "reconstruction_note": "zero-interest TradFi scenario with weekend off-hours premium halved after 2026-12-03 03:30 UTC; excludes holidays, maintenance-margin funding cap/floor and any special dividend funding",
        })
    return pd.DataFrame(rows)


def write_reconstructed_funding(symbol: str, premium: pd.DataFrame, out_dir: Path,
                                apply_tradfi_offhours_coefficient: bool = False) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    funding = reconstruct_funding_from_premium(
        premium, apply_tradfi_offhours_coefficient=apply_tradfi_offhours_coefficient
    )
    path = out_dir / f"{symbol.lower()}_funding_reconstructed.csv"
    funding.to_csv(path, index=False)
    return funding


def normalize_usdt_symbol(symbol: str) -> str:
    symbol = str(symbol).strip().upper()
    if not symbol:
        return symbol
    return symbol if symbol.endswith(("USDT", "USDC")) else f"{symbol}USDT"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("symbols", nargs="*", default=["NVDAUSDT"])
    ap.add_argument("--start", default="2026-10-01")
    ap.add_argument("--end", default=None, help="inclusive UTC day; default yesterday")
    ap.add_argument("--premium-dir", default="artifacts/binance_premium_index")
    ap.add_argument("--funding-dir", default="artifacts/binance_equity_funding_reconstructed")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--us-equity-tradfi", action="store_true", help="force Binance's US-equity weekend off-hours premium coefficient for an unlisted/new TradFi symbol")
    args = ap.parse_args()
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.utcnow().normalize() - pd.Timedelta(days=1)
    if end.tzinfo is not None:
        end = end.tz_localize(None)
    summary = {}
    try:
        rwa_symbols = fetch_binance_rwa_symbols()
    except Exception as exc:  # noqa: BLE001 - static registry is only a degraded fallback
        print(json.dumps({"warning": f"live RWA classification failed, using incomplete static registry: {exc}"}), flush=True)
        rwa_symbols = set(US_EQUITY_TRADFI_SYMBOLS)
    errors = {}
    for raw_symbol in args.symbols:
        symbol = normalize_usdt_symbol(raw_symbol)
        try:
            premium = update_premium_cache(symbol, Path(args.premium_dir), pd.Timestamp(args.start), end, workers=args.workers)
            is_tradfi = bool(args.us_equity_tradfi) or symbol.upper() in rwa_symbols
            funding = write_reconstructed_funding(
                symbol, premium, Path(args.funding_dir),
                apply_tradfi_offhours_coefficient=is_tradfi,
            )
            summary[symbol] = {"premium_rows": int(len(premium)), "funding_rows": int(len(funding)), "us_equity_tradfi": is_tradfi}
            print(json.dumps({symbol: summary[symbol]}), flush=True)
        except Exception as exc:  # noqa: BLE001 - one missing contract must not erase the batch
            errors[symbol] = str(exc)[:200]
            print(json.dumps({symbol: {"error": errors[symbol]}}), flush=True)
    return 0 if summary else 1


if __name__ == "__main__":
    raise SystemExit(main())
