#!/usr/bin/env python3
"""Build the frozen FMRB-4 dividend-unadjusted raw-close panel.

Yahoo's adjusted close is back-adjusted for later dividends. Rewards and
returns correctly use adjusted prices, but level contexts must not. This
builder freezes the split-adjusted, dividend-unadjusted close series used only
for causal dollar-volume context construction.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from marketzero.fmrb4 import DEVELOPMENT_ASSETS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "fmrb4_rawclose"
OUT_PATH = OUT_DIR / "raw_close.csv.gz"
MANIFEST_PATH = OUT_DIR / "manifest.json"
VALIDATION_ASSETS_PATH = ROOT / "data" / "fmrb4_design" / "validation_assets.json"
PERIOD1 = int(datetime(2018, 1, 1, tzinfo=timezone.utc).timestamp())
PERIOD2 = int(datetime(2026, 12, 19, tzinfo=timezone.utc).timestamp())
LOCK_PATH = ROOT / "data" / ".fmrb4_rawclose_build.lock"


def acquire_build_lock() -> tuple[int, Path]:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise FileExistsError(
            f"FMRB-4 raw-close build lock already exists: {LOCK_PATH}; another build may be active, "
            "or a crashed build requires manual provenance review"
        ) from exc
    try:
        os.write(fd, f"pid={os.getpid()}\n".encode())
    except Exception:
        os.close(fd)
        try:
            LOCK_PATH.unlink()
        except FileNotFoundError:
            pass
        raise
    return fd, LOCK_PATH


def release_build_lock(fd: int, lock_path: Path) -> None:
    os.close(fd)
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass


def fetch_raw_close(symbol: str, retries: int = 3) -> tuple[str, pd.Series]:
    url = (
        f"https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?period1={PERIOD1}&period2={PERIOD2}&interval=1d&events=div%2Csplit"
    )
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as response:
                payload = json.load(response)
            result = payload["chart"]["result"][0]
            quote = result["indicators"]["quote"][0]
            idx = pd.to_datetime(result["timestamp"], unit="s", utc=True).date
            series = pd.Series(quote["close"], index=pd.to_datetime(idx), dtype=float, name=symbol)
            series = series.groupby(level=0).last().sort_index()
            if series.dropna().empty:
                raise ValueError(f"{symbol}: no raw close observations")
            return symbol, series
        except Exception as exc:  # network/API transient boundary
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{symbol}: raw close download failed: {last_error}")


def write_json_lf_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(payload)
    tmp.replace(path)


def deterministic_gzip_write(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as gz:
            gz.write(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _main_impl(args: argparse.Namespace) -> int:
    if OUT_PATH.exists() and not args.force_rebuild:
        raise SystemExit(f"refusing to overwrite immutable raw-close panel: {OUT_PATH}")

    validation_assets = json.loads(VALIDATION_ASSETS_PATH.read_text())
    symbols = list(validation_assets) + [s for s in DEVELOPMENT_ASSETS if s not in validation_assets]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(fetch_raw_close, symbols))

    series_map = dict(results)
    all_dates = sorted(set().union(*(set(s.dropna().index) for s in series_map.values())))
    wide = pd.concat([series_map[sym] for sym in symbols], axis=1).reindex(pd.DatetimeIndex(all_dates))
    wide.index = wide.index.strftime("%Y-%m-%d")
    wide.index.name = "date"
    payload = wide.to_csv(float_format="%.17g", lineterminator="\n").encode()
    payload_sha = hashlib.sha256(payload).hexdigest()
    gzip_sha = deterministic_gzip_write(OUT_PATH, payload)

    coverage = {}
    for sym in symbols:
        s = series_map[sym].dropna()
        coverage[sym] = {
            "first_date": str(s.index[0].date()),
            "last_date": str(s.index[-1].date()),
            "rows": int(len(s)),
        }
    manifest = {
        "schema": "fmrb4_rawclose_panel_v1",
        "price_field": "yahoo_chart_quote_close_split_adjusted_dividend_unadjusted",
        "purpose": "causal dollar-volume liquidity context only; rewards and returns use adjusted OHLC",
        "period1_unix": PERIOD1,
        "period2_unix_exclusive": PERIOD2,
        "interval": "1d",
        "symbols": symbols,
        "columns": ["date"] + symbols,
        "rows": int(len(wide)),
        "file": OUT_PATH.name,
        "payload_sha256": payload_sha,
        "gzip_sha256": gzip_sha,
        "coverage": coverage,
    }
    write_json_lf_atomic(MANIFEST_PATH, manifest)
    print(json.dumps({"rows": len(wide), "symbols": len(symbols), "payload_sha256": payload_sha, "gzip_sha256": gzip_sha}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    fd, lock_path = acquire_build_lock()
    try:
        return _main_impl(args)
    finally:
        release_build_lock(fd, lock_path)


if __name__ == "__main__":
    raise SystemExit(main())
