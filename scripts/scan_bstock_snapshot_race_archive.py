"""Measure historical post-snapshot stale-price selling races from public aggTrades archives.

Research-only descriptive evidence. Trade tape cannot prove queue position or
that a particular participant could have filled the measured volume.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import io
import json
import re
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.binance_spot_execution_recorder import normalize_bstock_base

ARCHIVE_URL = "https://data.binance.vision/data/spot/daily/aggTrades/{symbol}/{symbol}-aggTrades-{date}.zip"
FUTURES_ARCHIVE_URL = "https://data.binance.vision/data/futures/um/daily/aggTrades/{symbol}/{symbol}-aggTrades-{date}.zip"
HEADERS = {"User-Agent": "marketzero-research/1.0", "Accept-Encoding": "identity"}
OFFSET_SECONDS = (1, 2, 5, 10, 20, 30, 60, 120)


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def normalize_trade_time_ms(value) -> int:
    raw = int(value)
    return raw // 1000 if raw > 10**14 else raw


def parse_aggtrade_rows(handle) -> list[dict]:
    rows = []
    for row in csv.reader(handle):
        if not row or row[0] == "agg_trade_id":
            continue
        rows.append({
            "agg_id": int(row[0]),
            "price": float(row[1]),
            "quantity": float(row[2]),
            "time_ms": normalize_trade_time_ms(row[5]),
            "buyer_maker": str(row[6]).lower() == "true",
        })
    rows.sort(key=lambda row: row["time_ms"])
    return rows


def vwap(rows: list[dict]) -> float | None:
    quantity = sum(row["quantity"] for row in rows)
    if quantity <= 0.0:
        return None
    return sum(row["price"] * row["quantity"] for row in rows) / quantity


def download_daily_aggtrades(symbol: str, day, cache_dir: Path) -> Path:
    return download_daily_archive(ARCHIVE_URL, symbol, day, cache_dir, "spot")


def download_daily_futures_aggtrades(symbol: str, day, cache_dir: Path) -> Path:
    return download_daily_archive(FUTURES_ARCHIVE_URL, symbol, day, cache_dir, "futures")


def download_daily_archive(url_template: str, symbol: str, day, cache_dir: Path, kind: str) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    date_text = day.strftime("%Y-%m-%d")
    out = cache_dir / f"{symbol}-{kind}-aggTrades-{date_text}.csv"
    legacy_spot = cache_dir / f"{symbol}-aggTrades-{date_text}.csv"
    if kind == "spot" and legacy_spot.exists():
        return legacy_spot
    if out.exists():
        return out
    response = requests.get(url_template.format(symbol=symbol, date=date_text), headers=HEADERS, timeout=60)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        name = archive.namelist()[0]
        out.write_bytes(archive.read(name))
    return out


def analyze_snapshot_race_trades(
    trades: list[dict],
    snapshot_ms: int,
    *,
    equilibrium_offset_secs: int = 3600,
    equilibrium_window_secs: int = 300,
    pre_reference_window_secs: int = 1800,
    offsets: tuple[int, ...] = OFFSET_SECONDS,
) -> dict:
    pre_window = [row for row in trades if snapshot_ms - pre_reference_window_secs * 1000 <= row["time_ms"] < snapshot_ms]
    pre_rows = [row for row in trades if row["time_ms"] < snapshot_ms]
    post_rows = [row for row in trades if row["time_ms"] >= snapshot_ms]
    pre_reference = vwap(pre_window)
    pre_reference_method = "pre_window_vwap"
    if pre_reference is None and pre_rows:
        pre_reference = pre_rows[-1]["price"]
        pre_reference_method = "last_pre_trade"
    eq_end = snapshot_ms + int(equilibrium_offset_secs) * 1000
    eq_start = max(snapshot_ms, eq_end - int(equilibrium_window_secs) * 1000)
    equilibrium_rows = [row for row in trades if eq_start <= row["time_ms"] < eq_end]
    equilibrium = vwap(equilibrium_rows)
    out = {
        "status": "ok" if pre_reference is not None and equilibrium is not None and post_rows else "insufficient_trade_coverage",
        "trade_rows": len(trades),
        "pre_reference_price": pre_reference,
        "pre_reference_method": pre_reference_method if pre_reference is not None else None,
        "post_equilibrium_price": equilibrium,
        "equilibrium_rows": len(equilibrium_rows),
        "snapshot_adjustment_bp": None if pre_reference is None or equilibrium is None else (equilibrium / pre_reference - 1.0) * 10000.0,
        "first_post_trade_delay_ms": None if not post_rows else post_rows[0]["time_ms"] - snapshot_ms,
        "offsets": {},
    }
    if equilibrium is None:
        return out
    if pre_reference is not None and equilibrium != pre_reference:
        for fraction in (0.1, 0.5, 0.9):
            hit = None
            for row in post_rows:
                progress = (row["price"] - pre_reference) / (equilibrium - pre_reference)
                if progress >= fraction:
                    hit = row["time_ms"] - snapshot_ms
                    break
            out[f"time_to_{int(fraction * 100)}pct_adjustment_ms"] = hit
    for offset in offsets:
        rows = [row for row in post_rows if row["time_ms"] < snapshot_ms + int(offset) * 1000]
        seller_rows = [row for row in rows if row["buyer_maker"]]
        buyer_rows = [row for row in rows if not row["buyer_maker"]]
        seller_notional = sum(row["price"] * row["quantity"] for row in seller_rows)
        buyer_notional = sum(row["price"] * row["quantity"] for row in buyer_rows)
        seller_premium = sum(max(0.0, row["price"] - equilibrium) * row["quantity"] for row in seller_rows)
        all_premium = sum(max(0.0, row["price"] - equilibrium) * row["quantity"] for row in rows)
        out["offsets"][str(offset)] = {
            "trade_count": len(rows),
            "quantity": sum(row["quantity"] for row in rows),
            "vwap": vwap(rows),
            "seller_taker_notional_usd": seller_notional,
            "buyer_taker_notional_usd": buyer_notional,
            "seller_taker_stale_premium_usd": seller_premium,
            "all_trade_stale_premium_usd": all_premium,
            "seller_taker_premium_bp": None if seller_notional <= 0.0 else seller_premium / seller_notional * 10000.0,
        }
    return out


def archive_days(snapshot: datetime) -> list:
    return [(snapshot - timedelta(days=1)).date(), snapshot.date(), (snapshot + timedelta(days=1)).date()]


def download_available_archives(spot_symbol: str, snapshot: datetime, cache_dir: Path) -> tuple[list[Path], list[str]]:
    return download_available_archive_kind(spot_symbol, snapshot, cache_dir, download_daily_aggtrades)


def download_available_futures_archives(futures_symbol: str, snapshot: datetime, cache_dir: Path) -> tuple[list[Path], list[str]]:
    return download_available_archive_kind(futures_symbol, snapshot, cache_dir, download_daily_futures_aggtrades)


def download_available_archive_kind(symbol: str, snapshot: datetime, cache_dir: Path, downloader) -> tuple[list[Path], list[str]]:
    paths = []
    warnings = []
    for day in archive_days(snapshot):
        try:
            paths.append(downloader(symbol, day, cache_dir))
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status == 404:
                warnings.append(f"missing archive {symbol} {day.isoformat()}: 404")
                continue
            raise
    return paths, warnings


def analyze_reference_race_trades(trades: list[dict], snapshot_ms: int) -> dict:
    pre_rows = [row for row in trades if snapshot_ms - 1_800_000 <= row["time_ms"] < snapshot_ms]
    post_rows = [row for row in trades if row["time_ms"] >= snapshot_ms]
    eq_rows = [row for row in trades if snapshot_ms + 3_300_000 <= row["time_ms"] < snapshot_ms + 3_600_000]
    pre_reference = vwap(pre_rows)
    equilibrium = vwap(eq_rows)
    out = {
        "status": "ok" if pre_reference is not None and equilibrium is not None and post_rows else "insufficient_trade_coverage",
        "trade_rows": len(trades),
        "pre_reference_price": pre_reference,
        "post_equilibrium_price": equilibrium,
        "first_post_trade_delay_ms": None if not post_rows else post_rows[0]["time_ms"] - snapshot_ms,
    }
    if pre_reference is None or equilibrium is None or equilibrium == pre_reference:
        return out
    out["snapshot_adjustment_bp"] = (equilibrium / pre_reference - 1.0) * 10_000.0
    for fraction in (0.1, 0.5, 0.9):
        hit = None
        for row in post_rows:
            progress = (row["price"] - pre_reference) / (equilibrium - pre_reference)
            if progress >= fraction:
                hit = row["time_ms"] - snapshot_ms
                break
        out[f"time_to_{int(fraction * 100)}pct_adjustment_ms"] = hit
    return out


def load_archive_trades(paths: list[Path]) -> list[dict]:
    trades = []
    for path in paths:
        with open(path, newline="") as handle:
            trades.extend(parse_aggtrade_rows(handle))
    return sorted(trades, key=lambda row: row["time_ms"])


def analyze_basis_corrected_seller_race(spot_trades: list[dict], futures_trades: list[dict], snapshot_ms: int, offsets: tuple[int, ...] = OFFSET_SECONDS) -> dict:
    pre_start = snapshot_ms - 1_800_000
    spot_pre = vwap([row for row in spot_trades if pre_start <= row["time_ms"] < snapshot_ms])
    futures_pre = vwap([row for row in futures_trades if pre_start <= row["time_ms"] < snapshot_ms])
    out = {
        "status": "ok" if spot_pre is not None and futures_pre is not None and futures_trades else "insufficient_reference_coverage",
        "pre_spot_vwap": spot_pre,
        "pre_futures_vwap": futures_pre,
        "pre_spot_futures_basis_bp": None if spot_pre is None or futures_pre is None else (spot_pre / futures_pre - 1.0) * 10_000.0,
        "offsets": {},
    }
    if spot_pre is None or futures_pre is None or not futures_trades:
        return out
    prebasis = spot_pre / futures_pre
    futures_times = [row["time_ms"] for row in futures_trades]
    for offset in offsets:
        end_ms = snapshot_ms + int(offset) * 1000
        seller_rows = [row for row in spot_trades if snapshot_ms <= row["time_ms"] < end_ms and row["buyer_maker"]]
        excess = 0.0
        notional = 0.0
        matched = 0
        for trade in seller_rows:
            index = bisect.bisect_left(futures_times, trade["time_ms"]) - 1
            if index < 0:
                continue
            expected = futures_trades[index]["price"] * prebasis
            excess += (trade["price"] - expected) * trade["quantity"]
            notional += trade["price"] * trade["quantity"]
            matched += 1
        out["offsets"][str(offset)] = {
            "seller_taker_trade_count": len(seller_rows),
            "reference_matched_trade_count": matched,
            "seller_taker_notional_usd": notional,
            "basis_corrected_excess_usd": excess,
            "basis_corrected_excess_bp": None if notional <= 0.0 else excess / notional * 10_000.0,
        }
    return out


def archive_dates_covered(paths: list[Path]) -> set[str]:
    dates = set()
    for path in paths:
        match = re.search(r"(\d{4}-\d{2}-\d{2})", path.name)
        if match:
            dates.add(match.group(1))
    return dates


def required_archive_dates(snapshot: datetime, equilibrium_offset_secs: int) -> set[str]:
    start = snapshot - timedelta(seconds=1800)
    coverage_seconds = max(int(equilibrium_offset_secs), max(OFFSET_SECONDS))
    end = snapshot + timedelta(seconds=coverage_seconds, milliseconds=-1)
    dates = set()
    current = start.date()
    while current <= end.date():
        dates.add(current.isoformat())
        current += timedelta(days=1)
    return dates


def scan_event(symbol: str, snapshot_utc: str, cache_dir: Path, equilibrium_offset_secs: int, include_futures_reference: bool = False) -> dict:
    snapshot = parse_utc(snapshot_utc)
    canonical_base, token = normalize_bstock_base(symbol)
    spot_symbol = f"{token}USDT"
    paths, archive_warnings = download_available_archives(spot_symbol, snapshot, cache_dir)
    if not paths:
        raise FileNotFoundError(f"no aggTrades archives available for {spot_symbol}")
    trades = load_archive_trades(paths)
    result = analyze_snapshot_race_trades(trades, int(snapshot.timestamp() * 1000), equilibrium_offset_secs=int(equilibrium_offset_secs))
    required_dates = required_archive_dates(snapshot, equilibrium_offset_secs)
    covered_dates = archive_dates_covered(paths)
    missing_required_dates = sorted(required_dates - covered_dates)
    if missing_required_dates and result.get("status") == "ok":
        result["status"] = "insufficient_trade_coverage"
    result["required_archive_dates"] = sorted(required_dates)
    result["covered_archive_dates"] = sorted(covered_dates)
    result["missing_required_archive_dates"] = missing_required_dates
    result.update({
        "event_type": "bstock_snapshot_race_archive_scan",
        "research_only": True,
        "symbol": symbol.upper(),
        "spot_symbol": spot_symbol,
        "snapshot_utc": snapshot.isoformat().replace("+00:00", "Z"),
        "source": "data.binance.vision public aggTrades archive",
        "archive_paths": [str(path) for path in paths],
        "archive_warnings": archive_warnings,
    })
    if include_futures_reference:
        futures_symbol = f"{canonical_base}USDT"
        try:
            futures_paths, futures_warnings = download_available_futures_archives(futures_symbol, snapshot, cache_dir)
            if futures_paths:
                futures_trades = load_archive_trades(futures_paths)
                reference = analyze_reference_race_trades(futures_trades, int(snapshot.timestamp() * 1000))
                reference["basis_corrected_seller_race"] = analyze_basis_corrected_seller_race(trades, futures_trades, int(snapshot.timestamp() * 1000))
                reference["archive_paths"] = [str(path) for path in futures_paths]
                reference["archive_warnings"] = futures_warnings
                reference["futures_symbol"] = futures_symbol
            else:
                reference = {"status": "missing_futures_archive", "archive_warnings": futures_warnings, "futures_symbol": futures_symbol}
        except Exception as exc:  # noqa: BLE001 - reference failure must not erase spot evidence
            reference = {"status": "futures_reference_error", "error": f"{type(exc).__name__}: {exc}", "futures_symbol": futures_symbol}
        result["futures_reference"] = reference
    return result


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", action="append", required=True, help="SYMBOL=UTC snapshot time; repeatable")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--equilibrium-offset-secs", type=int, default=3600)
    parser.add_argument("--include-futures-reference", action="store_true")
    args = parser.parse_args()
    rc = 0
    for spec in args.event:
        symbol, snapshot_utc = spec.split("=", 1)
        try:
            row = scan_event(symbol, snapshot_utc, args.cache_dir, args.equilibrium_offset_secs, include_futures_reference=args.include_futures_reference)
        except Exception as exc:  # noqa: BLE001 - preserve explicit scan failure in evidence tape
            row = {
                "event_type": "bstock_snapshot_race_archive_scan",
                "research_only": True,
                "symbol": symbol.upper(),
                "snapshot_utc": snapshot_utc,
                "status": "scan_error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            rc = 1
        append_jsonl(args.out, row)
        print(json.dumps(row, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(main())
