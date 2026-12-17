"""Validate paired bull/bear leveraged-decay shadows from Binance public archives."""
from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.validate_leveraged_decay_funding_history import parse_funding_csv_full

PAIRS = {
    "SOX": {"bull": "SOXLUSDT", "bear": "SOXSUSDT", "leverage": 3.0},
    "QQQ": {"bull": "TQQQUSDT", "bear": "SQQQUSDT", "leverage": 3.0},
    "SKH": {"bull": "SKUUUSDT", "bear": "SKDDUSDT", "leverage": 2.0},
}
BASE = "https://data.binance.vision/data/futures/um/monthly"
PERP_TAKER_FEE_RATE = 0.0004


def parse_klines_csv(text: str) -> list[tuple[int, float]]:
    lines = text.splitlines()
    if lines and not lines[0][0].isdigit():
        lines = lines[1:]
    rows = []
    for row in csv.reader(lines):
        if len(row) < 5:
            continue
        try:
            rows.append((int(row[0]) + 3_600_000, float(row[4])))
        except (TypeError, ValueError):
            continue
    return rows


def download_archive(symbol: str, kind: str, months: list[str], interval: str = "1h") -> list[tuple]:
    rows = []
    for month in months:
        if kind == "klines":
            name = f"{symbol}-{interval}-{month}.zip"
            url = f"{BASE}/klines/{symbol}/{interval}/{name}"
            parser = parse_klines_csv
        else:
            name = f"{symbol}-fundingRate-{month}.zip"
            url = f"{BASE}/fundingRate/{symbol}/{name}"
            parser = parse_funding_csv_full
        response = requests.get(url, timeout=30)
        if response.status_code == 404:
            continue
        response.raise_for_status()
        archive = zipfile.ZipFile(io.BytesIO(response.content))
        rows.extend(parser(archive.read(archive.namelist()[0]).decode()))
    return sorted(rows)


def download_archive_with_coverage(symbol: str, kind: str, months: list[str], interval: str = "1h") -> tuple[list[tuple], list[str]]:
    rows = []
    missing = []
    for month in months:
        before = len(rows)
        if kind == "klines":
            name = f"{symbol}-{interval}-{month}.zip"
            url = f"{BASE}/klines/{symbol}/{interval}/{name}"
            parser = parse_klines_csv
        else:
            name = f"{symbol}-fundingRate-{month}.zip"
            url = f"{BASE}/fundingRate/{symbol}/{name}"
            parser = parse_funding_csv_full
        response = requests.get(url, timeout=30)
        if response.status_code == 404:
            missing.append(month)
            continue
        response.raise_for_status()
        archive = zipfile.ZipFile(io.BytesIO(response.content))
        rows.extend(parser(archive.read(archive.namelist()[0]).decode()))
        if len(rows) == before:
            missing.append(month)
    return sorted(rows), missing


def nearest_price(rows: list[tuple[int, float]], target_ms: int) -> float | None:
    best = None
    for ms, price in rows:
        if ms > target_ms:
            break
        best = price
    return best


def rebalance_due(ms: int, frequency: str, last_date) -> bool:
    dt = datetime.fromtimestamp(ms / 1000.0, timezone.utc)
    if frequency == "none":
        return False
    if frequency == "daily":
        return dt.weekday() < 5 and dt.hour == 22 and dt.date() != last_date
    if frequency == "weekly":
        return dt.weekday() == 0 and dt.hour == 22 and (last_date is None or (dt.date() - last_date).days >= 6)
    if frequency == "monthly":
        return dt.day == 1 and dt.hour == 0 and (last_date is None or dt.month != last_date.month)
    raise ValueError(f"unknown frequency: {frequency}")


def simulate_pair(bull_rows: list[tuple[int, float]], bear_rows: list[tuple[int, float]], bull_funding: list[tuple], bear_funding: list[tuple], frequency: str, per_leg_notional: float = 500.0, fee_rate: float = PERP_TAKER_FEE_RATE) -> dict:
    bull = dict(bull_rows)
    bear = dict(bear_rows)
    times = sorted(set(bull) & set(bear))
    if len(times) < 3:
        return {"status": "insufficient_aligned_klines"}
    gaps = [later - earlier for earlier, later in zip(times, times[1:]) if later - earlier > 6 * 3_600_000]
    if gaps:
        return {"status": "insufficient_discontinuous_price_archive", "max_gap_hours": max(gaps) / 3_600_000.0}
    start_ms = times[0]
    funding_times = sorted({int(row[0]) for row in bull_funding + bear_funding if times[0] < int(row[0]) < times[-1]})
    bull_funding_map = {int(row[0]): float(row[1]) for row in bull_funding}
    bear_funding_map = {int(row[0]): float(row[1]) for row in bear_funding}
    qb = -float(per_leg_notional) / bull[times[0]]
    qs = -float(per_leg_notional) / bear[times[0]]
    equity = 0.0
    bull_equity = 0.0
    bear_equity = 0.0
    fees = 2.0 * float(per_leg_notional) * float(fee_rate)
    funding = 0.0
    bull_funding = 0.0
    bear_funding = 0.0
    turnover = 2.0 * float(per_leg_notional)
    last_rebalance = None
    curve = []
    funding_index = 0
    for previous_ms, ms in zip(times, times[1:]):
        bull_delta = qb * (bull[ms] - bull[previous_ms])
        bear_delta = qs * (bear[ms] - bear[previous_ms])
        bull_equity += bull_delta
        bear_equity += bear_delta
        equity += bull_delta + bear_delta
        while funding_index < len(funding_times) and funding_times[funding_index] <= ms:
            boundary = funding_times[funding_index]
            if boundary > previous_ms:
                bull_price = nearest_price(bull_rows, boundary)
                bear_price = nearest_price(bear_rows, boundary)
                if bull_price and boundary in bull_funding_map:
                    cashflow = -qb * bull_price * bull_funding_map[boundary]
                    bull_funding += cashflow
                    funding += cashflow
                if bear_price and boundary in bear_funding_map:
                    cashflow = -qs * bear_price * bear_funding_map[boundary]
                    bear_funding += cashflow
                    funding += cashflow
            funding_index += 1
        if rebalance_due(ms, frequency, last_rebalance):
            target_bull = -float(per_leg_notional) / bull[ms]
            target_bear = -float(per_leg_notional) / bear[ms]
            traded = abs(target_bull - qb) * bull[ms] + abs(target_bear - qs) * bear[ms]
            fees += traded * float(fee_rate)
            turnover += traded
            qb, qs = target_bull, target_bear
            last_rebalance = datetime.fromtimestamp(ms / 1000.0, timezone.utc).date()
        curve.append((ms, equity + funding - fees))
    days = max(1e-9, (times[-1] - times[0]) / 86_400_000.0)
    initial_total = 2.0 * float(per_leg_notional)
    peak = 0.0
    max_drawdown = 0.0
    for _ms, value in curve:
        peak = max(peak, value)
        max_drawdown = min(max_drawdown, value - peak)
    net = curve[-1][1] if curve else 0.0
    return {
        "status": "ok",
        "frequency": frequency,
        "days": days,
        "aligned_hours": len(times),
        "gross_price_pnl_bp": equity / initial_total * 10_000.0,
        "bull_price_pnl_bp": bull_equity / initial_total * 10_000.0,
        "bear_price_pnl_bp": bear_equity / initial_total * 10_000.0,
        "funding_income_bp": funding / initial_total * 10_000.0,
        "bull_funding_income_bp": bull_funding / initial_total * 10_000.0,
        "bear_funding_income_bp": bear_funding / initial_total * 10_000.0,
        "fees_bp": fees / initial_total * 10_000.0,
        "net_bp": net / initial_total * 10_000.0,
        "net_bp_per_30d": net / initial_total * 10_000.0 / days * 30.0,
        "max_drawdown_bp": max_drawdown / initial_total * 10_000.0,
        "turnover_ratio": turnover / initial_total,
        "funding_events": len(funding_times),
    }


def row_months(rows: list[tuple]) -> set[str]:
    return {datetime.fromtimestamp((int(row[0]) - 1) / 1000.0, timezone.utc).strftime("%Y-%m") for row in rows}


def validate(months: list[str], frequencies: list[str]) -> dict:
    result = {"event_type": "paired_leveraged_decay_history_validation", "months": months, "pairs": {}, "limitations": "raw perpetual klines do not explicitly model corporate-action quantity/contract adjustments; forward validation is required"}
    for name, spec in PAIRS.items():
        bull_rows = download_archive(spec["bull"], "klines", months)
        bear_rows = download_archive(spec["bear"], "klines", months)
        bull_funding, bull_funding_missing = download_archive_with_coverage(spec["bull"], "fundingRate", months)
        bear_funding, bear_funding_missing = download_archive_with_coverage(spec["bear"], "fundingRate", months)
        overlap_months = row_months(bull_rows) & row_months(bear_rows)
        overlap_times = sorted(set(int(row[0]) for row in bull_rows) & set(int(row[0]) for row in bear_rows))
        required_months = set(overlap_months)
        bull_relevant_missing = sorted(set(bull_funding_missing) & required_months)
        bear_relevant_missing = sorted(set(bear_funding_missing) & required_months)
        if bull_relevant_missing or bear_relevant_missing:
            result["pairs"][name] = {
                "status": "insufficient_funding_archive_coverage",
                "bull_missing_months": bull_relevant_missing,
                "bear_missing_months": bear_relevant_missing,
                "ignored_nonoverlap_missing_months": sorted((set(bull_funding_missing) | set(bear_funding_missing)) - required_months),
            }
            continue
        result["pairs"][name] = {frequency: simulate_pair(bull_rows, bear_rows, bull_funding, bear_funding, frequency) for frequency in frequencies}
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", default="2026-07,2026-08,2026-09,2026-10,2026-11")
    parser.add_argument("--frequencies", default="daily,weekly,monthly,none")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = validate([x.strip() for x in args.months.split(",") if x.strip()], [x.strip() for x in args.frequencies.split(",") if x.strip()])
    text = json.dumps(result, sort_keys=True)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
