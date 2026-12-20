"""Validate leveraged-decay hedge funding economics from Binance's public archive."""
from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import sys
import zipfile
from pathlib import Path

import requests

PAIRS = {
    "MUU": ("MUUUSDT", "MUUSDT"),
    "MVLL": ("MVLLUSDT", "MRVLUSDT"),
    "INTW": ("INTWUSDT", "INTCUSDT"),
    "SNXX": ("SNXXUSDT", "SNDKUSDT"),
}
BASE = "https://data.binance.vision/data/futures/um/monthly/fundingRate"


def parse_funding_csv_full(text: str) -> list[tuple[int, float, float]]:
    lines = text.splitlines()
    if lines and not lines[0][0].isdigit():
        lines = lines[1:]
    rows = []
    for row in csv.reader(lines):
        if len(row) < 3:
            continue
        try:
            rows.append((int(row[0]), float(row[-1]), float(row[1])))
        except (TypeError, ValueError):
            continue
    return rows


def parse_funding_csv(text: str) -> list[tuple[int, float]]:
    return [(timestamp, rate) for timestamp, rate, _interval_hours in parse_funding_csv_full(text)]


def download_symbol(symbol: str, months: list[str], timeout: float = 20.0) -> list[tuple[int, float]]:
    rows = []
    for month in months:
        name = f"{symbol}-fundingRate-{month}.zip"
        url = f"{BASE}/{symbol}/{name}"
        response = requests.get(url, timeout=timeout)
        if response.status_code == 404:
            continue
        response.raise_for_status()
        archive = zipfile.ZipFile(io.BytesIO(response.content))
        rows.extend(parse_funding_csv_full(archive.read(archive.namelist()[0]).decode()))
    return rows


def summarize(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    return {
        "count": len(values),
        "mean_bp_per_8h": statistics.mean(values) * 10_000.0,
        "median_bp_per_8h": statistics.median(values) * 10_000.0,
        "p90_bp_per_8h": ordered[int((len(ordered) - 1) * 0.9)] * 10_000.0,
        "negative_share": sum(value < 0.0 for value in values) / len(values),
        "annualized_cost_bp_at_three_settlements_per_day": statistics.mean(values) * 3.0 * 365.0 * 10_000.0,
        "thirty_day_cost_bp_at_three_settlements_per_day": statistics.mean(values) * 3.0 * 30.0 * 10_000.0,
    }


def aligned_funding_summary(leveraged_rows: list[tuple], underlying_rows: list[tuple], leverage: float = 2.0) -> dict:
    """Account every settlement in either leg over their overlapping observation span.

    Positive total cost means funding paid by the leveraged-decay hedge. Underlying
    rates are scaled because the hedge holds leverage-times dollar notional. Rows may
    be two-tuples from legacy callers or three-tuples including interval hours.
    """
    if not leveraged_rows or not underlying_rows:
        return {"settlement_events": 0}
    lev = {int(row[0]): float(row[1]) for row in leveraged_rows}
    und = {int(row[0]): float(row[1]) for row in underlying_rows}
    start = max(min(lev), min(und))
    end = min(max(lev), max(und))
    if end <= start:
        return {"settlement_events": 0}
    timestamps = sorted(timestamp for timestamp in set(lev) | set(und) if start <= timestamp <= end)
    if not timestamps:
        return {"settlement_events": 0}
    total_cost = sum(float(leverage) * und.get(timestamp, 0.0) - lev.get(timestamp, 0.0) for timestamp in timestamps)
    span_hours = max(1e-9, (end - start) / 3_600_000.0)
    span_days = span_hours / 24.0
    return {
        "settlement_events": len(timestamps),
        "leveraged_settlements": sum(timestamp in lev for timestamp in timestamps),
        "underlying_settlements": sum(timestamp in und for timestamp in timestamps),
        "span_hours": span_hours,
        "total_cost_bp": total_cost * 10_000.0,
        "cost_bp_per_8h_equivalent": total_cost / (span_hours / 8.0) * 10_000.0,
        "thirty_day_cost_bp": total_cost / span_days * 30.0 * 10_000.0,
        "negative_event_share": sum((float(leverage) * und.get(timestamp, 0.0) - lev.get(timestamp, 0.0)) < 0.0 for timestamp in timestamps) / len(timestamps),
    }


def pair_funding_costs(leveraged_rows: list[tuple[int, float]], underlying_rows: list[tuple[int, float]], leverage: float = 2.0) -> list[float]:
    lev = {timestamp: rate for timestamp, rate in leveraged_rows}
    und = {timestamp: rate for timestamp, rate in underlying_rows}
    # Positive values are hedge cost: positive funding is paid by the long underlying
    # hedge and received by the short leveraged leg.
    return [float(leverage) * und[timestamp] - lev[timestamp] for timestamp in sorted(set(lev) & set(und))]


def validate(months: list[str]) -> dict:
    result = {"event_type": "leveraged_decay_funding_history_validation", "months": months, "pairs": {}}
    for pair, (lev_sym, und_sym) in PAIRS.items():
        lev_rows = download_symbol(lev_sym, months)
        und_rows = download_symbol(und_sym, months)
        funding_cost = aligned_funding_summary(lev_rows, und_rows)
        result["pairs"][pair] = {
            "leveraged_symbol": lev_sym,
            "underlying_symbol": und_sym,
            "aligned_settlements": funding_cost.get("settlement_events", 0),
            "leveraged_rows": len(lev_rows),
            "underlying_rows": len(und_rows),
            "funding_cost": funding_cost,
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", default="2026-07,2026-08,2026-09,2026-10,2026-11")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = validate([part.strip() for part in args.months.split(",") if part.strip()])
    text = json.dumps(result, sort_keys=True)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
