"""Outcome-blind FMRB-3 candidate-universe audit.

This script audits raw 4h OHLCV files for continuity, liquidity, volatility,
and deterministic staggered-entry eligibility. It does not compute prediction
outcomes, action rewards, controller performance, or any validation result.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marketzero.fmrb1 import VALIDATION_CANDIDATES as FMRB1_CANDIDATES  # noqa: E402
from marketzero.fmrb2 import DEVELOPMENT_ASSETS, read_symbol_csv  # noqa: E402

EXPLICIT_NONCRYPTO_EXCLUSIONS = {
    # Stable/fiat-backed or wrapped/staked representations are not independent
    # normal crypto return processes for this benchmark.
    "BNSOLUSDT",
    "EURIUSDT",
    "FDUSDUSDT",
    "TUSDUSDT",
    "USDCUSDT",
    "WBETHUSDT",
    "WBTCUSDT",
}

VALIDATION_MONTHS = pd.period_range("2024-01", "2026-11", freq="M")
TRAIN_BARS = 2160
ENTRY_LAG_DAYS = 361


def prior_burned_symbols(repo_root: Path) -> set[str]:
    audit_path = repo_root / "data" / "fmrb2_design" / "candidate_universe_audit.csv"
    fmrb2_audit = pd.read_csv(audit_path)
    return set(DEVELOPMENT_ASSETS) | set(FMRB1_CANDIDATES) | set(fmrb2_audit.symbol)


def candidate_symbols(scan_path: Path, prior: set[str]) -> list[str]:
    scan = json.loads(scan_path.read_text())
    return sorted(
        row["symbol"]
        for row in scan
        if row["symbol"] not in prior
        and row["symbol"] not in EXPLICIT_NONCRYPTO_EXCLUSIONS
        and row["first_utc"] < "2025-01-01"
    )


def entry_month_for(first_actual: pd.Timestamp) -> pd.Period | None:
    eligible = first_actual + pd.Timedelta(days=ENTRY_LAG_DAYS)
    for month in VALIDATION_MONTHS:
        if month.start_time >= eligible:
            return month
    return None


def audit_symbol(path: Path, first_actual: pd.Timestamp) -> dict:
    df = read_symbol_csv(path).copy()
    # Raw Binance files use open-time rows; benchmark rows use completed-bar closes.
    df.index = df.index + pd.Timedelta(hours=4)
    entry = entry_month_for(first_actual)
    reasons: list[str] = []

    if len(df) == 0:
        return {
            "coverage": 0.0,
            "max_gap_bars": 0,
            "episode_min_coverage": 0.0,
            "training_coverage": 0.0,
            "training_median_dollar_volume": 0.0,
            "training_return_volatility": 0.0,
            "entry_month": "",
            "validation_episodes": 0,
            "include": 0,
            "exclusion_reasons": "empty",
        }

    # Continuity starts at the independently observed listing time, not at
    # the first row that happens to be present in the cache. For assets listed
    # before the download window, 2022-01-01 is the causal acquisition origin.
    # Align the first expected completed-bar close to the exchange 4h grid.
    boundary_origin = max(first_actual + pd.Timedelta(hours=4), pd.Timestamp("2022-01-01 04:00"))
    epoch = pd.Timestamp("2020-01-01")
    elapsed_bars = (boundary_origin - epoch) / pd.Timedelta(hours=4)
    start = epoch + int(np.ceil(elapsed_bars)) * pd.Timedelta(hours=4)
    end = pd.Timestamp("2026-12-01")
    grid = pd.date_range(start, end, freq="4h", inclusive="left")
    present = grid.isin(df.index)
    coverage = float(present.mean())
    run = max_gap = 0
    for ok in present:
        run = 0 if ok else run + 1
        max_gap = max(max_gap, run)

    if coverage < 0.98:
        reasons.append("coverage_below_0.98_since_listing_or_2022")
    if max_gap > 12:
        reasons.append("max_gap_above_12_bars")
    if not (df[["open", "high", "low", "close"]] > 0).all().all():
        reasons.append("nonpositive_ohlc")
    if (df.volume < 0).any():
        reasons.append("negative_volume")

    episode_min = 1.0
    training_coverage = 0.0
    median_dv = 0.0
    return_vol = 0.0
    validation_episodes = 0
    if entry is None:
        reasons.append("no_validation_entry_before_end")
    else:
        validation_episodes = sum(1 for month in VALIDATION_MONTHS if month >= entry)
        for month in VALIDATION_MONTHS:
            if month < entry:
                continue
            expected = len(pd.date_range(month.start_time, (month + 1).start_time, freq="4h", inclusive="left"))
            observed = len(df[(df.index >= month.start_time) & (df.index < (month + 1).start_time)])
            episode_min = min(episode_min, observed / expected)
        if episode_min < 0.90:
            reasons.append("episode_coverage_below_0.90")

        training_end = entry.start_time
        training_start = training_end - pd.Timedelta(hours=4 * TRAIN_BARS)
        training_grid = pd.date_range(training_start, training_end, freq="4h", inclusive="left")
        hist = df.reindex(training_grid)
        close = hist.close.to_numpy(dtype=float)
        volume = hist.volume.to_numpy(dtype=float)
        dollar_volume = close * volume
        training_coverage = float(np.isfinite(close).mean())
        median_dv = float(np.nanmedian(dollar_volume)) if np.isfinite(dollar_volume).any() else 0.0
        returns = np.log(close[1:] / close[:-1])
        return_vol = float(np.nanstd(returns)) if np.isfinite(returns).sum() > 10 else 0.0
        if training_coverage < 0.98:
            reasons.append("training_window_coverage_below_0.98")
        if median_dv < 100_000:
            reasons.append("training_median_dollar_volume_below_100k")
        if return_vol < 0.005:
            reasons.append("training_return_volatility_below_0.005")

    return {
        "coverage": coverage,
        "max_gap_bars": int(max_gap),
        "episode_min_coverage": episode_min,
        "training_coverage": training_coverage,
        "training_median_dollar_volume": median_dv,
        "training_return_volatility": return_vol,
        "entry_month": str(entry) if entry is not None else "",
        "validation_episodes": validation_episodes,
        "include": int(not reasons),
        "exclusion_reasons": ";".join(reasons),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "fmrb3_download_cache")
    parser.add_argument("--scan", type=Path, default=Path("data/fmrb3_design/binance_usdt_listing_scan_20261221.json"))
    parser.add_argument("--output", type=Path, default=Path("data/fmrb3_design/candidate_universe_audit.csv"))
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    scan_rows = {row["symbol"]: row for row in json.loads(args.scan.read_text())}
    expected = set(candidate_symbols(args.scan, prior_burned_symbols(repo_root)))
    rows = []
    for path in sorted(args.cache_dir.glob("*_4h.csv")):
        symbol = path.name.replace("_4h.csv", "").upper()
        if symbol not in expected or symbol not in scan_rows:
            continue
        first = pd.Timestamp(scan_rows[symbol]["first_utc"])
        if first.tzinfo is not None:
            first = first.tz_convert(None)
        row = audit_symbol(path, first)
        row["symbol"] = symbol
        row["first_actual"] = str(first)
        rows.append(row)

    missing = sorted(expected - {row["symbol"] for row in rows})
    if missing:
        raise FileNotFoundError(f"missing candidate raw files: {missing}")
    fields = [
        "symbol", "first_actual", "entry_month", "validation_episodes",
        "coverage", "max_gap_bars", "episode_min_coverage", "training_coverage",
        "training_median_dollar_volume", "training_return_volatility",
        "include", "exclusion_reasons",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in sorted(rows, key=lambda x: x["symbol"]):
            writer.writerow(row)
    included = sum(row["include"] for row in rows)
    episodes = sum(row["validation_episodes"] for row in rows if row["include"])
    print(f"audited={len(rows)} included={included} episodes={episodes} output={args.output}")


if __name__ == "__main__":
    main()
