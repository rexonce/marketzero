"""Audit raw blinded FMRB-2 candidate data before any outcome generation."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marketzero.fmrb1 import read_symbol_csv  # noqa: E402


def audit_symbol(path: Path) -> dict:
    df = read_symbol_csv(path).copy()
    df.index = df.index + pd.Timedelta(hours=4)
    quality_start = pd.Timestamp("2022-01-01")
    quality_end = pd.Timestamp("2026-12-01")
    sub = df[(df.index >= quality_start) & (df.index < quality_end)]
    expected = len(pd.date_range(quality_start, quality_end, freq="4h", inclusive="left"))
    coverage = len(sub) / expected
    grid = pd.date_range(quality_start, quality_end, freq="4h", inclusive="left")
    present = grid.isin(sub.index)
    run = max_gap = 0
    for ok in present:
        run = 0 if ok else run + 1
        max_gap = max(max_gap, run)

    episode_min = 1.0
    for per in pd.period_range("2024-01", "2026-11", freq="M"):
        start = per.start_time
        end = (per + 1).start_time
        expected_month = len(pd.date_range(start, end, freq="4h", inclusive="left"))
        observed = len(df[(df.index >= start) & (df.index < end)])
        episode_min = min(episode_min, observed / expected_month)

    initial_end = pd.Timestamp("2024-01-01")
    initial_start = initial_end - pd.Timedelta(hours=4 * 1080)
    initial_grid = pd.date_range(initial_start, initial_end, freq="4h", inclusive="left")
    hist = df.reindex(initial_grid)
    close = hist.close.to_numpy(dtype=float)
    volume = hist.volume.to_numpy(dtype=float)
    dollar_volume = close * volume
    if np.isfinite(dollar_volume).any():
        median_dv = float(np.nanmedian(dollar_volume))
        log_median_dv = float(np.log(median_dv)) if median_dv > 0 else float("-inf")
    else:
        log_median_dv = float("-inf")
    returns = np.log(close[1:] / close[:-1]) if len(close) > 1 else np.array([])
    return_vol = float(np.nanstd(returns)) if np.isfinite(returns).sum() > 10 else 0.0

    quality_reasons: list[str] = []
    if coverage < 0.98:
        quality_reasons.append("coverage_below_0.98")
    if max_gap > 12:
        quality_reasons.append("max_gap_above_12_bars")
    if len(sub) and not (sub[["open", "high", "low", "close"]] > 0).all().all():
        quality_reasons.append("nonpositive_ohlc")
    if len(sub) and (sub.volume < 0).any():
        quality_reasons.append("negative_volume")
    if episode_min < 0.90:
        quality_reasons.append("episode_coverage_below_0.90")

    liquidity_pass = log_median_dv >= float(np.log(100_000))
    volatility_pass = return_vol >= 0.005
    reasons = quality_reasons.copy()
    if not reasons and not liquidity_pass:
        reasons.append("initial_median_dollar_volume_below_100k")
    if not reasons and not volatility_pass:
        reasons.append("initial_return_volatility_below_0.005")

    shifted_returns = np.log(sub.close / sub.close.shift()).replace([np.inf, -np.inf], np.nan)
    return {
        "coverage": coverage,
        "max_gap_bars": int(max_gap),
        "episode_min_coverage": episode_min,
        "initial_log_median_dollar_volume": log_median_dv,
        "initial_return_volatility": return_vol,
        "max_abs_one_bar_log_return": float(np.nanmax(np.abs(shifted_returns))) if np.isfinite(shifted_returns).any() else 0.0,
        "include": int(not reasons),
        "exclusion_reasons": ";".join(reasons),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "fmrb2_download_cache")
    parser.add_argument("--output", type=Path, default=Path("data/fmrb2_design/candidate_universe_audit.csv"))
    args = parser.parse_args()
    rows = []
    for path in sorted(args.cache_dir.glob("*_4h.csv")):
        row = audit_symbol(path)
        row["symbol"] = path.name.replace("_4h.csv", "").upper()
        rows.append(row)
    if not rows:
        raise ValueError(f"no candidate files found in {args.cache_dir}")
    fields = [
        "symbol", "coverage", "max_gap_bars", "episode_min_coverage",
        "initial_log_median_dollar_volume", "initial_return_volatility",
        "max_abs_one_bar_log_return", "include", "exclusion_reasons",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in sorted(rows, key=lambda x: x["symbol"]):
            writer.writerow(row)
    print(f"audited={len(rows)} included={sum(r['include'] for r in rows)} output={args.output}")


if __name__ == "__main__":
    main()
