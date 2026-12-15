"""Measure whether settled Binance equity funding is causally predictable.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.validate_binance_samevenue_carry import SYMBOLS, load_panels


def finite_or_none(value) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def settlement_rates(funding: pd.DataFrame) -> pd.Series:
    ordered = funding.copy()
    ordered["time"] = pd.to_datetime(ordered["time"])
    ordered = ordered.sort_values("time")
    return pd.to_numeric(ordered["funding_rate"], errors="coerce").dropna().reset_index(drop=True)


def event_prediction_rows(funding_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for base, funding in funding_map.items():
        rates = settlement_rates(funding)
        for i in range(8, len(rates) - 3):
            rows.append({
                "symbol": base,
                "event_index": i,
                "past_72h_ann": float(rates.iloc[i - 8:i + 1].mean() * 3.0 * 365.0),
                "future_24h_ann": float(rates.iloc[i + 1:i + 4].mean() * 3.0 * 365.0),
            })
    return pd.DataFrame(rows)


def cross_sectional_rows(funding_map: dict[str, pd.DataFrame], window_events: int = 42) -> pd.DataFrame:
    rows = []
    for base, funding in funding_map.items():
        rates = settlement_rates(funding)
        for i in range(window_events, len(rates) - window_events):
            rows.append({
                "symbol": base,
                "event_index": i,
                "past_14d_ann": float(rates.iloc[i - window_events + 1:i + 1].mean() * 3.0 * 365.0),
                "future_14d_ann": float(rates.iloc[i + 1:i + window_events + 1].mean() * 3.0 * 365.0),
            })
    return pd.DataFrame(rows)


def threshold_stats(rows: pd.DataFrame) -> list[dict]:
    out = []
    for threshold in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
        subset = rows[rows["past_72h_ann"] >= threshold]
        if not len(subset):
            continue
        out.append({
            "past_threshold_ann": threshold,
            "rows": int(len(subset)),
            "future_mean_ann": float(subset["future_24h_ann"].mean()),
            "future_median_ann": float(subset["future_24h_ann"].median()),
            "future_positive_fraction": float((subset["future_24h_ann"] > 0.0).mean()),
        })
    return out


def run_validation(root: Path) -> dict:
    panels, common, funding_map = load_panels(root, SYMBOLS, include_funding=True)
    if common is None or not len(common):
        raise RuntimeError("no overlapping Binance panels")
    event_rows = event_prediction_rows(funding_map)
    cross_rows = cross_sectional_rows(funding_map)
    quintiles = []
    if len(event_rows) >= 20:
        q = event_rows.copy()
        q["bucket"] = pd.qcut(q["past_72h_ann"], 5, duplicates="drop")
        grouped = q.groupby("bucket", observed=True).agg(
            past=("past_72h_ann", "mean"), future=("future_24h_ann", "mean"), rows=("future_24h_ann", "size"),
        ).reset_index()
        quintiles = [{
            "bucket": str(row["bucket"]), "past_mean_ann": float(row["past"]),
            "future_mean_ann": float(row["future"]), "rows": int(row["rows"]),
        } for row in grouped.to_dict("records")]
    return {
        "method": "settlement-level causal persistence: trailing settled funding predicts only subsequent settlements",
        "event_rows": int(len(event_rows)),
        "past72_to_future24": {
            "pearson": finite_or_none(event_rows["past_72h_ann"].corr(event_rows["future_24h_ann"])),
            "spearman": finite_or_none(event_rows["past_72h_ann"].corr(event_rows["future_24h_ann"], method="spearman")),
            "thresholds": threshold_stats(event_rows),
            "quintiles": quintiles,
        },
        "past14d_to_future14d": {
            "rows": int(len(cross_rows)),
            "pearson": finite_or_none(cross_rows["past_14d_ann"].corr(cross_rows["future_14d_ann"])) if len(cross_rows) > 2 else None,
            "spearman": finite_or_none(cross_rows["past_14d_ann"].corr(cross_rows["future_14d_ann"], method="spearman")) if len(cross_rows) > 2 else None,
            "past_mean_ann": finite_or_none(cross_rows["past_14d_ann"].mean()) if len(cross_rows) else None,
            "future_mean_ann": finite_or_none(cross_rows["future_14d_ann"].mean()) if len(cross_rows) else None,
        },
        "caveat": "short sample; December funding is reconstructed and not yet validated against the monthly archive; correlations are diagnostics, not evidence of tradable edge after costs",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--out", default="artifacts/research_loop/binance_funding_persistence.json")
    args = ap.parse_args()
    result = run_validation(Path(args.artifact_root))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({
        "event_rows": result["event_rows"],
        "p72_f24_pearson": round(result["past72_to_future24"]["pearson"], 3) if result["past72_to_future24"]["pearson"] is not None else None,
        "p72_f24_spearman": round(result["past72_to_future24"]["spearman"], 3) if result["past72_to_future24"]["spearman"] is not None else None,
        "p14_f14_pearson": round(result["past14d_to_future14d"]["pearson"], 3) if result["past14d_to_future14d"]["pearson"] is not None else None,
        "p14_f14_rows": result["past14d_to_future14d"]["rows"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
