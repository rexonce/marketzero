"""Parameter robustness of economically motivated carry entry/exit hysteresis."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scripts.validate_binance_dynamic_allocation import evaluate_allocation, load_full_history_panels
from scripts.validate_binance_funding_forecast import (
    FEATURE_COLUMNS,
    build_weekly_funding_features,
    json_safe,
    monthly_premium_frame,
    spot_volume_frame,
)
from scripts.validate_binance_ml_carry_allocation import allocation_boundaries, build_ml_allocation_schedule
from scripts.validate_binance_samevenue_carry import load_dividend_events, merge_dividend_event_maps


def run_robustness(root: Path, universe_path: Path, start: pd.Timestamp, end: pd.Timestamp, data_start: pd.Timestamp) -> dict:
    symbols = json.loads(universe_path.read_text())["overlap_symbols"]
    panels = load_full_history_panels(root, symbols, data_start, end)
    volume_frames = {}
    premium_frames = {}
    for base in panels:
        try:
            volume_frames[base] = spot_volume_frame(root, base)
        except Exception:
            pass
        try:
            premium_frames[base] = monthly_premium_frame(root, base)
        except Exception:
            pass
    features = build_weekly_funding_features(
        panels, volume_frames, allocation_boundaries(start, end), premium_frames, include_target=True
    )
    dividend_events = merge_dividend_event_maps(
        load_dividend_events(root / "binance_equity_dividend_events_expanded.jsonl"),
        load_dividend_events(root / "binance_special_dividend_events.jsonl"),
    )
    cost_annual = 28.0 / 10_000.0 * 365.0 / 90.0
    financing = 0.035
    rows = []
    for safety in [0.005, 0.01, 0.02]:
        entry = financing + cost_annual + safety
        for exit_threshold in [0.025, 0.035, 0.045]:
            if exit_threshold >= entry:
                continue
            desired, schedule = build_ml_allocation_schedule(
                features, panels, root,
                feature_columns=list(FEATURE_COLUMNS), top_n=8, buffer=4,
                min_median_spot_volume=100_000.0,
                hysteresis=True,
                entry_threshold_annual=entry,
                exit_threshold_annual=exit_threshold,
            )
            scenario_start = pd.Timestamp(schedule[0]["boundary"]) if schedule else start
            result = evaluate_allocation(panels, desired, dividend_events, evaluation_start=scenario_start)
            rows.append({
                "safety_margin_annual": safety,
                "entry_threshold_annual": entry,
                "exit_threshold_annual": exit_threshold,
                "total_return": result.get("total_return"),
                "annualized_simple_return": result.get("annualized_simple_return"),
                "sharpe": result.get("sharpe"),
                "funding_pnl": result.get("funding_pnl"),
                "price_pnl": result.get("price_pnl"),
                "cost_pnl": result.get("cost_pnl"),
                "financing_pnl": result.get("financing_pnl"),
                "mean_replacement_turnover_fraction": float(np.mean([x["replacement_turnover_fraction"] for x in schedule])) if schedule else 0.0,
                "active_weeks": int(sum(bool(x["selected"]) for x in schedule)),
            })
    return json_safe({
        "caveat": "in-sample parameter robustness diagnostic, not validation; all thresholds share one short regime and researcher-selection bias remains",
        "rows": rows,
        "positive_cells": int(sum((x.get("total_return") or 0.0) > 0.0 for x in rows)),
        "cells": int(len(rows)),
    })


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", default="artifacts")
    ap.add_argument("--universe", default="artifacts/binance_carry_universe.json")
    ap.add_argument("--start", default="2026-07-01")
    ap.add_argument("--end", default="2026-12-01")
    ap.add_argument("--data-start", default="2026-06-01")
    ap.add_argument("--out", default="artifacts/research_loop/binance_carry_hysteresis_robustness.json")
    args = ap.parse_args()
    result = run_robustness(
        Path(args.artifact_root), Path(args.universe), pd.Timestamp(args.start), pd.Timestamp(args.end), pd.Timestamp(args.data_start)
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
