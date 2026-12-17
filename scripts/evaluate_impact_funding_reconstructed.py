"""Evaluate frozen impact-premium forecasts against reconstructed funding actuals."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.evaluate_binance_impact_funding_forecasts import coverage_class, forecast_horizon_bucket, load_freeze_rows


def finite_or_none(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return float(value) if np.isfinite(value) else None


def load_reconstructed_actuals(directory: Path, symbols: set[str], settlements: set[int]) -> dict[tuple[str, int], float]:
    actuals = {}
    for symbol in sorted(symbols):
        path = directory / f"{symbol.lower()}usdt_funding_reconstructed.csv"
        if not path.exists():
            continue
        try:
            frame = pd.read_csv(path, usecols=["calc_time", "last_funding_rate"])
        except EmptyDataError:
            continue
        frame["calc_time"] = pd.to_numeric(frame["calc_time"], errors="coerce")
        frame["last_funding_rate"] = pd.to_numeric(frame["last_funding_rate"], errors="coerce")
        for settlement in settlements:
            rows = frame.loc[frame["calc_time"] == int(settlement)]
            if not rows.empty and np.isfinite(rows.iloc[-1]["last_funding_rate"]):
                actuals[(symbol, int(settlement))] = float(rows.iloc[-1]["last_funding_rate"]) * 10_000.0
    return actuals


def evaluate_reconstructed(freeze_rows: list[dict], actuals: dict[tuple[str, int], float]) -> dict:
    evaluations = []
    metric_rows = []
    for freeze in freeze_rows:
        cutoff_ms = int(freeze.get("cutoff_ms") or 0)
        for symbol, symbol_row in (freeze.get("symbols") or {}).items():
            if "error" in symbol_row:
                continue
            settlement_ms = int(symbol_row.get("next_funding_ms") or 0)
            actual_bps = actuals.get((symbol, settlement_ms))
            if actual_bps is None:
                continue
            forecast_rows = {}
            for name, forecast_bps in (symbol_row.get("forecasts_bps") or {}).items():
                if forecast_bps is None:
                    continue
                forecast_rows[name] = {
                    "forecast_bps": float(forecast_bps),
                    "error_bps": float(forecast_bps) - float(actual_bps),
                    "abs_error_bps": abs(float(forecast_bps) - float(actual_bps)),
                }
            if not forecast_rows:
                continue
            seconds_before = (settlement_ms - cutoff_ms) / 1000.0
            evaluation = {
                "symbol": symbol,
                "cutoff_ms": cutoff_ms,
                "cutoff_utc": freeze.get("cutoff_utc"),
                "settlement_ms": settlement_ms,
                "seconds_before_settlement": seconds_before,
                "horizon_bucket": forecast_horizon_bucket(seconds_before),
                "coverage_class": coverage_class(symbol_row),
                "actual_reconstructed_bps": float(actual_bps),
                "forecasts": forecast_rows,
            }
            evaluations.append(evaluation)
            for name, row in forecast_rows.items():
                metric_rows.append({
                    "variant": name,
                    "coverage_class": evaluation["coverage_class"],
                    "horizon_bucket": evaluation["horizon_bucket"],
                    "error_bps": row["error_bps"],
                    "abs_error_bps": row["abs_error_bps"],
                    "sq_error_bps": row["error_bps"] ** 2,
                    "actual_bps": float(actual_bps),
                    "forecast_bps": row["forecast_bps"],
                })
    metrics = []
    if metric_rows:
        frame = pd.DataFrame(metric_rows)
        for (variant, cohort, horizon), group in frame.groupby(["variant", "coverage_class", "horizon_bucket"]):
            item = {
                "variant": variant,
                "coverage_class": cohort,
                "horizon_bucket": horizon,
                "n": int(len(group)),
                "mae_bps": float(group["abs_error_bps"].mean()),
                "rmse_bps": float(np.sqrt(group["sq_error_bps"].mean())),
                "bias_bps": float(group["error_bps"].mean()),
            }
            if len(group) >= 3 and group["forecast_bps"].std() > 0.0 and group["actual_bps"].std() > 0.0:
                pearson = finite_or_none(group["forecast_bps"].corr(group["actual_bps"], method="pearson"))
                spearman = finite_or_none(group["forecast_bps"].corr(group["actual_bps"], method="spearman"))
                if pearson is not None:
                    item["pearson"] = pearson
                if spearman is not None:
                    item["spearman"] = spearman
            metrics.append(item)
    return {
        "event_type": "impact_funding_reconstructed_evaluation",
        "research_only": True,
        "live_trading_authorized": False,
        "actuals_note": "actuals are premium-index reconstructed funding rates, not the final pre-boundary websocket proxy; they are independent of the displayed-rate feedback loop but still depend on archive reconstruction accuracy",
        "independence_note": "metrics include overlapping repeated freeze rows for the same symbol/settlement; treat n as forecast observations rather than independent statistical samples",
        "evaluations": evaluations,
        "metrics": sorted(metrics, key=lambda row: (row["coverage_class"], row["horizon_bucket"], row["mae_bps"], row["variant"])),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-state", type=Path, required=True)
    parser.add_argument("--reconstructed-dir", type=Path, required=True)
    parser.add_argument("--settlement-ms", type=int, action="append", default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    freeze_rows = load_freeze_rows(args.freeze_state)
    symbols = {symbol for freeze in freeze_rows for symbol in (freeze.get("symbols") or {})}
    settlements = set(args.settlement_ms or [])
    if not settlements:
        settlements = {int(row.get("next_funding_ms") or 0) for freeze in freeze_rows for row in (freeze.get("symbols") or {}).values()}
    actuals = load_reconstructed_actuals(args.reconstructed_dir, symbols, settlements)
    result = evaluate_reconstructed(freeze_rows, actuals)
    result["freeze_rows"] = len(freeze_rows)
    result["actual_rows"] = len(actuals)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        input_paths = {args.freeze_state.resolve()}
        input_paths.update(path.resolve() for path in args.reconstructed_dir.glob("*_funding_reconstructed.csv"))
        if args.out.resolve() in input_paths:
            raise ValueError("--out must not overwrite freeze state or reconstructed funding inputs")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
