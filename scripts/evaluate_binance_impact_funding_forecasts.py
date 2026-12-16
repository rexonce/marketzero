"""Evaluate frozen impact-premium funding forecasts against post-settlement evidence."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_binance_impact_premium import load_mark_rows


def finite_or_none(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return float(value) if np.isfinite(value) else None


def load_freeze_rows(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event_type") == "binance_impact_funding_forecast_freeze":
                rows.append(row)
    return rows


def extract_settlement_stream_proxy(mark_paths: list[Path], symbols: set[str], settlement_ms: int) -> dict[str, dict]:
    """Latest pre-boundary stream funding rate, explicitly labelled as a proxy.

    Binance does not expose realtime funding-rate history through the public mirror
    available to this research VM. The last mark-price stream update whose exchange
    timestamp is before the funding boundary is therefore the best immediate causal
    evidence. Because the displayed rate is itself a trailing estimate, this proxy
    can differ slightly from the official settlement row later published in archives.
    """
    marks = load_mark_rows(mark_paths, symbols)
    out = {}
    if marks.empty:
        return out
    for symbol in sorted(symbols):
        frame = marks.loc[marks["symbol"] == symbol].sort_values("exchange_ms")
        if frame.empty:
            continue
        targeted = frame.loc[pd.to_numeric(frame["next_funding_ms"], errors="coerce") == int(settlement_ms)]
        before = targeted.loc[targeted["exchange_ms"] < int(settlement_ms)]
        after = frame.loc[frame["exchange_ms"] >= int(settlement_ms)]
        if before.empty:
            out[symbol] = {"symbol": symbol, "error": "no pre-settlement mark rows targeting requested settlement"}
            continue
        final = before.iloc[-1]
        confirmations = after.loc[pd.to_numeric(after["next_funding_ms"], errors="coerce") > int(settlement_ms)]
        confirmation = confirmations.iloc[0] if not confirmations.empty else None
        first_after = after.iloc[0] if not after.empty else None
        out[symbol] = {
            "symbol": symbol,
            "settlement_ms": int(settlement_ms),
            "realized_stream_proxy": float(final["funding_rate"]),
            "realized_stream_proxy_bps": float(final["funding_rate"]) * 10_000.0,
            "final_pre_settlement_exchange_utc": str(pd.to_datetime(int(final["exchange_ms"]), unit="ms", utc=True)),
            "final_pre_settlement_recv_utc": str(pd.to_datetime(int(final["recv_ms"]), unit="ms", utc=True)),
            "proxy_age_ms_before_settlement": int(settlement_ms - int(final["exchange_ms"])),
            "next_target_confirmed": bool(confirmation is not None and int(confirmation.get("next_funding_ms") or 0) > int(settlement_ms)),
            "first_post_settlement_exchange_utc": None if first_after is None else str(pd.to_datetime(int(first_after["exchange_ms"]), unit="ms", utc=True)),
            "target_confirmation_exchange_utc": None if confirmation is None else str(pd.to_datetime(int(confirmation["exchange_ms"]), unit="ms", utc=True)),
            "first_post_next_funding_ms": None if confirmation is None else int(confirmation.get("next_funding_ms") or 0),
        }
    return out


def coverage_class(symbol_row: dict) -> str:
    missing = symbol_row.get("missing_capture_weight_fraction")
    observed = symbol_row.get("observed_capture_weight_fraction")
    if missing is None or observed is None:
        return "pre_coverage_diagnostics"
    if float(missing) > 0.001:
        return "degraded_missing_precapture"
    return "interval_files_complete"



def forecast_horizon_bucket(seconds_before_settlement: float) -> str:
    seconds = float(seconds_before_settlement)
    if seconds < 0.0:
        return "post_boundary_error"
    if seconds < 3_600.0:
        return "lt_1h"
    if seconds < 2 * 3_600.0:
        return "1h_to_2h"
    if seconds < 4 * 3_600.0:
        return "2h_to_4h"
    if seconds < 8 * 3_600.0:
        return "4h_to_8h"
    return "gte_8h"


def evaluate_freezes(freeze_rows: list[dict], realized_by_settlement: dict[int, dict[str, dict]]) -> dict:
    evaluations = []
    for freeze in freeze_rows:
        cutoff_ms = int(freeze.get("cutoff_ms") or 0)
        for symbol, symbol_row in freeze.get("symbols", {}).items():
            if "error" in symbol_row:
                continue
            settlement_ms = int(symbol_row.get("next_funding_ms") or 0)
            realized = (realized_by_settlement.get(settlement_ms) or {}).get(symbol)
            if realized is None or "error" in realized:
                continue
            actual_bps = float(realized["realized_stream_proxy_bps"])
            forecast_rows = {}
            for name, forecast_bps in (symbol_row.get("forecasts_bps") or {}).items():
                if forecast_bps is None:
                    continue
                forecast_rows[name] = {
                    "forecast_bps": float(forecast_bps),
                    "error_bps": float(forecast_bps) - actual_bps,
                    "abs_error_bps": abs(float(forecast_bps) - actual_bps),
                }
            if not forecast_rows:
                continue
            seconds_before = (settlement_ms - cutoff_ms) / 1000.0
            evaluations.append({
                "symbol": symbol,
                "cutoff_ms": cutoff_ms,
                "cutoff_utc": freeze.get("cutoff_utc"),
                "settlement_ms": settlement_ms,
                "seconds_before_settlement": seconds_before,
                "horizon_bucket": forecast_horizon_bucket(seconds_before),
                "coverage_class": coverage_class(symbol_row),
                "actual_stream_proxy_bps": actual_bps,
                "stream_proxy_evidence": realized,
                "forecasts": forecast_rows,
            })

    metric_rows = []
    for evaluation in evaluations:
        for name, row in evaluation["forecasts"].items():
            metric_rows.append({
                "variant": name,
                "coverage_class": evaluation["coverage_class"],
                "horizon_bucket": evaluation["horizon_bucket"],
                "error_bps": row["error_bps"],
                "abs_error_bps": row["abs_error_bps"],
                "sq_error_bps": row["error_bps"] ** 2,
                "actual_bps": evaluation["actual_stream_proxy_bps"],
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
        "event_type": "binance_impact_funding_forecast_evaluation",
        "research_only": True,
        "live_trading_authorized": False,
        "realized_proxy_note": "actuals are latest pre-boundary markPrice stream funding rates, not official archived settlement rows; archive validation is still required when daily/monthly funding data is published",
        "independence_note": "metrics are split by forecast-horizon bucket but still include overlapping repeated freeze rows for the same symbol/settlement; treat n as forecast observations rather than independent statistical samples",
        "evaluations": evaluations,
        "metrics": sorted(metrics, key=lambda row: (row["coverage_class"], row["horizon_bucket"], row["mae_bps"], row["variant"])),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-state", type=Path, required=True)
    parser.add_argument("--mark-paths", type=Path, nargs="+", required=True)
    parser.add_argument("--settlement-ms", type=int, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    freeze_rows = load_freeze_rows(args.freeze_state)
    symbols = {
        symbol
        for freeze in freeze_rows
        for symbol, row in freeze.get("symbols", {}).items()
        if int(row.get("next_funding_ms") or 0) == int(args.settlement_ms)
    }
    realized = extract_settlement_stream_proxy(args.mark_paths, symbols, int(args.settlement_ms))
    result = evaluate_freezes(freeze_rows, {int(args.settlement_ms): realized})
    result["settlement_ms"] = int(args.settlement_ms)
    result["freeze_rows"] = len(freeze_rows)
    result["symbols"] = sorted(symbols)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        input_paths = {args.freeze_state.resolve(), *(path.resolve() for path in args.mark_paths)}
        if args.out.resolve() in input_paths:
            raise ValueError("--out must not overwrite immutable freeze state or mark captures")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
