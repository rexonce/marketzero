"""Validate audited-income distribution run-rates against realized events."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.freeze_leveraged_distribution_ensemble_forecast import latest_rows


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def regression(rows: list[dict]) -> dict:
    errors = [float(row["actual_gross_yield_bp"]) - float(row["audited_income_distribution_yield_bp"]) for row in rows]
    if not errors:
        return {"n": 0}
    mae = sum(abs(x) for x in errors) / len(errors)
    bias = sum(errors) / len(errors)
    rmse = math.sqrt(sum(x * x for x in errors) / len(errors))
    return {"n": len(errors), "mae_bp": mae, "bias_bp": bias, "rmse_bp": rmse}


def validation_rows(audited: dict, history: list[dict], start_date: str, end_date: str, confirmed_zeros: set[str]) -> list[dict]:
    by_symbol = {}
    for row in history:
        if row.get("event_type") != "leveraged_distribution_history_event":
            continue
        ex_date = str(row.get("ex_date") or "")
        if not (start_date <= ex_date <= end_date):
            continue
        by_symbol.setdefault(row.get("symbol"), []).append(row)
    out = []
    for (symbol, _ex_date), audit in sorted(audited.items()):
        events = by_symbol.get(symbol, [])
        if not events and symbol in confirmed_zeros:
            events = [{"ex_date": None, "gross_distribution_yield_bp": 0.0, "zero_distribution_confirmed": True}]
        for event in events:
            actual = float(event.get("gross_distribution_yield_bp") or 0.0)
            predicted = float(audit["audited_income_distribution_yield_bp"])
            out.append({
                "research_only": True,
                "symbol": symbol,
                "validation_ex_date": event.get("ex_date"),
                "audited_income_distribution_yield_bp": predicted,
                "actual_gross_yield_bp": actual,
                "error_bp": actual - predicted,
                "abs_error_bp": abs(actual - predicted),
                "zero_distribution_confirmed": bool(event.get("zero_distribution_confirmed")),
                "audited_income_model": audit.get("model"),
                "source_period_end": audit.get("source_period_end"),
                "source_filed_date": audit.get("source_filed_date"),
            })
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audited-income-path", type=Path, required=True)
    parser.add_argument("--history-path", type=Path, required=True)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--confirmed-zero-symbol", action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.audited_income_path.exists():
        raise FileNotFoundError(args.audited_income_path)
    if not args.history_path.exists():
        raise FileNotFoundError(args.history_path)
    audited = latest_rows(args.audited_income_path, "leveraged_distribution_audited_income_forecast")
    history = [json.loads(line) for line in open(args.history_path, encoding="utf-8") if line.strip()]
    rows = validation_rows(audited, history, args.start_date, args.end_date, set(args.confirmed_zero_symbol))
    result = {
        "research_only": True,
        "live_trading_authorized": False,
        "validation_type": "leveraged_distribution_audited_income_validation",
        "captured_utc": iso_ms(int(time.time() * 1000)),
        "start_date": args.start_date,
        "end_date": args.end_date,
        "confirmed_zero_symbols": sorted(set(args.confirmed_zero_symbol)),
        "metrics": regression(rows),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, sort_keys=True) + "\n")
    print(json.dumps({"written": len(rows), "metrics": result["metrics"], "out": str(args.out)}, sort_keys=True))


if __name__ == "__main__":
    main()
