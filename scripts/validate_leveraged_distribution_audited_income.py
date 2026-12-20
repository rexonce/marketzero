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

from scripts.freeze_leveraged_distribution_ensemble_forecast import latest_rows, publication_end_ms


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


def day_start_ms(value: str) -> int:
    dt = datetime.fromisoformat(value).replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def valid_causal_audit(candidates: list[dict], cutoff_ms: int) -> dict | None:
    usable = []
    for row in candidates:
        if row.get("model") == "audited_ncsrs_net_investment_income_runrate_v1":
            continue
        filed_ms = publication_end_ms(row.get("source_filed_date"))
        if filed_ms is not None and filed_ms < int(cutoff_ms):
            usable.append((filed_ms, row))
    if not usable:
        return None
    return sorted(usable, key=lambda item: item[0])[-1][1]


def validation_rows(audited: dict, history: list[dict], start_date: str, end_date: str, confirmed_zeros: set[str]) -> list[dict]:
    events_by_symbol = {}
    for row in history:
        if row.get("event_type") != "leveraged_distribution_history_event":
            continue
        ex_date = str(row.get("ex_date") or "")
        if not (start_date <= ex_date <= end_date):
            continue
        # Later corrected captures replace earlier copies of the same payout.
        events_by_symbol.setdefault(row.get("symbol"), {})[ex_date] = row

    audits_by_symbol = {}
    for (_symbol_key, _target_date), audit in audited.items():
        audits_by_symbol.setdefault(_symbol_key, []).append(audit)

    out = []
    symbols = sorted(set(events_by_symbol) | (set(confirmed_zeros) & set(audits_by_symbol)))
    for symbol in symbols:
        events = sorted(events_by_symbol.get(symbol, {}).values(), key=lambda row: str(row.get("ex_date") or ""))
        if not events and symbol in confirmed_zeros:
            events = [{"ex_date": None, "gross_distribution_yield_bp": 0.0, "zero_distribution_confirmed": True}]
        for event in events:
            cutoff_date = str(event.get("ex_date") or start_date)
            audit = valid_causal_audit(audits_by_symbol.get(symbol, []), day_start_ms(cutoff_date))
            if audit is None:
                continue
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
                "causality_basis": "source filing published before validation event; validates the input transform, not pre-outcome model-selection causality",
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
