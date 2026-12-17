"""Post-hoc attribution for the frozen leveraged-decay perpetual paper portfolio."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.leveraged_decay_perp_paper import PAIRS, parse_ms, read_jsonl


def log_return_series(rows: list[tuple[int, float]]) -> list[dict]:
    out = []
    for (previous_ms, previous_price), (ms, price) in zip(rows, rows[1:]):
        if previous_price > 0 and price > 0:
            out.append({"start_ms": previous_ms, "end_ms": ms, "log_return": math.log(price / previous_price)})
    return out


def realized_variance(returns: list[dict]) -> float:
    values = [float(row["log_return"]) for row in returns]
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values)


def in_us_regular_hours(ms: int) -> bool:
    seconds = (ms // 1000) % 86_400
    return 14 * 3600 + 30 * 60 <= seconds < 21 * 3600


def attribution(lev_rows: list[tuple[int, float]], und_rows: list[tuple[int, float]], leverage: float) -> dict:
    if len(lev_rows) < 2 or len(und_rows) < 2:
        return {"status": "insufficient_mark_series"}
    start_ms = max(lev_rows[0][0], und_rows[0][0])
    end_ms = min(lev_rows[-1][0], und_rows[-1][0])
    lev = [(ms, price) for ms, price in lev_rows if start_ms <= ms <= end_ms]
    und = [(ms, price) for ms, price in und_rows if start_ms <= ms <= end_ms]
    if len(lev) < 2 or len(und) < 2:
        return {"status": "insufficient_overlapping_mark_series"}
    lev_log = math.log(lev[-1][1] / lev[0][1])
    und_log = math.log(und[-1][1] / und[0][1])
    residual = lev_log - float(leverage) * und_log
    returns = log_return_series(und)
    variance = realized_variance(returns)
    regular_variance = realized_variance([row for row in returns if in_us_regular_hours(row["start_ms"])])
    offhours_variance = realized_variance([row for row in returns if not in_us_regular_hours(row["start_ms"])])
    variance_term = 0.5 * (float(leverage) - float(leverage) ** 2) * variance
    return {
        "status": "ok",
        "start_ms": lev[0][0],
        "end_ms": lev[-1][0],
        "observations": min(len(lev), len(und)),
        "leveraged_log_return_bp": lev_log * 10_000.0,
        "underlying_log_return_bp": und_log * 10_000.0,
        "beta_adjusted_leveraged_residual_bp": residual * 10_000.0,
        "short_residual_capture_bp": -residual * 10_000.0,
        "underlying_minute_realized_variance": variance,
        "theoretical_variance_term_bp": variance_term * 10_000.0,
        "short_theoretical_variance_capture_bp": -variance_term * 10_000.0,
        "implied_financing_expense_tracking_residual_bp": (residual - variance_term) * 10_000.0,
        "underlying_regular_hours_variance": regular_variance,
        "underlying_offhours_variance": offhours_variance,
    }


def opening_prices(freeze: dict) -> dict[str, float]:
    return {str(row["symbol"]): float(row["execution_price"]) for row in freeze.get("opening_trades") or [] if row.get("symbol")}


def analyze(events_path: Path, freeze: dict) -> dict:
    rows = [row for row in read_jsonl(events_path) if row.get("event_type") == "leveraged_decay_paper_snapshot" and row.get("freeze_sha256") == freeze.get("freeze_sha256") and row.get("marks")]
    rows.sort(key=lambda row: parse_ms(row["captured_utc"]))
    result = {"event_type": "leveraged_decay_forward_attribution", "freeze_sha256": freeze.get("freeze_sha256"), "snapshots": len(rows), "pairs": {}}
    if not rows:
        result["status"] = "no_matching_snapshots"
        return result
    for pair, spec in PAIRS.items():
        lev_sym = f"{pair}USDT"
        und_sym = f"{spec['underlying']}USDT"
        lev_rows = [(parse_ms(row["captured_utc"]), float(row["marks"][lev_sym])) for row in rows if lev_sym in row["marks"]]
        und_rows = [(parse_ms(row["captured_utc"]), float(row["marks"][und_sym])) for row in rows if und_sym in row["marks"]]
        result["pairs"][pair] = attribution(lev_rows, und_rows, spec["leverage"])
    latest = rows[-1]
    result["status"] = "ok"
    result["latest_snapshot_utc"] = latest.get("captured_utc")
    result["ledger_equity_return_bp"] = latest.get("equity_return_on_initial_leveraged_short_notional_bp")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    freezes = read_jsonl(args.freeze)
    if not freezes:
        return 2
    freeze = freezes[-1]
    result = analyze(args.events, freeze)
    text = json.dumps(result, sort_keys=True)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
