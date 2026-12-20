"""Post-hoc attribution for the frozen leveraged-decay perpetual paper portfolio."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.leveraged_decay_perp_paper import PAIRS, parse_ms, read_jsonl


def log_return_series(rows: list[tuple[int, float]], nominal_ms: int = 60_000, tolerance_ms: int = 15_000) -> list[dict]:
    out = []
    for (previous_ms, previous_price), (ms, price) in zip(rows, rows[1:]):
        elapsed_ms = ms - previous_ms
        if previous_price > 0 and price > 0 and abs(elapsed_ms - nominal_ms) <= tolerance_ms:
            out.append({"start_ms": previous_ms, "end_ms": ms, "elapsed_ms": elapsed_ms, "log_return": math.log(price / previous_price)})
    return out


def median_positive_interval_ms(rows: list[tuple[int, float]]) -> int:
    intervals = [ms - previous_ms for (previous_ms, _price), (ms, _next_price) in zip(rows, rows[1:]) if ms > previous_ms]
    if not intervals:
        return 60_000
    rounded = [max(15_000, int(round(interval / 15_000.0)) * 15_000) for interval in intervals]
    return Counter(rounded).most_common(1)[0][0]


def realized_variance(returns: list[dict]) -> float:
    values = [float(row["log_return"]) for row in returns]
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values)


def easter_date(year: int) -> datetime:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return datetime(year, month, day)


def observed_holiday(month: int, day: int, year: int) -> datetime:
    actual = datetime(year, month, day)
    if actual.weekday() == 5:
        return actual - timedelta(days=1)
    if actual.weekday() == 6:
        return actual + timedelta(days=1)
    return actual


def nth_weekday(year: int, month: int, weekday: int, n: int) -> datetime:
    first = datetime(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def last_weekday(year: int, month: int, weekday: int) -> datetime:
    if month == 12:
        cursor = datetime(year, 12, 31)
    else:
        cursor = datetime(year, month + 1, 1) - timedelta(days=1)
    return cursor - timedelta(days=(cursor.weekday() - weekday) % 7)


def nyse_full_close_dates(year: int) -> set:
    thanksgiving = nth_weekday(year, 11, 3, 4)
    dates = {
        observed_holiday(1, 1, year).date(),
        nth_weekday(year, 1, 0, 3).date(),
        nth_weekday(year, 2, 0, 3).date(),
        (easter_date(year) - timedelta(days=2)).date(),
        last_weekday(year, 5, 0).date(),
        observed_holiday(6, 19, year).date(),
        observed_holiday(7, 4, year).date(),
        nth_weekday(year, 9, 0, 1).date(),
        thanksgiving.date(),
        observed_holiday(12, 25, year).date(),
    }
    return dates


def in_us_regular_hours(ms: int) -> bool:
    et = datetime.fromtimestamp(ms / 1000.0, timezone.utc).astimezone(ZoneInfo("America/New_York"))
    if et.weekday() >= 5 or et.date() in nyse_full_close_dates(et.year):
        return False
    seconds = et.hour * 3600 + et.minute * 60 + et.second
    return 9 * 3600 + 30 * 60 <= seconds < 16 * 3600


def regular_hours_overlap_ms(start_ms: int, end_ms: int) -> int:
    eastern = ZoneInfo("America/New_York")
    start = datetime.fromtimestamp(int(start_ms) / 1000.0, timezone.utc)
    end = datetime.fromtimestamp(int(end_ms) / 1000.0, timezone.utc)
    if end <= start:
        return 0
    start_date = start.astimezone(eastern).date()
    end_date = end.astimezone(eastern).date()
    overlap_ms = 0
    cursor = start_date
    while cursor <= end_date:
        probe = datetime(cursor.year, cursor.month, cursor.day, 12, tzinfo=eastern)
        if probe.weekday() < 5 and cursor not in nyse_full_close_dates(cursor.year):
            open_dt = datetime(cursor.year, cursor.month, cursor.day, 9, 30, tzinfo=eastern).astimezone(timezone.utc)
            close_dt = datetime(cursor.year, cursor.month, cursor.day, 16, 0, tzinfo=eastern).astimezone(timezone.utc)
            overlap_start = max(start, open_dt)
            overlap_end = min(end, close_dt)
            if overlap_end > overlap_start:
                overlap_ms += int((overlap_end - overlap_start).total_seconds() * 1000)
        cursor += timedelta(days=1)
    return overlap_ms


def session_bucket(row: dict) -> str:
    elapsed = int(row["end_ms"]) - int(row["start_ms"])
    overlap = regular_hours_overlap_ms(int(row["start_ms"]), int(row["end_ms"]))
    if overlap >= elapsed:
        return "regular"
    if overlap <= 0:
        return "offhours"
    return "mixed"


def attribution(lev_rows: list[tuple[int, float]], und_rows: list[tuple[int, float]], leverage: float) -> dict:
    if len(lev_rows) < 2 or len(und_rows) < 2:
        return {"status": "insufficient_mark_series"}
    start_ms = max(lev_rows[0][0], und_rows[0][0])
    end_ms = min(lev_rows[-1][0], und_rows[-1][0])
    lev_by_ms = dict(lev_rows)
    und_by_ms = dict(und_rows)
    common_ms = sorted(set(lev_by_ms) & set(und_by_ms))
    common_ms = [ms for ms in common_ms if start_ms <= ms <= end_ms]
    lev = [(ms, lev_by_ms[ms]) for ms in common_ms]
    und = [(ms, und_by_ms[ms]) for ms in common_ms]
    if len(lev) < 2:
        return {"status": "insufficient_synchronized_mark_series"}
    lev_log = math.log(lev[-1][1] / lev[0][1])
    und_log = math.log(und[-1][1] / und[0][1])
    residual = lev_log - float(leverage) * und_log
    nominal_interval_ms = median_positive_interval_ms(und)
    returns = log_return_series(und, nominal_ms=nominal_interval_ms)
    expected_intervals = max(0, len(und) - 1)
    variance = realized_variance(returns)
    buckets = [session_bucket(row) for row in returns]
    regular_variance = realized_variance([row for row, bucket in zip(returns, buckets) if bucket == "regular"])
    offhours_variance = realized_variance([row for row, bucket in zip(returns, buckets) if bucket == "offhours"])
    mixed_count = sum(bucket == "mixed" for bucket in buckets)
    variance_term = 0.5 * (float(leverage) - float(leverage) ** 2) * variance
    coverage_ratio = len(returns) / expected_intervals if expected_intervals else 0.0
    variance_complete = len(returns) >= 2 and coverage_ratio >= 0.5
    return {
        "status": "ok" if variance_complete else "ok_degraded_variance_coverage",
        "start_ms": lev[0][0],
        "end_ms": lev[-1][0],
        "observations": min(len(lev), len(und)),
        "leveraged_log_return_bp": lev_log * 10_000.0,
        "underlying_log_return_bp": und_log * 10_000.0,
        "beta_adjusted_leveraged_residual_bp": residual * 10_000.0,
        "short_residual_capture_bp": -residual * 10_000.0,
        "underlying_sampled_realized_variance": variance,
        "sample_return_count": len(returns),
        "sample_return_coverage_ratio": coverage_ratio if expected_intervals else None,
        "sample_interval_ms": nominal_interval_ms,
        "variance_complete": variance_complete,
        "theoretical_variance_term_bp": variance_term * 10_000.0 if variance_complete else None,
        "short_theoretical_variance_capture_bp": -variance_term * 10_000.0 if variance_complete else None,
        "implied_financing_expense_tracking_residual_bp": (residual - variance_term) * 10_000.0 if variance_complete else None,
        "underlying_regular_hours_variance": regular_variance,
        "underlying_offhours_variance": offhours_variance,
        "mixed_session_return_count": mixed_count,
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
    if latest.get("missing_symbols"):
        result["ledger_status"] = "incomplete_latest_marks_ledger_not_validated"
        result["ledger_missing_symbols"] = list(latest.get("missing_symbols") or [])
    else:
        result["ledger_status"] = "complete_latest_marks"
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
