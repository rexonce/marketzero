"""Evaluate exact ERC-8056 multiplier adjustments against frozen forecasts."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parse_ms(value) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value)
    if text.endswith("+00:00"):
        text = text[:-6] + "Z"
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def load_series(path: Path, symbol: str) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            item = (row.get("symbols") or {}).get(symbol)
            if item is None or item.get("ui_multiplier") is None:
                continue
            rows.append({
                "ms": int(row.get("captured_ms") or parse_ms(row.get("captured_utc"))),
                "captured_utc": row.get("captured_utc"),
                "ui_multiplier": float(item["ui_multiplier"]),
                "pending_multiplier": item.get("pending_multiplier"),
                "pending_effective_at_utc": item.get("pending_effective_at_utc"),
                "total_supply_raw_units": item.get("total_supply_raw_units"),
                "total_supply_ui_units": item.get("total_supply_ui_units"),
            })
    return sorted(rows, key=lambda row: row["ms"])


def evaluate_adjustment(series: list[dict], adjustment_ms: int, post_window_ms: int = 1_800_000) -> dict:
    before = [row for row in series if row["ms"] < adjustment_ms]
    after_window = [row for row in series if adjustment_ms <= row["ms"] <= adjustment_ms + post_window_ms]
    if not before:
        return {"status": "missing_pre_adjustment_multiplier"}
    baseline_rows = [row for row in before if row["ms"] >= adjustment_ms - post_window_ms] or before[-1:]
    baseline = statistics.median(row["ui_multiplier"] for row in baseline_rows)
    base = {
        "baseline_ui_multiplier": baseline,
        "baseline_rows": len(baseline_rows),
        "last_pre_adjustment_utc": before[-1]["captured_utc"],
    }
    changed = [row for row in after_window if abs(row["ui_multiplier"] - baseline) > 1e-12]
    if not changed:
        return {
            **base,
            "status": "no_multiplier_change_observed_in_post_window",
            "post_rows": len(after_window),
            "post_window_end_utc": iso_ms(adjustment_ms + post_window_ms),
        }
    first = changed[0]
    post_rows = [row for row in after_window if row["ms"] >= first["ms"]]
    post = statistics.median(row["ui_multiplier"] for row in post_rows)
    increment_bp = (post / baseline - 1.0) * 10_000.0
    return {
        **base,
        "status": "complete",
        "first_change_utc": first["captured_utc"],
        "first_change_delay_secs": (first["ms"] - adjustment_ms) / 1000.0,
        "post_ui_multiplier": post,
        "post_rows": len(post_rows),
        "observed_increment_bp": increment_bp,
        "pending_multiplier_at_first_change": first.get("pending_multiplier"),
        "total_supply_raw_units_at_first_change": first.get("total_supply_raw_units"),
        "total_supply_ui_units_at_first_change": first.get("total_supply_ui_units"),
    }


def load_forecast(path: Path | None, symbol: str) -> dict | None:
    if path is None or not path.exists():
        return None
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row.get("symbol") == symbol:
                    rows.append(row)
    return rows[-1] if rows else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--multiplier-path", type=Path, required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--adjustment-time-utc", required=True)
    parser.add_argument("--forecast-path", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--post-window-mins", type=float, default=30.0)
    args = parser.parse_args()
    symbol = args.symbol.upper()
    adjustment_ms = parse_ms(args.adjustment_time_utc)
    series = load_series(args.multiplier_path, symbol)
    result = evaluate_adjustment(series, adjustment_ms, int(float(args.post_window_mins) * 60_000.0))
    forecast = load_forecast(args.forecast_path, symbol)
    row = {
        "event_type": "multiplier_adjustment_evaluation",
        "research_only": True,
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "adjustment_time_utc": args.adjustment_time_utc,
        **result,
    }
    if forecast:
        row["forecast"] = {
            "freeze_utc": forecast.get("freeze_utc"),
            "official_amount_usd": forecast.get("official_amount_usd"),
            "forecast_increment_bp": forecast.get("forecast_increment_bp"),
        }
        observed = result.get("observed_increment_bp")
        ranges = (forecast.get("forecast_increment_bp") or {})
        for key in ("withholding_30pct_range", "no_withholding_range"):
            try:
                lo, hi = ranges[key]
                row[f"inside_{key}"] = bool(observed is not None and lo <= observed <= hi)
            except (TypeError, ValueError):
                pass
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
