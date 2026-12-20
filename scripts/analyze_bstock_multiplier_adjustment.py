"""Analyze an exact bStock multiplier adjustment against pre-registered forecasts."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.freeze_leveraged_distribution_decisions import latest_before
from scripts.replay_leveraged_distribution_shadow import (
    iso_ms,
    load_perp_marks,
    load_perp_quotes,
    load_spot_quotes,
    parse_ms,
    read_jsonl,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def nearest_row(rows: list[dict], target_ms: int, max_distance_ms: int) -> dict | None:
    best = None
    best_distance = None
    for row in rows:
        try:
            distance = abs(int(row["recv_ms"]) - int(target_ms))
        except (KeyError, TypeError, ValueError):
            continue
        if best_distance is None or distance < best_distance:
            best = row
            best_distance = distance
    if best is None or best_distance is None or best_distance > int(max_distance_ms):
        return None
    return {**best, "distance_ms": best_distance}


def mid(row: dict | None) -> float | None:
    if row is None:
        return None
    try:
        return (float(row["bid"]) + float(row["ask"])) / 2.0
    except (KeyError, TypeError, ValueError):
        return None


def exact_events(rows: list[dict], symbol: str, start_ms: int, end_ms: int) -> list[dict]:
    out = []
    for row in rows:
        if row.get("event_type") != "bstock_multiplier_exact_event" or str(row.get("symbol") or "").upper() != symbol.upper():
            continue
        try:
            effective_ms = int(row["effective_at_unix"]) * 1000
        except (KeyError, TypeError, ValueError):
            continue
        if start_ms <= effective_ms <= end_ms:
            out.append(row)
    return sorted(out, key=lambda x: int(x["effective_at_unix"]))


def first_pending_evidence(snapshot_rows: list[dict], symbol: str, pending_multiplier: float, effective_unix: int) -> dict | None:
    first = None
    for row in snapshot_rows:
        item = (row.get("symbols") or {}).get(symbol.upper())
        if not item:
            continue
        try:
            pending = float(item.get("pending_multiplier"))
            effective = int(item.get("pending_effective_at_unix"))
        except (TypeError, ValueError):
            continue
        if abs(pending - float(pending_multiplier)) < 1e-12 and effective == int(effective_unix):
            first = row
            break
    if first is None:
        return None
    return {
        "first_seen_utc": first.get("captured_utc"),
        "first_seen_ms": int(first.get("captured_ms") or parse_ms(first.get("captured_utc"))),
        "ui_multiplier_when_first_seen": item.get("ui_multiplier"),
    }


def returns_vs_effective(snapshots: list[dict]) -> dict:
    effective = next((item for item in snapshots if item.get("label") == "effective"), None)
    if not effective:
        return {}
    out = {}
    for item in snapshots:
        label = item.get("label")
        entry = {"label": label}
        for field in ("spot_mid", "perp_mid", "basis_bp"):
            base = effective.get(field)
            value = item.get(field)
            if base not in (None, 0.0) and value is not None:
                if field == "basis_bp":
                    entry[field + "_change_bp"] = float(value) - float(base)
                else:
                    entry[field + "_return_bp"] = (float(value) / float(base) - 1.0) * 10_000.0
        out[str(label)] = entry
    return out


def classify_ratio(ratio_bp: float, forecast: dict | None) -> dict:
    if not forecast:
        return {"classification": "no_pre_registered_forecast"}
    inc = forecast.get("forecast_increment_bp") or {}
    def inside(key):
        try:
            lo, hi = inc[key]
            return float(lo) <= ratio_bp <= float(hi)
        except (KeyError, TypeError, ValueError):
            return False

    def near_point(key):
        try:
            point = float(inc[key])
            return abs(ratio_bp / point - 1.0) <= 0.02
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return False

    if inside("no_withholding_range"):
        classification = "consistent_with_near_zero_withholding"
    elif inside("withholding_30pct_range"):
        classification = "consistent_with_30pct_withholding"
    elif near_point("gross_global_dilution_point"):
        classification = "consistent_with_gross_global_dilution"
    elif near_point("withheld30_global_dilution_point"):
        classification = "consistent_with_withheld30_global_dilution"
    else:
        classification = "outside_pre_registered_withholding_ranges"
    return {
        "classification": classification,
        "no_withholding_range_bp": inc.get("no_withholding_range"),
        "withholding_30pct_range_bp": inc.get("withholding_30pct_range"),
        "gross_global_dilution_point_bp": inc.get("gross_global_dilution_point"),
        "withheld30_global_dilution_point_bp": inc.get("withheld30_global_dilution_point"),
    }


def latest_forecast(rows: list[dict], symbol: str) -> dict | None:
    matches = [
        row for row in rows
        if str(row.get("symbol") or "").upper() == symbol.upper()
        and row.get("forecast_increment_bp") is not None
    ]
    return matches[-1] if matches else None


def analyze_adjustment(
    symbol: str,
    exact_rows: list[dict],
    multiplier_rows: list[dict],
    forecast_rows: list[dict],
    futures_dir: Path,
    spot_dir: Path,
    start_ms: int,
    end_ms: int,
) -> list[dict]:
    events = exact_events(exact_rows, symbol, start_ms, end_ms)
    if not events:
        return [{
            "event_type": "bstock_multiplier_adjustment_analysis",
            "research_only": True,
            "symbol": symbol.upper(),
            "status": "no_exact_event_in_window",
            "analysis_utc": utc_now(),
            "window_start_utc": iso_ms(start_ms),
            "window_end_utc": iso_ms(end_ms),
        }]
    spot_rows = load_spot_quotes(spot_dir, symbol.upper(), start_ms - 3_600_000, end_ms + 3_600_000)
    perp_rows = load_perp_quotes(futures_dir, f"{symbol.upper()}USDT", start_ms - 3_600_000, end_ms + 3_600_000)
    mark_rows = load_perp_marks(futures_dir, f"{symbol.upper()}USDT", start_ms - 3_600_000, end_ms + 3_600_000)
    forecast = latest_forecast(forecast_rows, symbol)
    out = []
    for event in events:
        effective_ms = int(event["effective_at_unix"]) * 1000
        old = float(event["old_multiplier"])
        new = float(event["new_multiplier"])
        ratio_bp = (new / old - 1.0) * 10_000.0 if old > 0.0 else None
        pending = first_pending_evidence(multiplier_rows, symbol.upper(), new, int(event["effective_at_unix"]))
        snapshots = []
        for label, offset_ms in (
            ("minus_1h", -3_600_000), ("minus_15m", -900_000), ("effective", 0),
            ("plus_15m", 900_000), ("plus_1h", 3_600_000), ("plus_2h", 7_200_000),
        ):
            target = effective_ms + offset_ms
            spot = nearest_row(spot_rows, target, 120_000)
            perp = nearest_row(perp_rows, target, 120_000)
            spot_mid = mid(spot)
            perp_mid = mid(perp)
            basis = None if spot_mid is None or perp_mid is None else (perp_mid / spot_mid - 1.0) * 10_000.0
            snapshots.append({
                "label": label,
                "target_utc": iso_ms(target),
                "spot_mid": spot_mid,
                "perp_mid": perp_mid,
                "basis_bp": basis,
                "spot_distance_ms": None if spot is None else spot.get("distance_ms"),
                "perp_distance_ms": None if perp is None else perp.get("distance_ms"),
            })
        mark = nearest_row(mark_rows, effective_ms, 300_000)
        schedule_lag_secs = int(event["effective_at_unix"]) - int(event.get("block_unix") or 0)
        pending_lead_secs = None
        if pending is not None:
            pending_lead_secs = int((effective_ms - int(pending["first_seen_ms"])) / 1000)
        row = {
            "event_type": "bstock_multiplier_adjustment_analysis",
            "research_only": True,
            "live_trading_authorized": False,
            "symbol": symbol.upper(),
            "status": "analyzed",
            "analysis_utc": utc_now(),
            "transaction_hash": event.get("transaction_hash"),
            "block_number": event.get("block_number"),
            "block_utc": event.get("block_utc"),
            "effective_at_utc": event.get("effective_at_utc"),
            "old_multiplier": old,
            "new_multiplier": new,
            "exact_multiplier_increment_bp": ratio_bp,
            "schedule_lag_secs": schedule_lag_secs,
            "first_pending_evidence": pending,
            "pending_public_lead_secs": pending_lead_secs,
            "price_basis_snapshots": snapshots,
            "returns_vs_effective_bp": returns_vs_effective(snapshots),
            "nearest_funding_rate": None if mark is None else mark.get("rate"),
            "nearest_funding_mark_utc": None if mark is None else iso_ms(int(mark["recv_ms"])),
            "diagnostic_note": "public tape/chain reconstruction; not executable-order proof",
        }
        if ratio_bp is not None and forecast is not None:
            try:
                amount = float(forecast.get("official_amount_usd"))
                ratio = float(ratio_bp) / 10_000.0
                if amount > 0.0 and ratio > 0.0:
                    row["implied_conversion_price_no_withholding"] = amount / ratio
                    row["implied_conversion_price_with_30pct_withholding"] = amount * 0.7 / ratio
                    effective_snapshot = next((item for item in snapshots if item["label"] == "effective"), {})
                    effective_spot = effective_snapshot.get("spot_mid")
                    if effective_spot:
                        row["implied_price_vs_effective_spot_pct"] = {
                            "no_withholding": (row["implied_conversion_price_no_withholding"] / float(effective_spot) - 1.0) * 100.0,
                            "with_30pct_withholding": (row["implied_conversion_price_with_30pct_withholding"] / float(effective_spot) - 1.0) * 100.0,
                        }
                    distance_by_label = {}
                    for item in snapshots:
                        spot_mid = item.get("spot_mid")
                        if not spot_mid:
                            continue
                        distance_by_label[item["label"]] = {
                            "no_withholding": abs(row["implied_conversion_price_no_withholding"] / float(spot_mid) - 1.0) * 100.0,
                            "with_30pct_withholding": abs(row["implied_conversion_price_with_30pct_withholding"] / float(spot_mid) - 1.0) * 100.0,
                        }
                    if distance_by_label:
                        row["implied_price_distance_to_spot_pct"] = distance_by_label
                        effective_distances = distance_by_label.get("effective")
                        if effective_distances:
                            row["nearest_withholding_hypothesis_at_effective_spot"] = min(
                                effective_distances,
                                key=lambda key: effective_distances[key],
                            )
            except (TypeError, ValueError, ZeroDivisionError):
                pass
        if ratio_bp is not None:
            row.update(classify_ratio(ratio_bp, forecast))
        if forecast is not None:
            row["forecast_freeze_used"] = {
                "freeze_type": forecast.get("freeze_type"),
                "version": forecast.get("version"),
                "frozen_utc": forecast.get("frozen_utc"),
                "corrected_tax_hypothesis": forecast.get("corrected_tax_hypothesis") or forecast.get("tax_hypothesis"),
            }
        out.append(row)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--start-utc", required=True)
    parser.add_argument("--end-utc", required=True)
    parser.add_argument("--exact-event-path", type=Path, required=True)
    parser.add_argument("--multiplier-snapshot-path", type=Path, required=True)
    parser.add_argument("--forecast-path", type=Path)
    parser.add_argument("--futures-dir", type=Path, required=True)
    parser.add_argument("--spot-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = analyze_adjustment(
        args.symbol,
        read_jsonl(args.exact_event_path),
        read_jsonl(args.multiplier_snapshot_path),
        read_jsonl(args.forecast_path) if args.forecast_path else [],
        args.futures_dir,
        args.spot_dir,
        parse_ms(args.start_utc),
        parse_ms(args.end_utc),
    )
    existing = set()
    if args.out.exists():
        for row in read_jsonl(args.out):
            existing.add((row.get("symbol"), row.get("transaction_hash"), row.get("status")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.out.open("a") as handle:
        for row in rows:
            key = (row.get("symbol"), row.get("transaction_hash"), row.get("status"))
            if key in existing:
                continue
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            written += 1
    print(json.dumps({"written": written, "statuses": [row.get("status") for row in rows]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
