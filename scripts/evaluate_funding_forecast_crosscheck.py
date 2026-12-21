"""Compare simple, mature impact, and custom impact funding forecasts at one settlement."""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.leveraged_decay_perp_paper import iso_ms


def open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if path.suffix == ".gz" else path.open("r", encoding="utf-8", errors="replace")


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with open_text(path) as handle:
        for line in handle:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def load_jsonl(path: Path):
    return list(iter_jsonl(path) or [])


def base_symbol(symbol: str) -> str:
    return str(symbol).upper().removesuffix("USDT")


def parse_iso_ms(value) -> int | None:
    if not value:
        return None
    try:
        return int(datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp() * 1000)
    except (TypeError, ValueError):
        return None


def hourly_mark_paths(mark_dir: Path, settlement_ms: int) -> list[Path]:
    settlement = datetime.fromtimestamp(settlement_ms / 1000, timezone.utc)
    current = (settlement - timedelta(hours=8)).replace(minute=0, second=0, microsecond=0)
    end = settlement.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    paths = []
    while current <= end:
        plain = mark_dir / f"binance_execution_stream_{current:%Y%m%d_%H}.jsonl"
        compressed = mark_dir / f"binance_execution_stream_{current:%Y%m%d_%H}.jsonl.gz"
        if plain.exists():
            paths.append(plain)
        elif compressed.exists():
            paths.append(compressed)
        current += timedelta(hours=1)
    return paths


def extract_actuals(mark_paths: list[Path], settlement_ms: int) -> dict[str, dict]:
    candidates = defaultdict(list)
    post_confirmation = defaultdict(list)
    for path in mark_paths:
        for row in iter_jsonl(path) or []:
            if row.get("event") != "markPriceUpdate":
                continue
            data = row.get("data") or {}
            try:
                symbol = base_symbol(row["symbol"])
                exchange_ms = int(data["E"])
                target = int(data["T"])
                recv_ms = int(float(row.get("recv_unix")) * 1000)
            except (KeyError, TypeError, ValueError):
                continue
            if target == int(settlement_ms) and exchange_ms < int(settlement_ms):
                try:
                    if data.get("r") in (None, ""):
                        continue
                    rate = float(data["r"])
                except (TypeError, ValueError):
                    continue
                candidates[symbol].append((exchange_ms, recv_ms, rate))
            if target > int(settlement_ms) and exchange_ms >= int(settlement_ms):
                # Rollover timing is independent evidence even when a venue update
                # omits the next funding-rate field.
                post_confirmation[symbol].append((exchange_ms, target))
    out = {}
    for symbol, rows in candidates.items():
        exchange_ms, recv_ms, rate = max(rows)
        confirmations = sorted(post_confirmation.get(symbol, []))
        age_ms = int(settlement_ms - exchange_ms)
        confirmed = bool(confirmations)
        usable = confirmed and age_ms <= 90_000
        out[symbol] = {
            "actual_rate": rate,
            "actual_bp": rate * 10_000.0,
            "final_pre_settlement_exchange_ms": exchange_ms,
            "final_pre_settlement_exchange_utc": iso_ms(exchange_ms),
            "final_pre_settlement_recv_ms": recv_ms,
            "proxy_age_ms_before_settlement": age_ms,
            "next_target_confirmed": confirmed,
            "usable_exact_stream_evidence": usable,
            "first_post_target_ms": confirmations[0][1] if confirmations else None,
        }
    return out


def horizon_bucket(minutes: float) -> str:
    for edge in (15, 30, 60, 120, 240, 360, 480):
        if minutes <= edge:
            return f"le_{edge}m"
    return "gt_480m"


def collect_forecasts(simple_path: Path, mature_path: Path, custom_path: Path, settlement_ms: int) -> list[dict]:
    rows = []
    for snap in load_jsonl(simple_path):
        if snap.get("freeze_type") != "funding_rate_forecast_v0_1":
            continue
        for item in snap.get("rows") or []:
            try:
                if int(item.get("next_funding_ms") or 0) != int(settlement_ms):
                    continue
                observed_ms = int(item["observed_ms"])
                snap_frozen_ms = int(snap.get("frozen_ms") or parse_iso_ms(snap.get("frozen_utc")) or observed_ms)
                minutes = (settlement_ms - snap_frozen_ms) / 60_000.0
                if minutes <= 0:
                    continue
                rows.append({
                    "epistemic_mode": "unknown_future_forecast",
                    "source": "simple_displayed",
                    "model": "displayed_carry",
                    "symbol": base_symbol(item["symbol"]),
                    "forecast_bp": float(item["rate"]) * 10_000.0,
                    "frozen_ms": snap_frozen_ms,
                    "frozen_utc": iso_ms(snap_frozen_ms),
                    "underlying_observed_ms": observed_ms,
                    "minutes_before_settlement": minutes,
                    "horizon_bucket": horizon_bucket(minutes),
                    "status": "frozen",
                    "executable_eligible": False,
                })
            except (KeyError, TypeError, ValueError):
                continue
    for freeze in load_jsonl(mature_path):
        if freeze.get("event_type") != "binance_impact_funding_forecast_freeze":
            continue
        cutoff_ms = int(freeze.get("cutoff_ms") or 0)
        minutes = (settlement_ms - cutoff_ms) / 60_000.0
        if minutes < 0:
            continue
        for symbol, item in (freeze.get("symbols") or {}).items():
            try:
                if int(item.get("next_funding_ms") or 0) != int(settlement_ms):
                    continue
                for model, value in (item.get("forecasts_bps") or {}).items():
                    if value is None:
                        continue
                    rows.append({
                        "epistemic_mode": "unknown_future_forecast",
                        "source": "mature_impact",
                        "model": str(model),
                        "symbol": base_symbol(symbol),
                        "forecast_bp": float(value),
                        "frozen_ms": cutoff_ms,
                        "frozen_utc": freeze.get("cutoff_utc"),
                        "minutes_before_settlement": minutes,
                        "horizon_bucket": horizon_bucket(minutes),
                        "status": "frozen",
                        "coverage_class": "degraded_missing_precapture" if float(item.get("missing_capture_weight_fraction") or 0.0) > 0.001 else "interval_files_complete",
                        "executable_eligible": False,
                    })
            except (TypeError, ValueError):
                continue
    for item in load_jsonl(custom_path):
        if item.get("event_type") != "impact_premium_funding_forecast_v0_1" or int(item.get("boundary_ms") or 0) != int(settlement_ms):
            continue
        try:
            minutes = float(item.get("actual_horizon_minutes") or item.get("target_horizon_minutes"))
            rows.append({
                "epistemic_mode": "unknown_future_forecast",
                "source": "custom_minute_impact",
                "model": str(item["model"]),
                "symbol": base_symbol(item["symbol"]),
                "forecast_bp": float(item["prediction_bp"]),
                "frozen_ms": int(item["frozen_ms"]),
                "frozen_utc": item.get("frozen_utc"),
                "minutes_before_settlement": minutes,
                "horizon_bucket": horizon_bucket(minutes),
                "status": item.get("status"),
                "coverage_ratio": item.get("coverage_ratio"),
                "executable_eligible": bool(item.get("executable_eligible")),
            })
        except (KeyError, TypeError, ValueError):
            continue
    return rows


def summarize(rows: list[dict], actuals: dict[str, dict]) -> dict:
    scored = []
    for row in rows:
        actual = actuals.get(row["symbol"])
        if not actual or not actual.get("usable_exact_stream_evidence"):
            continue
        error = float(row["forecast_bp"]) - float(actual["actual_bp"])
        scored.append({**row, "actual_bp": actual["actual_bp"], "error_bp": error, "abs_error_bp": abs(error), "sq_error_bp": error * error})
    groups = defaultdict(list)
    for row in scored:
        groups[(row["source"], row["model"], row["horizon_bucket"], row.get("coverage_class") or row.get("status") or "unknown")].append(row)
    metrics = []
    for (source, model, bucket, cohort), items in groups.items():
        n = len(items)
        mae = sum(x["abs_error_bp"] for x in items) / n
        rmse = math.sqrt(sum(x["sq_error_bp"] for x in items) / n)
        bias = sum(x["error_bp"] for x in items) / n
        nonzero = [x for x in items if abs(x["actual_bp"]) >= 0.5]
        sign_hits = sum(1 for x in nonzero if x["forecast_bp"] * x["actual_bp"] > 0 or (x["forecast_bp"] == 0 and x["actual_bp"] == 0))
        metrics.append({
            "source": source,
            "model": model,
            "horizon_bucket": bucket,
            "cohort": cohort,
            "n": n,
            "mae_bp": mae,
            "rmse_bp": rmse,
            "bias_bp": bias,
            "nonzero_actual_n": len(nonzero),
            "sign_accuracy_nonzero": sign_hits / len(nonzero) if nonzero else None,
        })
    large_events = sorted((x for x in scored if abs(x["actual_bp"]) >= 2.0), key=lambda x: (x["symbol"], x["minutes_before_settlement"], x["source"], x["model"]))
    return {
        "event_type": "funding_forecast_crosscheck_evaluation_v0_1",
        "research_only": True,
        "live_trading_authorized": False,
        "overlapping_observation_note": "rows include repeated overlapping freezes and are forecast observations, not independent statistical samples",
        "actual_evidence_note": "actuals are final pre-boundary markPrice stream rates targeting the settlement; they are immediate stream evidence, with independent archive reconstruction still preferred when available",
        "scored_rows": len(scored),
        "metrics": sorted(metrics, key=lambda x: (x["horizon_bucket"], x["source"], x["mae_bp"], x["model"])),
        "large_nonzero_event_rows": large_events,
        "scored_detail_rows": scored,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--settlement-ms", type=int, required=True)
    parser.add_argument("--simple-path", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/funding_rate_forecast_freeze.jsonl"))
    parser.add_argument("--mature-path", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_impact_funding_forecast_freeze.jsonl"))
    parser.add_argument("--custom-path", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/impact_premium_funding_forecast_freeze.jsonl"))
    parser.add_argument("--mark-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_stream"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    mark_paths = hourly_mark_paths(args.mark_dir, args.settlement_ms)
    actuals = extract_actuals(mark_paths, args.settlement_ms)
    rows = collect_forecasts(args.simple_path, args.mature_path, args.custom_path, args.settlement_ms)
    result = summarize(rows, actuals)
    result["settlement_ms"] = args.settlement_ms
    result["settlement_utc"] = iso_ms(args.settlement_ms)
    result["mark_paths"] = [str(x) for x in mark_paths]
    result["actuals"] = actuals
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise ValueError("refusing to overwrite existing evaluation artifact")
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"scored_rows": result["scored_rows"], "actual_symbols": len(actuals), "out": str(args.out)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
