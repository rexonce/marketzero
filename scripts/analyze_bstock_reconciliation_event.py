"""Evaluate a frozen bStock reconciliation-burn forecast from live capture artifacts."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_ms(value: str) -> int:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def nearest_before(rows: list[dict], target_ms: int, min_captured_ms: int | None = None) -> dict | None:
    candidates = []
    for row in rows:
        try:
            ms = int(row.get("captured_ms") or parse_ms(row["captured_utc"]))
        except (KeyError, TypeError, ValueError):
            continue
        if ms <= target_ms and (min_captured_ms is None or ms >= int(min_captured_ms)):
            candidates.append((ms, row))
    if not candidates:
        return None
    ms, row = max(candidates, key=lambda item: item[0])
    return {**row, "distance_to_target_ms": target_ms - ms}


def burn_rows(transfers: list[dict], symbol: str, start_ms: int, end_ms: int) -> list[dict]:
    out = []
    for row in transfers:
        if row.get("event_type") != "bstock_transfer" or str(row.get("symbol") or "").upper() != symbol.upper():
            continue
        if row.get("transfer_type") != "burn":
            continue
        try:
            ms = int(row["block_timestamp_unix"]) * 1000
        except (KeyError, TypeError, ValueError):
            continue
        if start_ms <= ms <= end_ms:
            out.append(row)
    return sorted(out, key=lambda row: (int(row["block_timestamp_unix"]), int(row.get("log_index") or 0)))


def heartbeat_coverage(rows: list[dict], start_ms: int, end_ms: int, max_gap_ms: int = 120_000) -> dict:
    times = sorted(
        int(row.get("captured_ms") or parse_ms(row["captured_utc"]))
        for row in rows
        if row.get("event_type") == "bstock_transfer_scan_heartbeat" and (row.get("captured_ms") or row.get("captured_utc"))
    )
    before_start = [value for value in times if value <= start_ms]
    after_end = [value for value in times if value >= end_ms]
    anchor_start = max(before_start) if before_start else None
    anchor_end = min(after_end) if after_end else None
    relevant = [value for value in times if (anchor_start is not None and value >= anchor_start) and (anchor_end is not None and value <= anchor_end)]
    out = {
        "heartbeat_count": len(relevant),
        "first_heartbeat_utc": iso_ms(relevant[0]) if relevant else None,
        "last_heartbeat_utc": iso_ms(relevant[-1]) if relevant else None,
        "max_heartbeat_gap_ms": None,
        "complete": False,
    }
    if not times:
        out["incomplete_reason"] = "no_transfer_scan_heartbeats"
        return out
    gaps = [b - a for a, b in zip(relevant, relevant[1:])]
    max_gap = max(gaps, default=0)
    out["max_heartbeat_gap_ms"] = max_gap
    if anchor_start is None:
        out["incomplete_reason"] = "first_heartbeat_after_burn_window_start"
    elif anchor_end is None:
        out["incomplete_reason"] = "last_heartbeat_before_burn_window_end"
    elif max_gap > max_gap_ms:
        out["incomplete_reason"] = "heartbeat_gap_exceeds_coverage_threshold"
    else:
        out["complete"] = True
    return out


def undated_burn_rows(rows: list[dict], symbol: str, start_ms: int) -> list[dict]:
    out = []
    for row in rows:
        if row.get("event_type") != "bstock_transfer" or str(row.get("symbol") or "").upper() != symbol.upper():
            continue
        if row.get("transfer_type") != "burn":
            continue
        try:
            int(row["block_timestamp_unix"])
            continue
        except (KeyError, TypeError, ValueError):
            pass
        try:
            captured_ms = int(row.get("captured_ms") or parse_ms(row["captured_utc"]))
        except (KeyError, TypeError, ValueError):
            captured_ms = None
        if captured_ms is not None and captured_ms < start_ms:
            continue
        out.append(row)
    return out


def labeled_raw_balances(row: dict | None) -> dict[str, float]:
    if not row:
        return {}
    out = {}
    for label, value in (row.get("labeled_balances") or {}).items():
        try:
            out[str(label)] = float((value or {}).get("raw_balance") or 0.0)
        except (TypeError, ValueError, AttributeError):
            continue
    return out


def balance_deltas(before: dict | None, after: dict | None) -> dict:
    incomplete = {
        "complete": False,
        "incomplete_reason": "missing_before_or_after_supply_snapshot",
        "labeled_delta_raw_units": {},
        "unlabeled_delta_raw_units": None,
        "hotwallet_delta_raw_units": None,
        "custody_proxy_delta_raw_units": None,
        "operator_labeled_delta_raw_units": None,
    }
    if not before or not after:
        return incomplete
    before_labels = labeled_raw_balances(before)
    after_labels = labeled_raw_balances(after)
    labels = sorted(set(before_labels) | set(after_labels))
    missing_labels = [label for label in labels if label not in before_labels or label not in after_labels]
    labeled_delta = {}
    for label in labels:
        labeled_delta[label] = None if label in missing_labels else after_labels[label] - before_labels[label]
    before_unlabeled_raw = (before or {}).get("unlabeled_raw_units")
    after_unlabeled_raw = (after or {}).get("unlabeled_raw_units")
    unlabeled_delta = None
    if before_unlabeled_raw is not None and after_unlabeled_raw is not None:
        unlabeled_delta = float(after_unlabeled_raw) - float(before_unlabeled_raw)
    operator_labels = ("hotwallet", "minting", "redemption", "issuer_operator", "admin")
    operator_delta = None
    if all(label in labeled_delta and labeled_delta[label] is not None for label in operator_labels):
        operator_delta = sum(float(labeled_delta[label]) for label in operator_labels)
    missing_reason = None
    if missing_labels:
        missing_reason = "labeled_balance_missing_in_one_snapshot"
    elif unlabeled_delta is None:
        missing_reason = "unlabeled_balance_missing_in_one_snapshot"
    return {
        "complete": missing_reason is None,
        "incomplete_reason": missing_reason,
        "missing_labels": missing_labels,
        "labeled_delta_raw_units": labeled_delta,
        "unlabeled_delta_raw_units": unlabeled_delta,
        "hotwallet_delta_raw_units": labeled_delta.get("hotwallet"),
        "custody_proxy_delta_raw_units": labeled_delta.get("bstock_custody_proxy"),
        "operator_labeled_delta_raw_units": operator_delta,
    }


def analyze_reconciliation_event(
    symbol: str,
    freeze: dict,
    transfers: list[dict],
    supply_rows: list[dict],
    burn_start_ms: int,
    burn_end_ms: int,
    activation_ms: int,
) -> dict:
    symbol = symbol.upper()
    burns = burn_rows(transfers, symbol, burn_start_ms, burn_end_ms)
    burn_total = sum(float(row.get("amount_raw_units") or 0.0) for row in burns)
    frozen_proxy = float(freeze.get("neutralizing_burn_proxy_raw_units") or 0.0)
    record_total = float(freeze.get("record_total_supply_raw_units") or 0.0)
    latest_burn_ms = max((int(row["block_timestamp_unix"]) * 1000 for row in burns), default=None)
    supply_floor_ms = None if latest_burn_ms is None else latest_burn_ms + 1
    pre_burn = nearest_before(supply_rows, burn_start_ms)
    post_burn = nearest_before(supply_rows, burn_end_ms, supply_floor_ms)
    pre_activation = nearest_before(supply_rows, activation_ms, supply_floor_ms)
    activation_total = None if pre_activation is None else pre_activation.get("total_supply_raw_units")
    final_net_inflation = None
    if activation_total is not None and record_total > 0.0:
        final_net_inflation = float(activation_total) - record_total
    coverage = heartbeat_coverage(transfers, burn_start_ms, burn_end_ms)
    undated_burns = undated_burn_rows(transfers, symbol, burn_start_ms)
    coverage["undated_burn_event_count"] = len(undated_burns)
    if undated_burns and coverage["complete"]:
        coverage["complete"] = False
        coverage["incomplete_reason"] = "undated_burn_events_present"
    row = {
        "event_type": "bstock_reconciliation_event_analysis",
        "research_only": True,
        "live_trading_authorized": False,
        "analysis_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "freeze_type": freeze.get("event_type") or freeze.get("freeze_type"),
        "freeze_sha256": freeze.get("payload_sha256") or freeze.get("freeze_sha256"),
        "burn_window_start_utc": iso_ms(burn_start_ms),
        "burn_window_end_utc": iso_ms(burn_end_ms),
        "activation_utc": iso_ms(activation_ms),
        "burn_event_count": len(burns),
        "burn_total_raw_units": burn_total,
        "burn_total_is_complete_window_evidence": coverage["complete"],
        "transfer_capture_coverage": coverage,
        "burn_events": [
            {
                "utc": row.get("block_timestamp_utc"),
                "amount_raw_units": row.get("amount_raw_units"),
                "transaction_hash": row.get("transaction_hash"),
                "log_index": row.get("log_index"),
            }
            for row in burns
        ],
        "frozen_neutralizing_burn_proxy_raw_units": frozen_proxy or None,
        "burn_ratio_to_frozen_proxy": burn_total / frozen_proxy if frozen_proxy > 0.0 else None,
        "record_total_supply_raw_units": record_total or None,
        "pre_burn_supply": pre_burn,
        "post_burn_supply": post_burn,
        "pre_activation_supply": pre_activation,
        "preactivation_total_supply_raw_units": activation_total,
        "burn_window_balance_deltas": balance_deltas(pre_burn, post_burn),
        "preactivation_balance_deltas_vs_pre_burn": balance_deltas(pre_burn, pre_activation),
        "supply_snapshots_required_after_latest_burn_ms": latest_burn_ms,
        "activation_supply_ratio_vs_record": float(activation_total) / record_total if activation_total is not None and record_total > 0.0 else None,
        "final_net_postrecord_inflation_raw_units": final_net_inflation,
        "burn_ratio_to_final_net_inflation": burn_total / final_net_inflation if final_net_inflation and final_net_inflation > 0.0 else None,
        "interpretation_note": "continuous evidence only; interpret jointly with exact multiplier increment, cohort entitlement evidence, and transfer/conversion gates",
    }
    if not coverage["complete"]:
        row["reconciliation_observation"] = "incomplete_transfer_capture_coverage"
    elif burn_total <= 0.0:
        row["reconciliation_observation"] = "no_burn_observed_in_frozen_window"
    elif frozen_proxy > 0.0 and burn_total / frozen_proxy >= 0.8:
        row["reconciliation_observation"] = "large_burn_consistent_with_operator_reconciliation"
    elif frozen_proxy > 0.0 and burn_total / frozen_proxy >= 0.2:
        row["reconciliation_observation"] = "partial_burn_reconciliation"
    else:
        row["reconciliation_observation"] = "small_burn_or_passive_mechanical_branch"
    return row


def latest_freeze(rows: list[dict], symbol: str) -> dict:
    matches = [
        row for row in rows
        if str(row.get("symbol") or "").upper() == symbol.upper()
        and "reconciliation_burn_forecast_freeze" in str(row.get("event_type") or row.get("freeze_type") or "")
    ]
    if not matches:
        raise ValueError(f"no reconciliation burn freeze for {symbol}")
    return matches[-1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--freeze-path", type=Path, required=True)
    parser.add_argument("--transfer-path", type=Path, required=True)
    parser.add_argument("--supply-path", type=Path, required=True)
    parser.add_argument("--burn-start-utc", required=True)
    parser.add_argument("--burn-end-utc", required=True)
    parser.add_argument("--activation-utc", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    freeze = latest_freeze(read_jsonl(args.freeze_path), args.symbol)
    row = analyze_reconciliation_event(
        args.symbol,
        freeze,
        read_jsonl(args.transfer_path),
        [row for row in read_jsonl(args.supply_path) if str(row.get("symbol") or "").upper() == args.symbol.upper()],
        parse_ms(args.burn_start_utc),
        parse_ms(args.burn_end_utc),
        parse_ms(args.activation_utc),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"out": str(args.out), "burn_total_raw_units": row["burn_total_raw_units"], "observation": row["reconciliation_observation"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
