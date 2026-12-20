"""Reconstruct post-record cohort bounds for public bStock holders.

Research only. Positive-net reconstruction gives a lower bound on post-record
units still held; gross inflow gives an upper bound. Fungible intra-wallet cost
basis is not public, so the interval is the honest causal output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ZERO = "0x0000000000000000000000000000000000000000"


def parse_time(value: str) -> int:
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000)


def utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat().replace("+00:00", "Z")


def read_jsonl(path: Path) -> list[dict]:
    if not path or not Path(path).exists():
        return []
    rows = []
    with Path(path).open(errors="ignore") as handle:
        for line in handle:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def transfer_time_ms(row: dict) -> int | None:
    if row.get("block_timestamp_unix") is not None:
        return int(float(row["block_timestamp_unix"]) * 1000)
    if row.get("block_timestamp_utc"):
        return parse_time(row["block_timestamp_utc"])
    return None


def dedupe_transfers(paths: list[Path], symbol: str) -> tuple[list[dict], int]:
    rows = []
    for path in paths:
        rows.extend(read_jsonl(path))
    best = {}
    token = (symbol + "B").upper()
    for row in rows:
        if row.get("event_type") not in (None, "bstock_transfer"):
            continue
        if row.get("symbol") and str(row["symbol"]).upper() not in (symbol.upper(), token):
            continue
        key = (row.get("transaction_hash"), row.get("log_index"), row.get("block_number"), row.get("from"), row.get("to"), row.get("amount_raw_units"))
        if row.get("amount_raw_units") is None or not row.get("from") or not row.get("to"):
            continue
        current = best.get(key)
        if current is None or (transfer_time_ms(current) is None and transfer_time_ms(row) is not None):
            best[key] = row
    out = list(best.values())
    timed = [row for row in out if transfer_time_ms(row) is not None]
    untimed_count = len(out) - len(timed)
    return sorted(timed, key=lambda row: (transfer_time_ms(row), int(row.get("log_index") or 0))), untimed_count


def latest_holder_snapshot(path: Path, before_ms: int | None = None) -> dict | None:
    rows = read_jsonl(path)
    valid = []
    for row in rows:
        if not row.get("holders"):
            continue
        captured = int(row.get("captured_ms") or 0)
        if before_ms is not None and captured > before_ms:
            continue
        valid.append((captured, row))
    return max(valid, default=(0, None), key=lambda item: item[0])[1]


def parse_labeled(items: list[str]) -> dict[str, str]:
    labels = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"labeled address must be label=address: {item}")
        label, address = item.split("=", 1)
        labels[address.lower()] = label
    labels[ZERO] = "zero"
    return labels


def reconstruct_cohorts(transfers: list[dict], holders: list[dict], labels: dict[str, str], record_ms: int) -> dict:
    gross_in = defaultdict(float)
    gross_out = defaultdict(float)
    net = defaultdict(float)
    migration_in = defaultdict(float)
    first_in = {}
    for row in transfers:
        row_ms = transfer_time_ms(row)
        if row_ms is None or row_ms < int(record_ms):
            continue
        try:
            amount = float(row["amount_raw_units"])
        except (TypeError, ValueError):
            continue
        source = str(row["from"]).lower()
        target = str(row["to"]).lower()
        kind = row.get("transfer_type") or ("mint" if source == ZERO else "burn" if target == ZERO else "transfer")
        if kind == "transfer":
            net[source] -= amount
            net[target] += amount
            gross_out[source] += amount
            gross_in[target] += amount
            if source in labels and labels[source] not in ("zero",) and target not in labels:
                migration_in[target] += amount
        elif kind == "mint":
            net[target] += amount
            gross_in[target] += amount
        elif kind == "burn":
            net[source] -= amount
            gross_out[source] += amount
        if target not in labels and target not in first_in and gross_in[target] > 0:
            first_in[target] = {"utc": utc(row_ms), "amount_raw_units": amount, "from_label": labels.get(source, "unlabeled"), "transfer_type": kind}

    holder_rows = []
    total_unlabeled = 0.0
    lower_total = 0.0
    upper_total = 0.0
    migration_total = 0.0
    for holder in holders:
        address = str(holder.get("address", "")).lower()
        try:
            balance = float(holder.get("raw_balance"))
        except (TypeError, ValueError):
            continue
        if address in labels:
            continue
        lower = min(balance, max(0.0, net[address]))
        upper = min(balance, gross_in[address])
        migration = min(balance, migration_in[address])
        total_unlabeled += balance
        lower_total += lower
        upper_total += upper
        migration_total += migration
        holder_rows.append({
            "address": address,
            "raw_balance": balance,
            "postrecord_net_raw_units": net[address],
            "postrecord_gross_inflow_raw_units": gross_in[address],
            "postrecord_gross_outflow_raw_units": gross_out[address],
            "postrecord_retained_lower_bound_raw_units": lower,
            "postrecord_retained_upper_bound_raw_units": upper,
            "labeled_migration_inflow_raw_units": migration_in[address],
            "first_postrecord_inflow": first_in.get(address),
        })
    holder_rows.sort(key=lambda row: row["raw_balance"], reverse=True)
    return {
        "record_utc": utc(record_ms),
        "unlabeled_holder_count": len(holder_rows),
        "current_unlabeled_raw_units": total_unlabeled,
        "postrecord_retained_lower_bound_raw_units": lower_total,
        "postrecord_retained_upper_bound_raw_units": upper_total,
        "labeled_to_unlabeled_migration_upper_bound_raw_units": migration_total,
        "holders": holder_rows,
        "interpretation": "lower bound assumes post-record outflows consume post-record inventory first; upper bound assumes they consume pre-record inventory first. The true cohort quantity is not publicly observable for fungible balances.",
    }


def analyze(symbol: str, transfer_paths: list[Path], holder_path: Path, labels: dict[str, str], record_ms: int, before_ms: int | None = None, transfer_coverage_start_ms: int | None = None) -> dict:
    snapshot = latest_holder_snapshot(holder_path, before_ms)
    transfers, untimed_count = dedupe_transfers(transfer_paths, symbol)
    snapshot_ms = int((snapshot or {}).get("captured_ms") or 0) or None
    if snapshot_ms is not None:
        # The balance sheet and flow ledger must end at the same state. Never
        # compare a snapshot with transfers that had not yet occurred.
        transfers = [row for row in transfers if transfer_time_ms(row) <= snapshot_ms]
    elif before_ms is not None:
        transfers = [row for row in transfers if transfer_time_ms(row) <= before_ms]

    coverage_reasons = []
    if snapshot is None:
        coverage_reasons.append("no_holder_snapshot_before_cutoff")
    if transfer_coverage_start_ms is None or int(transfer_coverage_start_ms) > int(record_ms):
        coverage_reasons.append("transfer_coverage_start_not_at_or_before_record")
    if untimed_count:
        coverage_reasons.append("untimed_transfers_excluded")
    coverage_complete = not coverage_reasons

    cohorts = reconstruct_cohorts(transfers, (snapshot or {}).get("holders", []), labels, record_ms) if snapshot is not None else {
        "record_utc": utc(record_ms),
        "unlabeled_holder_count": 0,
        "current_unlabeled_raw_units": None,
        "postrecord_retained_lower_bound_raw_units": None,
        "postrecord_retained_upper_bound_raw_units": None,
        "labeled_to_unlabeled_migration_upper_bound_raw_units": None,
        "holders": [],
        "interpretation": "no holder snapshot is available at or before the requested cutoff",
    }
    if not coverage_complete:
        # Flow rows remain diagnostic, but cohort bounds are not meaningful when
        # part of the post-record ledger may be missing.
        cohorts["postrecord_retained_lower_bound_raw_units"] = None
        cohorts["postrecord_retained_upper_bound_raw_units"] = None
        cohorts["labeled_to_unlabeled_migration_upper_bound_raw_units"] = None
        for holder in cohorts.get("holders", []):
            holder["postrecord_retained_lower_bound_raw_units"] = None
            holder["postrecord_retained_upper_bound_raw_units"] = None

    payload = {
        "event_type": "bstock_postrecord_cohort_analysis",
        "research_only": True,
        "live_trading_authorized": False,
        "symbol": symbol.upper(),
        "requested_before_utc": utc(before_ms) if before_ms is not None else None,
        "analysis_asof_utc": utc(snapshot_ms) if snapshot_ms is not None else None,
        "holder_snapshot_utc": (snapshot or {}).get("captured_utc"),
        "holder_snapshot_stale_for_requested_cutoff": bool(before_ms is not None and snapshot_ms is not None and snapshot_ms < before_ms),
        "transfer_rows": len(transfers),
        "untimed_transfer_rows_excluded": int(untimed_count),
        "transfer_coverage_start_utc": utc(transfer_coverage_start_ms) if transfer_coverage_start_ms is not None else None,
        "cohort_bounds_valid": bool(coverage_complete),
        "coverage_status": "complete" if coverage_complete else "incomplete:" + ",".join(coverage_reasons),
        **cohorts,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    payload["sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
    return payload


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--transfer-path", type=Path, action="append", required=True)
    parser.add_argument("--holder-path", type=Path, required=True)
    parser.add_argument("--record-utc", required=True)
    parser.add_argument("--before-utc", default=None)
    parser.add_argument("--transfer-coverage-start-utc", default=None, help="proven start of complete transfer scan; required for valid cohort bounds")
    parser.add_argument("--address", action="append", default=[], help="label=address; repeatable")
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    result = analyze(
        args.symbol,
        args.transfer_path,
        args.holder_path,
        parse_labeled(args.address),
        parse_time(args.record_utc),
        parse_time(args.before_utc) if args.before_utc else None,
        parse_time(args.transfer_coverage_start_utc) if args.transfer_coverage_start_utc else None,
    )
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a") as handle:
            handle.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
