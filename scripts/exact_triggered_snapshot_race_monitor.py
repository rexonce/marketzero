"""Freeze paper snapshot-race entries when exact multiplier precommitments appear."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.binance_spot_execution_recorder import normalize_bstock_base
from scripts.evaluate_bstock_snapshot_race_forward import special_funding_settlement_ms
from scripts.freeze_bstock_snapshot_race_entry import (
    hourly_paths,
    is_spot_depth_row,
    parse_ms,
    read_rows,
    freeze_entry,
)

LEVERAGED_SYMBOLS = {
    "INTW", "KORU", "MUU", "MVLL", "SKDD", "SKUU", "SNXX",
    "SOXL", "SOXS", "SQQQ", "TMF", "TQQQ", "UVXY",
}
FIXED_ROUNDTRIP_FEE_BP = 28.0
SAFETY_MARGIN_BP = 10.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_symbol(value: str) -> str:
    base, _token = normalize_bstock_base(str(value))
    return base


def exact_increment_bp(row: dict) -> float | None:
    try:
        old = float(row.get("old_multiplier"))
        new = float(row.get("new_multiplier"))
    except (TypeError, ValueError):
        return None
    if old <= 0.0 or new <= old:
        return None
    return (new / old - 1.0) * 10_000.0


def seen_keys(path: Path) -> set[tuple[str, int]]:
    out = set()
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        event = row.get("trigger_event") or row
        tx = event.get("transaction_hash")
        if tx:
            out.add((str(tx), int(event.get("log_index") or 0)))
    return out


def load_causal_rows(spot_dir: Path, futures_dir: Path, symbol: str, decision_ms: int) -> tuple[list[dict], list[dict]]:
    spot_paths = sorted({
        path
        for prefix in ("binance_spot_race_stream", "binance_spot_execution_stream")
        for path in hourly_paths(spot_dir, prefix, decision_ms)
    })
    futures_paths = hourly_paths(futures_dir, "binance_execution_stream", decision_ms)
    spot_rows = read_rows(
        spot_paths,
        tail_bytes=None,
        keep=lambda row: row.get("symbol") == symbol and is_spot_depth_row(row),
    )
    futures_rows = read_rows(
        futures_paths,
        tail_bytes=None,
        keep=lambda row: row.get("symbol") == f"{symbol}USDT" and row.get("event") == "depthUpdate",
    )
    return spot_rows, futures_rows


def edge_metrics(row: dict, exact_bp: float) -> dict:
    entry = row.get("entry") or {}
    spot_cost = float(entry.get("spot_entry_cost_bp_vs_mid") or 0.0)
    perp_cost = float(entry.get("perp_entry_cost_bp_vs_mid") or 0.0)
    visible_roundtrip_cost = 2.0 * (spot_cost + perp_cost)
    spot_perp_basis = float(entry.get("spot_perp_mid_basis_bp") or 0.0)
    basis_discount_cost = max(0.0, spot_perp_basis)
    expected = exact_bp - FIXED_ROUNDTRIP_FEE_BP - SAFETY_MARGIN_BP - visible_roundtrip_cost - basis_discount_cost
    return {
        "visible_entry_cost_bp_one_way": spot_cost + perp_cost,
        "modeled_roundtrip_visible_cost_bp": visible_roundtrip_cost,
        "basis_discount_cost_bp": basis_discount_cost,
        "fixed_roundtrip_fee_bp": FIXED_ROUNDTRIP_FEE_BP,
        "safety_margin_bp": SAFETY_MARGIN_BP,
        "expected_net_edge_bp": expected,
    }


def rehash_trigger_row(row: dict) -> dict:
    inner_hash = row.pop("freeze_sha256", None)
    if inner_hash:
        row["entry_freeze_sha256"] = inner_hash
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"))
    row["freeze_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return row


def trigger_row(event: dict, spot_dir: Path, futures_dir: Path, notional_usd: float, min_edge_bp: float, now_ms: int) -> dict | None:
    symbol = canonical_symbol(str(event.get("symbol") or ""))
    if symbol not in LEVERAGED_SYMBOLS:
        return None
    exact_bp = exact_increment_bp(event)
    if exact_bp is None:
        return None
    effective_ms = int(float(event["effective_at_unix"]) * 1000)
    snapshot_ms = special_funding_settlement_ms(effective_ms)
    entry_cutoff_ms = min(snapshot_ms, effective_ms)
    base = {
        "trigger_policy_name": "exact_precommitment_snapshot_race_v0_1",
        "trigger_event": event,
        "exact_pending_increment_bp": exact_bp,
        "trigger_detected_utc": datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc).isoformat(),
        "trigger_effective_at_utc": event.get("effective_at_utc"),
        "snapshot_cutoff_utc": datetime.fromtimestamp(snapshot_ms / 1000, tz=timezone.utc).isoformat(),
        "entry_cutoff_utc": datetime.fromtimestamp(entry_cutoff_ms / 1000, tz=timezone.utc).isoformat(),
        "lead_seconds_remaining_at_detection": (effective_ms - now_ms) / 1000.0,
        "quote_selection_cutoff_utc": datetime.fromtimestamp((now_ms - 1) / 1000, tz=timezone.utc).isoformat(),
    }
    if now_ms >= entry_cutoff_ms:
        passed = "snapshot" if snapshot_ms <= effective_ms else "activation"
        row = {
            "freeze_type": "bstock_snapshot_race_entry_v1",
            "research_only": True,
            "live_trading_authorized": False,
            "symbol": symbol,
            "status": f"exact_trigger_no_entry_{passed}_already_passed",
            "decision": "cash",
            "snapshot_utc": datetime.fromtimestamp(snapshot_ms / 1000, tz=timezone.utc).isoformat(),
            "decision_utc": datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc).isoformat(),
            **base,
        }
        return rehash_trigger_row(row)
    spot_rows, futures_rows = load_causal_rows(spot_dir, futures_dir, symbol, now_ms)
    row = freeze_entry(spot_rows, futures_rows, symbol, snapshot_ms, now_ms, exact_bp, notional_usd, quote_cutoff_ms=now_ms - 1)
    row.update(base)
    if row.get("status") == "frozen_entry":
        metrics = edge_metrics(row, exact_bp)
        row.update(metrics)
        if float(metrics["expected_net_edge_bp"]) < float(min_edge_bp):
            row["status"] = "exact_trigger_no_entry_nonpositive_edge"
            row["decision"] = "cash"
        else:
            row["decision"] = "paper_enter"
    else:
        row["decision"] = "cash"
    return rehash_trigger_row(row)


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--precommitment-path", type=Path, required=True)
    parser.add_argument("--spot-race-dir", type=Path, required=True)
    parser.add_argument("--futures-depth-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--notional-usd", type=float, default=1000.0)
    parser.add_argument("--min-edge-bp", type=float, default=0.0)
    parser.add_argument("--interval-secs", type=float, default=2.0)
    parser.add_argument("--since-utc")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    since_ms = parse_ms(args.since_utc) if args.since_utc else int(time.time() * 1000)
    seen = seen_keys(args.out)
    while True:
        rows = []
        if args.precommitment_path.exists():
            for line in args.precommitment_path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("event_type") == "bstock_multiplier_exact_precommitment":
                    rows.append(row)
        for event in rows:
            key = (str(event.get("transaction_hash")), int(event.get("log_index") or 0))
            if key in seen:
                continue
            try:
                captured_ms = parse_ms(event.get("captured_utc"))
                effective_ms = int(float(event.get("effective_at_unix")) * 1000)
            except (TypeError, ValueError):
                continue
            if captured_ms < since_ms and effective_ms < since_ms:
                continue
            now_ms = int(time.time() * 1000)
            out = trigger_row(event, args.spot_race_dir, args.futures_depth_dir, args.notional_usd, args.min_edge_bp, now_ms)
            if out is not None:
                append_row(args.out, out)
                print(json.dumps({"symbol": out.get("symbol"), "status": out.get("status"), "edge": out.get("expected_net_edge_bp")}), flush=True)
            seen.add(key)
        if args.once:
            return 0
        time.sleep(max(0.2, float(args.interval_secs)))


if __name__ == "__main__":
    sys.exit(main())
