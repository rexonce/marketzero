"""Freeze paper snapshot-race entries when exact multiplier precommitments appear."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.binance_spot_execution_recorder import normalize_bstock_base
from scripts.evaluate_bstock_snapshot_race_forward import special_funding_settlement_ms
from scripts.freeze_bstock_snapshot_race_entry import (
    hourly_paths,
    is_spot_depth_row,
    parse_ms,
    read_rows,
    latest_before,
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


def edge_metrics(row: dict, exact_bp: float, regular_funding_rate_bp: float = 0.0) -> dict:
    entry = row.get("entry") or {}
    spot_cost = float(entry.get("spot_entry_cost_bp_vs_mid") or 0.0)
    perp_cost = float(entry.get("perp_entry_cost_bp_vs_mid") or 0.0)
    visible_roundtrip_cost = 2.0 * (spot_cost + perp_cost)
    spot_perp_basis = float(entry.get("spot_perp_mid_basis_bp") or 0.0)
    basis_discount_cost = max(0.0, spot_perp_basis)
    try:
        funding_notional_ratio = float(entry.get("perp_short", {}).get("filled_notional_usd")) / float(entry.get("spot_buy", {}).get("filled_notional_usd"))
    except (TypeError, ValueError, ZeroDivisionError):
        funding_notional_ratio = 1.0
    regular_funding_edge_bp = float(regular_funding_rate_bp) * funding_notional_ratio
    expected = exact_bp - FIXED_ROUNDTRIP_FEE_BP - SAFETY_MARGIN_BP - visible_roundtrip_cost - basis_discount_cost + regular_funding_edge_bp
    return {
        "visible_entry_cost_bp_one_way": spot_cost + perp_cost,
        "modeled_roundtrip_visible_cost_bp": visible_roundtrip_cost,
        "basis_discount_cost_bp": basis_discount_cost,
        "fixed_roundtrip_fee_bp": FIXED_ROUNDTRIP_FEE_BP,
        "safety_margin_bp": SAFETY_MARGIN_BP,
        "regular_funding_rate_bp": float(regular_funding_rate_bp),
        "regular_funding_notional_ratio": funding_notional_ratio,
        "regular_funding_edge_bp": regular_funding_edge_bp,
        "expected_net_edge_bp": expected,
    }


def regular_funding_boundaries(start_ms: int, end_ms: int) -> list[int]:
    start = datetime.fromtimestamp(int(start_ms) / 1000.0, tz=timezone.utc)
    day = start.replace(hour=0, minute=0, second=0, microsecond=0)
    out = []
    for days in range(3):
        for hour in (0, 8, 16):
            boundary = day + timedelta(days=days, hours=hour)
            boundary_ms = int(boundary.timestamp() * 1000.0)
            if int(start_ms) < boundary_ms <= int(end_ms):
                out.append(boundary_ms)
    return sorted(set(out))


def load_latest_mark_row(mark_dir: Path | None, symbol: str, decision_ms: int) -> dict | None:
    if mark_dir is None:
        return None
    paths = hourly_paths(mark_dir, "binance_execution_stream", decision_ms)
    rows = read_rows(
        paths,
        tail_bytes=131_072,
        keep=lambda row: row.get("symbol") == f"{symbol}USDT" and row.get("event") == "markPriceUpdate",
    )
    return latest_before(rows, lambda row: True, decision_ms, max_age_ms=10_000)


def regular_funding_evidence(mark_row: dict | None, decision_ms: int, final_exit_ms: int) -> tuple[float, dict, str | None]:
    boundaries = regular_funding_boundaries(decision_ms, final_exit_ms)
    if not boundaries:
        return 0.0, {"regular_funding_settlement_ms": None, "regular_funding_treatment": "no_regular_funding_settlement_crossed"}, None
    if len(boundaries) > 1:
        return 0.0, {"regular_funding_settlement_ms": boundaries}, "multiple_regular_funding_settlements_require_forecast"
    boundary_ms = boundaries[0]
    if mark_row is None:
        return 0.0, {"regular_funding_settlement_ms": boundary_ms}, "missing_causal_regular_funding_rate"
    data = mark_row.get("data") or {}
    try:
        rate = float(data.get("r"))
        next_funding_ms = int(data.get("T"))
    except (TypeError, ValueError):
        return 0.0, {"regular_funding_settlement_ms": boundary_ms}, "invalid_causal_regular_funding_rate"
    detail = {
        "regular_funding_settlement_ms": boundary_ms,
        "regular_funding_rate": rate,
        "regular_funding_rate_recv_ms": mark_row.get("recv_ms") or (float(mark_row.get("recv_unix")) * 1000.0 if mark_row.get("recv_unix") is not None else None),
        "regular_funding_next_ms": next_funding_ms,
        "regular_funding_treatment": "signed_short_perp_cashflow_positive_rate_is_income",
    }
    if next_funding_ms != boundary_ms:
        return 0.0, detail, "regular_funding_rate_timestamp_mismatch"
    # Binance positive funding is paid by longs to shorts, so a positive rate
    # is positive edge for the short-perp leg.
    return rate * 10_000.0, detail, None


def rehash_trigger_row(row: dict) -> dict:
    inner_hash = row.pop("freeze_sha256", None)
    if inner_hash:
        row["entry_freeze_sha256"] = inner_hash
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"))
    row["freeze_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return row


def trigger_row(event: dict, spot_dir: Path, futures_dir: Path, notional_usd: float, min_edge_bp: float, now_ms: int, mark_dir: Path | None = None) -> dict | None:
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
    final_exit_ms = snapshot_ms + 120_000
    mark_row = load_latest_mark_row(mark_dir, symbol, now_ms)
    funding_edge_bp, funding_detail, funding_error = regular_funding_evidence(mark_row, now_ms, final_exit_ms)
    row.update(funding_detail)
    if row.get("status") == "frozen_entry" and funding_error:
        row["status"] = f"exact_trigger_no_entry_{funding_error}"
        row["decision"] = "cash"
    elif row.get("status") == "frozen_entry":
        metrics = edge_metrics(row, exact_bp, funding_edge_bp)
        row.update(metrics)
        if float(metrics["expected_net_edge_bp"]) < float(min_edge_bp):
            row["status"] = "exact_trigger_no_entry_nonpositive_edge"
            row["decision"] = "cash"
        else:
            row["decision"] = "paper_enter"
    else:
        row["decision"] = "cash"
    return rehash_trigger_row(row)


def filter_reorged_events(rows: list[dict]) -> list[dict]:
    removed = set()
    for row in rows:
        if row.get("event_type") == "bstock_multiplier_exact_precommitment_removed" and row.get("transaction_hash"):
            removed.add((str(row.get("transaction_hash")), int(row.get("log_index") or 0)))
    return [
        row for row in rows
        if row.get("event_type") == "bstock_multiplier_exact_precommitment"
        and (str(row.get("transaction_hash")), int(row.get("log_index") or 0)) not in removed
    ]


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--precommitment-path", type=Path, required=True)
    parser.add_argument("--spot-race-dir", type=Path, required=True)
    parser.add_argument("--futures-depth-dir", type=Path, required=True)
    parser.add_argument("--futures-mark-dir", type=Path)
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
                rows.append(row)
        for event in filter_reorged_events(rows):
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
            out = trigger_row(event, args.spot_race_dir, args.futures_depth_dir, args.notional_usd, args.min_edge_bp, now_ms, args.futures_mark_dir)
            if out is not None:
                append_row(args.out, out)
                print(json.dumps({"symbol": out.get("symbol"), "status": out.get("status"), "edge": out.get("expected_net_edge_bp")}), flush=True)
            seen.add(key)
        if args.once:
            return 0
        time.sleep(max(0.2, float(args.interval_secs)))


if __name__ == "__main__":
    sys.exit(main())
