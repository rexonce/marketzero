#!/usr/bin/env python3
"""Evaluate frozen bStock snapshot-race paper entries with fixed causal exit arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.binance_spot_execution_recorder import normalize_bstock_base
from scripts.freeze_bstock_snapshot_race_entry import hourly_paths, is_spot_depth_row, latest_before, normalize_levels, parse_ms, read_rows, row_recv_ms, sweep_quantity

EXIT_OFFSETS_SECS = (1, 2, 5, 10, 20, 30, 60, 120)
NEAREST_TOLERANCE_MS = 1_800
SPOT_FEE_RATE = 0.001
PERP_TAKER_FEE_RATE = 0.0004
LEVERAGED_SPECIAL_FUNDING_EXCLUDED = {
    "INTW", "KORU", "MUU", "MVLL", "SKDD", "SKUU", "SNXX",
    "SOXL", "SOXS", "SQQQ", "TMF", "TQQQ", "UVXY",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def nearest_row(rows: list[dict], target_ms: int, tolerance_ms: int = NEAREST_TOLERANCE_MS) -> dict | None:
    best = None
    best_distance = None
    for row in rows:
        recv_ms = row_recv_ms(row)
        if recv_ms is None:
            continue
        distance = abs(recv_ms - int(target_ms))
        if distance <= int(tolerance_ms) and (best_distance is None or distance < best_distance):
            best = row
            best_distance = distance
    if best is None:
        return None
    return {**best, "distance_ms": best_distance, "recv_ms": row_recv_ms(best)}


def depth_levels(row: dict, bid_key: str, ask_key: str) -> tuple[list, list]:
    if row.get("type") == "spot_depth20":
        return row.get("bids") or [], row.get("asks") or []
    data = row.get("data") or {}
    return data.get(bid_key) or [], data.get(ask_key) or []


def filter_entry_attempts(rows: list[dict], symbol: str | None = None) -> list[dict]:
    attempts = [row for row in rows if row.get("freeze_type") == "bstock_snapshot_race_entry_v1"]
    if symbol:
        try:
            wanted, _token = normalize_bstock_base(str(symbol))
        except ValueError:
            wanted = str(symbol).upper()
        attempts = [row for row in attempts if str(row.get("symbol") or "").upper() == wanted]
    return attempts


def with_cost_amendments(rows: list[dict], attempt: dict) -> dict:
    entry = dict(attempt)
    amendments = [row for row in rows if row.get("amends_freeze_sha256") == attempt.get("freeze_sha256")]
    if amendments:
        entry["cost_policy_amendments"] = amendments
    return entry


def select_entry_freeze(rows: list[dict], symbol: str | None = None, freeze_sha256: str | None = None) -> dict:
    attempts = filter_entry_attempts(rows, symbol)
    if freeze_sha256:
        attempts = [row for row in attempts if freeze_sha256 in {row.get("freeze_sha256"), row.get("entry_freeze_sha256")}]
    if not attempts:
        if symbol or freeze_sha256:
            return {"status": "missing_requested_entry_freeze", "requested_symbol": symbol, "requested_freeze_sha256": freeze_sha256}
        return rows[-1]
    executable = [row for row in attempts if row.get("status") == "frozen_entry"]
    entry = with_cost_amendments(rows, executable[-1] if executable else attempts[-1])
    return entry


def executable_entry_freezes(rows: list[dict], symbol: str | None = None) -> list[dict]:
    attempts = filter_entry_attempts(rows, symbol)
    executable = []
    seen_identities = set()
    for row in attempts:
        if row.get("status") != "frozen_entry":
            continue
        identity = entry_identity(row) or f"unhashed-row-{len(seen_identities)}"
        if identity in seen_identities:
            continue
        seen_identities.add(identity)
        executable.append(row)
    if executable:
        return [with_cost_amendments(rows, row) for row in executable]
    if attempts:
        return [with_cost_amendments(rows, attempts[-1])]
    return []


def entry_identity(entry_freeze: dict) -> str | None:
    return entry_freeze.get("entry_freeze_sha256") or entry_freeze.get("freeze_sha256")


def special_funding_settlement_ms(snapshot_ms: int) -> int:
    snapshot = datetime.fromtimestamp(int(snapshot_ms) / 1000.0, tz=timezone.utc)
    ex_midnight_et = datetime(
        snapshot.year,
        snapshot.month,
        snapshot.day,
        tzinfo=ZoneInfo("America/New_York"),
    )
    settlement_et = ex_midnight_et - timedelta(days=1) + timedelta(hours=20)
    return int(settlement_et.astimezone(timezone.utc).timestamp() * 1000.0)


def evaluate_race(entry_freeze: dict, spot_rows: list[dict], futures_rows: list[dict], evaluation_ms: int) -> dict:
    base = {
        "event_type": "bstock_snapshot_race_forward_evaluation",
        "research_only": True,
        "live_trading_authorized": False,
        "symbol": entry_freeze.get("symbol"),
        "snapshot_utc": entry_freeze.get("snapshot_utc"),
        "entry_freeze_sha256": entry_identity(entry_freeze),
        "evaluation_utc": utc_now(),
        "no_ex_post_best_exit_selection": True,
    }
    if entry_freeze.get("status") != "frozen_entry":
        return {**base, "status": "no_entry frozen_input_fail_closed", "entry_status": entry_freeze.get("status")}
    snapshot_ms = parse_ms(str(entry_freeze["snapshot_utc"]))
    if not entry_freeze.get("decision_utc"):
        return {**base, "status": "invalid_entry_freeze_missing_decision_time"}
    decision_ms = parse_ms(str(entry_freeze["decision_utc"]))
    quantity = float(entry_freeze["entry"]["spot_buy"]["quantity"])
    entry_spot_cost = float(entry_freeze["entry"]["spot_buy"]["filled_notional_usd"])
    entry_perp_proceeds = float(entry_freeze["entry"]["perp_short"]["filled_notional_usd"])
    notional = float(entry_freeze.get("notional_usd_target") or entry_spot_cost)
    roundtrip_fees = notional * (SPOT_FEE_RATE + PERP_TAKER_FEE_RATE) * 2.0
    arms = []
    for offset in EXIT_OFFSETS_SECS:
        target_ms = snapshot_ms + int(offset) * 1000
        if target_ms > int(evaluation_ms):
            arms.append({"offset_secs": offset, "status": "not_yet_reached"})
            continue
        if target_ms <= decision_ms:
            arms.append({"offset_secs": offset, "status": "before_entry_decision"})
            continue
        spot_row = latest_before([row for row in spot_rows if is_spot_depth_row(row)], lambda row: True, target_ms, max_age_ms=NEAREST_TOLERANCE_MS)
        futures_row = latest_before([row for row in futures_rows if row.get("event") == "depthUpdate"], lambda row: True, target_ms, max_age_ms=NEAREST_TOLERANCE_MS)
        if spot_row is None or futures_row is None:
            arms.append({"offset_secs": offset, "status": "missing_causal_contemporaneous_depth", "spot_depth_found": spot_row is not None, "futures_depth_found": futures_row is not None})
            continue
        spot_bids, _ = depth_levels(spot_row, "bids", "asks")
        futures_bids, futures_asks = depth_levels(futures_row, "b", "a")
        spot_exit = sweep_quantity(normalize_levels(spot_bids), quantity, "sell_spot")
        perp_exit = sweep_quantity(normalize_levels(futures_asks), quantity, "buyback_perp")
        if not spot_exit["complete"] or not perp_exit["complete"]:
            arms.append({"offset_secs": offset, "status": "fail_closed_incomplete_visible_exit_depth", "spot_exit": spot_exit, "perp_exit": perp_exit})
            continue
        gross_pnl = spot_exit["filled_notional_usd"] - entry_spot_cost + entry_perp_proceeds - perp_exit["filled_notional_usd"]
        net_pnl = gross_pnl - roundtrip_fees
        try:
            regular_funding_rate = float(entry_freeze.get("regular_funding_rate"))
        except (TypeError, ValueError):
            regular_funding_rate = None
        if regular_funding_rate is not None:
            estimated_regular_funding_cash = regular_funding_rate * entry_perp_proceeds
            funding_edge_bp = estimated_regular_funding_cash / notional * 10_000.0
        else:
            funding_edge_bp = float(entry_freeze.get("regular_funding_edge_bp") or 0.0)
            estimated_regular_funding_cash = notional * funding_edge_bp / 10_000.0
        net_after_regular_funding = net_pnl + estimated_regular_funding_cash
        forecast_bp = float(entry_freeze.get("forecast_net_increment_bp") or 0.0)
        eligible_for_snapshot_credit = decision_ms <= snapshot_ms
        credit_full = notional * forecast_bp / 10_000.0 if eligible_for_snapshot_credit else 0.0
        canonical_base = str(entry_freeze.get("symbol") or "").upper()
        leveraged_excluded = canonical_base in LEVERAGED_SPECIAL_FUNDING_EXCLUDED
        special_funding_ms = special_funding_settlement_ms(snapshot_ms)
        exposed_to_special_funding = not leveraged_excluded and decision_ms <= special_funding_ms
        special_cost_lower = credit_full if exposed_to_special_funding else 0.0
        special_cost_upper = credit_full / 0.7 if exposed_to_special_funding else 0.0
        arms.append({
            "offset_secs": offset,
            "status": "evaluated",
            "spot_depth_distance_ms": spot_row.get("distance_ms"),
            "perp_depth_distance_ms": futures_row.get("distance_ms"),
            "spot_exit_vwap": spot_exit["vwap"],
            "perp_buyback_vwap": perp_exit["vwap"],
            "gross_race_execution_pnl_usd": gross_pnl,
            "pre_registered_roundtrip_fees_usd": roundtrip_fees,
            "net_race_execution_pnl_usd": net_pnl,
            "net_race_execution_return_bp": net_pnl / notional * 10_000.0,
            "estimated_regular_funding_edge_bp": funding_edge_bp,
            "estimated_regular_funding_cash_usd": estimated_regular_funding_cash,
            "net_execution_after_regular_funding_pnl_usd": net_after_regular_funding,
            "zero_credit_total_pnl_usd": net_after_regular_funding,
            "snapshot_credit_eligible": eligible_for_snapshot_credit,
            "full_credit_total_pnl_usd": net_after_regular_funding + credit_full,
            "special_funding_settlement_utc": datetime.fromtimestamp(special_funding_ms / 1000.0, tz=timezone.utc).isoformat(),
            "perp_special_funding_treatment": "leveraged_etf_excluded" if leveraged_excluded else ("estimated_regular_equity_short_pays_gross_dividend" if exposed_to_special_funding else "entry_after_special_funding_no_charge"),
            "estimated_perp_special_funding_cost_low_usd": special_cost_lower,
            "estimated_perp_special_funding_cost_high_usd": special_cost_upper,
            "full_credit_after_perp_special_funding_pnl_low_usd": net_after_regular_funding + credit_full - special_cost_upper,
            "full_credit_after_perp_special_funding_pnl_high_usd": net_after_regular_funding + credit_full - special_cost_lower,
            "credit_scenario_note": "zero-credit is the conservative execution control; regular funding uses the causal entry-rate estimate, while special funding bounds use forecast net credit as gross (lower) and net/0.7 as gross withholding-normalized (upper) until exact dividend composition is known",
        })
    row = {**base, "status": "evaluated", "quantity": quantity, "arms": arms}
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"))
    row["evaluation_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return row


def event_tape_paths(directory: Path, prefix: str, snapshot_ms: int) -> list[Path]:
    last_exit_ms = int(snapshot_ms) + max(EXIT_OFFSETS_SECS) * 1000
    paths = set(hourly_paths(directory, prefix, snapshot_ms, hours_back=1))
    paths.update(hourly_paths(directory, prefix, last_exit_ms, hours_back=0))
    return sorted(paths)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry-freeze", type=Path, required=True)
    parser.add_argument("--spot-race-dir", type=Path, required=True)
    parser.add_argument("--futures-depth-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--symbol")
    parser.add_argument("--freeze-sha256")
    args = parser.parse_args()
    lines = [json.loads(line) for line in args.entry_freeze.read_text().splitlines() if line.strip()]
    entry = select_entry_freeze(lines, symbol=args.symbol, freeze_sha256=args.freeze_sha256)
    if entry.get("status") == "missing_requested_entry_freeze":
        row = {
            "event_type": "bstock_snapshot_race_forward_evaluation",
            "research_only": True,
            "live_trading_authorized": False,
            "evaluation_utc": utc_now(),
            **entry,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        print(json.dumps(row, indent=2, sort_keys=True))
        return 2
    entries = [entry] if args.symbol or args.freeze_sha256 else executable_entry_freezes(lines)
    if not entries:
        entries = [entry]
    rows_out = []
    evaluation_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    for item in entries:
        snapshot_ms = parse_ms(str(item["snapshot_utc"]))
        canonical_base, _ = normalize_bstock_base(str(item["symbol"]))
        spot_paths = sorted({path for prefix in ("binance_spot_race_stream", "binance_spot_execution_stream") for path in event_tape_paths(args.spot_race_dir, prefix, snapshot_ms)})
        futures_paths = event_tape_paths(args.futures_depth_dir, "binance_execution_stream", snapshot_ms)
        spot_rows = read_rows(spot_paths, tail_bytes=None, keep=lambda row: row.get("symbol") == canonical_base and is_spot_depth_row(row))
        futures_rows = read_rows(futures_paths, tail_bytes=None, keep=lambda row: row.get("symbol") == f"{canonical_base}USDT" and row.get("event") == "depthUpdate")
        rows_out.append(evaluate_race(item, spot_rows, futures_rows, evaluation_ms))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as handle:
        for row in rows_out:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    for row in rows_out:
        print(json.dumps(row, indent=2, sort_keys=True))
    return 0 if any(row.get("status") == "evaluated" for row in rows_out) else 2


if __name__ == "__main__":
    sys.exit(main())
