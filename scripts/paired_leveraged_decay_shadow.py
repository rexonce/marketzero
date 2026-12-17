"""Research-only paired short leveraged/inverse-ETF perpetual decay shadow."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_leveraged_decay_spot_shadow import append_funding_event_archive, append_funding_scan_coverage, exact_funding_events, funding_archive_complete_through, funding_coverage_gaps, funding_event_archive_path, funding_event_scan_rows, load_funding_event_archive, merge_funding_event_maps, sweep_quantity
from scripts.freeze_leveraged_decay_spot_shadow import latest_perp_depth, perp_levels
from scripts.leveraged_decay_perp_paper import iso_ms, parse_ms, read_jsonl, sweep_notional

PAIRS = {
    "SOX": {"bull": "SOXLUSDT", "bear": "SOXSUSDT", "leverage": 3.0},
    "QQQ": {"bull": "TQQQUSDT", "bear": "SQQQUSDT", "leverage": 3.0},
    "SKH": {"bull": "SKUUUSDT", "bear": "SKDDUSDT", "leverage": 2.0},
}
PERP_TAKER_FEE_RATE = 0.0004
TARGET_NOTIONAL_PER_LEG_USD = 250.0


def build_pair_opening(name: str, spec: dict, bull_row: dict, bear_row: dict) -> dict:
    out = {"pair": name, "leverage": float(spec["leverage"]), "legs": {}}
    complete = True
    for leg, row in (("bull", bull_row), ("bear", bear_row)):
        book = perp_levels(row)
        sweep = sweep_notional(book["bids"], TARGET_NOTIONAL_PER_LEG_USD)
        complete = complete and bool(sweep["complete"])
        out["legs"][leg] = {
            "symbol": spec[leg],
            "short_quantity": -float(sweep["quantity"]),
            "entry_price": sweep["vwap"],
            "entry_fee_usd": TARGET_NOTIONAL_PER_LEG_USD * PERP_TAKER_FEE_RATE,
            "sweep": sweep,
        }
    out["status"] = "frozen" if complete else "failed_closed_incomplete_visible_depth"
    return out


def freeze(depth_dir: Path, target_ms: int) -> dict:
    openings = []
    missing = []
    for name, spec in PAIRS.items():
        bull = latest_perp_depth(depth_dir, spec["bull"], target_ms)
        bear = latest_perp_depth(depth_dir, spec["bear"], target_ms)
        if bull is None or bear is None:
            missing.append({"pair": name, "missing_bull": bull is None, "missing_bear": bear is None})
            continue
        openings.append(build_pair_opening(name, spec, bull, bear))
    row = {
        "freeze_type": "paired_leveraged_decay_shadow_v0_1",
        "research_only": True,
        "live_trading_authorized": False,
        "frozen_utc": iso_ms(target_ms),
        "target_notional_per_leg_usd": TARGET_NOTIONAL_PER_LEG_USD,
        "perp_taker_fee_rate": PERP_TAKER_FEE_RATE,
        "policy": "short equal dollar notional of bull and inverse leveraged ETF perpetuals; v0.1 measures entries/funding/liquidation before the pre-planned weekly rebalance layer",
        "openings": openings,
        "missing": missing,
    }
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"))
    row["freeze_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return row


def parse_rebalance_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event_type") == "paired_leveraged_decay_rebalance_v0_1":
                rows.append(row)
    return sorted(rows, key=lambda row: parse_ms(row.get("executed_utc")))


def active_quantities(freeze: dict, rebalances: list[dict], target_ms: int) -> dict[str, float]:
    quantities = {}
    for opening in freeze.get("openings") or []:
        if opening.get("status") != "frozen":
            continue
        for leg, payload in opening.get("legs", {}).items():
            quantities[str(payload["symbol"])] = float(payload["short_quantity"])
    for event in rebalances:
        if event.get("freeze_sha256") != freeze.get("freeze_sha256") or parse_ms(event.get("executed_utc")) > int(target_ms):
            continue
        if event.get("status") != "frozen":
            continue
        for trade in event.get("trades") or []:
            quantities[str(trade["symbol"])] = float(trade["new_quantity"])
    return quantities


def solve_rebalance_target(old_qty: float, bids: list[list[float]], asks: list[list[float]], target_notional: float = TARGET_NOTIONAL_PER_LEG_USD) -> dict:
    if not bids or not asks:
        return {"complete": False, "reason": "empty_book"}
    mid = (float(bids[0][0]) + float(asks[0][0])) / 2.0
    target = -float(target_notional) / mid
    sweep = None
    side = "none"
    for _ in range(8):
        delta = target - float(old_qty)
        if abs(delta) * mid < 1.0:
            return {"complete": True, "target_quantity": float(old_qty), "trade_quantity": 0.0, "side": "none", "sweep": {"complete": True, "quantity": 0.0, "notional_usd": 0.0, "vwap": mid, "levels": []}}
        side = "sell" if delta < 0.0 else "buy"
        sweep = sweep_quantity(bids if side == "sell" else asks, abs(delta))
        if not sweep["complete"] or not sweep.get("vwap"):
            return {"complete": False, "target_quantity": target, "trade_quantity": delta, "side": side, "sweep": sweep}
        updated = -float(target_notional) / float(sweep["vwap"])
        if abs(updated - target) <= max(1e-12, abs(target) * 1e-10):
            target = updated
            break
        target = updated
    delta = target - float(old_qty)
    side = "sell" if delta < 0.0 else "buy" if delta > 0.0 else "none"
    if side == "none":
        sweep = {"complete": True, "quantity": 0.0, "notional_usd": 0.0, "vwap": mid, "levels": []}
    else:
        sweep = sweep_quantity(bids if side == "sell" else asks, abs(delta))
    return {"complete": bool(sweep.get("complete")), "target_quantity": target, "trade_quantity": delta, "side": side, "sweep": sweep}


def execute_rebalance_pair(opening: dict, depth_dir: Path, target_ms: int, quantities: dict[str, float], policy_sha256: str, freeze_sha256: str, scheduled_ms: int) -> dict:
    trades = []
    missing = []
    for leg, payload in opening.get("legs", {}).items():
        symbol = str(payload["symbol"])
        depth = latest_perp_depth(depth_dir, symbol, target_ms)
        if depth is None:
            missing.append({"symbol": symbol, "missing_depth": True})
            continue
        old_qty = float(quantities.get(symbol, payload["short_quantity"]))
        book = perp_levels(depth)
        solution = solve_rebalance_target(old_qty, book["bids"], book["asks"])
        if not solution["complete"]:
            missing.append({"symbol": symbol, "incomplete_rebalance_depth": True, "side": solution.get("side"), "reason": solution.get("reason")})
            continue
        side = solution["side"]
        sweep = solution["sweep"]
        if side == "none":
            trades.append({"leg": leg, "symbol": symbol, "old_quantity": old_qty, "new_quantity": old_qty, "trade_quantity": 0.0, "trade_notional_usd": 0.0, "fee_usd": 0.0, "side": "none"})
            continue
        signed_trade = float(solution["trade_quantity"])
        trades.append({
            "leg": leg,
            "symbol": symbol,
            "side": side,
            "old_quantity": old_qty,
            "new_quantity": old_qty + signed_trade,
            "trade_quantity": signed_trade,
            "trade_notional_usd": float(sweep["notional_usd"]),
            "execution_vwap": float(sweep["vwap"]),
            "fee_usd": float(sweep["notional_usd"]) * PERP_TAKER_FEE_RATE,
            "sweep": sweep,
        })
    status = "frozen" if len(trades) == len(opening.get("legs", {})) and not missing else "failed_closed_incomplete_visible_depth"
    if status != "frozen":
        trades = []
    return {
        "event_type": "paired_leveraged_decay_rebalance_v0_1",
        "research_only": True,
        "live_trading_authorized": False,
        "policy_sha256": policy_sha256,
        "freeze_sha256": freeze_sha256,
        "pair": opening["pair"],
        "scheduled_utc": iso_ms(scheduled_ms),
        "executed_utc": iso_ms(target_ms),
        "target_notional_per_leg_usd": TARGET_NOTIONAL_PER_LEG_USD,
        "status": status,
        "trades": trades,
        "missing": missing,
    }


def monday_rebalance_due(target_ms: int) -> tuple[int, bool]:
    dt = datetime.fromtimestamp(target_ms / 1000.0, timezone.utc)
    if dt.weekday() != 0:
        return target_ms, False
    scheduled = datetime(dt.year, dt.month, dt.day, 21, 5, tzinfo=timezone.utc)
    scheduled_ms = int(scheduled.timestamp() * 1000)
    return scheduled_ms, scheduled_ms <= target_ms <= scheduled_ms + 15 * 60_000


def lot_states_after_trades(freeze: dict, rebalances: list[dict], target_ms: int) -> dict[str, dict]:
    states = {}
    for opening in freeze.get("openings") or []:
        if opening.get("status") != "frozen":
            continue
        for leg, payload in opening.get("legs", {}).items():
            qty = float(payload["short_quantity"])
            states[str(payload["symbol"])] = {
                "quantity": qty,
                "average_entry": float(payload["entry_price"]),
                "realized_usd": 0.0,
                "fees_usd": float(payload["entry_fee_usd"]),
            }
    for event in rebalances:
        if event.get("freeze_sha256") != freeze.get("freeze_sha256") or parse_ms(event.get("executed_utc")) > int(target_ms):
            continue
        if event.get("status") != "frozen":
            continue
        for trade in event.get("trades") or []:
            state = states.setdefault(str(trade["symbol"]), {"quantity": 0.0, "average_entry": 0.0, "realized_usd": 0.0, "fees_usd": 0.0})
            qty = float(state["quantity"])
            avg = float(state["average_entry"])
            trade_qty = float(trade["trade_quantity"])
            price = float(trade.get("execution_vwap") or 0.0)
            state["fees_usd"] += float(trade.get("fee_usd") or 0.0)
            if trade_qty > 0.0 and qty < 0.0:
                closing = min(trade_qty, abs(qty))
                state["realized_usd"] += closing * (avg - price)
                qty += closing
                trade_qty -= closing
                if qty == 0.0:
                    avg = 0.0
            if trade_qty < 0.0:
                added = abs(trade_qty)
                if qty < 0.0:
                    avg = (abs(qty) * avg + added * price) / (abs(qty) + added)
                    qty -= added
                elif qty == 0.0:
                    avg = price
                    qty = -added
            state["quantity"] = qty
            state["average_entry"] = avg
    return states


def evaluate(freeze: dict, depth_dir: Path, target_ms: int, mark_dir: Path | None = None, rebalance_file: Path | None = None) -> dict:
    freeze_ms = parse_ms(freeze["frozen_utc"])
    rebalances = parse_rebalance_events(rebalance_file or Path("/home/ubuntu/repos/marketzero/artifacts/paired_leveraged_decay_rebalance_events.jsonl"))
    positions = []
    for opening in freeze.get("openings") or []:
        if opening.get("status") != "frozen":
            continue
        for leg, payload in opening.get("legs", {}).items():
            positions.append((opening["pair"], leg, payload))
    symbols = {str(payload["symbol"]) for _pair, _leg, payload in positions}
    archive_path = funding_event_archive_path(mark_dir or depth_dir, "paired_leveraged_decay_funding_event_archive")
    incremental_start_ms = max(freeze_ms, int(target_ms) - 2 * 3_600_000)
    scan_start_ms = incremental_start_ms
    if any(funding_archive_complete_through(archive_path, symbol, freeze_ms, int(target_ms)) < incremental_start_ms for symbol in symbols):
        scan_start_ms = freeze_ms
    scan_rows = funding_event_scan_rows(mark_dir or depth_dir, symbols, scan_start_ms, target_ms)
    if mark_dir is not None and mark_dir != depth_dir and funding_coverage_gaps(scan_rows, symbols, scan_start_ms, target_ms):
        scan_rows.extend(funding_event_scan_rows(depth_dir, symbols, scan_start_ms, target_ms))
    deduped = {}
    for scan_row in scan_rows:
        deduped[(scan_row["symbol"], scan_row["ms"], scan_row["next_funding_ms"])] = scan_row
    scan_rows = sorted(deduped.values(), key=lambda scan_row: (scan_row["symbol"], scan_row["ms"]))
    scan_events = exact_funding_events(scan_rows, symbols, scan_start_ms, target_ms)
    missing = funding_coverage_gaps(scan_rows, symbols, scan_start_ms, target_ms)
    if not missing:
        append_funding_event_archive(archive_path, scan_events, int(target_ms))
        append_funding_scan_coverage(archive_path, symbols, scan_start_ms, int(target_ms))
    archived_events = load_funding_event_archive(archive_path, symbols, freeze_ms, target_ms)
    events = merge_funding_event_maps(archived_events, scan_events)
    rows = []
    total_entry_fees = 0.0
    total_pnl = 0.0
    initial_notional = 0.0
    total_funding = 0.0
    for pair, leg, payload in positions:
        symbol = str(payload["symbol"])
        depth = latest_perp_depth(depth_dir, symbol, target_ms)
        if depth is None:
            missing.append({"symbol": symbol, "missing_depth": True})
            continue
        lot_state = lot_states_after_trades(freeze, rebalances, target_ms).get(symbol, {"quantity": float(payload["short_quantity"]), "average_entry": float(payload["entry_price"]), "realized_usd": 0.0, "fees_usd": float(payload["entry_fee_usd"])})
        qty = float(lot_state["quantity"])
        close = sweep_quantity(perp_levels(depth)["asks"], abs(qty))
        if not close["complete"]:
            missing.append({"symbol": symbol, "incomplete_close_depth": True})
            continue
        exit_fee = float(close["notional_usd"]) * PERP_TAKER_FEE_RATE
        unrealized = abs(qty) * (float(lot_state["average_entry"]) - float(close["vwap"])) if qty < 0.0 else qty * (float(close["vwap"]) - float(lot_state["average_entry"]))
        price_pnl = float(lot_state["realized_usd"]) + unrealized
        funding_rows = []
        funding = 0.0
        for event in events.get(symbol) or []:
            event_state = lot_states_after_trades(freeze, rebalances, int(event["boundary_ms"]) - 1).get(symbol, lot_state)
            event_qty = float(event_state["quantity"])
            cashflow = -event_qty * float(event["price"]) * float(event["rate"])
            funding += cashflow
            funding_rows.append({"boundary_utc": iso_ms(event["boundary_ms"]), "quantity": event_qty, "mark_price": event["price"], "funding_rate": event["rate"], "cashflow_usd": cashflow})
        accumulated_fees = float(lot_state["fees_usd"])
        total_entry_fees += accumulated_fees
        total_funding += funding
        total_pnl += price_pnl + funding - accumulated_fees - exit_fee
        initial_notional += abs(float(payload["short_quantity"])) * float(payload["entry_price"])
        rows.append({"pair": pair, "leg": leg, "symbol": symbol, "quantity": qty, "average_entry": lot_state["average_entry"], "close_vwap": close["vwap"], "price_pnl_usd": price_pnl, "accumulated_entry_rebalance_fees_usd": accumulated_fees, "exit_fee_usd": exit_fee, "funding_usd": funding, "funding_rows": funding_rows})
    return {
        "event_type": "paired_leveraged_decay_shadow_snapshot",
        "research_only": True,
        "live_trading_authorized": False,
        "freeze_sha256": freeze.get("freeze_sha256"),
        "captured_utc": iso_ms(target_ms),
        "status": "ok" if rows and not missing else "incomplete_fail_closed",
        "rows": rows,
        "missing": missing,
        "initial_short_notional_usd": initial_notional,
        "funding_usd": total_funding,
        "applied_rebalances": len([row for row in rebalances if row.get("freeze_sha256") == freeze.get("freeze_sha256") and row.get("status") == "frozen" and parse_ms(row.get("executed_utc")) <= target_ms]),
        "equity_usd": total_pnl,
        "equity_return_on_initial_short_notional_bp": total_pnl / initial_notional * 10_000.0 if initial_notional else None,
    }


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze", "snapshot", "monitor", "rebalance"])
    parser.add_argument("--depth-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream"))
    parser.add_argument("--freeze-file", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/paired_leveraged_decay_shadow_freeze.jsonl"))
    parser.add_argument("--events-out", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/paired_leveraged_decay_shadow_events.jsonl"))
    parser.add_argument("--mark-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_stream"))
    parser.add_argument("--rebalance-file", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/paired_leveraged_decay_rebalance_events.jsonl"))
    parser.add_argument("--target-utc")
    args = parser.parse_args()
    target_ms = parse_ms(args.target_utc) if args.target_utc else int(datetime.now(timezone.utc).timestamp() * 1000)
    if args.mode == "freeze":
        row = freeze(args.depth_dir, target_ms)
        append(args.freeze_file, row)
    else:
        freezes = [row for row in read_jsonl(args.freeze_file) if row.get("freeze_type") == "paired_leveraged_decay_shadow_v0_1" and parse_ms(row.get("frozen_utc")) <= target_ms]
        frozen = [row for row in freezes if any(opening.get("status") == "frozen" for opening in row.get("openings") or [])]
        if not frozen:
            print(json.dumps({"status": "no_causally_available_paired_shadow"}))
            return 2
        if args.mode == "snapshot":
            row = evaluate(frozen[-1], args.depth_dir, target_ms, mark_dir=args.mark_dir, rebalance_file=args.rebalance_file)
            append(args.events_out, row)
        elif args.mode in {"rebalance", "monitor"}:
            events = parse_rebalance_events(args.rebalance_file)
            scheduled_ms, in_window = monday_rebalance_due(target_ms)
            if args.mode == "rebalance" and args.target_utc is None:
                scheduled_ms = target_ms
            latest = frozen[-1]
            successful_pairs = {row.get("pair") for row in events if row.get("freeze_sha256") == latest.get("freeze_sha256") and int(parse_ms(row.get("scheduled_utc"))) == scheduled_ms and row.get("status") == "frozen"}
            due_openings = [opening for opening in latest.get("openings") or [] if opening.get("status") == "frozen" and opening.get("pair") not in successful_pairs]
            freeze_events = [event for event in events if event.get("freeze_sha256") == latest.get("freeze_sha256") and event.get("status") == "frozen"]
            later_events = [event for event in freeze_events if parse_ms(event.get("executed_utc")) >= target_ms]
            if args.mode == "monitor" and (not in_window or not due_openings):
                row = {"status": "no_rebalance_due", "captured_utc": iso_ms(target_ms)}
            elif later_events:
                row = {"status": "rejected_out_of_order_rebalance", "captured_utc": iso_ms(target_ms), "latest_recorded_rebalance_utc": max(event.get("executed_utc") for event in later_events)}
            else:
                quantities = active_quantities(latest, events, target_ms)
                rows = []
                for opening in due_openings:
                    rows.append(execute_rebalance_pair(opening, args.depth_dir, target_ms, quantities, "30e113291fe04b848208eaef595e96d875d73863fb6479d62919575fd03ab488", latest.get("freeze_sha256"), scheduled_ms))
                for rebalance_row in rows:
                    append(args.rebalance_file, rebalance_row)
                row = {"status": "rebalanced", "scheduled_utc": iso_ms(scheduled_ms), "executed_utc": iso_ms(target_ms), "pairs": len(rows), "frozen": len([x for x in rows if x.get("status") == "frozen"])}
    print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
