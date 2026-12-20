"""Research-only forward evaluation of pre-registered paired-decay rebalance arms."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_leveraged_decay_spot_shadow import append_funding_event_archive, append_funding_scan_coverage, exact_funding_events, funding_archive_complete_through, funding_coverage_gaps, funding_event_archive_path, funding_event_scan_rows, load_funding_event_archive, merge_funding_event_maps, sweep_quantity
from scripts.freeze_leveraged_decay_spot_shadow import latest_perp_depth, perp_levels
from scripts.leveraged_decay_perp_paper import iso_ms, parse_ms, read_jsonl
from scripts.paired_leveraged_decay_shadow import PAIRS, PERP_TAKER_FEE_RATE, solve_rebalance_target

ARMS = {
    "fixed_equal_weekly": {"type": "fixed", "bull": 250.0, "bear": 250.0, "schedule": "weekly"},
    "no_rebalance": {"type": "none", "bull": 250.0, "bear": 250.0, "schedule": "never"},
    "fixed_equal_daily": {"type": "fixed", "bull": 250.0, "bear": 250.0, "schedule": "daily"},
    "bear_two_to_one_weekly": {"type": "fixed", "bull": 125.0, "bear": 250.0, "schedule": "weekly"},
    "equity_scaled_equal_weekly": {"type": "equity", "schedule": "weekly"},
    "threshold10_equal": {"type": "fixed", "bull": 250.0, "bear": 250.0, "schedule": "threshold", "threshold": 1.10},
    "threshold20_equal": {"type": "fixed", "bull": 250.0, "bear": 250.0, "schedule": "threshold", "threshold": 1.20},
}
EVENT_TYPE = "paired_leveraged_decay_alternative_arm_rebalance_v0_1"
SNAPSHOT_TYPE = "paired_leveraged_decay_alternative_arms_snapshot_v0_1"
POLICY_HASHES = {
    "base": "ea85895f4aee612d1061af30640d5bacb4616f31b8febc01b34458bfac15eda7",
    "equity": "e80fe7166689790ce5bd2ace2bc3c7ab26608901cefe47d58e309c6af9778181",
    "threshold": "fcc33b8ebb48b220ef89e282fa6b7e731d1fa592ea7f4e4cfc14deced47bbc49",
}


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def load_freeze(path: Path, target_ms: int | None = None) -> dict:
    rows = [row for row in read_jsonl(path) if row.get("freeze_type") == "paired_leveraged_decay_shadow_v0_1"]
    if target_ms is not None:
        rows = [row for row in rows if parse_ms(row.get("frozen_utc")) <= int(target_ms)]
    valid = [row for row in rows if any(opening.get("status") == "frozen" for opening in row.get("openings") or [])]
    if not valid:
        raise ValueError("no causally available valid paired freeze")
    return valid[-1]


def load_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event_type") == EVENT_TYPE:
                rows.append(row)
    return sorted(rows, key=lambda row: parse_ms(row.get("executed_utc")))


def initial_state(freeze: dict, arm: str) -> dict:
    spec = ARMS[arm]
    state = {"pairs": {}, "initial_notional_usd": 0.0, "initial_capital_usd": 0.0}
    for opening in freeze.get("openings") or []:
        if opening.get("status") != "frozen":
            continue
        pair = opening["pair"]
        pair_state = {}
        pair_initial = 0.0
        for leg, payload in opening.get("legs", {}).items():
            target = float(spec.get("bull" if leg == "bull" else "bear", 250.0))
            scale = target / 250.0
            qty = float(payload["short_quantity"]) * scale
            pair_state[str(payload["symbol"])] = {
                "leg": leg,
                "quantity": qty,
                "average_entry": float(payload["entry_price"]),
                "realized_usd": 0.0,
                "fees_usd": float(payload["entry_fee_usd"]) * scale,
            }
            pair_initial += abs(qty) * float(payload["entry_price"])
        state["pairs"][pair] = pair_state
        state["initial_notional_usd"] += pair_initial
        state["initial_capital_usd"] += 500.0
    return state


def apply_trade(position: dict, trade_quantity: float, price: float, fee: float) -> None:
    qty = float(position["quantity"])
    avg = float(position["average_entry"])
    position["fees_usd"] += float(fee)
    if trade_quantity > 0.0 and qty < 0.0:
        closing = min(trade_quantity, abs(qty))
        position["realized_usd"] += closing * (avg - price)
        qty += closing
        trade_quantity -= closing
        if abs(qty) < 1e-12:
            qty = 0.0
            avg = 0.0
    if trade_quantity < 0.0:
        added = abs(trade_quantity)
        if qty < 0.0:
            avg = (abs(qty) * avg + added * price) / (abs(qty) + added)
            qty -= added
        elif qty == 0.0:
            avg = price
            qty = -added
    position["quantity"] = qty
    position["average_entry"] = avg


def clone_state(state: dict) -> dict:
    return json.loads(json.dumps(state))


def apply_event(state: dict, event: dict) -> None:
    if event.get("status") != "frozen":
        return
    for trade in event.get("trades") or []:
        pair = str(trade.get("pair"))
        position = state["pairs"].get(pair, {}).get(str(trade.get("symbol")))
        if position is not None:
            apply_trade(position, float(trade.get("trade_quantity") or 0.0), float(trade.get("execution_vwap") or 0.0), float(trade.get("fee_usd") or 0.0))


def timeline_funding(state: dict, funding_events: dict[str, list[dict]], rebalances: list[dict], freeze: dict, arm: str, target_ms: int) -> tuple[dict, float, list[dict]]:
    out = clone_state(state)
    events = []
    for symbol, rows in funding_events.items():
        for row in rows:
            events.append({"kind": "funding", **row, "ms": int(row["boundary_ms"]), "symbol": symbol})
    for row in rebalances:
        if row.get("arm") == arm and row.get("source_freeze_sha256") == freeze.get("freeze_sha256") and parse_ms(row.get("executed_utc")) <= int(target_ms):
            events.append({"kind": "rebalance", "ms": parse_ms(row["executed_utc"]), "row": row})
    total_funding = 0.0
    pair_funding = {}
    funding_rows = []
    for event in sorted(events, key=lambda row: row["ms"]):
        if event["kind"] == "rebalance":
            apply_event(out, event["row"])
            continue
        cashflow = 0.0
        for pair, positions in out["pairs"].items():
            position = positions.get(event["symbol"])
            if position is not None:
                leg_cashflow = -float(position["quantity"]) * float(event["price"]) * float(event["rate"])
                cashflow += leg_cashflow
                pair_funding[pair] = pair_funding.get(pair, 0.0) + leg_cashflow
        total_funding += cashflow
        funding_rows.append({"symbol": event["symbol"], "boundary_utc": iso_ms(event["ms"]), "cashflow_usd": cashflow, "funding_rate": event["rate"]})
    return out, total_funding, funding_rows, pair_funding


def scan_funding(freeze: dict, depth_dir: Path, mark_dir: Path, target_ms: int) -> tuple[dict, list[dict]]:
    symbols = set()
    for opening in freeze.get("openings") or []:
        for payload in opening.get("legs", {}).values():
            symbols.add(str(payload["symbol"]))
    freeze_ms = parse_ms(freeze["frozen_utc"])
    archive_path = funding_event_archive_path(mark_dir, "paired_leveraged_decay_funding_event_archive")
    incremental_start_ms = max(freeze_ms, int(target_ms) - 2 * 3_600_000)
    scan_start_ms = incremental_start_ms
    if any(funding_archive_complete_through(archive_path, symbol, freeze_ms, int(target_ms)) < incremental_start_ms for symbol in symbols):
        scan_start_ms = freeze_ms
    rows = funding_event_scan_rows(mark_dir, symbols, scan_start_ms, target_ms)
    if mark_dir != depth_dir and funding_coverage_gaps(rows, symbols, scan_start_ms, target_ms):
        rows.extend(funding_event_scan_rows(depth_dir, symbols, scan_start_ms, target_ms))
    dedup = {(row["symbol"], row["ms"], row["next_funding_ms"]): row for row in rows}
    rows = sorted(dedup.values(), key=lambda row: (row["symbol"], row["ms"]))
    scan_events = exact_funding_events(rows, symbols, scan_start_ms, target_ms)
    coverage_missing = funding_coverage_gaps(rows, symbols, scan_start_ms, target_ms)
    if not coverage_missing:
        append_funding_event_archive(archive_path, scan_events, int(target_ms))
        append_funding_scan_coverage(archive_path, symbols, scan_start_ms, int(target_ms))
    archived_events = load_funding_event_archive(archive_path, symbols, freeze_ms, target_ms)
    return merge_funding_event_maps(archived_events, scan_events), coverage_missing


def liquidation_snapshot(state: dict, depth_dir: Path, target_ms: int) -> tuple[dict, list[dict], float]:
    legs = []
    missing = []
    total = 0.0
    for pair, positions in state["pairs"].items():
        for symbol, position in positions.items():
            depth = latest_perp_depth(depth_dir, symbol, target_ms)
            if depth is None:
                missing.append({"symbol": symbol, "missing_depth": True})
                continue
            qty = float(position["quantity"])
            close = sweep_quantity(perp_levels(depth)["asks"], abs(qty))
            if not close["complete"] or close.get("vwap") is None:
                missing.append({"symbol": symbol, "incomplete_close_depth": True})
                continue
            exit_fee = float(close["notional_usd"]) * PERP_TAKER_FEE_RATE
            unrealized = abs(qty) * (float(position["average_entry"]) - float(close["vwap"])) if qty < 0.0 else 0.0
            equity = float(position["realized_usd"]) + unrealized - float(position["fees_usd"]) - exit_fee
            total += equity
            legs.append({"pair": pair, "symbol": symbol, "leg": position["leg"], "quantity": qty, "average_entry": position["average_entry"], "close_vwap": close["vwap"], "market_value_usd": abs(qty) * float(close["vwap"]), "equity_before_funding_usd": equity, "exit_fee_usd": exit_fee})
    return legs, missing, total


def evaluate_arm(freeze: dict, arm: str, events: list[dict], funding_events: dict, depth_dir: Path, target_ms: int) -> dict:
    base = initial_state(freeze, arm)
    state, funding, funding_rows, pair_funding = timeline_funding(base, funding_events, events, freeze, arm, target_ms)
    legs, missing, price_fee_equity = liquidation_snapshot(state, depth_dir, target_ms)
    equity = price_fee_equity + funding
    return {
        "arm": arm,
        "status": "ok" if legs and not missing else "incomplete_fail_closed",
        "equity_usd": equity,
        "funding_usd": funding,
        "equity_return_on_initial_notional_bp": equity / float(state["initial_notional_usd"]) * 10_000.0 if state["initial_notional_usd"] else None,
        "initial_notional_usd": state["initial_notional_usd"],
        "legs": legs,
        "funding_rows": funding_rows,
        "missing": missing,
    }


def schedule_due(arm: str, target_ms: int) -> tuple[int, bool]:
    dt = datetime.fromtimestamp(target_ms / 1000.0, timezone.utc)
    spec = ARMS[arm]
    if spec["schedule"] == "never":
        return target_ms, False
    if spec["schedule"] == "weekly":
        scheduled = datetime(dt.year, dt.month, dt.day, 21, 5, tzinfo=timezone.utc)
        sms = int(scheduled.timestamp() * 1000)
        return sms, dt.weekday() == 0 and sms <= target_ms <= sms + 15 * 60_000
    if spec["schedule"] in {"daily", "threshold"}:
        scheduled = datetime(dt.year, dt.month, dt.day, 22, 0, tzinfo=timezone.utc)
        sms = int(scheduled.timestamp() * 1000)
        return sms, dt.weekday() < 5 and sms <= target_ms <= sms + 15 * 60_000
    return target_ms, False


def target_notional(arm: str, leg: str, equity: float | None = None) -> float:
    spec = ARMS[arm]
    if spec["type"] == "equity":
        if equity is None or equity <= 0.0:
            return 0.0
        return 0.5 * equity
    return float(spec[leg])


def build_rebalance(freeze: dict, arm: str, state: dict, depth_dir: Path, target_ms: int, scheduled_ms: int, equity_by_pair: dict[str, float] | None = None, pairs_filter: set[str] | None = None) -> dict:
    trades = []
    missing = []
    for opening in freeze.get("openings") or []:
        if opening.get("status") != "frozen":
            continue
        pair = opening["pair"]
        if pairs_filter is not None and pair not in pairs_filter:
            continue
        pair_trades = []
        for leg, payload in opening.get("legs", {}).items():
            symbol = str(payload["symbol"])
            position = state["pairs"][pair][symbol]
            depth = latest_perp_depth(depth_dir, symbol, target_ms)
            if depth is None:
                missing.append({"pair": pair, "symbol": symbol, "missing_depth": True})
                continue
            book = perp_levels(depth)
            desired_notional = target_notional(arm, leg, None if equity_by_pair is None else equity_by_pair.get(pair))
            if desired_notional <= 0.0:
                missing.append({"pair": pair, "symbol": symbol, "invalid_target_notional": True})
                continue
            solution = solve_rebalance_target(float(position["quantity"]), book["bids"], book["asks"], target_notional=desired_notional)
            if not solution["complete"]:
                missing.append({"pair": pair, "symbol": symbol, "incomplete_rebalance_depth": True})
                continue
            sweep = solution["sweep"]
            side = solution["side"]
            signed = float(solution["trade_quantity"])
            pair_trades.append({"pair": pair, "leg": leg, "symbol": symbol, "side": side, "old_quantity": position["quantity"], "new_quantity": float(position["quantity"]) + signed, "trade_quantity": signed, "trade_notional_usd": float(sweep.get("notional_usd") or 0.0), "execution_vwap": sweep.get("vwap"), "fee_usd": float(sweep.get("notional_usd") or 0.0) * PERP_TAKER_FEE_RATE, "target_notional_usd": desired_notional, "sweep": sweep})
        if len(pair_trades) == len(opening.get("legs", {})):
            trades.extend(pair_trades)
        else:
            missing.append({"pair": pair, "pair_failed_closed": True})
    status = "frozen" if trades and not missing else "failed_closed_incomplete_visible_depth"
    if status != "frozen":
        trades = []
    return {"event_type": EVENT_TYPE, "research_only": True, "live_trading_authorized": False, "arm": arm, "source_freeze_sha256": freeze.get("freeze_sha256"), "scheduled_utc": iso_ms(scheduled_ms), "executed_utc": iso_ms(target_ms), "status": status, "trades": trades, "missing": missing, "pre_rebalance_equity_usd": equity_by_pair}


def current_account_state(freeze: dict, arm: str, events: list[dict], funding_events: dict, target_ms: int) -> tuple[dict, float]:
    base = initial_state(freeze, arm)
    return timeline_funding(base, funding_events, events, freeze, arm, target_ms)[:2]


def pair_market_values(state: dict, depth_dir: Path, target_ms: int) -> dict:
    values = {}
    for pair, positions in state["pairs"].items():
        legs = {}
        complete = True
        for symbol, position in positions.items():
            depth = latest_perp_depth(depth_dir, symbol, target_ms)
            if depth is None:
                complete = False
                continue
            close = sweep_quantity(perp_levels(depth)["asks"], abs(float(position["quantity"])))
            if not close["complete"]:
                complete = False
                continue
            legs[position["leg"]] = abs(float(position["quantity"])) * float(close["vwap"])
        if complete and len(legs) == 2:
            values[pair] = legs
    return values


def run_monitor(freeze: dict, depth_dir: Path, mark_dir: Path, events_file: Path, target_ms: int) -> dict:
    events = load_events(events_file)
    funding_events, coverage_missing = scan_funding(freeze, depth_dir, mark_dir, target_ms)
    acted = []
    for arm in ARMS:
        scheduled_ms, due = schedule_due(arm, target_ms)
        if not due:
            continue
        prior_handled = {row.get("arm") for row in events if row.get("source_freeze_sha256") == freeze.get("freeze_sha256") and int(parse_ms(row.get("scheduled_utc"))) == scheduled_ms and row.get("status") in {"frozen", "skipped_threshold_not_crossed"}}
        if arm in prior_handled:
            continue
        state, _funding = current_account_state(freeze, arm, events, funding_events, target_ms)
        if ARMS[arm]["schedule"] == "threshold":
            values = pair_market_values(state, depth_dir, target_ms)
            triggered = []
            for pair, legs in values.items():
                ratio = max(legs.values()) / max(1e-12, min(legs.values()))
                if ratio > float(ARMS[arm]["threshold"]):
                    triggered.append(pair)
            if len(values) != len(state["pairs"]):
                row = {"event_type": EVENT_TYPE, "research_only": True, "arm": arm, "source_freeze_sha256": freeze.get("freeze_sha256"), "scheduled_utc": iso_ms(scheduled_ms), "executed_utc": iso_ms(target_ms), "status": "failed_closed_missing_threshold_depth", "trades": [], "missing": [{"missing_complete_pair_depth": True}]}
                append(events_file, row)
                acted.append(row)
                continue
            if not triggered:
                row = {"event_type": EVENT_TYPE, "research_only": True, "arm": arm, "source_freeze_sha256": freeze.get("freeze_sha256"), "scheduled_utc": iso_ms(scheduled_ms), "executed_utc": iso_ms(target_ms), "status": "skipped_threshold_not_crossed", "trades": [], "missing": [], "market_values": values}
                append(events_file, row)
                acted.append(row)
                continue
        equity_by_pair = None
        if ARMS[arm]["type"] == "equity":
            legs, missing, price_fee_equity = liquidation_snapshot(state, depth_dir, target_ms)
            if not missing:
                equity_by_pair = {pair: 500.0 for pair in state["pairs"]}
                for leg_row in legs:
                    equity_by_pair[leg_row["pair"]] = equity_by_pair.get(leg_row["pair"], 500.0) + float(leg_row["equity_before_funding_usd"])
                _state, _total_funding, _rows, pair_funding = timeline_funding(initial_state(freeze, arm), funding_events, events, freeze, arm, target_ms)
                for pair, cashflow in pair_funding.items():
                    equity_by_pair[pair] = equity_by_pair.get(pair, 500.0) + cashflow
        row = build_rebalance(freeze, arm, state, depth_dir, target_ms, scheduled_ms, equity_by_pair=equity_by_pair, pairs_filter=set(triggered) if ARMS[arm]["schedule"] == "threshold" else None)
        append(events_file, row)
        acted.append(row)
    return {"status": "ok", "captured_utc": iso_ms(target_ms), "acted": len(acted), "coverage_missing": coverage_missing}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["monitor", "snapshot"])
    parser.add_argument("--depth-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream"))
    parser.add_argument("--mark-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_stream"))
    parser.add_argument("--freeze-file", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/paired_leveraged_decay_shadow_freeze.jsonl"))
    parser.add_argument("--events-file", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/paired_leveraged_decay_alternative_arm_events.jsonl"))
    parser.add_argument("--snapshots-out", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/paired_leveraged_decay_alternative_arm_snapshots.jsonl"))
    parser.add_argument("--target-utc")
    args = parser.parse_args()
    target_ms = parse_ms(args.target_utc) if args.target_utc else int(datetime.now(timezone.utc).timestamp() * 1000)
    freeze = load_freeze(args.freeze_file, target_ms=target_ms)
    if args.mode == "monitor":
        row = run_monitor(freeze, args.depth_dir, args.mark_dir, args.events_file, target_ms)
    else:
        events = load_events(args.events_file)
        funding_events, coverage_missing = scan_funding(freeze, args.depth_dir, args.mark_dir, target_ms)
        arms = [evaluate_arm(freeze, arm, events, funding_events, args.depth_dir, target_ms) for arm in ARMS]
        row = {"event_type": SNAPSHOT_TYPE, "research_only": True, "live_trading_authorized": False, "captured_utc": iso_ms(target_ms), "source_freeze_sha256": freeze.get("freeze_sha256"), "policy_hashes": POLICY_HASHES, "coverage_missing": coverage_missing, "arms": arms, "status": "ok" if not coverage_missing and all(arm.get("status") == "ok" for arm in arms) else "incomplete_fail_closed"}
        append(args.snapshots_out, row)
    print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
