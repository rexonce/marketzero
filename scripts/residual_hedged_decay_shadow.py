"""Forward paper test of residual-hedged bull/bear leveraged decay."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_leveraged_decay_spot_shadow import load_funding_event_archive, sweep_quantity
from scripts.freeze_leveraged_decay_spot_shadow import latest_perp_depth, perp_levels
from scripts.leveraged_decay_perp_paper import iso_ms, parse_ms, read_jsonl, sweep_notional as sweep_exact_notional

PAIRS = {
    "QQQ": {"bull": "TQQQUSDT", "bear": "SQQQUSDT", "underlying": "QQQUSDT", "leverage": 3.0},
    "SKH": {"bull": "SKUUUSDT", "bear": "SKDDUSDT", "underlying": "SKHYUSDT", "leverage": 2.0},
}
ARMS = {"daily_hedged": {"schedule": "daily"}, "threshold10_hedged": {"schedule": "threshold", "threshold": 0.10}}
PERP_TAKER_FEE_RATE = 0.0004
TARGET_NOTIONAL_PER_LEG_USD = 250.0
FREEZE_TYPE = "residual_hedged_decay_shadow_v0_1"
EVENT_TYPE = "residual_hedged_decay_hedge_v0_1"
ARCHIVE = Path("/home/ubuntu/repos/marketzero/artifacts/generic_funding_event_archive.jsonl")


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def mid(depth: dict) -> float:
    book = perp_levels(depth)
    return (float(book["bids"][0][0]) + float(book["asks"][0][0])) / 2.0


def sell_opening(symbol: str, depth: dict, notional: float) -> dict:
    sweep = sweep_exact_notional(perp_levels(depth)["bids"], notional)
    vwap = float(sweep["vwap"]) if sweep.get("vwap") is not None else 0.0
    return {"symbol": symbol, "quantity": -float(sweep["quantity"]), "vwap": vwap, "fee_usd": float(sweep["filled_notional_usd"]) * PERP_TAKER_FEE_RATE, "sweep": sweep, "complete": bool(sweep["complete"])}


def freeze(depth_dir: Path, target_ms: int) -> dict:
    openings = []
    missing = []
    for pair, spec in PAIRS.items():
        rows = {key: latest_perp_depth(depth_dir, symbol, target_ms) for key, symbol in (("bull", spec["bull"]), ("bear", spec["bear"]), ("underlying", spec["underlying"]))}
        if any(row is None for row in rows.values()):
            missing.append({"pair": pair, "missing": {key: row is None for key, row in rows.items()}})
            continue
        bull = sell_opening(spec["bull"], rows["bull"], TARGET_NOTIONAL_PER_LEG_USD)
        bear = sell_opening(spec["bear"], rows["bear"], TARGET_NOTIONAL_PER_LEG_USD)
        openings.append({"pair": pair, "leverage": spec["leverage"], "underlying_symbol": spec["underlying"], "status": "frozen" if bull["complete"] and bear["complete"] else "failed_closed_incomplete_visible_depth", "legs": {"bull": bull, "bear": bear}, "underlying_mid": mid(rows["underlying"])})
    row = {"freeze_type": FREEZE_TYPE, "research_only": True, "live_trading_authorized": False, "frozen_utc": iso_ms(target_ms), "target_notional_per_leg_usd": TARGET_NOTIONAL_PER_LEG_USD, "perp_taker_fee_rate": PERP_TAKER_FEE_RATE, "arms": ARMS, "policy": "short equal dollar bull and inverse leveraged perpetuals without rebalancing them; hedge residual underlying delta either daily at 22:00 UTC on weekdays or when it exceeds 10% of pair notional; SOX excluded because no direct underlying perpetual is captured", "openings": openings, "missing": missing}
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"))
    row["freeze_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return row


def load_events(path: Path) -> list[dict]:
    return sorted((row for row in read_jsonl(path) if row.get("event_type") == EVENT_TYPE), key=lambda row: parse_ms(row.get("executed_utc")))


def initial_trades(freeze: dict) -> list[dict]:
    trades = []
    for opening in freeze.get("openings") or []:
        if opening.get("status") != "frozen":
            continue
        for payload in opening.get("legs", {}).values():
            trades.append({"pair": opening["pair"], "symbol": payload["symbol"], "quantity": payload["quantity"], "vwap": payload["vwap"], "fee_usd": payload["fee_usd"], "ms": parse_ms(freeze["frozen_utc"])})
    return trades


def hedge_trades(events: list[dict], freeze_hash: str, target_ms: int) -> list[dict]:
    trades = []
    for event in events:
        if event.get("freeze_sha256") != freeze_hash or event.get("status") != "frozen" or parse_ms(event.get("executed_utc")) > int(target_ms):
            continue
        trades.append({"pair": event["pair"], "arm": event["arm"], "symbol": event["symbol"], "quantity": float(event["trade_quantity"]), "vwap": float(event["vwap"]), "fee_usd": float(event["fee_usd"]), "ms": parse_ms(event["executed_utc"])})
    return trades


def quantities_at(freeze: dict, events: list[dict], target_ms: int) -> dict:
    out = {}
    for trade in initial_trades(freeze):
        if trade["ms"] <= int(target_ms):
            for arm in ARMS:
                key = (arm, trade["pair"], trade["symbol"])
                out[key] = out.get(key, 0.0) + float(trade["quantity"])
    for trade in hedge_trades(events, freeze.get("freeze_sha256"), target_ms):
        key = (trade["arm"], trade["pair"], trade["symbol"])
        out[key] = out.get(key, 0.0) + float(trade["quantity"])
    return out


def cash_at(freeze: dict, events: list[dict], funding_events: dict[str, list[dict]], target_ms: int) -> dict:
    cash = {(arm, pair): 0.0 for arm in ARMS for pair in PAIRS}
    for trade in initial_trades(freeze):
        if trade["ms"] <= int(target_ms):
            for arm in ARMS:
                cash[(arm, trade["pair"])] += -float(trade["quantity"]) * float(trade["vwap"]) - float(trade["fee_usd"])
    for trade in hedge_trades(events, freeze.get("freeze_sha256"), target_ms):
        cash[(trade["arm"], trade["pair"])] += -float(trade["quantity"]) * float(trade["vwap"]) - float(trade["fee_usd"])
    boundaries = sorted({int(row["boundary_ms"]) for rows in funding_events.values() for row in rows if int(row["boundary_ms"]) <= int(target_ms)})
    for boundary in boundaries:
        quantities = quantities_at(freeze, events, boundary - 1)
        for symbol, rows in funding_events.items():
            row = next((row for row in rows if int(row["boundary_ms"]) == boundary), None)
            if row is None:
                continue
            for (arm, pair, quantity_symbol), qty in quantities.items():
                if quantity_symbol == symbol:
                    cash[(arm, pair)] += -float(qty) * float(row["price"]) * float(row["rate"])
    return cash


def liquidation_values(quantities: dict, depth_dir: Path, target_ms: int) -> tuple[dict, list[dict]]:
    values = {}
    missing = []
    for key, qty in quantities.items():
        if abs(qty) < 1e-12:
            values[key] = {"proceeds_usd": 0.0, "fee_usd": 0.0, "complete": True}
            continue
        depth = latest_perp_depth(depth_dir, key[2], target_ms)
        if depth is None:
            missing.append({"symbol": key[2], "missing_depth": True})
            values[key] = {"proceeds_usd": 0.0, "fee_usd": 0.0, "complete": False}
            continue
        book = perp_levels(depth)
        sweep = sweep_quantity(book["asks"] if qty < 0 else book["bids"], abs(qty))
        proceeds = -float(sweep["notional_usd"]) if qty < 0 else float(sweep["notional_usd"])
        values[key] = {"proceeds_usd": proceeds, "fee_usd": float(sweep["notional_usd"]) * PERP_TAKER_FEE_RATE, "complete": bool(sweep["complete"]), "vwap": float(sweep["vwap"])}
        if not sweep["complete"]:
            missing.append({"symbol": key[2], "incomplete_close_depth": True})
    return values, missing


def expected_eight_hour_boundaries(start_ms: int, target_ms: int) -> list[int]:
    first = ((int(start_ms) // 28_800_000) + 1) * 28_800_000
    return [boundary for boundary in range(first, int(target_ms) + 1, 28_800_000)]


def missing_expected_funding(freeze: dict, events: list[dict], funding_events: dict[str, list[dict]], start_ms: int, target_ms: int) -> list[dict]:
    missing = []
    boundaries = expected_eight_hour_boundaries(start_ms, target_ms)
    for boundary in boundaries:
        boundary_quantities = quantities_at(freeze, events, boundary - 1)
        active_symbols = sorted({key[2] for key, qty in boundary_quantities.items() if abs(qty) > 1e-12})
        for symbol in active_symbols:
            rows = funding_events.get(symbol) or []
            archived = {int(row["boundary_ms"]): int(row.get("ms") or 0) for row in rows}
            if boundary not in archived:
                missing.append({"symbol": symbol, "missing_exact_funding_boundary_ms": boundary})
            elif boundary - archived[boundary] > 300_000:
                missing.append({"symbol": symbol, "stale_exact_funding_boundary_ms": boundary, "observed_ms": archived[boundary]})
    return missing


def opening_coverage_missing(freeze: dict) -> list[dict]:
    missing = []
    frozen_openings = 0
    for opening in freeze.get("openings") or []:
        if opening.get("status") == "frozen":
            frozen_openings += 1
        else:
            missing.append({"pair": opening.get("pair"), "opening_status": opening.get("status") or "missing"})
    for item in freeze.get("missing") or []:
        missing.append({"opening_missing": item})
    if frozen_openings == 0:
        missing.append({"no_frozen_openings": True})
    return missing


def evaluate(freeze: dict, events: list[dict], depth_dir: Path, target_ms: int) -> dict:
    quantities = quantities_at(freeze, events, target_ms)
    symbols = {key[2] for key in quantities}
    funding_events = load_funding_event_archive(ARCHIVE, symbols, parse_ms(freeze["frozen_utc"]), target_ms)
    cash = cash_at(freeze, events, funding_events, target_ms)
    liquidation, missing = liquidation_values(quantities, depth_dir, target_ms)
    missing.extend(opening_coverage_missing(freeze))
    missing.extend(missing_expected_funding(freeze, events, funding_events, parse_ms(freeze["frozen_utc"]), target_ms))
    rows = []
    for arm in ARMS:
        for pair, spec in PAIRS.items():
            if not any(opening.get("pair") == pair and opening.get("status") == "frozen" for opening in freeze.get("openings") or []):
                continue
            equity = float(cash.get((arm, pair), 0.0))
            legs = []
            for role, symbol in (("bull", spec["bull"]), ("bear", spec["bear"]), ("underlying", spec["underlying"])):
                key = (arm, pair, symbol)
                close = liquidation.get(key, {"proceeds_usd": 0.0, "fee_usd": 0.0, "complete": True})
                equity += float(close["proceeds_usd"]) - float(close["fee_usd"])
                legs.append({"role": role, "symbol": symbol, "quantity": quantities.get(key, 0.0), "close": close})
            rows.append({"arm": arm, "pair": pair, "equity_usd": equity, "equity_return_on_initial_notional_bp": equity / (2 * TARGET_NOTIONAL_PER_LEG_USD) * 10_000.0, "legs": legs})
    return {"event_type": "residual_hedged_decay_snapshot_v0_1", "research_only": True, "live_trading_authorized": False, "captured_utc": iso_ms(target_ms), "source_freeze_sha256": freeze.get("freeze_sha256"), "status": "ok" if not missing else "incomplete_coverage", "coverage_missing": missing, "rows": rows}


def net_delta(freeze_opening: dict, quantities: dict, arm: str, depth_rows: dict) -> float:
    pair = freeze_opening["pair"]
    spec = PAIRS[pair]
    bull_qty = quantities.get((arm, pair, spec["bull"]), 0.0)
    bear_qty = quantities.get((arm, pair, spec["bear"]), 0.0)
    hedge_qty = quantities.get((arm, pair, spec["underlying"]), 0.0)
    leveraged_delta = float(spec["leverage"]) * (bull_qty * mid(depth_rows[spec["bull"]]) - bear_qty * mid(depth_rows[spec["bear"]]))
    return leveraged_delta + hedge_qty * mid(depth_rows[spec["underlying"]])


def execute_hedge(freeze: dict, events: list[dict], depth_dir: Path, target_ms: int, arm: str, opening: dict, reason: str) -> dict:
    pair = opening["pair"]
    spec = PAIRS[pair]
    symbols = [spec["bull"], spec["bear"], spec["underlying"]]
    depth_rows = {symbol: latest_perp_depth(depth_dir, symbol, target_ms) for symbol in symbols}
    if any(row is None for row in depth_rows.values()):
        return {"event_type": EVENT_TYPE, "status": "failed_closed_missing_depth", "freeze_sha256": freeze.get("freeze_sha256"), "arm": arm, "pair": pair, "reason": reason, "executed_utc": iso_ms(target_ms)}
    quantities = quantities_at(freeze, events, target_ms)
    delta = net_delta(opening, quantities, arm, depth_rows)
    under_mid = mid(depth_rows[spec["underlying"]])
    current_qty = quantities.get((arm, pair, spec["underlying"]), 0.0)
    trade_qty = -delta / under_mid
    target_qty = current_qty + trade_qty
    book = perp_levels(depth_rows[spec["underlying"]])
    sweep = {"complete": True, "quantity": 0.0, "vwap": under_mid, "notional_usd": 0.0, "levels": []} if abs(trade_qty) < 1e-12 else sweep_quantity(book["asks"] if trade_qty > 0 else book["bids"], abs(trade_qty))
    status = "frozen" if sweep["complete"] else "failed_closed_incomplete_visible_depth"
    row = {"event_type": EVENT_TYPE, "research_only": True, "live_trading_authorized": False, "freeze_sha256": freeze.get("freeze_sha256"), "arm": arm, "pair": pair, "reason": reason, "executed_utc": iso_ms(target_ms), "symbol": spec["underlying"], "net_delta_usd_before": delta, "current_quantity": current_qty, "target_quantity": target_qty, "trade_quantity": trade_qty if sweep["complete"] else 0.0, "vwap": float(sweep["vwap"]), "fee_usd": float(sweep["notional_usd"]) * PERP_TAKER_FEE_RATE, "sweep": sweep, "status": status}
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"))
    row["event_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return row


def has_later_frozen_event(events: list[dict], freeze_hash: str, arm: str, pair: str, target_ms: int) -> bool:
    return any(
        event.get("freeze_sha256") == freeze_hash
        and event.get("arm") == arm
        and event.get("pair") == pair
        and event.get("status") == "frozen"
        and parse_ms(event.get("executed_utc")) > int(target_ms)
        for event in events
    )


def blocked_backfill_event(freeze: dict, arm: str, pair: str, reason: str, target_ms: int) -> dict:
    row = {"event_type": EVENT_TYPE, "research_only": True, "live_trading_authorized": False, "freeze_sha256": freeze.get("freeze_sha256"), "arm": arm, "pair": pair, "reason": reason, "executed_utc": iso_ms(target_ms), "status": "failed_closed_nonmonotonic_backfill", "trade_quantity": 0.0}
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"))
    row["event_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return row


def monitor(freeze: dict, events: list[dict], depth_dir: Path, target_ms: int) -> list[dict]:
    out = []
    now = datetime.fromtimestamp(target_ms / 1000.0, timezone.utc)
    quantities = quantities_at(freeze, events, target_ms)
    for opening in freeze.get("openings") or []:
        if opening.get("status") != "frozen":
            continue
        pair = opening["pair"]
        spec = PAIRS[pair]
        for arm, config in ARMS.items():
            already = [event for event in events if event.get("freeze_sha256") == freeze.get("freeze_sha256") and event.get("arm") == arm and event.get("pair") == pair and event.get("status") == "frozen" and parse_ms(event.get("executed_utc")) <= int(target_ms)]
            due = False
            reason = None
            if config["schedule"] == "daily" and now.weekday() < 5 and now.hour == 22:
                day = now.date().isoformat()
                due = not any(event.get("executed_utc", "")[:10] == day for event in already)
                reason = "weekday_22utc"
            elif config["schedule"] == "threshold":
                depth_rows = {symbol: latest_perp_depth(depth_dir, symbol, target_ms) for symbol in (spec["bull"], spec["bear"], spec["underlying"])}
                if all(row is not None for row in depth_rows.values()):
                    delta = net_delta(opening, quantities, arm, depth_rows)
                    due = abs(delta) / (2 * TARGET_NOTIONAL_PER_LEG_USD) > float(config["threshold"])
                    reason = "threshold10"
            if due:
                if has_later_frozen_event(events + out, freeze.get("freeze_sha256"), arm, pair, target_ms):
                    out.append(blocked_backfill_event(freeze, arm, pair, str(reason), target_ms))
                else:
                    out.append(execute_hedge(freeze, events + out, depth_dir, target_ms, arm, opening, reason))
    return out


def latest_freeze(path: Path, target_ms: int) -> dict | None:
    rows = [row for row in read_jsonl(path) if row.get("freeze_type") == FREEZE_TYPE and parse_ms(row.get("frozen_utc")) <= int(target_ms)]
    return rows[-1] if rows else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze", "monitor", "snapshot"])
    parser.add_argument("--depth-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream"))
    parser.add_argument("--freeze-file", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/residual_hedged_decay_freeze.jsonl"))
    parser.add_argument("--events-file", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/residual_hedged_decay_events.jsonl"))
    parser.add_argument("--snapshots-file", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/residual_hedged_decay_snapshots.jsonl"))
    parser.add_argument("--target-utc")
    args = parser.parse_args()
    target_ms = parse_ms(args.target_utc) if args.target_utc else int(datetime.now(timezone.utc).timestamp() * 1000)
    if args.mode == "freeze":
        row = freeze(args.depth_dir, target_ms)
        append(args.freeze_file, row)
        print(json.dumps({"status": "frozen", "freeze_sha256": row["freeze_sha256"], "openings": len(row["openings"])}))
        return 0
    frozen = latest_freeze(args.freeze_file, target_ms)
    if frozen is None:
        print(json.dumps({"status": "no_causally_available_residual_hedged_freeze"}))
        return 2
    events = load_events(args.events_file)
    if args.mode == "monitor":
        rows = monitor(frozen, events, args.depth_dir, target_ms)
        for row in rows:
            append(args.events_file, row)
        print(json.dumps({"status": "ok", "hedge_events": len(rows)}))
        return 0
    row = evaluate(frozen, events, args.depth_dir, target_ms)
    append(args.snapshots_file, row)
    print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
