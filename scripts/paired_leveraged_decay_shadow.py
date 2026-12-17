"""Research-only paired short leveraged/inverse-ETF perpetual decay shadow."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_leveraged_decay_spot_shadow import exact_funding_events, funding_coverage_gaps, funding_event_scan_rows, sweep_quantity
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


def evaluate(freeze: dict, depth_dir: Path, target_ms: int, mark_dir: Path | None = None) -> dict:
    freeze_ms = parse_ms(freeze["frozen_utc"])
    positions = []
    for opening in freeze.get("openings") or []:
        if opening.get("status") != "frozen":
            continue
        for leg, payload in opening.get("legs", {}).items():
            positions.append((opening["pair"], leg, payload))
    symbols = {str(payload["symbol"]) for _pair, _leg, payload in positions}
    scan_rows = funding_event_scan_rows(mark_dir or depth_dir, symbols, freeze_ms, target_ms)
    if mark_dir is not None and mark_dir != depth_dir:
        scan_rows.extend(funding_event_scan_rows(depth_dir, symbols, freeze_ms, target_ms))
    deduped = {}
    for scan_row in scan_rows:
        deduped[(scan_row["symbol"], scan_row["ms"], scan_row["next_funding_ms"])] = scan_row
    scan_rows = sorted(deduped.values(), key=lambda scan_row: (scan_row["symbol"], scan_row["ms"]))
    events = exact_funding_events(scan_rows, symbols, freeze_ms, target_ms)
    rows = []
    missing = funding_coverage_gaps(scan_rows, symbols, freeze_ms, target_ms)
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
        qty = float(payload["short_quantity"])
        close = sweep_quantity(perp_levels(depth)["asks"], abs(qty))
        if not close["complete"]:
            missing.append({"symbol": symbol, "incomplete_close_depth": True})
            continue
        entry_fee = float(payload["entry_fee_usd"])
        exit_fee = float(close["notional_usd"]) * PERP_TAKER_FEE_RATE
        price_pnl = qty * (float(close["vwap"]) - float(payload["entry_price"]))
        funding_rows = []
        funding = 0.0
        for event in events.get(symbol) or []:
            cashflow = -qty * float(event["price"]) * float(event["rate"])
            funding += cashflow
            funding_rows.append({"boundary_utc": iso_ms(event["boundary_ms"]), "mark_price": event["price"], "funding_rate": event["rate"], "cashflow_usd": cashflow})
        total_entry_fees += entry_fee
        total_funding += funding
        total_pnl += price_pnl + funding - entry_fee - exit_fee
        initial_notional += abs(qty) * float(payload["entry_price"])
        rows.append({"pair": pair, "leg": leg, "symbol": symbol, "close_vwap": close["vwap"], "price_pnl_usd": price_pnl, "entry_fee_usd": entry_fee, "exit_fee_usd": exit_fee, "funding_usd": funding, "funding_rows": funding_rows})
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
        "equity_usd": total_pnl,
        "equity_return_on_initial_short_notional_bp": total_pnl / initial_notional * 10_000.0 if initial_notional else None,
    }


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze", "snapshot"])
    parser.add_argument("--depth-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream"))
    parser.add_argument("--freeze-file", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/paired_leveraged_decay_shadow_freeze.jsonl"))
    parser.add_argument("--events-out", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/paired_leveraged_decay_shadow_events.jsonl"))
    parser.add_argument("--mark-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_stream"))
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
        row = evaluate(frozen[-1], args.depth_dir, target_ms, mark_dir=args.mark_dir)
        append(args.events_out, row)
    print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
