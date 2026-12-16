"""Analyze operational mint/burn reconciliation in bStock token-transfer history.

Research-only structural evidence. Binplorer is a third-party indexer; results are
used to generate hypotheses and should be cross-checked against exact chain state.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ZERO_ADDRESS = "0x" + "0" * 40
BINPLORER_URL = "https://api.binplorer.com/getTokenHistory/{contract}?apiKey=freekey&type=transfer&limit=100"
USER_AGENT = {"User-Agent": "Mozilla/5.0 (compatible; MarketZero research-only reconciliation history)"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def day_from_unix(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), timezone.utc).date().isoformat()


def normalize_operation(row: dict) -> dict | None:
    try:
        op_type = str(row.get("type") or "").lower()
        if op_type not in {"mint", "burn", "transfer"}:
            return None
        return {
            "timestamp": int(row["timestamp"]),
            "utc": datetime.fromtimestamp(int(row["timestamp"]), timezone.utc).isoformat(),
            "type": op_type,
            "transaction_hash": row.get("transactionHash"),
            "priority": row.get("priority"),
            "from": str(row.get("from") or "").lower(),
            "to": str(row.get("to") or "").lower(),
            "amount_raw_units": int(row.get("value") or 0) / 1e18,
        }
    except (KeyError, TypeError, ValueError):
        return None


def fetch_binplorer_operations(contract: str, start_unix: int, max_pages: int = 30, sleep_secs: float = 3.0, timeout_secs: float = 20.0) -> tuple[list[dict], dict]:
    operations = []
    seen = set()
    before = None
    pages_fetched = 0
    oldest_seen = None
    exhausted = False
    for _ in range(int(max_pages)):
        pages_fetched += 1
        url = BINPLORER_URL.format(contract=contract)
        if before is not None:
            url += f"&timestamp={before}"
        response = requests.get(url, timeout=timeout_secs, headers=USER_AGENT)
        response.raise_for_status()
        rows = response.json().get("operations") or []
        if not rows:
            exhausted = True
            break
        for raw in rows:
            row = normalize_operation(raw)
            if row is None:
                continue
            key = (row["transaction_hash"], row.get("priority"), row["type"], row["from"], row["to"])
            if key not in seen:
                seen.add(key)
                operations.append(row)
        oldest = min(int(row["timestamp"]) for row in rows)
        oldest_seen = oldest if oldest_seen is None else min(oldest_seen, oldest)
        if oldest < int(start_unix):
            break
        before = oldest
        if sleep_secs:
            time.sleep(float(sleep_secs))
    operations = [row for row in operations if row["timestamp"] >= int(start_unix)]
    complete = exhausted or oldest_seen is None or oldest_seen < int(start_unix)
    meta = {
        "history_complete_to_start": complete,
        "pages_fetched": pages_fetched,
        "oldest_indexed_unix": oldest_seen,
        "oldest_indexed_utc": datetime.fromtimestamp(oldest_seen, timezone.utc).isoformat() if oldest_seen is not None else None,
    }
    if not complete:
        meta["partial_history_reason"] = "max_pages reached before crossing start_unix"
    return sorted(operations, key=lambda row: (row["timestamp"], str(row.get("transaction_hash") or ""), int(row.get("priority") or 0))), meta


def daily_totals(operations: list[dict]) -> list[dict]:
    grouped = collections.defaultdict(lambda: {"mint": 0.0, "burn": 0.0, "transfer_count": 0, "operation_count": 0})
    for row in operations:
        day = day_from_unix(row["timestamp"])
        grouped[day]["operation_count"] += 1
        if row["type"] in {"mint", "burn"}:
            grouped[day][row["type"]] += float(row["amount_raw_units"])
        else:
            grouped[day]["transfer_count"] += 1
    return [
        {
            "date": day,
            "minted_raw_units": values["mint"],
            "burned_raw_units": values["burn"],
            "net_supply_change_raw_units": values["mint"] - values["burn"],
            "transfer_count": values["transfer_count"],
            "operation_count": values["operation_count"],
        }
        for day, values in sorted(grouped.items())
    ]


def net_address_flows(operations: list[dict]) -> dict[str, dict]:
    flows = collections.defaultdict(lambda: {"net": 0.0, "inflow": 0.0, "outflow": 0.0, "operations": 0})
    for row in operations:
        amount = float(row["amount_raw_units"])
        for sign, address in ((1.0, row["to"]), (-1.0, row["from"])):
            item = flows[address]
            item["net"] += sign * amount
            item["operations"] += 1
            if sign > 0:
                item["inflow"] += amount
            else:
                item["outflow"] += amount
    return {address: dict(values) for address, values in flows.items()}


def burn_time_pattern(operations: list[dict]) -> list[dict]:
    rows = []
    for row in operations:
        if row["type"] != "burn":
            continue
        dt = datetime.fromtimestamp(row["timestamp"], timezone.utc)
        rows.append({
            "utc": row["utc"],
            "time_utc": dt.time().isoformat(),
            "amount_raw_units": row["amount_raw_units"],
            "from": row["from"],
            "transaction_hash": row["transaction_hash"],
        })
    return rows


def counterparties(operations: list[dict], center_address: str) -> dict[str, float]:
    center = center_address.lower()
    out = collections.defaultdict(float)
    for row in operations:
        amount = float(row["amount_raw_units"])
        if row["to"] == center:
            out[row["from"]] += amount
        if row["from"] == center:
            out[row["to"]] -= amount
    return dict(sorted(out.items(), key=lambda item: abs(item[1]), reverse=True))


def summarize_operations(symbol: str, contract: str, start_unix: int, operations: list[dict], inventory_address: str | None = None, captured_utc: str | None = None) -> dict:
    minted = sum(float(row["amount_raw_units"]) for row in operations if row["type"] == "mint")
    burned = sum(float(row["amount_raw_units"]) for row in operations if row["type"] == "burn")
    flows = net_address_flows(operations)
    nonzero_external = {
        address: values for address, values in flows.items()
        if address != ZERO_ADDRESS and abs(values["net"]) > 1e-9
    }
    row = {
        "event_type": "bstock_reconciliation_history_summary",
        "research_only": True,
        "live_trading_authorized": False,
        "captured_utc": captured_utc or utc_now(),
        "symbol": symbol.upper(),
        "contract": contract.lower(),
        "start_unix": int(start_unix),
        "start_utc": datetime.fromtimestamp(int(start_unix), timezone.utc).isoformat(),
        "operation_count": len(operations),
        "mint_count": sum(1 for row in operations if row["type"] == "mint"),
        "burn_count": sum(1 for row in operations if row["type"] == "burn"),
        "transfer_count": sum(1 for row in operations if row["type"] == "transfer"),
        "minted_raw_units": minted,
        "burned_raw_units": burned,
        "net_supply_change_raw_units": minted - burned,
        "burn_to_mint_ratio": burned / minted if minted > 0 else None,
        "daily_totals": daily_totals(operations),
        "burn_time_pattern": burn_time_pattern(operations),
        "largest_net_address_flows": [
            {"address": address, **flows[address]}
            for address in sorted(nonzero_external, key=lambda item: abs(nonzero_external[item]["net"]), reverse=True)[:12]
        ],
        "indexer_caveat": "Binplorer indexer output; validate economically important rows against exact archive logs and totalSupply state",
    }
    if operations:
        row["first_operation_utc"] = operations[0]["utc"]
        row["last_operation_utc"] = operations[-1]["utc"]
    if inventory_address:
        inventory_address = inventory_address.lower()
        row["inventory_address"] = inventory_address
        row["inventory_net_flow"] = flows.get(inventory_address)
        row["inventory_counterparty_net_flows"] = counterparties(operations, inventory_address)
    return row


def parse_unix_utc(value: str) -> int:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--contract", required=True)
    parser.add_argument("--start-utc", required=True)
    parser.add_argument("--inventory-address")
    parser.add_argument("--max-pages", type=int, default=30)
    parser.add_argument("--sleep-secs", type=float, default=3.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start_unix = parse_unix_utc(args.start_utc)
    operations, fetch_meta = fetch_binplorer_operations(args.contract, start_unix, args.max_pages, args.sleep_secs)
    row = summarize_operations(args.symbol, args.contract, start_unix, operations, args.inventory_address)
    row.update(fetch_meta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"out": str(args.out), "operations": len(operations), "net_supply_change_raw_units": row["net_supply_change_raw_units"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
