"""Scan all public bStock contracts for exact ERC-8056 multiplier precommitments."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

MULTIPLIER_TOPIC = "0x2205df4534432b2f60654a3fdb48737ffdaf3e9edb1a498bd985bc026b15b055"
DEFAULT_RWA_PATH = Path("/home/ubuntu/repos/marketzero/artifacts/bstock_rwa_public_snapshots.jsonl")
DEFAULT_OUT = Path("/home/ubuntu/repos/marketzero/artifacts/bstock_multiplier_precommitment_watch.jsonl")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def latest_assets(rows: list[dict]) -> list[dict]:
    for row in reversed(rows):
        assets = row.get("assets")
        if isinstance(assets, list) and assets:
            return assets
    return []


def contracts_from_assets(assets: list[dict]) -> dict[str, str]:
    out = {}
    for row in assets:
        symbol = str(row.get("symbol") or row.get("ticker") or "").upper()
        contract = str(row.get("contract") or "").lower()
        if symbol and contract.startswith("0x") and len(contract) == 42:
            out[symbol] = contract
    return dict(sorted(out.items()))


def rpc_batch(url: str, calls: list[dict], timeout_secs: float = 20.0) -> list[dict]:
    payload = []
    for idx, call in enumerate(calls):
        payload.append({"jsonrpc": "2.0", "id": idx + 1, "method": call["method"], "params": call["params"]})
    response = requests.post(url, json=payload, timeout=timeout_secs)
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, list):
        raise ValueError("batch RPC response was not a list")
    return sorted(body, key=lambda row: int(row.get("id") or 0))


def single_result(row: dict) -> object:
    if "error" in row:
        raise RuntimeError(row["error"])
    return row.get("result")


def scan_range_logs(rpc_url: str, contracts: dict[str, str], start_block: int, end_block: int, addresses_per_query: int = 10) -> tuple[list[tuple[str, dict]], list[dict]]:
    address_map = {contract.lower(): symbol for symbol, contract in contracts.items()}
    addresses = sorted(address_map)
    calls = []
    for index in range(0, len(addresses), int(addresses_per_query)):
        calls.append({
            "method": "eth_getLogs",
            "params": [{
                "fromBlock": hex(int(start_block)),
                "toBlock": hex(int(end_block)),
                "address": addresses[index:index + int(addresses_per_query)],
                "topics": [MULTIPLIER_TOPIC],
            }],
        })
    rows = rpc_batch(rpc_url, calls)
    logs = []
    errors = []
    for row in rows:
        if "error" in row:
            errors.append({"error": row["error"], "start_block": start_block, "end_block": end_block})
            continue
        for log in row.get("result") or []:
            symbol = address_map.get(str(log.get("address") or "").lower())
            if symbol:
                logs.append((symbol, log))
    return logs, errors


def scan_contracts(rpc_url: str, contracts: dict[str, str], lookback_blocks: int = 499) -> tuple[list[tuple[str, dict]], dict]:
    block_call = rpc_batch(rpc_url, [{"method": "eth_blockNumber", "params": []}])
    latest = int(single_result(block_call[0]), 16)
    start = max(0, latest - int(lookback_blocks))
    logs, errors = scan_range_logs(rpc_url, contracts, start, latest)
    return logs, {"latest_block": latest, "start_block": start, "contract_count": len(contracts), "errors": errors}


def data_words(data: str) -> list[int]:
    raw = data[2:] if data.startswith("0x") else data
    return [int(raw[i:i + 64], 16) for i in range(0, len(raw), 64) if len(raw[i:i + 64]) == 64]


def block_times(rpc_url: str, block_numbers: list[int]) -> dict[int, int]:
    unique = sorted(set(block_numbers))
    if not unique:
        return {}
    rows = rpc_batch(rpc_url, [{"method": "eth_getBlockByNumber", "params": [hex(number), False]} for number in unique])
    out = {}
    for number, row in zip(unique, rows):
        block = single_result(row)
        if block:
            out[number] = int(block["timestamp"], 16)
    return out


def event_rows(logs: list[tuple[str, dict]], rpc_url: str, scan_meta: dict) -> list[dict]:
    block_numbers = [int(log["blockNumber"], 16) for _symbol, log in logs]
    timestamps = block_times(rpc_url, block_numbers)
    rows = []
    for symbol, log in logs:
        vals = data_words(str(log.get("data") or "0x"))
        if len(vals) < 3:
            continue
        block_number = int(log["blockNumber"], 16)
        block_unix = timestamps.get(block_number)
        row = {
            "event_type": "bstock_multiplier_exact_precommitment",
            "research_only": True,
            "live_trading_authorized": False,
            "symbol": symbol,
            "contract": str(log.get("address") or "").lower(),
            "block_number": block_number,
            "transaction_hash": log.get("transactionHash"),
            "log_index": int(log.get("logIndex", "0x0"), 16),
            "old_multiplier": vals[0] / 1e18,
            "new_multiplier": vals[1] / 1e18,
            "effective_at_unix": vals[2],
            "effective_at_utc": datetime.fromtimestamp(vals[2], timezone.utc).isoformat(),
            "block_unix": block_unix,
            "block_utc": datetime.fromtimestamp(block_unix, timezone.utc).isoformat() if block_unix else None,
            "captured_utc": utc_now(),
            "lead_seconds": vals[2] - block_unix if block_unix else None,
            "scan_mode": "all_bstock_recent_block_batch_poll",
            "scan_latest_block": scan_meta.get("latest_block"),
        }
        rows.append(row)
    return rows


def seen_keys(rows: list[dict]) -> set[tuple[str, int]]:
    out = set()
    for row in rows:
        if row.get("transaction_hash") and row.get("log_index") is not None:
            out.add((str(row["transaction_hash"]), int(row["log_index"])))
    return out


def append_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def scan_once(rpc_url: str, contracts: dict[str, str], out: Path, lookback_blocks: int = 499, catchup: bool = True) -> dict:
    existing = read_jsonl(out)
    seen = seen_keys(existing)
    all_new_rows = []
    errors = []
    latest_scanned = None
    if catchup:
        heartbeats = [row for row in existing if row.get("event_type") == "bstock_multiplier_precommitment_scan_heartbeat" and row.get("latest_block") is not None]
        if heartbeats:
            previous_latest = max(int(row["latest_block"]) for row in heartbeats)
            current_latest = int(single_result(rpc_batch(rpc_url, [{"method": "eth_blockNumber", "params": []}])[0]), 16)
            if current_latest - previous_latest > int(lookback_blocks):
                # Re-scan any sleep/restart gap in RPC-sized chunks. One log query covers every contract.
                chunk_start = previous_latest + 1
                while chunk_start <= current_latest:
                    chunk_end = min(current_latest, chunk_start + int(lookback_blocks))
                    logs, chunk_errors = scan_range_logs(rpc_url, contracts, chunk_start, chunk_end)
                    rows = event_rows(logs, rpc_url, {"latest_block": chunk_end})
                    all_new_rows.extend(row for row in rows if (str(row.get("transaction_hash")), int(row.get("log_index") or 0)) not in seen)
                    seen.update((str(row.get("transaction_hash")), int(row.get("log_index") or 0)) for row in rows)
                    errors.extend(chunk_errors)
                    latest_scanned = chunk_end
                    chunk_start = chunk_end + 1
    logs, meta = scan_contracts(rpc_url, contracts, lookback_blocks)
    rows = event_rows(logs, rpc_url, meta)
    new_rows = [row for row in rows if (str(row.get("transaction_hash")), int(row.get("log_index") or 0)) not in seen]
    all_new_rows.extend(new_rows)
    errors.extend(meta.get("errors") or [])
    latest_scanned = meta["latest_block"] if latest_scanned is None else max(latest_scanned, meta["latest_block"])
    heartbeat = {
        "event_type": "bstock_multiplier_precommitment_scan_heartbeat",
        "research_only": True,
        "captured_utc": utc_now(),
        "contract_count": meta["contract_count"],
        "start_block": meta["start_block"],
        "latest_block": latest_scanned,
        "raw_event_count": len(rows),
        "new_event_count": len(all_new_rows),
        "rpc_error_count": len(errors),
        "rpc_errors": errors,
    }
    append_rows(out, all_new_rows + [heartbeat])
    return {"new_events": len(all_new_rows), "raw_events": len(rows), "contracts": meta["contract_count"], "errors": len(errors)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rpc-url", default="https://bsc.publicnode.com")
    parser.add_argument("--rwa-path", type=Path, default=DEFAULT_RWA_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--lookback-blocks", type=int, default=499)
    parser.add_argument("--interval-secs", type=float, default=30.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    while True:
        try:
            contracts = contracts_from_assets(latest_assets(read_jsonl(args.rwa_path)))
            if not contracts:
                raise ValueError("no bStock contracts in RWA snapshot")
            result = scan_once(args.rpc_url, contracts, args.out, args.lookback_blocks)
            print(json.dumps({"utc": utc_now(), **result}, sort_keys=True), flush=True)
        except Exception as exc:
            print(json.dumps({"utc": utc_now(), "error": repr(exc)}, sort_keys=True), flush=True)
        if args.once:
            return 0
        time.sleep(args.interval_secs)


if __name__ == "__main__":
    sys.exit(main())
