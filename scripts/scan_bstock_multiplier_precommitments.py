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
            "scan_mode": "all_bstock_confirmed_checkpoint_batch_poll",
            "scan_latest_block": scan_meta.get("latest_block"),
        }
        rows.append(row)
    return rows


def seen_keys(rows: list[dict]) -> set[tuple[str, int]]:
    return {
        (str(row["transaction_hash"]), int(row["log_index"]))
        for row in rows
        if row.get("event_type") == "bstock_multiplier_exact_precommitment"
        and row.get("transaction_hash") and row.get("log_index") is not None
    }


def active_keys(rows: list[dict]) -> set[tuple[str, int]]:
    active = set()
    for row in rows:
        if not row.get("transaction_hash") or row.get("log_index") is None:
            continue
        key = (str(row["transaction_hash"]), int(row["log_index"]))
        if row.get("event_type") == "bstock_multiplier_exact_precommitment":
            active.add(key)
        elif row.get("event_type") == "bstock_multiplier_exact_precommitment_removed":
            active.discard(key)
    return active


def event_key(row: dict) -> tuple[str, int] | None:
    if not row.get("transaction_hash") or row.get("log_index") is None:
        return None
    return (str(row["transaction_hash"]), int(row["log_index"]))


def timestamp_missing_keys(rows: list[dict]) -> set[tuple[str, int]]:
    missing = set()
    confirmed = set()
    for row in rows:
        key = event_key(row)
        if key is None:
            continue
        event_type = row.get("event_type")
        if event_type == "bstock_multiplier_exact_precommitment_removed":
            missing.discard(key)
            confirmed.discard(key)
        elif event_type == "bstock_multiplier_exact_precommitment" and row.get("block_unix") is None and key not in confirmed:
            missing.add(key)
        elif event_type == "bstock_multiplier_exact_precommitment_confirmed" and row.get("block_unix") is not None:
            confirmed.add(key)
            missing.discard(key)
    return missing - confirmed


def confirmation_row(row: dict) -> dict:
    out = dict(row)
    out["event_type"] = "bstock_multiplier_exact_precommitment_confirmed"
    out["enrichment_of_event_type"] = "bstock_multiplier_exact_precommitment"
    out["enrichment_reason"] = "block_timestamp_backfilled_without_overwriting_unconfirmed_websocket_row"
    return out


def append_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def coverage_checkpoint(rows: list[dict], confirmation_blocks: int = 15) -> int | None:
    values = []
    for row in rows:
        if row.get("event_type") != "bstock_multiplier_precommitment_scan_heartbeat":
            continue
        if row.get("coverage_complete_through_block") is not None:
            value = int(row["coverage_complete_through_block"])
            if int(confirmation_blocks) == 0 and int(row.get("reorg_safety_blocks") or 0) != 32:
                value = max(0, value - 32)
            values.append(value)
        elif row.get("latest_block") is not None and not row.get("rpc_error_count"):
            # Legacy heartbeats used the unconfirmed chain head as their scan boundary.
            # Treat only the confirmed portion as covered, then rescan the rest contiguously.
            values.append(max(0, int(row["latest_block"]) - int(confirmation_blocks)))
    return max(values) if values else None


def covered_contract_symbols(rows: list[dict]) -> set[str]:
    covered = set()
    for row in rows:
        if row.get("event_type") != "bstock_multiplier_precommitment_scan_heartbeat":
            continue
        covered.update(str(symbol) for symbol in row.get("contract_symbols") or [])
    return covered


def scan_once(rpc_url: str, contracts: dict[str, str], out: Path, lookback_blocks: int = 499, confirmation_blocks: int = 15) -> dict:
    existing = read_jsonl(out)
    seen = active_keys(existing)
    chain_latest = int(single_result(rpc_batch(rpc_url, [{"method": "eth_blockNumber", "params": []}])[0]), 16)
    confirmed_latest = max(0, chain_latest - int(confirmation_blocks))
    coverage_latest = max(0, confirmed_latest - 32) if int(confirmation_blocks) == 0 else confirmed_latest
    previous_checkpoint = coverage_checkpoint(existing, confirmation_blocks)
    scan_start = max(0, confirmed_latest - int(lookback_blocks)) if previous_checkpoint is None else previous_checkpoint + 1
    complete_through = previous_checkpoint
    all_new_rows = []
    new_event_count = 0
    missing_timestamps = timestamp_missing_keys(existing)
    errors = []
    raw_event_count = 0

    def collect_rows(scan_contracts: dict[str, str], start_block: int, end_block: int) -> bool:
        nonlocal complete_through, raw_event_count, new_event_count
        chunk_start = int(start_block)
        while chunk_start <= int(end_block):
            chunk_end = min(int(end_block), chunk_start + int(lookback_blocks))
            logs, chunk_errors = scan_range_logs(rpc_url, scan_contracts, chunk_start, chunk_end)
            if chunk_errors:
                errors.extend(chunk_errors)
                return False
            rows = event_rows(logs, rpc_url, {"latest_block": chunk_end})
            raw_event_count += len(rows)
            new_rows = []
            confirmations = []
            for row in rows:
                key = event_key(row)
                if key is None:
                    continue
                if key not in seen:
                    new_rows.append(row)
                elif key in missing_timestamps and row.get("block_unix") is not None:
                    confirmations.append(confirmation_row(row))
                    missing_timestamps.discard(key)
            all_new_rows.extend(new_rows + confirmations)
            new_event_count += len(new_rows)
            seen.update(event_key(row) for row in rows if event_key(row) is not None)
            if scan_contracts == contracts:
                complete_through = min(chunk_end, coverage_latest)
            chunk_start = chunk_end + 1
        return True

    has_prior_heartbeat = any(row.get("event_type") == "bstock_multiplier_precommitment_scan_heartbeat" for row in existing)
    previously_covered = covered_contract_symbols(existing) & set(contracts)
    new_symbols = set() if not has_prior_heartbeat else set(contracts) - previously_covered
    newly_covered = set()
    if new_symbols:
        new_contracts = {symbol: contracts[symbol] for symbol in sorted(new_symbols)}
        backfill_start = max(0, confirmed_latest - int(lookback_blocks))
        saved_checkpoint = complete_through
        if collect_rows(new_contracts, backfill_start, confirmed_latest):
            newly_covered = new_symbols
        complete_through = saved_checkpoint

    normal_complete = collect_rows(contracts, scan_start, confirmed_latest)
    if not has_prior_heartbeat and normal_complete:
        covered_now = set(contracts)
    else:
        covered_now = previously_covered | newly_covered
    scan_complete = not errors and normal_complete
    heartbeat = {
        "event_type": "bstock_multiplier_precommitment_scan_heartbeat",
        "research_only": True,
        "captured_utc": utc_now(),
        "contract_count": len(contracts),
        "contract_symbols": sorted(covered_now),
        "new_contract_symbols": sorted(new_symbols),
        "start_block": scan_start,
        "latest_block": confirmed_latest,
        "chain_head_block": chain_latest,
        "confirmation_blocks": int(confirmation_blocks),
        "coverage_complete_through_block": complete_through,
        "reorg_safety_blocks": 32 if int(confirmation_blocks) == 0 else 0,
        "scan_complete": scan_complete,
        "raw_event_count": raw_event_count,
        "new_event_count": new_event_count,
        "rpc_error_count": len(errors),
        "rpc_errors": errors,
    }
    append_rows(out, all_new_rows + [heartbeat])
    return {
        "new_events": new_event_count,
        "raw_events": raw_event_count,
        "contracts": len(contracts),
        "errors": len(errors),
        "scan_complete": scan_complete,
        "coverage_complete_through_block": complete_through,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rpc-url", default="https://bsc.publicnode.com")
    parser.add_argument("--rwa-path", type=Path, default=DEFAULT_RWA_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--lookback-blocks", type=int, default=499)
    parser.add_argument("--interval-secs", type=float, default=30.0)
    parser.add_argument("--confirmation-blocks", type=int, default=15)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    while True:
        try:
            contracts = contracts_from_assets(latest_assets(read_jsonl(args.rwa_path)))
            if not contracts:
                raise ValueError("no bStock contracts in RWA snapshot")
            result = scan_once(args.rpc_url, contracts, args.out, args.lookback_blocks, args.confirmation_blocks)
            print(json.dumps({"utc": utc_now(), **result}, sort_keys=True), flush=True)
            failed = bool(result.get("errors")) or not bool(result.get("scan_complete"))
        except Exception as exc:
            print(json.dumps({"utc": utc_now(), "error": repr(exc)}, sort_keys=True), flush=True)
            failed = True
        if args.once:
            return 1 if failed else 0
        time.sleep(args.interval_secs)


if __name__ == "__main__":
    sys.exit(main())
