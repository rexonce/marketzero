"""Watch public bStock ERC-20 Transfer events with causal scan coverage.

Mint/burn/transfer flows are needed to interpret multiplier adjustments:
supply created after a record date can dilute or interact with a global
ERC-8056 multiplier.  This recorder uses only public BSC JSON-RPC endpoints
and writes both decoded transfers and scan-heartbeat coverage rows.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.bstock_multiplier_recorder import CONTRACTS, RPC_ENDPOINTS, append_jsonl, utc_now

TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
ZERO_ADDRESS = "0x0000000000000000000000000000000000000000"


def rpc_call(session: requests.Session, endpoint: str, method: str, params: list, timeout_secs: float):
    payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    response = session.post(endpoint, json=payload, timeout=timeout_secs)
    response.raise_for_status()
    body = response.json()
    if "error" in body:
        raise ValueError(str(body["error"]))
    return body.get("result")


def rpc_with_fallback(session: requests.Session, method: str, params: list, timeout_secs: float):
    errors = []
    for endpoint in RPC_ENDPOINTS:
        try:
            return rpc_call(session, endpoint, method, params, timeout_secs), endpoint, None
        except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"{endpoint}: {exc}")
    return None, None, "; ".join(errors)


def topic_address(topic: str) -> str:
    return "0x" + topic[-40:].lower()


def decode_transfer_log(log: dict, symbol: str, contract: str, block_timestamp_unix: int | None) -> dict:
    if len(log.get("topics") or []) != 3:
        raise ValueError("erc20 Transfer log must have exactly three topics")
    value = int(log["data"], 16) / 1e18
    from_address = topic_address(log["topics"][1])
    to_address = topic_address(log["topics"][2])
    if from_address == ZERO_ADDRESS:
        transfer_type = "mint"
    elif to_address == ZERO_ADDRESS:
        transfer_type = "burn"
    else:
        transfer_type = "transfer"
    return {
        "event_type": "bstock_transfer",
        "research_only": True,
        "symbol": symbol,
        "contract": contract,
        "transfer_type": transfer_type,
        "from": from_address,
        "to": to_address,
        "amount_raw_units": value,
        "block_number": int(log["blockNumber"], 16),
        "block_timestamp_unix": block_timestamp_unix,
        "block_timestamp_utc": None if block_timestamp_unix is None else datetime.fromtimestamp(block_timestamp_unix, tz=timezone.utc).isoformat(),
        "transaction_hash": log["transactionHash"],
        "log_index": int(log["logIndex"], 16),
    }


def load_state(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def scan_contract(session: requests.Session, symbol: str, contract: str, start_block: int, end_block: int, timeout_secs: float, chunk_blocks: int) -> tuple[list[dict], list[str]]:
    logs = []
    errors = []
    for chunk_start in range(start_block, end_block + 1, chunk_blocks):
        chunk_end = min(end_block, chunk_start + chunk_blocks - 1)
        result, endpoint, error = rpc_with_fallback(
            session,
            "eth_getLogs",
            [{"address": contract, "topics": [TRANSFER_TOPIC], "fromBlock": hex(chunk_start), "toBlock": hex(chunk_end)}],
            timeout_secs,
        )
        if error:
            errors.append(error)
            continue
        logs.extend(result or [])
    rows = []
    block_times: dict[int, tuple[int | None, str | None]] = {}
    for log in logs:
        block_number = int(log["blockNumber"], 16)
        if block_number not in block_times:
            block, _, block_error = rpc_with_fallback(session, "eth_getBlockByNumber", [hex(block_number), False], timeout_secs)
            if block_error or not block:
                block_times[block_number] = (None, block_error or "missing block")
            else:
                block_times[block_number] = (int(block["timestamp"], 16), None)
        timestamp, timestamp_error = block_times[block_number]
        try:
            row = decode_transfer_log(log, symbol, contract, timestamp)
            if timestamp_error is not None:
                row["block_timestamp_error"] = timestamp_error
            rows.append(row)
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"decode {log.get('transactionHash')}: {exc}")
    if errors:
        return [], errors
    return rows, errors


def scan_once(out: Path, state_path: Path, symbols: list[str], timeout_secs: float, chunk_blocks: int, lookback_blocks: int, confirmations: int) -> dict:
    if chunk_blocks <= 0:
        raise ValueError("chunk_blocks must be positive")
    if lookback_blocks < 0 or confirmations < 0:
        raise ValueError("lookback_blocks and confirmations must be non-negative")
    session = requests.Session()
    state = load_state(state_path)
    symbol_summaries = {}
    for symbol in symbols:
        contract = CONTRACTS.get(symbol)
        if not contract:
            symbol_summaries[symbol] = {"error": "contract address unavailable"}
            continue
        latest_hex, endpoint, error = rpc_with_fallback(session, "eth_blockNumber", [], timeout_secs)
        if error or latest_hex is None:
            symbol_summaries[symbol] = {"error": error or "missing latest block"}
            continue
        latest = int(latest_hex, 16)
        end_block = max(0, latest - confirmations)
        key = symbol.lower()
        previous_cursor = state.get(key, {}).get("last_scanned_block")
        if previous_cursor is None:
            start_block = max(0, end_block - lookback_blocks)
            cursor = start_block - 1
        else:
            cursor = int(previous_cursor)
            start_block = cursor + 1
        if start_block > end_block:
            rows, errors = [], []
        else:
            rows, errors = scan_contract(session, symbol, contract, start_block, end_block, timeout_secs, chunk_blocks)
        scan_error = "; ".join(errors) if errors else None
        if scan_error is not None:
            rows = []
        elif start_block <= end_block:
            cursor = end_block
        for row in rows:
            row["captured_utc"] = utc_now()
            row["captured_ms"] = int(time.time() * 1000)
            append_jsonl(out, row)
        state[key] = {"last_scanned_block": cursor, "contract": contract, "updated_utc": utc_now()}
        symbol_summaries[symbol] = {
            "contract": contract,
            "latest_block": latest,
            "start_block": start_block,
            "end_block": end_block,
            "transfers": len(rows),
            "mints": sum(1 for row in rows if row["transfer_type"] == "mint"),
            "burns": sum(1 for row in rows if row["transfer_type"] == "burn"),
            "rpc": endpoint,
        }
        if scan_error is not None:
            symbol_summaries[symbol]["error"] = scan_error
    save_state(state_path, state)
    heartbeat = {
        "event_type": "bstock_transfer_scan_heartbeat",
        "research_only": True,
        "captured_utc": utc_now(),
        "captured_ms": int(time.time() * 1000),
        "source": "public_bsc_json_rpc_transfer_logs",
        "symbols": symbol_summaries,
    }
    append_jsonl(out, heartbeat)
    return heartbeat


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--state-path", type=Path, required=True)
    parser.add_argument("--symbols", nargs="+", default=["MUU"])
    parser.add_argument("--timeout-secs", type=float, default=10.0)
    parser.add_argument("--chunk-blocks", type=int, default=500)
    parser.add_argument("--lookback-blocks", type=int, default=2000)
    parser.add_argument("--confirmations", type=int, default=5)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--interval-secs", type=float, default=60.0)
    args = parser.parse_args()
    symbols = [str(symbol).upper() for symbol in args.symbols]
    while True:
        try:
            heartbeat = scan_once(args.out, args.state_path, symbols, float(args.timeout_secs), int(args.chunk_blocks), int(args.lookback_blocks), int(args.confirmations))
            print(json.dumps({"symbols": len(heartbeat["symbols"]), "transfers": sum(item.get("transfers", 0) for item in heartbeat["symbols"].values())}), flush=True)
        except Exception as exc:  # keep the forward tape alive through transient failures
            print(json.dumps({"error": str(exc)}), file=sys.stderr, flush=True)
        if not args.loop:
            return 0
        time.sleep(float(args.interval_secs))


if __name__ == "__main__":
    sys.exit(main())
