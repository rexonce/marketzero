"""Scan exact BEP-8056 UIMultiplierUpdated events for bStock contracts.

This is a post-event evidence collector: it does not alter trading decisions and
never requires credentials.  It uses public BSC JSON-RPC endpoints only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

UI_MULTIPLIER_UPDATED_TOPIC = "0x2205df4534432b2f60654a3fdb48737ffdaf3e9edb1a498bd985bc026b15b055"
DEFAULT_LOG_RPC = "https://bsc.api.pocket.network"
DEFAULT_BLOCK_RPC = "https://bsc.publicnode.com"
MAX_LOG_SPAN = 500


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).isoformat()


def parse_ms(value: str) -> int:
    return int(datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp() * 1000)


def rpc_call(rpc_url: str, method: str, params: list[Any], timeout: float = 20.0) -> Any:
    response = requests.post(
        rpc_url,
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    if "error" in payload:
        raise RuntimeError(payload["error"])
    return payload.get("result")


def block_timestamp(rpc_url: str, block_number: int) -> int:
    block = rpc_call(rpc_url, "eth_getBlockByNumber", [hex(int(block_number)), False])
    if not block:
        raise RuntimeError(f"missing block {block_number}")
    return int(block["timestamp"], 16)


def latest_block(rpc_url: str) -> int:
    return int(rpc_call(rpc_url, "eth_blockNumber", []), 16)


def find_block_at_or_after(rpc_url: str, timestamp_unix: int) -> int:
    lo = 1
    hi = latest_block(rpc_url)
    while lo < hi:
        mid = (lo + hi) // 2
        if block_timestamp(rpc_url, mid) < int(timestamp_unix):
            lo = mid + 1
        else:
            hi = mid
    return lo


def parse_uint256_words(data: str) -> list[int]:
    raw = data[2:] if data.startswith("0x") else data
    return [int(raw[index:index + 64], 16) for index in range(0, len(raw), 64) if len(raw[index:index + 64]) == 64]


def parse_multiplier_event(log: dict, block_unix: int | None = None) -> dict:
    values = parse_uint256_words(str(log.get("data") or "0x"))
    if len(values) < 3:
        raise ValueError("UIMultiplierUpdated log has fewer than three uint256 words")
    block_number = int(log["blockNumber"], 16)
    out = {
        "block_number": block_number,
        "transaction_hash": log.get("transactionHash"),
        "log_index": int(log.get("logIndex", "0x0"), 16),
        "old_multiplier": values[0] / 1e18,
        "new_multiplier": values[1] / 1e18,
        "effective_at_unix": values[2],
        "effective_at_utc": datetime.fromtimestamp(values[2], timezone.utc).isoformat(),
    }
    if block_unix is not None:
        out["block_unix"] = int(block_unix)
        out["block_utc"] = datetime.fromtimestamp(int(block_unix), timezone.utc).isoformat()
    return out


def scan_contract_events(
    contract: str,
    start_block: int,
    end_block: int,
    log_rpc_url: str = DEFAULT_LOG_RPC,
    block_rpc_url: str = DEFAULT_BLOCK_RPC,
    sleep_secs: float = 0.05,
) -> list[dict]:
    """Collect multiplier events in a bounded block range, oldest first."""
    events = []
    for start in range(int(start_block), int(end_block) + 1, MAX_LOG_SPAN):
        end = min(int(end_block), start + MAX_LOG_SPAN - 1)
        params = [{
            "fromBlock": hex(start),
            "toBlock": hex(end),
            "address": contract,
            "topics": [UI_MULTIPLIER_UPDATED_TOPIC],
        }]
        logs = None
        last_error = None
        for attempt in range(4):
            try:
                logs = rpc_call(log_rpc_url, "eth_getLogs", params)
                break
            except Exception as exc:  # transient public-RPC archive gaps/rate limits
                last_error = exc
                time.sleep(0.4 * (2 ** attempt))
        if logs is None:
            raise RuntimeError(f"eth_getLogs failed for blocks {start}-{end}: {last_error}")
        for log in logs:
            block_number = int(log["blockNumber"], 16)
            try:
                block_unix = int(log.get("blockTimestamp", "0x0"), 16)
            except (TypeError, ValueError):
                block_unix = 0
            if not block_unix:
                block_unix = block_timestamp(block_rpc_url, block_number)
            events.append(parse_multiplier_event(log, block_unix))
        if sleep_secs:
            time.sleep(float(sleep_secs))
    return sorted(events, key=lambda row: (row["block_number"], row["log_index"]))


def load_latest_contracts(multiplier_snapshot_path: Path) -> dict[str, str]:
    rows = [json.loads(line) for line in multiplier_snapshot_path.read_text().splitlines() if line.strip()]
    for row in reversed(rows):
        if row.get("event_type") != "bstock_multiplier_snapshot":
            continue
        return {
            str(symbol).upper(): str(item["contract"])
            for symbol, item in (row.get("symbols") or {}).items()
            if item.get("contract")
        }
    return {}


def load_registry_contracts(paths: list[Path] | None) -> dict[str, str]:
    contracts = {}
    for path in paths or []:
        if not path.exists():
            continue
        text = path.read_text()
        try:
            payload = json.loads(text)
            rows = payload.get("rows") or []
        except json.JSONDecodeError:
            rows = []
            for line in reversed(text.splitlines()):
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows = payload.get("assets") or payload.get("rows") or []
                if rows:
                    break
        for row in rows:
            contract = row.get("contract") or row.get("contractAddress")
            if row.get("ticker") and contract:
                contracts[str(row["ticker"]).upper()] = str(contract)
    return contracts


def existing_event_keys(path: Path) -> set[tuple[str, str, int]]:
    keys = set()
    if not path.exists():
        return keys
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event_type") == "bstock_multiplier_exact_event":
            keys.add((str(row.get("symbol")), str(row.get("transaction_hash")), int(row.get("log_index") or 0)))
    return keys


def scan_symbols(
    symbols: list[str],
    contracts: dict[str, str],
    start_ms: int,
    end_ms: int,
    log_rpc_url: str = DEFAULT_LOG_RPC,
    block_rpc_url: str = DEFAULT_BLOCK_RPC,
) -> list[dict]:
    start_block = find_block_at_or_after(block_rpc_url, start_ms // 1000)
    end_block = find_block_at_or_after(block_rpc_url, end_ms // 1000)
    rows = []
    for symbol in symbols:
        key = symbol.upper()
        contract = contracts.get(key)
        if not contract:
            rows.append({"event_type": "bstock_multiplier_exact_event_scan", "symbol": key, "status": "missing_contract"})
            continue
        events = scan_contract_events(contract, start_block, end_block, log_rpc_url, block_rpc_url)
        if not events:
            rows.append({
                "event_type": "bstock_multiplier_exact_event_scan",
                "symbol": key,
                "contract": contract,
                "status": "no_events_in_window",
                "start_block": start_block,
                "end_block": end_block,
                "scanned_utc": utc_now(),
            })
            continue
        for event in events:
            rows.append({
                "event_type": "bstock_multiplier_exact_event",
                "research_only": True,
                "symbol": key,
                "contract": contract,
                "scan_start_utc": iso_ms(start_ms),
                "scan_end_utc": iso_ms(end_ms),
                "scanned_utc": utc_now(),
                "source": "public_bsc_json_rpc_eth_getLogs",
                **event,
            })
    return rows


def parse_contract_overrides(values: list[str] | None) -> dict[str, str]:
    overrides = {}
    for value in values or []:
        symbol, sep, contract = value.partition("=")
        if not sep or not symbol.strip() or not contract.strip():
            raise ValueError("contract overrides must use SYMBOL=0x... format")
        overrides[symbol.strip().upper()] = contract.strip()
    return overrides


def append_new_rows(path: Path, rows: list[dict]) -> int:
    existing = existing_event_keys(path)
    new_rows = []
    for row in rows:
        if row.get("event_type") == "bstock_multiplier_exact_event":
            key = (str(row.get("symbol")), str(row.get("transaction_hash")), int(row.get("log_index") or 0))
            if key in existing:
                continue
            existing.add(key)
        new_rows.append(row)
    if new_rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for row in new_rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
    return len(new_rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--multiplier-snapshot-path", type=Path, required=True)
    parser.add_argument("--symbols", nargs="+", required=True)
    parser.add_argument("--start-utc", required=True)
    parser.add_argument("--end-utc", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log-rpc-url", default=DEFAULT_LOG_RPC)
    parser.add_argument("--block-rpc-url", default=DEFAULT_BLOCK_RPC)
    parser.add_argument("--contract-registry", type=Path, action="append", default=[], help="Optional bstock contract registry JSON; repeatable")
    parser.add_argument("--contract", action="append", default=[], help="Optional SYMBOL=0x... contract override; repeatable")
    args = parser.parse_args()
    contracts = load_registry_contracts(args.contract_registry)
    contracts.update(load_latest_contracts(args.multiplier_snapshot_path))
    contracts.update(parse_contract_overrides(args.contract))
    rows = scan_symbols(
        [symbol.upper() for symbol in args.symbols],
        contracts,
        parse_ms(args.start_utc),
        parse_ms(args.end_utc),
        args.log_rpc_url,
        args.block_rpc_url,
    )
    new_count = append_new_rows(args.out, rows)
    print(json.dumps({"rows": len(rows), "new_rows": new_count, "events": sum(row.get("event_type") == "bstock_multiplier_exact_event" for row in rows)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
