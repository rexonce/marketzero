"""Low-latency websocket trigger for exact bStock multiplier precommitment scans."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.scan_bstock_multiplier_precommitments import (
    DEFAULT_RWA_PATH,
    MULTIPLIER_TOPIC,
    append_rows,
    contracts_from_assets,
    latest_assets,
    read_jsonl,
    scan_once,
)


def subscription_params(contracts: dict[str, str]) -> dict:
    return {"address": sorted(contracts.values()), "topics": [MULTIPLIER_TOPIC]}


def log_symbol(log: dict, contracts: dict[str, str]) -> str | None:
    by_address = {str(address).lower(): symbol for symbol, address in contracts.items()}
    return by_address.get(str(log.get("address") or "").lower())


def removal_row(log: dict, contracts: dict[str, str]) -> dict:
    return {
        "event_type": "bstock_multiplier_exact_precommitment_removed",
        "research_only": True,
        "live_trading_authorized": False,
        "symbol": log_symbol(log, contracts),
        "contract": str(log.get("address") or "").lower(),
        "transaction_hash": log.get("transactionHash"),
        "log_index": int(log.get("logIndex", "0x0"), 16),
        "block_number": int(log.get("blockNumber", "0x0"), 16),
        "removed": True,
    }


def load_contracts(rwa_path: Path) -> dict[str, str]:
    return contracts_from_assets(latest_assets(read_jsonl(rwa_path)))


def scan_current(rpc_url: str, rwa_path: Path, out: Path) -> dict[str, str]:
    contracts = load_contracts(rwa_path)
    if contracts:
        try:
            scan_once(rpc_url, contracts, out, lookback_blocks=499, confirmation_blocks=0)
        except Exception as exc:
            print(json.dumps({"status": "precommitment_scan_error", "error": repr(exc)}), flush=True)
    return contracts


async def watch(ws_url: str, rpc_url: str, rwa_path: Path, out: Path) -> None:
    while True:
        contracts = scan_current(rpc_url, rwa_path, out)
        if not contracts:
            await asyncio.sleep(5.0)
            continue
        try:
            async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20, max_queue=1000) as ws:
                await ws.send(json.dumps({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "eth_subscribe",
                    "params": ["logs", subscription_params(contracts)],
                }))
                response = json.loads(await ws.recv())
                if response.get("error"):
                    raise RuntimeError(response["error"])
                print(json.dumps({"status": "subscribed", "contracts": len(contracts), "subscription": response.get("result")}), flush=True)
                while True:
                    try:
                        message = await asyncio.wait_for(ws.recv(), timeout=5.0)
                    except asyncio.TimeoutError:
                        refreshed = scan_current(rpc_url, rwa_path, out)
                        if refreshed != contracts:
                            break
                        contracts = refreshed
                        continue
                    body = json.loads(message)
                    result = ((body.get("params") or {}).get("result") or {})
                    if not result.get("transactionHash"):
                        continue
                    if result.get("removed"):
                        append_rows(out, [removal_row(result, contracts)])
                        print(json.dumps({"status": "reorg_removal_recorded", "tx": result.get("transactionHash")}), flush=True)
                        continue
                    refreshed = scan_current(rpc_url, rwa_path, out)
                    if refreshed != contracts:
                        break
                    contracts = refreshed
        except Exception as exc:
            print(json.dumps({"status": "websocket_reconnecting", "error": repr(exc)}), flush=True)
            await asyncio.sleep(2.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ws-url", default="wss://bsc.publicnode.com")
    parser.add_argument("--rpc-url", default="https://bsc.publicnode.com")
    parser.add_argument("--rwa-path", type=Path, default=DEFAULT_RWA_PATH)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(watch(args.ws_url, args.rpc_url, args.rwa_path, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
