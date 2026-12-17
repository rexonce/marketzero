"""Low-latency websocket watcher for exact bStock multiplier precommitments."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.scan_bstock_multiplier_precommitments import (
    DEFAULT_RWA_PATH,
    MULTIPLIER_TOPIC,
    append_rows,
    contracts_from_assets,
    event_rows,
    latest_assets,
    read_jsonl,
    seen_keys,
)


def subscription_params(contracts: dict[str, str]) -> dict:
    return {"address": sorted(contracts.values()), "topics": [MULTIPLIER_TOPIC]}


def log_symbol(log: dict, contracts: dict[str, str]) -> str | None:
    by_address = {str(address).lower(): symbol for symbol, address in contracts.items()}
    return by_address.get(str(log.get("address") or "").lower())


async def watch(ws_url: str, rpc_url: str, contracts: dict[str, str], out: Path) -> None:
    seen = seen_keys(read_jsonl(out))
    while True:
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
                async for message in ws:
                    body = json.loads(message)
                    result = ((body.get("params") or {}).get("result") or {})
                    if not result.get("transactionHash"):
                        continue
                    symbol = log_symbol(result, contracts)
                    key = (str(result.get("transactionHash")), int(result.get("logIndex", "0x0"), 16))
                    if not symbol or key in seen:
                        continue
                    rows = event_rows([(symbol, result)], rpc_url, {"latest_block": int(result.get("blockNumber", "0x0"), 16)})
                    for row in rows:
                        row["scan_mode"] = "all_bstock_websocket_log_subscription"
                    append_rows(out, rows)
                    seen.update((str(row.get("transaction_hash")), int(row.get("log_index") or 0)) for row in rows)
                    for row in rows:
                        print(json.dumps({"symbol": row.get("symbol"), "tx": row.get("transaction_hash"), "effective_at_utc": row.get("effective_at_utc")}), flush=True)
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
    contracts = contracts_from_assets(latest_assets(read_jsonl(args.rwa_path)))
    if not contracts:
        raise SystemExit("no bStock contracts available")
    asyncio.run(watch(args.ws_url, args.rpc_url, contracts, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
