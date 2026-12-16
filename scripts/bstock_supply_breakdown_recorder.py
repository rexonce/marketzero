"""Record public bStock supply split across labeled operational addresses."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

BALANCE_OF_SELECTOR = "0x70a08231"
TOTAL_SUPPLY_SELECTOR = "0x18160ddd"
RPC_ENDPOINTS = ["https://bsc.publicnode.com", "https://bsc-rpc.publicnode.com", "https://bsc.api.pocket.network"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def rpc_call(session: requests.Session, endpoint: str, method: str, params: list, timeout_secs: float):
    response = session.post(endpoint, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, timeout=timeout_secs)
    response.raise_for_status()
    body = response.json()
    if "error" in body:
        raise ValueError(str(body["error"]))
    return body.get("result")


def eth_call(session: requests.Session, contract: str, data: str, timeout_secs: float):
    errors = []
    for endpoint in RPC_ENDPOINTS:
        try:
            return rpc_call(session, endpoint, "eth_call", [{"to": contract, "data": data}, "latest"], timeout_secs), endpoint, None
        except Exception as exc:
            errors.append(f"{endpoint}: {exc}")
    return None, None, "; ".join(errors)


def uint256_hex_quantity(result: str | None) -> float | None:
    return None if result is None else int(result, 16) / 1e18


def balance_of(session: requests.Session, contract: str, address: str, timeout_secs: float) -> tuple[float | None, str | None]:
    data = BALANCE_OF_SELECTOR + "0" * 24 + address.lower().removeprefix("0x")
    result, _, error = eth_call(session, contract, data, timeout_secs)
    return uint256_hex_quantity(result), error


def snapshot_supply_breakdown(session: requests.Session, symbol: str, contract: str, labeled_addresses: dict[str, str], timeout_secs: float) -> dict:
    total_result, _, total_error = eth_call(session, contract, TOTAL_SUPPLY_SELECTOR, timeout_secs)
    total_supply = uint256_hex_quantity(total_result)
    balances = {}
    errors = {}
    for label, address in labeled_addresses.items():
        value, error = balance_of(session, contract, address, timeout_secs)
        balances[label] = {"address": address.lower(), "raw_balance": value}
        if error or value is None:
            errors[label] = error or "missing balance"
    tracked = sum(row["raw_balance"] or 0 for row in balances.values())
    other = None if total_supply is None or errors else total_supply - tracked
    return {
        "event_type": "bstock_supply_breakdown",
        "research_only": True,
        "captured_utc": utc_now(),
        "captured_ms": int(time.time() * 1000),
        "symbol": symbol,
        "contract": contract.lower(),
        "total_supply_raw_units": total_supply,
        "labeled_balances": balances,
        "tracked_labeled_raw_units": tracked,
        "unlabeled_raw_units": other,
        "unlabeled_fraction": None if other is None or not total_supply else other / total_supply,
        "errors": errors or None,
        "total_supply_error": total_error,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--contract", required=True)
    parser.add_argument("--address", action="append", required=True, help="label=0xaddress; repeatable")
    parser.add_argument("--out", required=True)
    parser.add_argument("--timeout-secs", type=float, default=8.0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--interval-secs", type=float, default=30.0)
    args = parser.parse_args()
    labeled = {}
    for item in args.address:
        label, address = item.split("=", 1)
        labeled[label] = address
    session = requests.Session()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    while True:
        row = snapshot_supply_breakdown(session, args.symbol, args.contract, labeled, args.timeout_secs)
        with open(out, "a") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
        if not args.loop:
            break
        time.sleep(args.interval_secs)


if __name__ == "__main__":
    main()
