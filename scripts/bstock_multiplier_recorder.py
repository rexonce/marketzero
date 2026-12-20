"""Record public on-chain ERC-8056 bStock multiplier state.

The multiplier is the exact mechanism by which BTech reinvests net
distributions.  Pending multiplier changes can appear before their effective
time, so this tape is a causal corporate-action feed rather than a price
signal.  It uses only public BNB Smart Chain JSON-RPC endpoints and no keys.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

UI_MULTIPLIER_SELECTOR = "0xa60bf13d"
NEW_UI_MULTIPLIER_SELECTOR = "0xdc767007"
PENDING_MULTIPLIER_SELECTOR = "0x6fe968a3"
TOTAL_SUPPLY_SELECTOR = "0x18160ddd"

CONTRACTS = {
    "AVGO": "0x76682c454467b3a1150ad8b6a92fc5ee2c21d7ed",
    "AGPU": "0xa455ae0f04a2b86eee47adca98985e61d14cbefb",
    "DRAM": "0x93862d63fd9fd488b1328e9b47717d75e994a84b",
    "INTW": "0x0735d9904b7e34e6fe39b0f66e00c111b3f2b681",
    "KORU": "0x1ffad32d69c5fead99f88c25ca0191edc3757636",
    "MUU": "0x0bb3fa77e0809f42948e435f04883c25415e8263",
    "MVLL": "0x7c26a12f20507e2cee22ceebed9e88fda47f866c",
    "SKDD": "0x515f386fc664980db2ab30c574ec210983232493",
    "SKUU": "0x97e8cfe35467d7ad6ed672d519e466200fb394d0",
    "SNXX": "0x9e82e3da8f1115b73d24bb24113ab836ffdab6b6",
    "SOXL": "0xd97d097a89113fa59b76c572e5b2eb647e8eefaf",
    "SOXS": "0xe28cd11c99af2df76bb8ada4cd0ef3904378280f",
    "SQQQ": "0x25e572b466d152604d9e6c3e53b432b978825342",
    "TMF": "0x19568bf80e61e6272ff04403c4d5b09833cc7c54",
    "TQQQ": "0x462b5f13b7c7748279358962925c5de83bb9e598",
    "UVXY": "0x63ba610118fff2d6b6052cb681dcfab78cea1aa9",
}

RPC_ENDPOINTS = [
    "https://bsc.publicnode.com",
    "https://bsc-dataseed.binance.org",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def decode_uint256_words(result_hex: str) -> list[int]:
    if not result_hex.startswith("0x"):
        raise ValueError("result is not hex")
    raw = result_hex[2:]
    if len(raw) % 64 != 0:
        raise ValueError("result is not a whole number of uint256 words")
    return [int(raw[pos:pos + 64], 16) for pos in range(0, len(raw), 64)] if raw else []


def scaled_multiplier(result_hex: str) -> float:
    words = decode_uint256_words(result_hex)
    if len(words) != 1:
        raise ValueError("multiplier result must contain one uint256")
    return words[0] / 1e18


def parse_pending(result_hex: str) -> tuple[float | None, int | None]:
    words = decode_uint256_words(result_hex)
    if len(words) != 2:
        raise ValueError("pending multiplier result must contain two uint256 words")
    if not words[0]:
        return None, None
    return words[0] / 1e18, int(words[1])


def eth_call(session: requests.Session, endpoint: str, address: str, selector: str, timeout_secs: float) -> str:
    payload = {
        "jsonrpc": "2.0", "id": 1, "method": "eth_call",
        "params": [{"to": address, "data": selector}, "latest"],
    }
    response = session.post(endpoint, json=payload, timeout=timeout_secs)
    response.raise_for_status()
    body = response.json()
    if "error" in body:
        raise ValueError(str(body["error"]))
    return str(body.get("result") or "")


def call_with_fallback(session: requests.Session, address: str, selector: str, timeout_secs: float) -> tuple[str | None, str | None, str | None]:
    errors = []
    for endpoint in RPC_ENDPOINTS:
        try:
            return eth_call(session, endpoint, address, selector, timeout_secs), endpoint, None
        except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"{endpoint}: {exc}")
    return None, None, "; ".join(errors)


def snapshot_symbol(session: requests.Session, symbol: str, address: str, timeout_secs: float) -> dict:
    row = {"symbol": symbol, "contract": address}
    for key, selector in (
        ("ui_multiplier", UI_MULTIPLIER_SELECTOR),
        ("new_ui_multiplier", NEW_UI_MULTIPLIER_SELECTOR),
    ):
        result, endpoint, error = call_with_fallback(session, address, selector, timeout_secs)
        if error:
            row[f"{key}_error"] = error
            continue
        try:
            row[key] = scaled_multiplier(result)
            row[f"{key}_rpc"] = endpoint
        except ValueError as exc:
            row[f"{key}_error"] = str(exc)
    result, endpoint, error = call_with_fallback(session, address, TOTAL_SUPPLY_SELECTOR, timeout_secs)
    if error:
        row["total_supply_error"] = error
    else:
        try:
            row["total_supply_raw_units"] = scaled_multiplier(result)
            if row.get("ui_multiplier") is not None:
                row["total_supply_ui_units"] = row["total_supply_raw_units"] * row["ui_multiplier"]
            row["total_supply_rpc"] = endpoint
        except ValueError as exc:
            row["total_supply_error"] = str(exc)
    result, endpoint, error = call_with_fallback(session, address, PENDING_MULTIPLIER_SELECTOR, timeout_secs)
    if error:
        row["pending_multiplier_error"] = error
    else:
        try:
            pending, effective = parse_pending(result)
            row["pending_multiplier"] = pending
            row["pending_effective_at_unix"] = effective
            row["pending_effective_at_utc"] = None if effective is None else datetime.fromtimestamp(effective, tz=timezone.utc).isoformat()
            row["pending_multiplier_rpc"] = endpoint
        except ValueError as exc:
            row["pending_multiplier_error"] = str(exc)
    return row


def collect_snapshot(symbols: list[str], timeout_secs: float) -> dict:
    session = requests.Session()
    rows = {}
    for symbol in symbols:
        address = CONTRACTS.get(symbol)
        if not address:
            rows[symbol] = {"symbol": symbol, "error": "contract address unavailable"}
            continue
        rows[symbol] = snapshot_symbol(session, symbol, address, timeout_secs)
    return {
        "event_type": "bstock_multiplier_snapshot",
        "research_only": True,
        "captured_utc": utc_now(),
        "captured_ms": int(time.time() * 1000),
        "source": "public_bsc_json_rpc_erc8056",
        "symbols": rows,
    }


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, allow_nan=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--symbols", nargs="+", default=sorted(CONTRACTS))
    parser.add_argument("--timeout-secs", type=float, default=10.0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--interval-secs", type=float, default=60.0)
    args = parser.parse_args()
    symbols = [str(symbol).upper() for symbol in args.symbols]
    while True:
        try:
            row = collect_snapshot(symbols, float(args.timeout_secs))
            append_jsonl(args.out, row)
            errors = sum(1 for item in row["symbols"].values() for key in item if key.endswith("_error") or key == "error")
            print(json.dumps({"symbols": len(row["symbols"]), "error_fields": errors}), flush=True)
        except Exception as exc:  # keep the forward tape alive through transient RPC failures
            print(json.dumps({"error": str(exc)}), file=sys.stderr, flush=True)
        if not args.loop:
            return 0
        time.sleep(float(args.interval_secs))


if __name__ == "__main__":
    sys.exit(main())
