"""Fetch public raw-token klines for Binance Web3 bStocks.

The public endpoint paginates forward from ``startTime``.  ``endTime`` is
filtered client-side because the documented start+end combination currently
returns ``illegal parameter`` even for valid short ranges.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

KLINE_URL = "https://www.binance.com/bapi/defi/v1/public/wallet-direct/buw/wallet/dex/market/token/kline/ai"
HEADERS = {"Accept-Encoding": "identity", "User-Agent": "marketzero-research/1.0"}
INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "12h": 43_200_000, "1d": 86_400_000}


def parse_ms(value: str) -> int:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def fetch_page(session: requests.Session, contract: str, interval: str, start_ms: int, limit: int, timeout_secs: float) -> list[list]:
    response = session.get(
        KLINE_URL,
        params={"chainId": "56", "contractAddress": contract, "interval": interval, "limit": int(limit), "startTime": int(start_ms)},
        headers=HEADERS,
        timeout=timeout_secs,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("success") or payload.get("code") != "000000":
        raise ValueError(f"unexpected kline response code={payload.get('code')} message={payload.get('message')}")
    return ((payload.get("data") or {}).get("klineInfos")) or []


def candle_row(symbol: str, contract: str, interval: str, raw: list) -> dict:
    return {
        "event_type": "bstock_rwa_raw_kline",
        "research_only": True,
        "symbol": symbol.upper(),
        "contract": contract,
        "interval": interval,
        "open_time_ms": int(raw[0]),
        "open_time_utc": iso_ms(int(raw[0])),
        "open": float(raw[1]),
        "high": float(raw[2]),
        "low": float(raw[3]),
        "close": float(raw[4]),
        "volume": float(raw[5]) if raw[5] not in (None, "") else None,
        "close_time_ms": int(raw[6]),
        "source": "binance_public_web3_raw_token_kline",
        "unit_note": "prices are raw on-chain token prices, not share-equivalent CEX UI prices; divide by the contemporaneous shares multiplier for reference price",
    }


def fetch_klines(symbol: str, contract: str, interval: str, start_ms: int, end_ms: int, timeout_secs: float = 10.0, limit: int = 300) -> list[dict]:
    if interval not in INTERVAL_MS:
        raise ValueError(f"unsupported interval {interval}")
    if end_ms <= start_ms:
        raise ValueError("end must be after start")
    session = requests.Session()
    rows = []
    seen = set()
    cursor = int(start_ms)
    step = INTERVAL_MS[interval]
    while cursor < end_ms:
        page_start = cursor
        page = fetch_page(session, contract, interval, cursor, limit, timeout_secs)
        if not page:
            cursor = page_start + int(limit) * step
            time.sleep(0.05)
            continue
        last_open_ms = None
        for raw in page:
            open_ms = int(raw[0])
            close_ms = int(raw[6])
            last_open_ms = open_ms if last_open_ms is None else max(last_open_ms, open_ms)
            if open_ms in seen:
                continue
            seen.add(open_ms)
            if int(start_ms) <= open_ms < int(end_ms) and close_ms < int(end_ms):
                rows.append(candle_row(symbol.upper(), contract, interval, raw))
        if last_open_ms is None or last_open_ms < page_start:
            cursor = page_start + int(limit) * step
        else:
            cursor = last_open_ms + step
        time.sleep(0.05)
    rows.sort(key=lambda row: row["open_time_ms"])
    return rows


def load_contracts(snapshot_path: Path) -> dict[str, str]:
    dynamic_contracts: dict[str, str] = {}
    full_contracts: dict[str, str] | None = None
    if not snapshot_path.exists():
        return {}
    for line in reversed(snapshot_path.read_text().splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        for asset in (row.get("dynamic") or {}).values():
            if asset.get("ticker") and asset.get("contract"):
                dynamic_contracts.setdefault(str(asset["ticker"]).upper(), str(asset["contract"]))
        assets = row.get("assets") or []
        if assets:
            full_contracts = {}
            for asset in assets:
                if asset.get("ticker") and asset.get("contract"):
                    full_contracts[str(asset["ticker"]).upper()] = str(asset["contract"])
            break
    if full_contracts is None:
        return dynamic_contracts
    for ticker, contract in dynamic_contracts.items():
        if ticker in full_contracts:
            full_contracts[ticker] = contract
    return full_contracts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot-path", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/bstock_rwa_public_snapshots.jsonl"))
    parser.add_argument("--symbols", nargs="+", required=True)
    parser.add_argument("--start-utc", required=True)
    parser.add_argument("--end-utc", required=True)
    parser.add_argument("--interval", default="1m", choices=sorted(INTERVAL_MS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout-secs", type=float, default=10.0)
    args = parser.parse_args()
    contracts = load_contracts(args.snapshot_path)
    start_ms = parse_ms(args.start_utc)
    end_ms = parse_ms(args.end_utc)
    all_rows = []
    missing = []
    for symbol in [value.upper() for value in args.symbols]:
        contract = contracts.get(symbol)
        if not contract:
            missing.append(symbol)
            continue
        all_rows.extend(fetch_klines(symbol, contract, args.interval, start_ms, end_ms, float(args.timeout_secs)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in sorted(all_rows, key=lambda item: (item["symbol"], item["open_time_ms"])):
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps({"rows": len(all_rows), "missing": missing, "out": str(args.out)}, sort_keys=True))
    return 0 if all_rows else 1


if __name__ == "__main__":
    sys.exit(main())
