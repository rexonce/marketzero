"""Record Binance's public bStock RWA list and selected dynamic token data.

This is public market-structure evidence only: no credentials and no trading.
The list endpoint is authoritative for the supported bStock universe, contract
addresses, spot symbols, and current share multipliers.  Dynamic rows add the
raw token reference price, holder counts, supply, volume, and asset trading status.
A zero-volume token price is venue/oracle reference evidence, not proof of executable liquidity.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

LIST_URL = "https://www.binance.com/bapi/defi/v1/public/wallet-direct/buw/wallet/market/token/rwa/stock/detail/list/ai"
DYNAMIC_URL = "https://www.binance.com/bapi/defi/v2/public/wallet-direct/buw/wallet/market/token/rwa/dynamic/ai"
MARKET_STATUS_URL = "https://www.binance.com/bapi/defi/v1/public/wallet-direct/buw/wallet/market/token/rwa/market/status/ai"
HEADERS = {"Accept-Encoding": "identity", "User-Agent": "marketzero-research/1.0"}

CORE_SYMBOLS = [
    "AVGO", "AGPU", "AMD", "CRCL", "CRM", "DRAM", "EWY", "GOOGL", "INTC", "INTW", "KORU", "LITE", "META", "MRVL", "MSTR", "MU", "MUU", "MVLL", "NBIS", "NVDA", "QQQ", "SKDD", "SKHY", "SKUU", "SNDK", "SNXX", "SOXL", "SOXS", "SPCX", "SPY", "SQQQ", "TQQQ", "TSLA", "TMF", "UVXY",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def public_get(session: requests.Session, url: str, params: dict | None, timeout_secs: float) -> dict:
    response = session.get(url, params=params or {}, headers=HEADERS, timeout=timeout_secs)
    response.raise_for_status()
    payload = response.json()
    if not payload.get("success") or payload.get("code") != "000000":
        raise ValueError(f"unexpected public RWA response code={payload.get('code')} success={payload.get('success')}")
    return payload.get("data")


def fetch_bstock_list(session: requests.Session, timeout_secs: float) -> list[dict]:
    rows = public_get(session, LIST_URL, {"type": 3}, timeout_secs)
    if not isinstance(rows, list):
        raise ValueError("bStock list response data is not a list")
    return [row for row in rows if str(row.get("chainId")) == "56" and row.get("ticker") and row.get("contractAddress")]


def fetch_market_status(session: requests.Session, timeout_secs: float) -> dict:
    data = public_get(session, MARKET_STATUS_URL, {}, timeout_secs)
    if not isinstance(data, dict):
        raise ValueError("market status response data is not an object")
    return data


def compact_asset(row: dict) -> dict:
    return {
        "ticker": row.get("ticker"),
        "symbol": row.get("symbol"),
        "contract": row.get("contractAddress"),
        "multiplier": float(row["multiplier"]) if row.get("multiplier") is not None else None,
        "spot_symbol": row.get("cs"),
        "last_update_ms": row.get("lastUpdateTime"),
    }


def fetch_dynamic(session: requests.Session, asset: dict, timeout_secs: float) -> dict:
    data = public_get(session, DYNAMIC_URL, {"chainId": "56", "contractAddress": asset["contractAddress"]}, timeout_secs)
    token = data.get("tokenInfo") or {}
    stock = data.get("stockInfo") or {}
    status = data.get("statusInfo") or {}
    limit = data.get("limitInfo") or {}
    token_price = float(token["price"]) if token.get("price") is not None else None
    multiplier = float(token["sharesMultiplier"]) if token.get("sharesMultiplier") is not None else None
    return {
        "ticker": data.get("ticker") or asset.get("ticker"),
        "symbol": data.get("symbol") or asset.get("symbol"),
        "contract": asset.get("contractAddress"),
        "token_price": token_price,
        "shares_multiplier": multiplier,
        "reference_price": token_price / multiplier if token_price is not None and multiplier else None,
        "circulating_supply": float(token["circulatingSupply"]) if token.get("circulatingSupply") is not None else None,
        "market_cap": float(token["marketCap"]) if token.get("marketCap") is not None else None,
        "bn_trader": int(token["bnTrader"]) if token.get("bnTrader") is not None else None,
        "bn_holder": int(token["bnHolder"]) if token.get("bnHolder") is not None else None,
        "token_volume24h": float(token["volume24h"]) if token.get("volume24h") is not None else None,
        "stock_price": float(stock["price"]) if stock.get("price") is not None else None,
        "stock_volume24h_usd": float(stock["volume24h"]) if stock.get("volume24h") is not None else None,
        "last_cash_amount": float(stock["lastCashAmount"]) if stock.get("lastCashAmount") is not None else None,
        "open_state": status.get("openState"),
        "market_status": status.get("marketStatus"),
        "reason_code": status.get("reasonCode"),
        "reason_msg": status.get("reasonMsg"),
        "next_open_ms": status.get("nextOpenTime"),
        "next_close_ms": status.get("nextCloseTime"),
        "max_active_notional_value": float(limit["maxActiveNotionalValue"]) if limit.get("maxActiveNotionalValue") is not None else None,
    }


def collect_snapshot(symbols: list[str], timeout_secs: float, include_assets: bool = True) -> dict:
    session = requests.Session()
    assets = fetch_bstock_list(session, timeout_secs)
    try:
        market_status = fetch_market_status(session, timeout_secs)
    except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
        market_status = {"error": str(exc)}
    by_ticker = {str(row["ticker"]).upper(): row for row in assets}
    dynamic = {}
    for symbol in symbols:
        asset = by_ticker.get(symbol.upper())
        if not asset:
            dynamic[symbol.upper()] = {"ticker": symbol.upper(), "error": "missing_from_public_bstock_list"}
            continue
        try:
            dynamic[symbol.upper()] = fetch_dynamic(session, asset, timeout_secs)
        except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
            dynamic[symbol.upper()] = {"ticker": symbol.upper(), "contract": asset.get("contractAddress"), "error": str(exc)}
    return {
        "event_type": "bstock_rwa_public_snapshot",
        "research_only": True,
        "captured_utc": utc_now(),
        "captured_ms": int(time.time() * 1000),
        "source": "binance_public_rwa_api",
        "market_status": market_status,
        "assets": [compact_asset(row) for row in assets] if include_assets else [],
        "dynamic": dynamic,
    }


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, allow_nan=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=CORE_SYMBOLS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout-secs", type=float, default=10.0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--interval-secs", type=float, default=60.0)
    parser.add_argument("--omit-assets", action="store_true", help="do not duplicate the full supported-asset list in every row")
    args = parser.parse_args()
    symbols = [symbol.upper() for symbol in args.symbols]
    while True:
        try:
            row = collect_snapshot(symbols, float(args.timeout_secs), include_assets=not args.omit_assets)
            append_jsonl(args.out, row)
            errors = sum(1 for item in row["dynamic"].values() if item.get("error"))
            print(json.dumps({"assets": len(row["assets"]), "dynamic": len(row["dynamic"]), "errors": errors}), flush=True)
        except Exception as exc:
            print(json.dumps({"error": str(exc)}), file=sys.stderr, flush=True)
        if not args.loop:
            return 0
        time.sleep(float(args.interval_secs))


if __name__ == "__main__":
    sys.exit(main())
