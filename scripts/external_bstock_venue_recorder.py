"""Record public external-venue bStock market data for cross-venue seam analysis."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

LBANK_BASE = "https://api.lbkex.com"
HOTCOIN_BASE = "https://api.hotcoinfin.com"
HOTCOIN_STATUS_URL = "https://www.hotcoin.com/hk-web/coinmarketcap/status"
OURBIT_STATUS_URL = "https://www.ourbit.com/api/platform/common/currency/deposit_withdraw/status"
COINGECKO_BASE = "https://api.coingecko.com/api/v3"
COINGECKO_IDS = {"MUUB": "direxion-mu-bull-2x-etf-bstocks-tokenized-stock"}
HEADERS = {"User-Agent": "marketzero-research/1.0", "Accept-Encoding": "identity"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_levels(rows) -> list[list[float]]:
    return [[float(price), float(quantity)] for price, quantity in rows or []]


def fetch_lbank(session: requests.Session, symbol: str, timeout_secs: float) -> dict:
    pair = f"{symbol.lower()}_usdt"
    ticker_response = session.get(f"{LBANK_BASE}/v2/ticker/24hr.do", params={"symbol": pair}, headers=HEADERS, timeout=timeout_secs)
    ticker_response.raise_for_status()
    ticker_body = ticker_response.json()
    ticker_rows = ticker_body.get("data") or []
    if not ticker_rows:
        raise ValueError(f"missing LBank ticker rows for {pair}")
    ticker = ticker_rows[0].get("ticker") or {}

    depth_response = session.get(f"{LBANK_BASE}/v2/depth.do", params={"symbol": pair, "size": 20}, headers=HEADERS, timeout=timeout_secs)
    depth_response.raise_for_status()
    depth_body = depth_response.json().get("data") or {}
    asks = parse_levels(depth_body.get("asks"))
    bids = parse_levels(depth_body.get("bids"))
    if not asks or not bids:
        raise ValueError(f"missing LBank depth for {pair}")
    best_ask = asks[0][0]
    best_bid = bids[0][0]
    mid = (best_ask + best_bid) / 2
    return {
        "venue": "lbank",
        "symbol": symbol.upper(),
        "pair": pair,
        "last": float(ticker["latest"]) if ticker.get("latest") is not None else None,
        "volume24h_base": float(ticker["vol"]) if ticker.get("vol") is not None else None,
        "turnover24h_quote": float(ticker["turnover"]) if ticker.get("turnover") is not None else None,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid": mid,
        "spread_bp": (best_ask / best_bid - 1) * 10_000,
        "bids": bids,
        "asks": asks,
        "venue_ticker_ms": ticker_rows[0].get("timestamp"),
    }


def fetch_hotcoin(session: requests.Session, symbol: str, timeout_secs: float) -> dict:
    pair = f"{symbol.lower()}_usdt"
    response = session.get(f"{HOTCOIN_BASE}/v1/market/ticker", params={"symbol": pair}, headers=HEADERS, timeout=timeout_secs)
    response.raise_for_status()
    body = response.json()
    rows = body.get("ticker") or []
    if not rows:
        raise ValueError(f"missing Hotcoin ticker rows for {pair}")
    nested = rows[0].get("ticker") or rows
    if not nested:
        raise ValueError(f"missing Hotcoin nested ticker for {pair}")
    ticker = nested[0]
    bid = float(ticker["buy"])
    ask = float(ticker["sell"])
    return {
        "venue": "hotcoin",
        "symbol": symbol.upper(),
        "pair": pair,
        "last": float(ticker["last"]),
        "volume24h_base": float(ticker["vol"]),
        "turnover24h_quote": float(ticker["amount"]),
        "best_bid": bid,
        "best_ask": ask,
        "mid": (bid + ask) / 2,
        "spread_bp": (ask / bid - 1) * 10_000,
        "venue_ticker_ms": ticker.get("ts"),
    }


def fetch_hotcoin_status(session: requests.Session, symbols: list[str], timeout_secs: float) -> dict:
    response = session.get(
        HOTCOIN_STATUS_URL,
        headers={**HEADERS, "Referer": "https://www.hotcoin.com/en_US/status/", "Accept": "application/json"},
        timeout=timeout_secs,
    )
    response.raise_for_status()
    body = response.json().get("data") or {}
    wanted = {symbol.upper() for symbol in symbols}
    rows = {}
    for row in body.get("list") or []:
        coin = str(row.get("coin") or "").upper()
        if coin in wanted:
            rows[coin] = {
                "coin_id": row.get("coinId"),
                "asset_type": row.get("assetType"),
                "deposits": row.get("deposits"),
                "withdrawals": row.get("withdrawals"),
                "trading": row.get("trading"),
                "pending_deposits": row.get("pendingDeposits"),
                "pending_withdrawals": row.get("pendingWithdrawals"),
                "maintenance_notes": row.get("maintenanceNotes"),
            }
    return {"venue": "hotcoin_status", "last_update_ms": body.get("lastUpdate"), "rows": rows}


def fetch_ourbit_status(session: requests.Session, symbols: list[str], timeout_secs: float) -> dict:
    response = session.get(
        OURBIT_STATUS_URL,
        headers={**HEADERS, "Referer": "https://www.ourbit.com/assets/status", "Accept": "application/json"},
        timeout=timeout_secs,
    )
    response.raise_for_status()
    body = response.json()
    wanted = {symbol.upper() for symbol in symbols}
    rows = {}
    for row in body.get("data") or []:
        coin = str(row.get("displayAlias") or row.get("currency") or "").upper()
        if coin in wanted:
            rows[coin] = {
                "deposit_state": row.get("depositState"),
                "withdraw_state": row.get("withdrawState"),
                "chains": row.get("chains") or [],
            }
    return {"venue": "ourbit_status", "rows": rows}


def fetch_coingecko(session: requests.Session, symbol: str, timeout_secs: float) -> dict:
    coin_id = COINGECKO_IDS[symbol.upper()]
    response = session.get(
        f"{COINGECKO_BASE}/coins/{coin_id}/tickers",
        params={"include_exchange_logo": "false", "depth": "true"},
        headers=HEADERS,
        timeout=timeout_secs,
    )
    response.raise_for_status()
    rows = response.json().get("tickers") or []
    venues = {}
    for row in rows:
        venue = ((row.get("market") or {}).get("identifier") or "unknown").lower()
        venues[venue] = {
            "base": row.get("base"),
            "target": row.get("target"),
            "last": row.get("last"),
            "volume_base": row.get("volume"),
            "bid_ask_spread_bp": None if row.get("bid_ask_spread_percentage") is None else row["bid_ask_spread_percentage"] * 100,
            "cost_to_move_up_usd": row.get("cost_to_move_up_usd"),
            "cost_to_move_down_usd": row.get("cost_to_move_down_usd"),
            "venue_timestamp": row.get("timestamp"),
            "converted_volume_usd": (row.get("converted_volume") or {}).get("usd"),
        }
    return {"venue": "coingecko", "coin_id": coin_id, "venues": venues, "ticker_count": len(rows)}


def snapshot(session: requests.Session, symbols: list[str], timeout_secs: float) -> dict:
    request_started_utc = utc_now()
    venues = {}
    hotcoin_status = None
    ourbit_status = None
    if symbols:
        try:
            hotcoin_status = fetch_hotcoin_status(session, symbols, timeout_secs)
        except Exception as exc:
            hotcoin_status = {"venue": "hotcoin_status", "error": str(exc)}
        try:
            ourbit_status = fetch_ourbit_status(session, symbols, timeout_secs)
        except Exception as exc:
            ourbit_status = {"venue": "ourbit_status", "error": str(exc)}
    for symbol in symbols:
        symbol_upper = symbol.upper()
        try:
            venues[symbol_upper] = {"lbank": fetch_lbank(session, symbol, timeout_secs)}
        except Exception as exc:  # measurement tape: preserve partial coverage explicitly
            venues.setdefault(symbol_upper, {})["lbank_error"] = str(exc)
        try:
            hotcoin = fetch_hotcoin(session, symbol, timeout_secs)
            status_row = ((hotcoin_status or {}).get("rows") or {}).get(symbol_upper)
            if status_row is not None:
                hotcoin["operational_status"] = status_row
            venues.setdefault(symbol_upper, {})["hotcoin"] = hotcoin
        except Exception as exc:
            venues.setdefault(symbol_upper, {})["hotcoin_error"] = str(exc)
        if hotcoin_status is not None:
            venues.setdefault(symbol_upper, {})["hotcoin_status"] = hotcoin_status
        if ourbit_status is not None:
            venues.setdefault(symbol_upper, {})["ourbit_status"] = ourbit_status
        if symbol_upper in COINGECKO_IDS:
            try:
                venues.setdefault(symbol_upper, {})["coingecko"] = fetch_coingecko(session, symbol, timeout_secs)
            except Exception as exc:
                venues.setdefault(symbol_upper, {})["coingecko_error"] = str(exc)
    return {
        "event_type": "external_bstock_venue_snapshot",
        "research_only": True,
        "request_started_utc": request_started_utc,
        "captured_utc": utc_now(),
        "captured_ms": int(time.time() * 1000),
        "venues": venues,
    }


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=["MUUB"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--timeout-secs", type=float, default=8.0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--interval-secs", type=float, default=30.0)
    args = parser.parse_args()
    session = requests.Session()
    while True:
        append_jsonl(Path(args.out), snapshot(session, args.symbols, args.timeout_secs))
        if not args.loop:
            break
        time.sleep(args.interval_secs)


if __name__ == "__main__":
    main()
