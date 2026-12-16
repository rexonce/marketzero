"""Record public external-venue bStock market data for cross-venue seam analysis."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

LBANK_BASE = "https://api.lbkex.com"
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


def snapshot(session: requests.Session, symbols: list[str], timeout_secs: float) -> dict:
    request_started_utc = utc_now()
    venues = {}
    for symbol in symbols:
        try:
            venues[symbol.upper()] = {"lbank": fetch_lbank(session, symbol, timeout_secs)}
        except Exception as exc:  # measurement tape: preserve partial coverage explicitly
            venues.setdefault(symbol.upper(), {})["lbank_error"] = str(exc)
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
