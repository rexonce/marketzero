"""Append-only forward recorder for Binance equity-perp public market tickers.

Uses CoinGecko's public derivatives endpoint because direct Binance futures API
access can be geographically restricted. Rows are research data only; ticker
last/spread values are not executable order-book fills.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

from scripts.binance_hl_carry_paper import _binance_book_cost, binance_symbol

COINGECKO_BINANCE_FUTURES = "https://api.coingecko.com/api/v3/derivatives/exchanges/binance_futures"
BINANCE_SPOT_MIRROR = "https://data-api.binance.vision/api/v3"

DEFAULT_SYMBOLS = [
    "AMDUSDT", "CRCLUSDT", "GOOGLUSDT", "INTCUSDT", "LITEUSDT", "MRVLUSDT",
    "MSTRUSDT", "MUUSDT", "NVDAUSDT", "QQQUSDT", "SKHYUSDT", "SNDKUSDT",
    "SOXLUSDT", "SOXSUSDT", "SPCXUSDT", "TSLAUSDT",
]

FIELDS = [
    "symbol", "contract_type", "last", "index", "index_basis_percentage",
    "bid_ask_spread", "funding_rate", "open_interest_usd", "h24_volume",
    "last_traded",
]


def fetch_spot_book_snapshots(symbols: list[str], target_notional: float = 12_500.0,
                              timeout: float = 10.0) -> dict:
    books = {}
    for symbol in symbols:
        base = symbol.upper().removesuffix("USDT")
        try:
            response = requests.get(
                f"{BINANCE_SPOT_MIRROR}/depth",
                params={"symbol": binance_symbol(base), "limit": 100},
                timeout=timeout,
            )
            response.raise_for_status()
            book = response.json()
            row = {"target_notional": float(target_notional)}
            for target in [12_500.0, 50_000.0, 100_000.0, 250_000.0]:
                suffix = "base" if target == target_notional else f"{int(target / 1000.0)}k"
                for side in ["buy", "sell"]:
                    cost = _binance_book_cost(book, side, target)
                    prefix = f"{side}" if suffix == "base" else f"{side}_{suffix}"
                    row[f"{prefix}_cost_bps"] = cost.get("cost_bps")
                    row[f"{prefix}_spread_bps"] = cost.get("spread_bps")
                    row[f"{prefix}_complete"] = bool(cost.get("complete"))
                    row[f"{prefix}_unfilled_notional"] = float(cost.get("unfilled_notional", 0.0))
            books[symbol] = row
        except Exception as exc:  # noqa: BLE001 - one thin/failed symbol must not erase the panel
            books[symbol] = {"target_notional": float(target_notional), "error": str(exc)[:200]}
        time.sleep(0.05)
    return books


def fetch_binance_equity_tickers(symbols: list[str], timeout: float = 20.0,
                                 include_spot_books: bool = False) -> dict:
    response = requests.get(
        COINGECKO_BINANCE_FUTURES,
        params={"include_tickers": "all"},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    wanted = set(symbols)
    rows = []
    for ticker in payload.get("tickers", []):
        if ticker.get("symbol") not in wanted:
            continue
        row = {k: ticker.get(k) for k in FIELDS}
        converted = ticker.get("converted_volume") or {}
        row["h24_volume_usd"] = (converted.get("usd") if isinstance(converted, dict) else None)
        rows.append(row)
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "source": "coingecko_public_derivatives",
        "caveat": "ticker snapshots plus displayed spot books, not guaranteed executable fills; funding_rate appears to be percent per settlement interval",
        "assets": rows,
        "spot_books": fetch_spot_book_snapshots(symbols) if include_spot_books else {},
    }


def append_snapshot(path: Path, snapshot: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(snapshot) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/binance_equity_metrics_5m.jsonl")
    ap.add_argument("--interval-secs", type=float, default=300.0)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    while True:
        started = time.time()
        try:
            snap = fetch_binance_equity_tickers(DEFAULT_SYMBOLS, include_spot_books=True)
        except Exception as exc:  # noqa: BLE001 - recorder must survive transient public API errors
            snap = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "source": "coingecko_public_derivatives",
                "error": str(exc),
                "assets": [],
            }
        append_snapshot(out, snap)
        print(json.dumps({"ts": snap["ts"], "n_ok": len(snap.get("assets", []))}), flush=True)
        if args.once:
            break
        time.sleep(max(1.0, float(args.interval_secs) - (time.time() - started)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
