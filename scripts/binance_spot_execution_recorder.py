"""Forward-record public Binance bStock spot top-of-book and depth snapshots.

The spot websocket is not reachable from every region, so this research-only
recorder uses Binance's public market-data mirror. It records all tokenized-stock
best bids/asks in one batched request and smaller selected depth-20 books for
visible-liquidity validation.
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

from scripts.binance_execution_stream_recorder import HourlyJsonlWriter

SPOT_MIRROR_BASE = "https://data-api.binance.vision"
DEFAULT_DEPTH_SYMBOLS = "AMD,CRCL,EWY,GOOGL,INTC,MU,MSTR,NBIS,NVDA,QQQ,SNDK,SOXL,SPCX,TSLA"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def bstock_symbol(base: str) -> str:
    base = base.upper().strip()
    return base if base.endswith("BUSDT") else f"{base}BUSDT"


def numeric(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and abs(out) != float("inf") else None


def parse_book_ticker_rows(payload: list[dict], recv_ms: int) -> dict:
    rows = {}
    for row in payload:
        symbol = str(row.get("symbol") or "")
        if not symbol.endswith("BUSDT"):
            continue
        bid = numeric(row.get("bidPrice"))
        ask = numeric(row.get("askPrice"))
        bid_qty = numeric(row.get("bidQty"))
        ask_qty = numeric(row.get("askQty"))
        if bid is None or ask is None or bid <= 0.0 or ask <= 0.0:
            continue
        rows[symbol[:-5]] = {
            "spot_symbol": symbol,
            "bid": bid,
            "ask": ask,
            "bid_qty": bid_qty,
            "ask_qty": ask_qty,
            "mid": (bid + ask) / 2.0,
            "spread_bps": (ask / bid - 1.0) * 10_000.0,
        }
    return {
        "ts": utc_now_iso(),
        "recv_ms": int(recv_ms),
        "type": "spot_book_ticker",
        "symbols": rows,
    }


def parse_depth_row(base: str, payload: dict, recv_ms: int) -> dict:
    bids = [[float(price), float(quantity)] for price, quantity, *_ in payload.get("bids", [])]
    asks = [[float(price), float(quantity)] for price, quantity, *_ in payload.get("asks", [])]
    return {
        "ts": utc_now_iso(),
        "recv_ms": int(recv_ms),
        "type": "spot_depth20",
        "symbol": base.upper(),
        "spot_symbol": bstock_symbol(base),
        "last_update_id": payload.get("lastUpdateId"),
        "bids": bids,
        "asks": asks,
    }


def fetch_book_ticker_row(session: requests.Session) -> dict:
    response = session.get(f"{SPOT_MIRROR_BASE}/api/v3/ticker/bookTicker", timeout=10)
    recv_ms = int(time.time() * 1000.0)
    response.raise_for_status()
    return parse_book_ticker_rows(response.json(), recv_ms)


def fetch_depth_row(session: requests.Session, base: str, limit: int = 20) -> dict:
    response = session.get(
        f"{SPOT_MIRROR_BASE}/api/v3/depth",
        params={"symbol": bstock_symbol(base), "limit": int(limit)},
        timeout=10,
    )
    recv_ms = int(time.time() * 1000.0)
    response.raise_for_status()
    return parse_depth_row(base, response.json(), recv_ms)


def record_spot_execution_data(
    out_dir: Path,
    depth_symbols: list[str],
    quote_interval_secs: float = 1.0,
    depth_interval_secs: float = 30.0,
    depth_limit: int = 20,
    max_iterations: int | None = None,
) -> None:
    writer = HourlyJsonlWriter(out_dir, prefix="binance_spot_execution_stream")
    session = requests.Session()
    iteration = 0
    last_depth_unix = 0.0
    try:
        while max_iterations is None or iteration < max_iterations:
            started = time.time()
            try:
                writer.write(fetch_book_ticker_row(session))
                if started - last_depth_unix >= depth_interval_secs:
                    for symbol in depth_symbols:
                        try:
                            writer.write(fetch_depth_row(session, symbol, limit=depth_limit))
                        except Exception as exc:  # noqa: BLE001 - one symbol must not stop the recorder
                            print(f"depth snapshot failed for {symbol}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                    last_depth_unix = started
                writer.flush()
            except Exception as exc:  # noqa: BLE001 - long-running recorder must continue
                print(f"spot mirror reconnect after {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                time.sleep(5.0)
            iteration += 1
            elapsed = time.time() - started
            if max_iterations is None or iteration < max_iterations:
                time.sleep(max(0.0, quote_interval_secs - elapsed))
    finally:
        writer.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth-symbols", default=DEFAULT_DEPTH_SYMBOLS)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/binance_spot_execution_stream"))
    parser.add_argument("--quote-interval-secs", type=float, default=1.0)
    parser.add_argument("--depth-interval-secs", type=float, default=30.0)
    parser.add_argument("--depth-limit", type=int, default=20)
    parser.add_argument("--max-iterations", type=int, default=None)
    args = parser.parse_args()
    symbols = [part.strip().upper() for part in str(args.depth_symbols).split(",") if part.strip()]
    record_spot_execution_data(
        args.out_dir,
        symbols,
        quote_interval_secs=args.quote_interval_secs,
        depth_interval_secs=args.depth_interval_secs,
        depth_limit=args.depth_limit,
        max_iterations=args.max_iterations,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
