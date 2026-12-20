"""Forward-record public Binance futures bookTicker and aggTrade streams.

This recorder is research-only market-data capture. It uses the public futures
websocket so later maker-execution validation can use exact best bid/ask quotes
rather than the coarse daily bookDepth midpoint proxy. Quote updates are
throttled per symbol because best-touch updates are otherwise extremely frequent.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import websockets

PUBLIC_STREAM_BASE = "wss://fstream.binance.com/public/stream?streams="
MARKET_STREAM_BASE = "wss://fstream.binance.com/market/stream?streams="


def normalize_combined_row(payload: dict, recv_unix: float) -> dict | None:
    stream = payload.get("stream")
    data = payload.get("data")
    if not stream or not isinstance(data, dict):
        return None
    event = data.get("e")
    symbol = data.get("s")
    if event not in {"bookTicker", "aggTrade", "depthUpdate", "markPriceUpdate"} or not symbol:
        return None
    return {
        "recv_unix": float(recv_unix),
        "recv_utc": datetime.fromtimestamp(recv_unix, tz=timezone.utc).isoformat(),
        "stream": str(stream),
        "event": str(event),
        "symbol": str(symbol),
        "data": data,
    }


def should_record_quote(last_quote_unix: float | None, recv_unix: float, quote_interval_secs: float) -> bool:
    return last_quote_unix is None or float(recv_unix) - float(last_quote_unix) >= float(quote_interval_secs)


def stream_url(
    symbols: list[str],
    endpoint: str,
    depth_levels: int | None = None,
    depth_update_ms: int = 500,
    include_mark_price: bool = False,
) -> str:
    if endpoint == "public":
        streams = [f"{symbol.lower()}@bookTicker" for symbol in symbols]
        if depth_levels is not None:
            if depth_levels not in {5, 10, 20}:
                raise ValueError("depth_levels must be 5, 10, or 20")
            if depth_update_ms not in {100, 500}:
                raise ValueError("depth_update_ms must be 100 or 500")
            streams.extend(f"{symbol.lower()}@depth{int(depth_levels)}@{int(depth_update_ms)}ms" for symbol in symbols)
        return PUBLIC_STREAM_BASE + "/".join(streams)
    if endpoint == "market":
        streams = [f"{symbol.lower()}@aggTrade" for symbol in symbols]
        if include_mark_price:
            streams.extend(f"{symbol.lower()}@markPrice@1s" for symbol in symbols)
        return MARKET_STREAM_BASE + "/".join(streams)
    raise ValueError("endpoint must be 'public' or 'market'")


def stream_urls(
    symbols: list[str],
    depth_levels: int | None = None,
    depth_update_ms: int = 500,
    include_mark_price: bool = False,
) -> dict[str, str]:
    return {
        "public": stream_url(symbols, "public", depth_levels=depth_levels, depth_update_ms=depth_update_ms),
        "market": stream_url(symbols, "market", include_mark_price=include_mark_price),
    }


class HourlyJsonlWriter:
    def __init__(self, out_dir: Path, prefix: str = "binance_execution_stream") -> None:
        self.out_dir = out_dir
        self.prefix = prefix
        self.current_key = None
        self.handle = None

    def _path_for(self, now: datetime) -> Path:
        key = now.strftime("%Y%m%d_%H")
        return self.out_dir / f"{self.prefix}_{key}.jsonl"

    def write(self, row: dict) -> None:
        now = datetime.now(timezone.utc)
        key = now.strftime("%Y%m%d_%H")
        if key != self.current_key:
            self.close()
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.handle = open(self._path_for(now), "a", encoding="utf-8", buffering=1)
            self.current_key = key
        assert self.handle is not None
        self.handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    def flush(self) -> None:
        if self.handle is not None:
            self.handle.flush()

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None
            self.current_key = None


async def record_streams(
    symbols: list[str],
    out_dir: Path,
    quote_interval_secs: float = 1.0,
    reconnect_delay_secs: float = 5.0,
    depth_levels: int | None = None,
    depth_update_ms: int = 500,
    include_mark_price: bool = False,
) -> None:
    writer = HourlyJsonlWriter(out_dir)
    last_quote = {}
    rows_since_flush = 0
    last_flush_unix = time.time()
    async def consume(endpoint: str, url: str) -> None:
        nonlocal rows_since_flush, last_flush_unix
        while True:
            try:
                async with websockets.connect(
                    url, ping_interval=20, ping_timeout=20, max_queue=1000
                ) as websocket:
                    async for raw in websocket:
                        recv_unix = time.time()
                        try:
                            payload = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        row = normalize_combined_row(payload, recv_unix)
                        if row is None:
                            continue
                        if row["event"] == "bookTicker":
                            if not should_record_quote(last_quote.get(row["symbol"]), recv_unix, quote_interval_secs):
                                continue
                            last_quote[row["symbol"]] = recv_unix
                        writer.write(row)
                        rows_since_flush += 1
                        if rows_since_flush >= 100 or recv_unix - last_flush_unix >= 1.0:
                            writer.flush()
                            rows_since_flush = 0
                            last_flush_unix = recv_unix
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - long-running recorder must reconnect
                print(f"{endpoint} websocket reconnect after {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                await asyncio.sleep(float(reconnect_delay_secs))

    try:
        urls = stream_urls(symbols, depth_levels=depth_levels, depth_update_ms=depth_update_ms, include_mark_price=include_mark_price)
        await asyncio.gather(*(consume(endpoint, url) for endpoint, url in urls.items()))
    finally:
        writer.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("symbols", nargs="+")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/binance_execution_stream"))
    parser.add_argument("--quote-interval-secs", type=float, default=1.0)
    parser.add_argument("--reconnect-delay-secs", type=float, default=5.0)
    parser.add_argument("--depth-levels", type=int, choices=[5, 10, 20], default=None)
    parser.add_argument("--depth-update-ms", type=int, choices=[100, 500], default=500)
    parser.add_argument("--mark-price", action="store_true")
    args = parser.parse_args()
    asyncio.run(record_streams(
        [symbol.upper() for symbol in args.symbols],
        args.out_dir,
        quote_interval_secs=args.quote_interval_secs,
        reconnect_delay_secs=args.reconnect_delay_secs,
        depth_levels=args.depth_levels,
        depth_update_ms=args.depth_update_ms,
        include_mark_price=args.mark_price,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
