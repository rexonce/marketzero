"""Forward-record high-frequency public Binance spot bStock race streams.

Research-only market-data capture. The mirror websocket is used because the main
spot websocket is location-restricted from this research environment. Local receive
time is not exchange matching-engine time; it is still much sharper than polling.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.binance_execution_stream_recorder import HourlyJsonlWriter
from scripts.binance_spot_execution_recorder import normalize_bstock_base

SPOT_STREAM_BASE = "wss://data-stream.binance.vision/stream?streams="


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def spot_stream_url(bases: list[str], depth_levels: int = 5, depth_update_ms: int = 100) -> str:
    if depth_levels not in {5, 10, 20}:
        raise ValueError("depth_levels must be 5, 10, or 20")
    if depth_update_ms not in {100, 1000}:
        raise ValueError("depth_update_ms must be 100 or 1000")
    streams = []
    for base in bases:
        _, token = normalize_bstock_base(base)
        symbol = f"{token}USDT".lower()
        streams.extend((
            f"{symbol}@aggTrade",
            f"{symbol}@bookTicker",
            f"{symbol}@depth{int(depth_levels)}" if int(depth_update_ms) == 1000 else f"{symbol}@depth{int(depth_levels)}@{int(depth_update_ms)}ms",
        ))
    return SPOT_STREAM_BASE + "/".join(streams)


def normalize_spot_stream_row(payload: dict, recv_unix: float) -> dict | None:
    stream = str(payload.get("stream") or "")
    data = payload.get("data")
    if not stream or not isinstance(data, dict):
        return None
    symbol = str(data.get("s") or stream.split("@", 1)[0]).upper()
    if not symbol.endswith("USDT"):
        return None
    token = symbol[:-4]
    try:
        canonical_base, _ = normalize_bstock_base(token)
    except ValueError:
        return None
    if stream.endswith("@aggTrade"):
        stream_type = "spot_ws_agg_trade"
    elif stream.endswith("@bookTicker"):
        stream_type = "spot_ws_book_ticker"
    elif "@depth" in stream:
        stream_type = "spot_ws_partial_depth"
    else:
        return None
    recv_ms = int(float(recv_unix) * 1000.0)
    event_ms = data.get("T") or data.get("E")
    return {
        "ts": utc_now_iso(),
        "recv_ms": recv_ms,
        "type": stream_type,
        "stream": stream,
        "symbol": canonical_base,
        "token": token,
        "spot_symbol": symbol,
        "event_ms": None if event_ms is None else int(event_ms),
        "local_lag_ms": None if event_ms is None else recv_ms - int(event_ms),
        "data": data,
    }


async def record_spot_race_streams(
    bases: list[str],
    out_dir: Path,
    depth_levels: int = 5,
    depth_update_ms: int = 100,
    reconnect_delay_secs: float = 5.0,
) -> None:
    writer = HourlyJsonlWriter(out_dir, prefix="binance_spot_race_stream")
    url = spot_stream_url(bases, depth_levels=depth_levels, depth_update_ms=depth_update_ms)
    rows_since_flush = 0
    last_flush_unix = time.time()
    try:
        while True:
            try:
                async with websockets.connect(url, ping_interval=20, ping_timeout=20, max_queue=1000) as websocket:
                    async for raw in websocket:
                        recv_unix = time.time()
                        try:
                            payload = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        row = normalize_spot_stream_row(payload, recv_unix)
                        if row is None:
                            continue
                        writer.write(row)
                        rows_since_flush += 1
                        if rows_since_flush >= 100 or recv_unix - last_flush_unix >= 1.0:
                            writer.flush()
                            rows_since_flush = 0
                            last_flush_unix = recv_unix
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - long-running recorder must reconnect
                print(f"spot race websocket reconnect after {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                await asyncio.sleep(float(reconnect_delay_secs))
    finally:
        writer.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("bases", nargs="+")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/binance_spot_race_stream"))
    parser.add_argument("--depth-levels", type=int, default=5)
    parser.add_argument("--depth-update-ms", type=int, default=100)
    parser.add_argument("--reconnect-delay-secs", type=float, default=5.0)
    args = parser.parse_args()
    asyncio.run(record_spot_race_streams(
        args.bases,
        args.out_dir,
        depth_levels=args.depth_levels,
        depth_update_ms=args.depth_update_ms,
        reconnect_delay_secs=args.reconnect_delay_secs,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
