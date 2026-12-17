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
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

from scripts.binance_execution_stream_recorder import HourlyJsonlWriter

SPOT_MIRROR_BASE = "https://data-api.binance.vision"
# Binance's bStock landing page listed these issued token tickers on 2026-12-15.
# Plain `endswith("BUSDT")` is not a safe classifier because ordinary crypto
# assets such as BNBUSDT/TRBUSDT/CKBUSDT also end in BUSDT. Keep the immutable
# research universe explicit rather than silently relabelling crypto pairs.
AUTHORITATIVE_BSTOCK_TOKENS_2026_12_15 = frozenset({
    'MUB',
    'CRCLB',
    'NVDAB',
    'SNDKB',
    'TSLAB',
    'SPCXB',
    'AMDB',
    'EWYB',
    'INTCB',
    'MSTRB',
    'LITEB',
    'METAB',
    'MSFTB',
    'PLTRB',
    'QQQB',
    'CBRSB',
    'COINB',
    'DRAMB',
    'GLWB',
    'GOOGLB',
    'NBISB',
    'QCOMB',
    'SOXLB',
    'SPYB',
    'WDCB',
    'SKHYB',
    'AAOIB',
    'ARMB',
    'AVGOB',
    'BABAB',
    'HOODB',
    'IBMB',
    'MRVLB',
    'NOKB',
    'TSMB',
    'RKLBB',
    'AXTIB',
    'CRWVB',
    'INTWB',
    'KORUB',
    'MUUB',
    'MVLLB',
    'ORCLB',
    'QNTB',
    'SNXXB',
    'TQQQB',
    'AAPLB',
    'AMATB',
    'AMZNB',
    'BEB',
    'DELLB',
    'FLNCB',
    'GSB',
    'PYPLB',
    'SMHB',
    'SOXSB',
    'ASMLB',
    'ASTSB',
    'BMNRB',
    'COHRB',
    'CRDOB',
    'IRENB',
    'NFLXB',
    'SMCIB',
    'USARB',
    'ALABB',
    'GMEB',
    'DJTB',
    'CRWDB',
    'MRNAB',
    'SQQQB',
    'STXB',
    'CRMB',
    'HIMSB',
    'BNCB',
    'GPROB',
    'RDDTB',
    'AGPUB',
    'AMCB',
    'CYPHB',
    'ADBEB',
    'FWDIB',
    'HPEB',
    'PDDB',
    'SHAZB',
    'WENB',
    'ZMB',
    'USDEB',
    'SECZB',
    'LLYB',
    'JPMB',
    'BBB',
    'MDBB',
    'PENGB',
    'UVXYB',
    'BOTB',
    'KSTRB',
    'TMFB',
    'VSTB',
    'BRKBB',
    'APPB',
    'BSPB',
    'GEVB',
    'SKDDB',
    'SKUUB',
    'EWJB',
    'EWTB',
    'EWZB',
    'EWZSB',
    'IWMB',
    'MELIB',
    'NUB',
    'ANTB',
    'SOXXB',
    'ARTYB',
    'FRHCB',
    'IBITB',
    'IGVB',
    'TTWOB',
    'TENCENTB',
    'MINIMAXB',
    'ZHIPUB',
    'XIAOMIB',
    'ZHONGJIB',
    'COSTB'
})


DEFAULT_DEPTH_SYMBOLS = "AMD,CRCL,EWY,GOOGL,INTC,MRVL,MU,MSTR,NBIS,NVDA,QQQ,SNDK,SOXL,SPCX,TSLA"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_bstock_base(value: str) -> tuple[str, str]:
    raw = value.upper().strip()
    if raw.endswith("USDT"):
        token = raw[:-4]
    elif raw in AUTHORITATIVE_BSTOCK_TOKENS_2026_12_15:
        token = raw
    else:
        token = f"{raw}B"
    if token not in AUTHORITATIVE_BSTOCK_TOKENS_2026_12_15:
        raise ValueError(f"unknown authoritative bStock token: {token}")
    return token[:-1], token


def bstock_symbol(base: str) -> str:
    _, token = normalize_bstock_base(base)
    return f"{token}USDT"


LEVERAGED_DISTRIBUTION_BSTOCK_BASES = frozenset({
    "INTW", "KORU", "MUU", "MVLL", "SKDD", "SKUU", "SNXX",
    "SOXL", "SOXS", "SQQQ", "TMF", "TQQQ", "UVXY",
})


def leveraged_compact_row(row: dict) -> dict | None:
    """Compact copy containing only leveraged-distribution candidates."""
    if row.get("type") == "spot_depth20":
        return dict(row) if row.get("symbol") in LEVERAGED_DISTRIBUTION_BSTOCK_BASES else None
    if row.get("type") != "spot_book_ticker":
        return None
    symbols = {
        symbol: payload
        for symbol, payload in (row.get("symbols") or {}).items()
        if symbol in LEVERAGED_DISTRIBUTION_BSTOCK_BASES
    }
    if not symbols:
        return None
    compact = dict(row)
    compact["symbols"] = symbols
    return compact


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
        token = symbol[:-4] if symbol.endswith("USDT") else ""
        if token not in AUTHORITATIVE_BSTOCK_TOKENS_2026_12_15:
            continue
        bid = numeric(row.get("bidPrice"))
        ask = numeric(row.get("askPrice"))
        bid_qty = numeric(row.get("bidQty"))
        ask_qty = numeric(row.get("askQty"))
        if bid is None or ask is None or bid <= 0.0 or ask <= 0.0:
            continue
        rows[token[:-1]] = {
            "token": token,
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
    canonical_base, token = normalize_bstock_base(base)
    bids = [[float(price), float(quantity)] for price, quantity, *_ in payload.get("bids", [])]
    asks = [[float(price), float(quantity)] for price, quantity, *_ in payload.get("asks", [])]
    return {
        "ts": utc_now_iso(),
        "recv_ms": int(recv_ms),
        "type": "spot_depth20",
        "depth_levels_returned": len(bids),
        "symbol": canonical_base,
        "token": token,
        "spot_symbol": f"{token}USDT",
        "last_update_id": payload.get("lastUpdateId"),
        "bids": bids,
        "asks": asks,
    }


def parse_agg_trades_row(base: str, payload: list[dict], recv_ms: int) -> dict:
    canonical_base, token = normalize_bstock_base(base)
    trades = []
    for item in payload:
        try:
            trades.append({
                "agg_id": int(item["a"]),
                "price": float(item["p"]),
                "quantity": float(item["q"]),
                "first_trade_id": int(item["f"]),
                "last_trade_id": int(item["l"]),
                "trade_time_ms": int(item["T"]),
                "buyer_maker": bool(item["m"]),
            })
        except (KeyError, TypeError, ValueError):
            continue
    return {
        "ts": utc_now_iso(),
        "recv_ms": int(recv_ms),
        "type": "spot_agg_trades",
        "symbol": canonical_base,
        "token": token,
        "spot_symbol": f"{token}USDT",
        "trades": trades,
    }


def fetch_book_ticker_row(session: requests.Session) -> dict:
    response = session.get(f"{SPOT_MIRROR_BASE}/api/v3/ticker/bookTicker", timeout=10)
    recv_ms = int(time.time() * 1000.0)
    response.raise_for_status()
    return parse_book_ticker_rows(response.json(), recv_ms)


def fetch_depth_row(session: requests.Session | None, base: str, limit: int = 20) -> dict:
    client = session if session is not None else requests
    response = client.get(
        f"{SPOT_MIRROR_BASE}/api/v3/depth",
        params={"symbol": bstock_symbol(base), "limit": int(limit)},
        timeout=10,
    )
    recv_ms = int(time.time() * 1000.0)
    response.raise_for_status()
    return parse_depth_row(base, response.json(), recv_ms)


def fetch_agg_trades_row(session: requests.Session | None, base: str, after_agg_id: int | None = None, limit: int = 100) -> dict:
    client = session if session is not None else requests
    params = {"symbol": bstock_symbol(base), "limit": int(limit)}
    if after_agg_id is not None:
        params["fromId"] = int(after_agg_id) + 1
    response = client.get(f"{SPOT_MIRROR_BASE}/api/v3/aggTrades", params=params, timeout=10)
    recv_ms = int(time.time() * 1000.0)
    response.raise_for_status()
    row = parse_agg_trades_row(base, response.json(), recv_ms)
    if after_agg_id is not None:
        row["trades"] = [trade for trade in row["trades"] if int(trade["agg_id"]) > int(after_agg_id)]
    return row


def load_last_agg_ids(out_dir: Path) -> dict[str, int]:
    """Recover per-symbol aggregate-trade cursors from the existing local tape."""
    cursors = {}
    if not out_dir.exists():
        return cursors
    for path in sorted(out_dir.glob("binance_spot_execution_stream_*.jsonl")):
        try:
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    if "spot_agg_trades" not in line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if row.get("type") != "spot_agg_trades" or not row.get("symbol"):
                        continue
                    ids = [int(trade["agg_id"]) for trade in row.get("trades") or [] if trade.get("agg_id") is not None]
                    if ids:
                        cursors[str(row["symbol"])] = max(int(cursors.get(str(row["symbol"]), 0)), max(ids))
        except OSError:
            continue
    return cursors


def record_spot_execution_data(
    out_dir: Path,
    depth_symbols: list[str],
    quote_interval_secs: float = 1.0,
    depth_interval_secs: float = 30.0,
    depth_limit: int = 20,
    trade_interval_secs: float = 10.0,
    max_workers: int = 8,
    max_iterations: int | None = None,
) -> None:
    canonical_depth_symbols = []
    for symbol in depth_symbols:
        try:
            canonical_base, _token = normalize_bstock_base(symbol)
        except ValueError as exc:
            print(f"depth symbol skipped: {exc}", file=sys.stderr, flush=True)
            continue
        if canonical_base not in canonical_depth_symbols:
            canonical_depth_symbols.append(canonical_base)
    depth_symbols = canonical_depth_symbols
    writer = HourlyJsonlWriter(out_dir, prefix="binance_spot_execution_stream")
    leveraged_writer = HourlyJsonlWriter(out_dir, prefix="binance_spot_leveraged_stream")
    session = requests.Session()
    iteration = 0
    last_quote_unix = 0.0
    last_depth_unix = 0.0
    last_trade_unix = 0.0
    last_agg_ids = load_last_agg_ids(out_dir)
    try:
        while max_iterations is None or iteration < max_iterations:
            started = time.time()
            try:
                if started - last_quote_unix >= quote_interval_secs:
                    book_row = fetch_book_ticker_row(session)
                    writer.write(book_row)
                    compact_book = leveraged_compact_row(book_row)
                    if compact_book is not None:
                        try:
                            leveraged_writer.write(compact_book)
                        except Exception as exc:  # noqa: BLE001 - compact indexing must not degrade the primary tape
                            print(f"leveraged compact quote write failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                    last_quote_unix = started
                if depth_symbols and started - last_depth_unix >= depth_interval_secs:
                    with ThreadPoolExecutor(max_workers=min(max(1, int(max_workers)), len(depth_symbols))) as executor:
                        futures = {
                            executor.submit(fetch_depth_row, session, symbol, depth_limit): symbol
                            for symbol in depth_symbols
                        }
                        for future in as_completed(futures):
                            symbol = futures[future]
                            try:
                                depth_row = future.result()
                                writer.write(depth_row)
                                compact_depth = leveraged_compact_row(depth_row)
                                if compact_depth is not None:
                                    try:
                                        leveraged_writer.write(compact_depth)
                                    except Exception as exc:  # noqa: BLE001 - compact indexing must not degrade the primary tape
                                        print(f"leveraged compact depth write failed for {symbol}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                            except Exception as exc:  # noqa: BLE001 - one symbol must not stop the recorder
                                print(f"depth snapshot failed for {symbol}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                    last_depth_unix = started
                if depth_symbols and trade_interval_secs > 0 and started - last_trade_unix >= trade_interval_secs:
                    with ThreadPoolExecutor(max_workers=min(max(1, int(max_workers)), len(depth_symbols))) as executor:
                        futures = {
                            executor.submit(fetch_agg_trades_row, session, symbol, last_agg_ids.get(symbol)): symbol
                            for symbol in depth_symbols
                        }
                        for future in as_completed(futures):
                            symbol = futures[future]
                            try:
                                trade_row = future.result()
                                trades = trade_row.get("trades") or []
                                if trades:
                                    writer.write(trade_row)
                                    last_agg_ids[symbol] = max(int(trade["agg_id"]) for trade in trades)
                                    if symbol in LEVERAGED_DISTRIBUTION_BSTOCK_BASES:
                                        try:
                                            leveraged_writer.write(trade_row)
                                        except Exception as exc:  # noqa: BLE001 - compact indexing must not degrade the primary tape
                                            print(f"leveraged compact trade write failed for {symbol}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                            except Exception as exc:  # noqa: BLE001 - one symbol must not stop the recorder
                                print(f"trade snapshot failed for {symbol}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                    last_trade_unix = started
                writer.flush()
                try:
                    leveraged_writer.flush()
                except Exception as exc:  # noqa: BLE001 - compact indexing must not degrade the primary tape
                    print(f"leveraged compact flush failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            except Exception as exc:  # noqa: BLE001 - long-running recorder must continue
                print(f"spot mirror reconnect after {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                time.sleep(5.0)
            iteration += 1
            elapsed = time.time() - started
            if max_iterations is None or iteration < max_iterations:
                positive_intervals = [float(quote_interval_secs)]
                if depth_symbols and depth_interval_secs > 0:
                    positive_intervals.append(float(depth_interval_secs))
                if depth_symbols and trade_interval_secs > 0:
                    positive_intervals.append(float(trade_interval_secs))
                time.sleep(max(0.0, min(positive_intervals) - elapsed))
    finally:
        writer.close()
        leveraged_writer.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth-symbols", default=DEFAULT_DEPTH_SYMBOLS)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/binance_spot_execution_stream"))
    parser.add_argument("--quote-interval-secs", type=float, default=1.0)
    parser.add_argument("--depth-interval-secs", type=float, default=30.0)
    parser.add_argument("--depth-limit", type=int, default=20)
    parser.add_argument("--trade-interval-secs", type=float, default=10.0)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--max-iterations", type=int, default=None)
    args = parser.parse_args()
    symbols = [part.strip().upper() for part in str(args.depth_symbols).split(",") if part.strip()]
    record_spot_execution_data(
        args.out_dir,
        symbols,
        quote_interval_secs=args.quote_interval_secs,
        depth_interval_secs=args.depth_interval_secs,
        depth_limit=args.depth_limit,
        trade_interval_secs=args.trade_interval_secs,
        max_workers=args.max_workers,
        max_iterations=args.max_iterations,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
