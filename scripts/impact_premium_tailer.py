"""Compute causal impact-premium minute bars from live depth and mark tapes."""
from __future__ import annotations

import argparse
import bisect
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.leveraged_decay_perp_paper import iso_ms, sweep_notional

DEFAULT_SYMBOLS = {
    "SKDDUSDT", "SKUUUSDT", "SOXLUSDT", "SOXSUSDT", "TQQQUSDT", "SQQQUSDT",
    "INTCUSDT", "INTWUSDT", "MRVLUSDT", "MVLLUSDT", "MUUUSDT", "MUUSDT",
    "SNDKUSDT", "SNXXUSDT", "QQQUSDT", "SKHYUSDT",
}
IMN_USD = 4000.0
# Official IMN is 200 USDT divided by the initial-margin rate at maximum leverage.
# Values below are point-in-time public-contract parameters; rows record the exact IMN used.
IMN_USD_BY_SYMBOL = {
    # DefiLlama/Binance trading-parameter snapshot on 2026-12-20; IMN = 200 * max leverage.
    "SKDDUSDT": 4000.0,   # 20x
    "SKUUUSDT": 4000.0,   # 20x
    "SOXLUSDT": 10000.0,  # 50x
    "SOXSUSDT": 5000.0,   # 25x
    "TQQQUSDT": 4000.0,   # 20x
    "SQQQUSDT": 4000.0,   # 20x
    "INTCUSDT": 5000.0,   # 25x
    "INTWUSDT": 5000.0,   # 25x
    "MRVLUSDT": 10000.0,  # 50x
    "MVLLUSDT": 4000.0,   # 20x
    "MUUUSDT": 5000.0,    # 25x
    "MUUSDT": 10000.0,    # 50x
    "SNDKUSDT": 15000.0,  # 75x
    "SNXXUSDT": 5000.0,   # 25x
    "QQQUSDT": 5000.0,    # 25x
    "SKHYUSDT": 10000.0,  # 50x
}



def hourly_file(directory: Path, moment: datetime) -> Path:
    return directory / f"binance_execution_stream_{moment:%Y%m%d_%H}.jsonl"


def candidate_files(directory: Path) -> list[Path]:
    now = datetime.now(timezone.utc)
    paths = []
    for moment in (now - timedelta(hours=1), now):
        path = hourly_file(directory, moment)
        if path.exists() and path not in paths:
            paths.append(path)
    return paths


class TapeTailer:
    def __init__(self, directory: Path):
        self.directory = directory
        self.offsets = {}
        self.bootstrapped = False

    def read_lines(self) -> list[str]:
        lines = []
        next_offsets = {}
        for path in candidate_files(self.directory):
            key = str(path)
            if key not in self.offsets:
                try:
                    self.offsets[key] = path.stat().st_size if not self.bootstrapped else 0
                except OSError:
                    self.offsets[key] = 0
            try:
                with path.open("r", encoding="utf-8", errors="replace") as handle:
                    handle.seek(self.offsets[key])
                    lines.extend(handle.readlines())
                    next_offsets[key] = handle.tell()
            except OSError:
                continue
        self.bootstrapped = True
        self.offsets.update(next_offsets)
        return lines


def parse_depth(line: str, symbols: set[str]) -> dict | None:
    if "depthUpdate" not in line:
        return None
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None
    if row.get("event") != "depthUpdate" or row.get("symbol") not in symbols:
        return None
    data = row.get("data") or {}
    try:
        return {
            "ms": int(float(row.get("recv_unix")) * 1000),
            "symbol": row["symbol"],
            "bids": [[float(x[0]), float(x[1])] for x in data.get("b") or []],
            "asks": [[float(x[0]), float(x[1])] for x in data.get("a") or []],
        }
    except (TypeError, ValueError):
        return None


def parse_mark(line: str, symbols: set[str]) -> dict | None:
    if "markPriceUpdate" not in line:
        return None
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None
    if row.get("event") != "markPriceUpdate" or row.get("symbol") not in symbols:
        return None
    data = row.get("data") or {}
    try:
        return {"ms": int(float(row.get("recv_unix")) * 1000), "symbol": row["symbol"], "index": float(data["i"])}
    except (KeyError, TypeError, ValueError):
        return None


def impact_price(book: list[list[float]], imn_usd: float = IMN_USD) -> tuple[float | None, bool]:
    sweep = sweep_notional(book, imn_usd)
    vwap = sweep.get("vwap")
    return (float(vwap) if vwap is not None else None, bool(sweep.get("complete")))


def nearest_mark(marks: list[tuple[int, float]], ms: int, max_distance_ms: int = 1500) -> float | None:
    if not marks:
        return None
    times = [row[0] for row in marks]
    pos = bisect.bisect_right(times, ms) - 1
    if pos < 0:
        return None
    best_ms, best_index = marks[pos]
    return float(best_index) if ms - best_ms <= int(max_distance_ms) else None


def load_written_minutes(path: Path) -> set[tuple[str, int]]:
    written = set()
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("event_type") in {"impact_premium_minute_v0_1", "impact_premium_minute_v0_5"}:
                    written.add((str(row.get("event_type")), str(row.get("symbol")), int(row.get("minute_ms") or 0)))
    return written


def append_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def tail(symbols: set[str], depth_dir: Path, mark_dir: Path, output: Path, poll_seconds: float) -> None:
    depth_tail = TapeTailer(depth_dir)
    mark_tail = TapeTailer(mark_dir)
    pending_depth = []
    marks = defaultdict(list)
    samples = defaultdict(lambda: defaultdict(list))
    incomplete = defaultdict(lambda: defaultdict(int))
    written = load_written_minutes(output)
    started_ms = int(time.time() * 1000)
    while True:
        try:
            now_ms = int(time.time() * 1000)
            for line in mark_tail.read_lines():
                row = parse_mark(line, symbols)
                if row is not None:
                    marks[row["symbol"]].append((row["ms"], row["index"]))
            for symbol in list(marks):
                marks[symbol] = [row for row in marks[symbol] if now_ms - row[0] < 10_000]
            for line in depth_tail.read_lines():
                row = parse_depth(line, symbols)
                if row is not None:
                    pending_depth.append(row)
            keep = []
            for row in pending_depth:
                if now_ms - int(row["ms"]) < 2_000:
                    keep.append(row)
                    continue
                symbol = row["symbol"]
                index = nearest_mark(marks[symbol], int(row["ms"]))
                minute_ms = (int(row["ms"]) // 60_000) * 60_000
                if index is None:
                    incomplete[symbol][minute_ms] += 1
                    continue
                imn_usd = float(IMN_USD_BY_SYMBOL.get(symbol, IMN_USD))
                bid, bid_complete = impact_price(row["bids"], imn_usd)
                ask, ask_complete = impact_price(row["asks"], imn_usd)
                if not bid_complete or not ask_complete or bid is None or ask is None:
                    incomplete[symbol][minute_ms] += 1
                    continue
                premium = (max(0.0, bid - index) - max(0.0, index - ask)) / index
                samples[symbol][minute_ms].append({"premium": premium, "bid": bid, "ask": ask, "index": index, "imn_usd": imn_usd})
            pending_depth = keep
            output_rows = []
            current_minute_ms = (now_ms // 60_000) * 60_000
            for symbol, by_minute in list(samples.items()):
                for minute_ms, rows in sorted(by_minute.items()):
                    minute_end_ms = minute_ms + 60_000
                    if minute_ms >= current_minute_ms or now_ms < minute_end_ms + 2_000:
                        continue
                    key = ("impact_premium_minute_v0_5", symbol, minute_ms)
                    if key in written or minute_ms < started_ms:
                        samples[symbol].pop(minute_ms, None)
                        incomplete[symbol].pop(minute_ms, None)
                        continue
                    premiums = [row["premium"] for row in rows]
                    output_rows.append({
                        "event_type": "impact_premium_minute_v0_5",
                        "research_only": True,
                        "symbol": symbol,
                        "minute_ms": int(minute_ms),
                        "minute_utc": iso_ms(minute_ms),
                        "premium": float(sum(premiums) / len(premiums)),
                        "sample_count": len(rows),
                        "incomplete_count": int(incomplete[symbol].get(minute_ms, 0)),
                        "mean_impact_bid": float(sum(row["bid"] for row in rows) / len(rows)),
                        "mean_impact_ask": float(sum(row["ask"] for row in rows) / len(rows)),
                        "mean_index": float(sum(row["index"] for row in rows) / len(rows)),
                        "imn_usd": float(rows[0]["imn_usd"]) if len({float(row["imn_usd"]) for row in rows}) == 1 else None,
                        "imn_source": "binance_public_leverage_brackets_snapshot_20261220",
                        "written_ms": now_ms,
                    })
                    written.add(key)
                    samples[symbol].pop(minute_ms, None)
                    incomplete[symbol].pop(minute_ms, None)
            append_rows(output, output_rows)
        except Exception as exc:  # noqa: BLE001 - recorder must survive malformed transient rows
            print(iso(int(time.time() * 1000)), "impact_tailer_error", type(exc).__name__, str(exc), flush=True)
        time.sleep(poll_seconds)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream"))
    parser.add_argument("--mark-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_stream"))
    parser.add_argument("--output", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/impact_premium_minute.jsonl"))
    parser.add_argument("--poll-seconds", type=float, default=0.5)
    parser.add_argument("--symbols", nargs="*", default=sorted(DEFAULT_SYMBOLS))
    args = parser.parse_args()
    tail(set(args.symbols), args.depth_dir, args.mark_dir, args.output, args.poll_seconds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
