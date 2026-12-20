"""Causally backfill impact-premium minute bars from immutable depth/mark tapes."""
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

from scripts.impact_premium_tailer import (
    DEFAULT_SYMBOLS,
    IMN_USD,
    IMN_USD_BY_SYMBOL,
    impact_price,
    nearest_mark,
    parse_depth,
    parse_mark,
)
from scripts.leveraged_decay_perp_paper import iso_ms


def hourly_paths(directory: Path, start_hour: datetime, hours: int) -> list[Path]:
    paths = []
    for offset in range(hours):
        moment = start_hour + timedelta(hours=offset)
        plain = directory / f"binance_execution_stream_{moment:%Y%m%d_%H}.jsonl"
        compressed = directory / f"binance_execution_stream_{moment:%Y%m%d_%H}.jsonl.gz"
        if plain.exists():
            paths.append(plain)
        elif compressed.exists():
            paths.append(compressed)
    return paths


def open_text(path: Path):
    if path.suffix == ".gz":
        import gzip
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def existing_minutes(path: Path) -> set[tuple[str, int]]:
    existing = set()
    if not path.exists():
        return existing
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event_type") == "impact_premium_minute_v0_5":
                existing.add((str(row.get("symbol")), int(row.get("minute_ms") or 0)))
    return existing


def load_marks(paths: list[Path], symbols: set[str]) -> dict[str, list[tuple[int, float]]]:
    marks = defaultdict(list)
    for path in paths:
        with open_text(path) as handle:
            for line in handle:
                row = parse_mark(line, symbols)
                if row is not None:
                    marks[row["symbol"]].append((int(row["ms"]), float(row["index"])))
    return {symbol: sorted(rows) for symbol, rows in marks.items()}


def build_minute_rows(depth_paths: list[Path], marks: dict[str, list[tuple[int, float]]], symbols: set[str], now_ms: int) -> tuple[list[dict], dict]:
    stats = defaultdict(lambda: defaultdict(lambda: {"count": 0, "incomplete": 0, "premium": 0.0, "bid": 0.0, "ask": 0.0, "index": 0.0, "imn": set()}))
    scanned = 0
    for path in depth_paths:
        with open_text(path) as handle:
            for line in handle:
                row = parse_depth(line, symbols)
                if row is None:
                    continue
                scanned += 1
                symbol = row["symbol"]
                ms = int(row["ms"])
                index = nearest_mark(marks.get(symbol, []), ms)
                minute_ms = (ms // 60_000) * 60_000
                item = stats[symbol][minute_ms]
                if index is None:
                    item["incomplete"] += 1
                    continue
                imn_usd = float(IMN_USD_BY_SYMBOL.get(symbol, IMN_USD))
                bid, bid_complete = impact_price(row["bids"], imn_usd)
                ask, ask_complete = impact_price(row["asks"], imn_usd)
                if not bid_complete or not ask_complete or bid is None or ask is None:
                    item["incomplete"] += 1
                    continue
                premium = (max(0.0, bid - index) - max(0.0, index - ask)) / index
                item["count"] += 1
                item["premium"] += premium
                item["bid"] += bid
                item["ask"] += ask
                item["index"] += index
                item["imn"].add(imn_usd)
    rows = []
    summary = {"scanned_depth_rows": scanned, "candidate_minutes": 0, "symbols": len(symbols)}
    for symbol, by_minute in sorted(stats.items()):
        for minute_ms, item in sorted(by_minute.items()):
            if not item["count"] or now_ms < minute_ms + 62_000:
                continue
            count = item["count"]
            rows.append({
                "event_type": "impact_premium_minute_v0_5",
                "research_only": True,
                "symbol": symbol,
                "minute_ms": int(minute_ms),
                "minute_utc": iso_ms(minute_ms),
                "premium": float(item["premium"] / count),
                "sample_count": int(count),
                "incomplete_count": int(item["incomplete"]),
                "mean_impact_bid": float(item["bid"] / count),
                "mean_impact_ask": float(item["ask"] / count),
                "mean_index": float(item["index"] / count),
                "imn_usd": float(next(iter(item["imn"]))) if len(item["imn"]) == 1 else None,
                "imn_source": "binance_public_leverage_brackets_snapshot_20261220",
                "backfill_complete_minute": True,
                "backfill_source": "immutable_depth20_mark_receipt_tapes",
                "written_ms": int(now_ms),
            })
            summary["candidate_minutes"] += 1
    return rows, summary


def compare_existing(rows: list[dict], output: Path) -> dict:
    existing = {}
    if output.exists():
        with output.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("event_type") == "impact_premium_minute_v0_5" and not row.get("backfill_complete_minute"):
                    existing[(str(row.get("symbol")), int(row.get("minute_ms") or 0))] = row
    diffs = []
    for row in rows:
        old = existing.get((row["symbol"], row["minute_ms"]))
        if old:
            diffs.append(abs(float(old["premium"]) - float(row["premium"])) * 10_000)
    return {
        "overlap_count": len(diffs),
        "mean_abs_premium_diff_bp": sum(diffs) / len(diffs) if diffs else None,
        "max_abs_premium_diff_bp": max(diffs) if diffs else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream"))
    parser.add_argument("--mark-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_stream"))
    parser.add_argument("--output", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/impact_premium_minute.jsonl"))
    parser.add_argument("--start-hour", type=str, required=True, help="UTC hour like 2026-12-20T10")
    parser.add_argument("--hours", type=int, default=1)
    parser.add_argument("--symbols", nargs="*", default=sorted(DEFAULT_SYMBOLS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    start_hour = datetime.fromisoformat(args.start_hour).replace(tzinfo=timezone.utc, minute=0, second=0, microsecond=0)
    depth_paths = hourly_paths(args.depth_dir, start_hour, args.hours)
    mark_paths = hourly_paths(args.mark_dir, start_hour, args.hours)
    symbols = set(args.symbols)
    now_ms = int(time.time() * 1000)
    marks = load_marks(mark_paths, symbols)
    rows, summary = build_minute_rows(depth_paths, marks, symbols, now_ms)
    comparison = compare_existing(rows, args.output)
    existing = existing_minutes(args.output)
    append = [row for row in rows if (row["symbol"], row["minute_ms"]) not in existing]
    result = {
        **summary,
        **comparison,
        "depth_paths": [str(path) for path in depth_paths],
        "mark_paths": [str(path) for path in mark_paths],
        "append_rows": len(append),
        "dry_run": bool(args.dry_run),
    }
    if append and not args.dry_run:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8") as handle:
            for row in append:
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
