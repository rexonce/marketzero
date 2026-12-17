"""Append exact funding settlement marks by following live mark-price tapes."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_leveraged_decay_spot_shadow import append_funding_event_archive

DEFAULT_SYMBOLS = {
    "SKDDUSDT", "SKUUUSDT", "SOXLUSDT", "SOXSUSDT", "TQQQUSDT", "SQQQUSDT",
    "INTCUSDT", "INTWUSDT", "MRVLUSDT", "MVLLUSDT", "MUUUSDT", "MUUSDT",
    "SNDKUSDT", "SNXXUSDT", "QQQUSDT", "SKHYUSDT",
}


def iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, timezone.utc).isoformat()


def hourly_file(directory: Path, moment: datetime) -> Path:
    return directory / f"binance_execution_stream_{moment:%Y%m%d_%H}.jsonl"


def current_file(directory: Path) -> Path:
    return hourly_file(directory, datetime.now(timezone.utc))


def candidate_files(directory: Path) -> list[Path]:
    now = datetime.now(timezone.utc)
    paths = []
    for moment in (now - timedelta(hours=1), now):
        path = hourly_file(directory, moment)
        if path.exists() and path not in paths:
            paths.append(path)
    return paths


def tail(symbol_set: set[str], mark_dir: Path, output: Path, poll_seconds: float) -> None:
    last = {}
    offsets = {}
    pending = []
    bootstrapped = False
    while True:
        try:
            paths = candidate_files(mark_dir)
            if not paths:
                time.sleep(poll_seconds)
                continue
            lines = []
            next_offsets = {}
            for path in paths:
                key = str(path)
                if key not in offsets:
                    try:
                        offsets[key] = path.stat().st_size if not bootstrapped else 0
                    except OSError:
                        offsets[key] = 0
                with path.open("r", encoding="utf-8", errors="replace") as handle:
                    handle.seek(offsets[key])
                    lines.extend(handle.readlines())
                    next_offsets[key] = handle.tell()
            bootstrapped = True
            detected = int(time.time() * 1000)
            events = {}
            for line in lines:
                if "markPriceUpdate" not in line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("event") != "markPriceUpdate" or row.get("symbol") not in symbol_set:
                    continue
                symbol = row["symbol"]
                data = row.get("data") or {}
                try:
                    observed = {
                        "ms": int(float(row.get("recv_unix")) * 1000),
                        "symbol": symbol,
                        "next_funding_ms": int(data["T"]),
                        "price": float(data["p"]),
                        "rate": float(data["r"]),
                    }
                except (KeyError, TypeError, ValueError):
                    continue
                old = last.get(symbol)
                if int(observed["ms"]) >= int(observed["next_funding_ms"]):
                    continue
                if old and int(observed["next_funding_ms"]) < int(old["next_funding_ms"]):
                    continue
                if old and int(observed["next_funding_ms"]) == int(old["next_funding_ms"]) and int(observed["ms"]) <= int(old["ms"]):
                    continue
                if old and int(old["next_funding_ms"]) < int(observed["next_funding_ms"]) and int(old["ms"]) < int(old["next_funding_ms"]):
                    events.setdefault(symbol, []).append({
                        "boundary_ms": int(old["next_funding_ms"]),
                        "ms": int(old["ms"]),
                        "price": float(old["price"]),
                        "rate": float(old["rate"]),
                    })
                last[symbol] = observed
            if events:
                pending.append((events, detected))
            retrying = pending
            pending = []
            for archived_events, archived_detected in retrying:
                try:
                    append_funding_event_archive(output, archived_events, archived_detected)
                    for symbol, rows in archived_events.items():
                        for row in rows:
                            print(iso(archived_detected), "settlement", symbol, row["boundary_ms"], row["rate"], row["price"], flush=True)
                except Exception as exc:  # noqa: BLE001 - retain settlement events for the next poll
                    pending.append((archived_events, archived_detected))
                    print(iso(detected), "archive_retry_pending", type(exc).__name__, str(exc), flush=True)
            offsets.update(next_offsets)
        except Exception as exc:  # noqa: BLE001 - recorder must survive malformed transient rows
            print(iso(int(time.time() * 1000)), "tailer_error", type(exc).__name__, str(exc), flush=True)
        time.sleep(poll_seconds)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mark-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_stream"))
    parser.add_argument("--output", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/generic_funding_event_archive.jsonl"))
    parser.add_argument("--poll-seconds", type=float, default=0.5)
    parser.add_argument("--symbols", nargs="*", default=sorted(DEFAULT_SYMBOLS))
    args = parser.parse_args()
    tail(set(args.symbols), args.mark_dir, args.output, args.poll_seconds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
