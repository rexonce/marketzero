"""Append exact funding settlement marks by following live mark-price tapes.

A settlement is emitted only after the observed tape time reaches the displayed
funding boundary, and only when that boundary is still the active next-funding
time in the latest pre-boundary tape row.  This intentionally does not infer
settlement merely from a forward jump in next-funding time: stock-perp
corporate-action feeds can oscillate between hourly and eight-hour schedules
or cancel an interim hourly boundary before the boundary.
"""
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


def process_mark_observation(state: dict, observed: dict) -> list[dict]:
    observations = state.setdefault("observations", {})
    state.setdefault("latest", None)
    boundary = int(observed["next_funding_ms"])
    emitted = []
    for due_boundary in sorted(list(observations)):
        if due_boundary > int(observed["ms"]):
            continue
        final_observation = observations.pop(due_boundary)
        latest_before = state.get("latest")
        schedule_still_active = (
            latest_before is not None
            and int(latest_before["ms"]) < due_boundary
            and int(latest_before["next_funding_ms"]) == due_boundary
        )
        if schedule_still_active and int(final_observation["ms"]) < due_boundary:
            emitted.append({
                "boundary_ms": due_boundary,
                "ms": int(final_observation["ms"]),
                "price": float(final_observation["price"]),
                "rate": float(final_observation["rate"]),
            })
    if int(observed["ms"]) < boundary:
        previous = observations.get(boundary)
        if previous is None or int(observed["ms"]) > int(previous["ms"]):
            observations[boundary] = observed
    latest = state.get("latest")
    if latest is None or int(observed["ms"]) >= int(latest["ms"]):
        state["latest"] = observed
    stale_boundaries = [key for key in observations if int(observed["ms"]) - int(key) > 86400000]
    for stale_boundary in stale_boundaries:
        observations.pop(stale_boundary, None)
    return emitted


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
                state = last.setdefault(symbol, {})
                emitted = process_mark_observation(state, observed)
                if emitted:
                    events.setdefault(symbol, []).extend(emitted)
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
