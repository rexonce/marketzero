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


BACKFILL_ALGORITHM_VERSION = "impact_premium_sample_imn_v0_6"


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


def existing_minutes(path: Path) -> dict[tuple[str, int], dict]:
    existing = {}
    if not path.exists():
        return existing
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event_type") == "impact_premium_minute_v0_5":
                existing[(str(row.get("symbol")), int(row.get("minute_ms") or 0))] = row
    return existing


def reconstruction_signature(row: dict) -> str:
    keys = (
        "premium", "sample_count", "incomplete_count", "mean_impact_bid", "mean_impact_ask",
        "mean_index", "imn_usd", "imn_provenance", "imn_strict_point_in_time_causal",
        "epistemic_mode", "backfill_algorithm_version",
    )
    return json.dumps({key: row.get(key) for key in keys}, sort_keys=True, allow_nan=False)


def needs_append(row: dict, existing: dict[tuple[str, int], dict]) -> bool:
    old = existing.get((row["symbol"], row["minute_ms"]))
    if old is None:
        return True
    if bool(old.get("backfill_complete_minute")) and not old.get("imn_provenance"):
        return True
    return reconstruction_signature(old) != reconstruction_signature(row)


def load_leverage_snapshots(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event_type") == "binance_leverage_bracket_snapshot_v0_1":
                rows.append(row)
    return sorted(rows, key=lambda row: int(row.get("captured_ms") or 0))


def leverage_imn_evidence(symbol: str, observation_ms: int, snapshots: list[dict]) -> dict | None:
    """Return explicitly namespaced IMN evidence for a historical minute.

    Point-in-time capture and retrospective unchanged proof are different
    epistemic objects.  The latter can reconstruct what the bracket probably was,
    but it was not knowledge available to the agent at the sample time.
    """
    strict_best = None
    retrospective_best = None
    for snapshot in snapshots:
        captured_ms = int(snapshot.get("captured_ms") or 0)
        item = (snapshot.get("symbols") or {}).get(symbol)
        if not item or not item.get("imn_usd"):
            continue
        update_ms = int(item.get("bracket_update_ms") or 0)
        candidate = {
            "imn_usd": float(item["imn_usd"]),
            "snapshot_captured_ms": captured_ms,
            "bracket_update_ms": update_ms,
            "snapshot_sha256": snapshot.get("sha256"),
        }
        if captured_ms <= int(observation_ms):
            if strict_best is None or captured_ms > strict_best["snapshot_captured_ms"]:
                strict_best = candidate
        elif update_ms > 0 and update_ms <= int(observation_ms):
            if retrospective_best is None or captured_ms > retrospective_best["snapshot_captured_ms"]:
                retrospective_best = candidate
    if strict_best is not None and retrospective_best is not None:
        strict_is_stale = (
            int(retrospective_best["bracket_update_ms"]) > int(strict_best["bracket_update_ms"])
            or float(retrospective_best["imn_usd"]) != float(strict_best["imn_usd"])
        )
        if strict_is_stale:
            return {
                **retrospective_best,
                "evidence_class": "retrospective_unchanged_proof",
                "strict_point_in_time_causal": False,
                "stale_point_in_time_capture_disqualified": True,
                "disqualified_snapshot_captured_ms": strict_best["snapshot_captured_ms"],
            }
    if strict_best is not None:
        return {
            **strict_best,
            "evidence_class": "point_in_time_capture",
            "strict_point_in_time_causal": True,
        }
    if retrospective_best is not None:
        return {
            **retrospective_best,
            "evidence_class": "retrospective_unchanged_proof",
            "strict_point_in_time_causal": False,
        }
    return None


def load_marks(paths: list[Path], symbols: set[str]) -> dict[str, list[tuple[int, float]]]:
    marks = defaultdict(list)
    for path in paths:
        with open_text(path) as handle:
            for line in handle:
                row = parse_mark(line, symbols)
                if row is not None:
                    marks[row["symbol"]].append((int(row["ms"]), float(row["index"])))
    return {symbol: sorted(rows) for symbol, rows in marks.items()}


def build_minute_rows(depth_paths: list[Path], marks: dict[str, list[tuple[int, float]]], symbols: set[str], now_ms: int, leverage_snapshots: list[dict] | None = None) -> tuple[list[dict], dict]:
    stats = defaultdict(lambda: defaultdict(lambda: {"count": 0, "incomplete": 0, "premium": 0.0, "bid": 0.0, "ask": 0.0, "index": 0.0, "imn": set(), "imn_meta": set()}))
    scanned = 0
    mark_times = {symbol: [row[0] for row in rows] for symbol, rows in marks.items()}
    for path in depth_paths:
        with open_text(path) as handle:
            for line in handle:
                row = parse_depth(line, symbols)
                if row is None:
                    continue
                scanned += 1
                symbol = row["symbol"]
                ms = int(row["ms"])
                symbol_marks = marks.get(symbol, [])
                times = mark_times.get(symbol, [])
                pos = bisect.bisect_right(times, ms) - 1
                index = float(symbol_marks[pos][1]) if pos >= 0 and ms - symbol_marks[pos][0] <= 1_500 else None
                minute_ms = (ms // 60_000) * 60_000
                item = stats[symbol][minute_ms]
                if index is None:
                    item["incomplete"] += 1
                    continue
                leverage = leverage_imn_evidence(symbol, ms, leverage_snapshots or [])
                if leverage is None:
                    item["incomplete"] += 1
                    continue
                imn_usd = float(leverage["imn_usd"])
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
                item["imn_meta"].add((imn_usd, int(leverage["snapshot_captured_ms"]), int(leverage["bracket_update_ms"]), str(leverage.get("snapshot_sha256")), str(leverage.get("evidence_class")), bool(leverage.get("strict_point_in_time_causal"))))
    rows = []
    observed_minutes = []
    for symbol, by_minute in sorted(stats.items()):
        for minute_ms, item in sorted(by_minute.items()):
            if int(item["count"]) + int(item["incomplete"]):
                observed_minutes.append([symbol, int(minute_ms)])
    summary = {"scanned_depth_rows": scanned, "candidate_minutes": 0, "symbols": len(symbols), "observed_minutes": observed_minutes}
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
                "imn_source": "binance_public_leverage_brackets_namespaced",
                "imn_provenance": [
                    {
                        "imn_usd": imn,
                        "snapshot_captured_ms": captured,
                        "bracket_update_ms": updated,
                        "snapshot_sha256": sha,
                        "evidence_class": evidence_class,
                        "strict_point_in_time_causal": strict_causal,
                    }
                    for imn, captured, updated, sha, evidence_class, strict_causal in sorted(item["imn_meta"])
                ],
                "imn_strict_point_in_time_causal": bool(item["imn_meta"]) and all(meta[-1] for meta in item["imn_meta"]),
                "epistemic_mode": "missing_past_reconstruction",
                "backfill_algorithm_version": BACKFILL_ALGORITHM_VERSION,
                "backfill_complete_minute": True,
                "backfill_source": "immutable_depth20_mark_receipt_tapes",
                "written_ms": int(now_ms),
            })
            summary["candidate_minutes"] += 1
    return rows, summary


def invalidation_rows(existing: dict[tuple[str, int], dict], rows: list[dict], observed_minutes: list[list], now_ms: int) -> list[dict]:
    corrected_keys = {(str(row.get("symbol")), int(row.get("minute_ms") or 0)) for row in rows}
    out = []
    for symbol, minute_ms in observed_minutes:
        key = (str(symbol), int(minute_ms))
        old = existing.get(key)
        if old is None or key in corrected_keys or not old.get("backfill_source"):
            continue
        out.append({
            "event_type": "impact_premium_minute_v0_5",
            "research_only": True,
            "symbol": str(symbol),
            "minute_ms": int(minute_ms),
            "minute_utc": iso_ms(int(minute_ms)),
            "sample_count": 0,
            "reconstruction_invalidated": True,
            "invalidation_reason": "current_sample_time_evidence_rules_do_not_support_prior_backfill",
            "invalidates_written_ms": int(old.get("written_ms") or 0),
            "epistemic_mode": "missing_past_reconstruction",
            "backfill_algorithm_version": BACKFILL_ALGORITHM_VERSION,
            "backfill_complete_minute": False,
            "backfill_source": "immutable_depth20_mark_receipt_tapes",
            "written_ms": int(now_ms),
        })
    return out


def compare_existing(rows: list[dict], output: Path) -> dict:
    existing = {}
    if output.exists():
        with output.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("event_type") == "impact_premium_minute_v0_5" and not row.get("backfill_complete_minute") and not row.get("reconstruction_invalidated"):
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
    parser.add_argument("--leverage-snapshots", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_leverage_bracket_snapshots.jsonl"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    start_hour = datetime.fromisoformat(args.start_hour).replace(tzinfo=timezone.utc, minute=0, second=0, microsecond=0)
    depth_paths = hourly_paths(args.depth_dir, start_hour, args.hours)
    mark_paths = hourly_paths(args.mark_dir, start_hour - timedelta(hours=1), args.hours + 1)
    symbols = set(args.symbols)
    now_ms = int(time.time() * 1000)
    marks = load_marks(mark_paths, symbols)
    leverage_snapshots = load_leverage_snapshots(args.leverage_snapshots)
    rows, summary = build_minute_rows(depth_paths, marks, symbols, now_ms, leverage_snapshots)
    comparison = compare_existing(rows, args.output)
    existing = existing_minutes(args.output)
    invalidations = invalidation_rows(existing, rows, summary.get("observed_minutes") or [], now_ms)
    append = [row for row in rows + invalidations if needs_append(row, existing)]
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
