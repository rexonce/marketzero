"""Depth-aware forward valuation of the frozen spot-hedged decay shadow."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.freeze_leveraged_decay_spot_shadow import latest_perp_depth, latest_spot_depth, perp_levels, spot_levels
from scripts.leveraged_decay_perp_paper import PAIRS, hourly_paths, iso_ms, open_text, parse_ms, read_jsonl, row_ms

PERP_TAKER_FEE_RATE = 0.0004
SPOT_TAKER_FEE_RATE = 0.001


def sweep_quantity(book: list[list[float]], quantity: float) -> dict:
    remaining = float(quantity)
    cost = 0.0
    filled = 0.0
    levels = []
    for price, available in book:
        if remaining <= 1e-12:
            break
        take = min(remaining, float(available))
        cost += take * float(price)
        filled += take
        remaining -= take
        levels.append({"price": float(price), "quantity": take, "notional_usd": take * float(price)})
    complete = remaining <= max(1e-9, float(quantity) * 1e-9)
    return {"complete": complete, "quantity": filled, "unfilled_quantity": max(0.0, remaining), "vwap": cost / filled if filled else None, "notional_usd": cost, "levels": levels}


def latest_mark(directory: Path, symbol: str, target_ms: int) -> dict | None:
    from scripts.freeze_leveraged_decay_spot_shadow import latest_row
    return latest_row(directory, "binance_execution_stream", symbol, target_ms, lambda row: row.get("event") == "markPriceUpdate")


def funding_event_scan_rows(mark_dir: Path, symbols: set[str], start_ms: int, target_ms: int) -> list[dict]:
    """Scan causal mark-price tape and return rows, preserving exact next-funding times."""
    hours_back = max(0, int((int(target_ms) - int(start_ms)) / 3_600_000.0) + 1)
    rows = []
    wanted = {symbol.encode() for symbol in symbols}
    for path in hourly_paths(mark_dir, "binance_execution_stream", target_ms, hours_back=hours_back):
        try:
            with open_text(path) as handle:
                for line in handle:
                    raw = line.encode() if isinstance(line, str) else line
                    if b"markPriceUpdate" not in raw or not any(symbol in raw for symbol in wanted):
                        continue
                    try:
                        row = json.loads(line)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                    if row.get("event") != "markPriceUpdate" or row.get("symbol") not in symbols:
                        continue
                    ms = row_ms(row)
                    data = row.get("data") or {}
                    try:
                        next_funding_ms = int(data.get("T"))
                        price = float(data.get("p"))
                        rate = float(data.get("r"))
                    except (TypeError, ValueError):
                        continue
                    if ms is not None and int(start_ms) <= ms <= int(target_ms):
                        rows.append({"ms": ms, "symbol": row["symbol"], "next_funding_ms": next_funding_ms, "price": price, "rate": rate})
        except OSError:
            continue
    rows.sort(key=lambda row: (row["symbol"], row["ms"]))
    return rows


def exact_funding_events(scan_rows: list[dict], symbols: set[str], start_ms: int, target_ms: int) -> dict[str, list[dict]]:
    """Infer exact settlement times from causal transitions in each row's next-funding timestamp."""
    events = {}
    for symbol in symbols:
        symbol_rows = [row for row in scan_rows if row["symbol"] == symbol]
        boundaries = sorted({row["next_funding_ms"] for row in symbol_rows if row["ms"] < row["next_funding_ms"] and int(start_ms) < row["next_funding_ms"] <= int(target_ms)})
        out = []
        for boundary in boundaries:
            causal = [row for row in symbol_rows if row["ms"] < boundary and row["next_funding_ms"] == boundary]
            if causal:
                out.append({"boundary_ms": boundary, **causal[-1]})
        events[symbol] = out
    return events


def funding_coverage_gaps(scan_rows: list[dict], symbols: set[str], start_ms: int, target_ms: int, max_gap_ms: int = 300_000) -> list[dict]:
    gaps = []
    for symbol in sorted(symbols):
        times = sorted(row["ms"] for row in scan_rows if row["symbol"] == symbol)
        if not times:
            gaps.append({"symbol": symbol, "missing_causal_mark_coverage": True, "reason": "no_rows"})
            continue
        if times[0] - int(start_ms) > max_gap_ms:
            gaps.append({"symbol": symbol, "missing_causal_mark_coverage": True, "reason": "start_gap", "gap_ms": times[0] - int(start_ms)})
        if int(target_ms) - times[-1] > max_gap_ms:
            gaps.append({"symbol": symbol, "missing_causal_mark_coverage": True, "reason": "end_gap", "gap_ms": int(target_ms) - times[-1]})
        largest = max((later - earlier for earlier, later in zip(times, times[1:])), default=0)
        if largest > max_gap_ms:
            gaps.append({"symbol": symbol, "missing_causal_mark_coverage": True, "reason": "interior_gap", "gap_ms": largest})
    return gaps


def funding_event_archive_path(mark_dir: Path, prefix: str) -> Path:
    default_dir = Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_stream").resolve()
    artifact_dir = Path("/home/ubuntu/repos/marketzero/artifacts")
    if mark_dir.resolve() == default_dir:
        return artifact_dir / f"{prefix}.jsonl"
    digest = hashlib.sha256(str(mark_dir.resolve()).encode()).hexdigest()[:16]
    return artifact_dir / f"{prefix}_{digest}.jsonl"


def load_funding_event_archive(path: Path, symbols: set[str], start_ms: int, target_ms: int) -> dict[str, list[dict]]:
    events = {symbol: [] for symbol in symbols}
    if not path.exists():
        return events
    best = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            symbol = str(row.get("symbol"))
            detected_ms = int(row.get("detected_ms") or row.get("written_ms") or row.get("boundary_ms") or 0)
            if symbol not in symbols or not (int(start_ms) < int(row.get("boundary_ms")) <= int(target_ms)) or detected_ms > int(target_ms):
                continue
            observed_ms = int(row.get("observed_ms") or row.get("ms") or row["boundary_ms"])
            key = (symbol, int(row["boundary_ms"]))
            if key in best and int(best[key].get("observed_ms") or 0) >= observed_ms:
                continue
            best[key] = row
    for (symbol, boundary), row in best.items():
        events[symbol].append({"boundary_ms": boundary, "ms": int(row.get("observed_ms") or row.get("ms") or boundary), "price": float(row["price"]), "rate": float(row["rate"])})
    for symbol in events:
        events[symbol].sort(key=lambda row: row["boundary_ms"])
    return events


def append_funding_event_archive(path: Path, events: dict[str, list[dict]], detected_ms: int) -> None:
    existing = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (str(row.get("symbol")), int(row.get("boundary_ms") or 0))
                observed = int(row.get("observed_ms") or 0)
                detected = int(row.get("detected_ms") or row.get("written_ms") or row.get("boundary_ms") or 0)
                best = existing.setdefault(key, {"max_observed": 0, "earliest_detected_at_max": None})
                if observed > best["max_observed"]:
                    best["max_observed"] = observed
                    best["earliest_detected_at_max"] = detected
                elif observed == best["max_observed"]:
                    best["earliest_detected_at_max"] = detected if best["earliest_detected_at_max"] is None else min(best["earliest_detected_at_max"], detected)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for symbol, rows in sorted(events.items()):
            for row in rows:
                key = (symbol, int(row["boundary_ms"]))
                observed_ms = int(row["ms"])
                best = existing.get(key, {"max_observed": 0, "earliest_detected_at_max": None})
                is_newer_observation = observed_ms > int(best["max_observed"])
                is_earlier_detection = observed_ms == int(best["max_observed"]) and (best["earliest_detected_at_max"] is None or int(detected_ms) < int(best["earliest_detected_at_max"]))
                if not is_newer_observation and not is_earlier_detection:
                    continue
                out = {"event_type": "exact_funding_observation_v0_2", "symbol": symbol, "boundary_ms": int(row["boundary_ms"]), "boundary_utc": iso_ms(row["boundary_ms"]), "observed_ms": observed_ms, "detected_ms": int(detected_ms), "price": float(row["price"]), "rate": float(row["rate"])}
                handle.write(json.dumps(out, sort_keys=True) + "\n")
                if is_newer_observation:
                    best["max_observed"] = observed_ms
                    best["earliest_detected_at_max"] = int(detected_ms)
                else:
                    best["earliest_detected_at_max"] = int(detected_ms)
                existing[key] = best

def funding_scan_coverage_path(event_archive_path: Path) -> Path:
    return event_archive_path.with_suffix(".coverage.jsonl")


def append_funding_scan_coverage(event_archive_path: Path, symbols: set[str], start_ms: int, target_ms: int) -> None:
    path = funding_scan_coverage_path(event_archive_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for symbol in sorted(symbols):
            row = {"event_type": "funding_scan_coverage_v0_1", "symbol": symbol, "start_ms": int(start_ms), "complete_through_ms": int(target_ms), "detected_ms": int(target_ms)}
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def funding_archive_complete_through(event_archive_path: Path, symbol: str, start_ms: int, target_ms: int) -> int:
    intervals = []
    path = funding_scan_coverage_path(event_archive_path)
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("symbol") == symbol and int(row.get("detected_ms") or row.get("complete_through_ms") or 0) <= int(target_ms):
                    intervals.append((int(row.get("start_ms") or 0), int(row.get("complete_through_ms") or 0)))
    covered = int(start_ms)
    for lo, hi in sorted(intervals):
        if lo <= covered + 300_000 and hi > covered:
            covered = hi
    return covered

def merge_funding_event_maps(older: dict[str, list[dict]], newer: dict[str, list[dict]]) -> dict[str, list[dict]]:
    merged = {}
    for symbol in set(older) | set(newer):
        by_boundary = {int(row["boundary_ms"]): row for row in older.get(symbol) or []}
        by_boundary.update({int(row["boundary_ms"]): row for row in newer.get(symbol) or []})
        merged[symbol] = [by_boundary[key] for key in sorted(by_boundary)]
    return merged


def funding_cashflows(freeze: dict, mark_dir: Path, target_ms: int) -> tuple[float, list[dict], list[dict]]:
    freeze_ms = parse_ms(freeze["frozen_utc"])
    openings = [opening for opening in freeze.get("openings") or [] if opening.get("status") == "frozen"]
    symbols = {str(opening["leveraged_symbol"]) for opening in openings}
    archive_path = funding_event_archive_path(mark_dir, "leveraged_decay_spot_funding_event_archive")
    incremental_start_ms = max(freeze_ms, int(target_ms) - 2 * 3_600_000)
    scan_start_ms = incremental_start_ms
    if any(funding_archive_complete_through(archive_path, symbol, freeze_ms, int(target_ms)) < incremental_start_ms for symbol in symbols):
        scan_start_ms = freeze_ms
    scan_rows = funding_event_scan_rows(mark_dir, symbols, scan_start_ms, int(target_ms))
    scan_events = exact_funding_events(scan_rows, symbols, scan_start_ms, int(target_ms))
    coverage_missing = funding_coverage_gaps(scan_rows, symbols, scan_start_ms, int(target_ms))
    if not coverage_missing:
        append_funding_event_archive(archive_path, scan_events, int(target_ms))
        append_funding_scan_coverage(archive_path, symbols, scan_start_ms, int(target_ms))
    archived_events = load_funding_event_archive(archive_path, symbols, freeze_ms, int(target_ms))
    exact_events = {}
    for symbol in symbols:
        merged = {(int(row["boundary_ms"])): row for row in archived_events.get(symbol) or []}
        merged.update({int(row["boundary_ms"]): row for row in scan_events.get(symbol) or []})
        exact_events[symbol] = [merged[key] for key in sorted(merged)]
    by_boundary = {}
    missing = []
    for opening in openings:
        symbol = str(opening["leveraged_symbol"])
        qty = float(opening["leveraged_short_quantity"])
        for event in exact_events.get(symbol) or []:
            cashflow = -qty * float(event["price"]) * float(event["rate"])
            row = {"symbol": symbol, "quantity": qty, "mark_price": event["price"], "funding_rate": event["rate"], "cashflow_usd": cashflow, "mark_observed_ms": event["ms"]}
            by_boundary.setdefault(int(event["boundary_ms"]), []).append(row)
    rows = []
    total = 0.0
    for boundary, boundary_rows in sorted(by_boundary.items()):
        boundary_total = sum(float(row["cashflow_usd"]) for row in boundary_rows)
        total += boundary_total
        rows.append({"boundary_utc": iso_ms(boundary), "rows": boundary_rows, "total_cashflow_usd": boundary_total})
    missing.extend(coverage_missing)
    return total, rows, missing


def evaluate(freeze: dict, spot_dir: Path, perp_depth_dir: Path, mark_dir: Path, target_ms: int) -> dict:
    pairs = []
    missing = []
    total_pnl = -sum(float(row.get("leveraged_entry_fee_usd") or 0.0) + float(row.get("underlying_entry_fee_usd") or 0.0) for row in freeze.get("openings") or [])
    initial_notional = 0.0
    for opening in freeze.get("openings") or []:
        if opening.get("status") != "frozen":
            continue
        pair = str(opening["pair"])
        lev_symbol = str(opening["leveraged_symbol"])
        und_base = str(PAIRS[pair]["underlying"])
        perp_row = latest_perp_depth(perp_depth_dir, lev_symbol, target_ms)
        spot_row = latest_spot_depth(spot_dir, und_base, target_ms)
        if perp_row is None or spot_row is None:
            missing.append({"pair": pair, "missing_perp": perp_row is None, "missing_spot": spot_row is None})
            continue
        lev_qty = float(opening["leveraged_short_quantity"])
        spot_qty = float(opening["underlying_spot_quantity"])
        perp_book = perp_levels(perp_row)
        spot_book = spot_levels(spot_row)
        lev_close = sweep_quantity(perp_book["asks"], abs(lev_qty))
        spot_close = sweep_quantity(spot_book["bids"], spot_qty)
        if not lev_close["complete"] or not spot_close["complete"]:
            missing.append({"pair": pair, "incomplete_close_depth": True})
            continue
        lev_pnl = lev_qty * (float(lev_close["vwap"]) - float(opening["leveraged_entry_price"]))
        spot_pnl = spot_qty * (float(spot_close["vwap"]) - float(opening["underlying_entry_price"]))
        exit_fees = float(lev_close["notional_usd"]) * PERP_TAKER_FEE_RATE + float(spot_close["notional_usd"]) * SPOT_TAKER_FEE_RATE
        pair_pnl = lev_pnl + spot_pnl - exit_fees
        total_pnl += pair_pnl
        initial_notional += abs(lev_qty) * float(opening["leveraged_entry_price"])
        pairs.append({
            "pair": pair,
            "leveraged_close_vwap": lev_close["vwap"],
            "underlying_close_vwap": spot_close["vwap"],
            "leveraged_pnl_usd": lev_pnl,
            "underlying_spot_pnl_usd": spot_pnl,
            "exit_fees_usd": exit_fees,
            "pair_pnl_before_entry_fees_usd": pair_pnl,
        })
    funding_total, funding_rows, funding_missing = funding_cashflows(freeze, mark_dir, target_ms)
    total_pnl += funding_total
    return {
        "event_type": "leveraged_decay_spot_shadow_snapshot",
        "research_only": True,
        "live_trading_authorized": False,
        "freeze_sha256": freeze.get("freeze_sha256"),
        "captured_utc": iso_ms(target_ms),
        "status": "ok" if pairs and not missing and not funding_missing else "incomplete_fail_closed",
        "pairs": pairs,
        "missing": missing,
        "funding_rows": funding_rows,
        "funding_missing": funding_missing,
        "funding_usd": funding_total,
        "initial_leveraged_short_notional_usd": initial_notional,
        "equity_usd": total_pnl,
        "equity_return_on_initial_leveraged_short_notional_bp": total_pnl / initial_notional * 10_000.0 if initial_notional else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-file", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/leveraged_decay_spot_shadow_freeze.jsonl"))
    parser.add_argument("--spot-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_spot_execution_stream"))
    parser.add_argument("--perp-depth-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream"))
    parser.add_argument("--mark-dir", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/binance_execution_stream"))
    parser.add_argument("--out", type=Path, default=Path("/home/ubuntu/repos/marketzero/artifacts/leveraged_decay_spot_shadow_events.jsonl"))
    parser.add_argument("--target-utc")
    args = parser.parse_args()
    freezes = [row for row in read_jsonl(args.freeze_file) if row.get("freeze_type") == "leveraged_decay_spot_hedged_shadow_v0_1"]
    target_ms = parse_ms(args.target_utc) if args.target_utc else int(datetime.now(timezone.utc).timestamp() * 1000)
    frozen = [
        row
        for row in freezes
        if parse_ms(row.get("frozen_utc")) <= target_ms and any(opening.get("status") == "frozen" for opening in row.get("openings") or [])
    ]
    if not frozen:
        print(json.dumps({"status": "no_causally_available_frozen_spot_shadow"}))
        return 2
    row = evaluate(frozen[-1], args.spot_dir, args.perp_depth_dir, args.mark_dir, target_ms)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
