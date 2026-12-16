"""Replay frozen leveraged-ETF distribution shadows against live quote tapes."""
from __future__ import annotations

import argparse
import bisect
import gzip
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from scripts.freeze_leveraged_distribution_shadow import binance_distribution_calendar_rows


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows




def jsonl_variants(path: Path) -> list[Path]:
    """Existing uncompressed or gzip-compressed variants of an hourly JSONL path."""
    out = []
    if path.exists():
        out.append(path)
    compressed = path.with_name(path.name + ".gz")
    if compressed.exists():
        out.append(compressed)
    return out


def iter_jsonl(path: Path):
    if not path.exists():
        return
    if str(path).endswith(".gz"):
        handle_cm = gzip.open(path, "rt", encoding="utf-8")
    else:
        handle_cm = open(path, encoding="utf-8")
    with handle_cm as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def parse_ms(value) -> int:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.tz_convert("UTC").timestamp() * 1000)


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def hourly_files(directory: Path, prefix: str, start_ms: int, end_ms: int) -> list[Path]:
    start = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc).replace(minute=0, second=0, microsecond=0)
    end = datetime.fromtimestamp(end_ms / 1000.0, tz=timezone.utc).replace(minute=0, second=0, microsecond=0)
    out = []
    cursor = start
    while cursor <= end:
        path = directory / f"{prefix}_{cursor:%Y%m%d_%H}.jsonl"
        out.extend(jsonl_variants(path))
        cursor += timedelta(hours=1)
    return out


def compact_covers_hour(path: Path, hour_start: datetime, tolerance_ms: int = 120_000) -> bool:
    try:
        for row in iter_jsonl(path):
            hour_ms = int(hour_start.replace(tzinfo=timezone.utc).timestamp() * 1000)
            return int(row.get("recv_ms") or 0) <= hour_ms + tolerance_ms
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return False
    return False


def hourly_files_preferring_compact(directory: Path, compact_prefix: str, fallback_prefix: str, start_ms: int, end_ms: int) -> list[Path]:
    start = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc).replace(minute=0, second=0, microsecond=0)
    end = datetime.fromtimestamp(end_ms / 1000.0, tz=timezone.utc).replace(minute=0, second=0, microsecond=0)
    out = []
    cursor = start
    while cursor <= end:
        compact = directory / f"{compact_prefix}_{cursor:%Y%m%d_%H}.jsonl"
        fallback = directory / f"{fallback_prefix}_{cursor:%Y%m%d_%H}.jsonl"
        compact_variants = jsonl_variants(compact)
        fallback_variants = jsonl_variants(fallback)
        covering_compact = next((path for path in compact_variants if compact_covers_hour(path, cursor)), None)
        if covering_compact is not None:
            out.append(covering_compact)
        else:
            out.extend(fallback_variants)
            out.extend(compact_variants)
        cursor += timedelta(hours=1)
    return out


def dedupe_by_recv_ms(rows: list[dict]) -> list[dict]:
    """Remove byte-equivalent duplicate tape rows without discarding distinct same-ms updates."""
    seen = set()
    deduped = []
    for row in rows:
        key = json.dumps(row, sort_keys=True, separators=(",", ":"), default=str)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return sorted(deduped, key=lambda x: int(x["recv_ms"]))


def load_perp_quotes(directory: Path, symbol: str, start_ms: int, end_ms: int) -> list[dict]:
    rows = []
    for path in hourly_files(directory, "binance_execution_stream", start_ms - 3_600_000, end_ms + 3_600_000):
        for row in iter_jsonl(path):
            if row.get("event") != "bookTicker" or row.get("symbol") != symbol:
                continue
            data = row.get("data") or {}
            try:
                rows.append({
                    "recv_ms": int(row.get("recv_ms") or parse_ms(row.get("recv_utc"))),
                    "bid": float(data["b"]), "ask": float(data["a"]),
                    "bid_qty": float(data.get("B") or 0.0), "ask_qty": float(data.get("A") or 0.0),
                })
            except (KeyError, TypeError, ValueError):
                continue
    return dedupe_by_recv_ms([r for r in rows if start_ms - 10_000 <= r["recv_ms"] <= end_ms + 10_000])


def load_spot_quotes(directory: Path, symbol: str, start_ms: int, end_ms: int) -> list[dict]:
    rows = []
    for path in hourly_files_preferring_compact(directory, "binance_spot_leveraged_stream", "binance_spot_execution_stream", start_ms - 3_600_000, end_ms + 3_600_000):
        for row in iter_jsonl(path):
            if row.get("type") != "spot_book_ticker":
                continue
            quote = (row.get("symbols") or {}).get(symbol)
            if not quote:
                continue
            try:
                rows.append({
                    "recv_ms": int(row["recv_ms"]),
                    "bid": float(quote["bid"]), "ask": float(quote["ask"]),
                    "bid_qty": float(quote.get("bid_qty") or 0.0), "ask_qty": float(quote.get("ask_qty") or 0.0),
                })
            except (KeyError, TypeError, ValueError):
                continue
    return dedupe_by_recv_ms([r for r in rows if start_ms - 10_000 <= r["recv_ms"] <= end_ms + 10_000])


def load_spot_depths(directory: Path, symbol: str, start_ms: int, end_ms: int) -> list[dict]:
    rows = []
    for path in hourly_files_preferring_compact(directory, "binance_spot_leveraged_stream", "binance_spot_execution_stream", start_ms - 3_600_000, end_ms + 3_600_000):
        for row in iter_jsonl(path):
            if row.get("type") != "spot_depth20" or row.get("symbol") != symbol:
                continue
            try:
                bids = [(float(price), float(qty)) for price, qty in row.get("bids") or []]
                asks = [(float(price), float(qty)) for price, qty in row.get("asks") or []]
                rows.append({"recv_ms": int(row["recv_ms"]), "bids": bids, "asks": asks})
            except (KeyError, TypeError, ValueError):
                continue
    return dedupe_by_recv_ms([r for r in rows if start_ms - 60_000 <= r["recv_ms"] <= end_ms + 60_000])


def nearest_depth(depths: list[dict], target_ms: int, max_distance_ms: int = 15_000) -> dict | None:
    """Latest depth snapshot knowable at the simulated fill time."""
    before = [row for row in depths if int(row["recv_ms"]) <= int(target_ms)]
    if not before:
        return None
    row = before[-1]
    return row if int(target_ms) - int(row["recv_ms"]) <= max_distance_ms else None


def depth_vwap(levels: list[tuple[float, float]], notional: float) -> dict:
    remaining = float(notional)
    cost = 0.0
    qty = 0.0
    levels_used = 0
    for price, level_qty in levels:
        if price <= 0.0 or level_qty <= 0.0 or remaining <= 0.0:
            continue
        level_notional = price * level_qty
        take_notional = min(remaining, level_notional)
        take_qty = take_notional / price
        cost += take_notional
        qty += take_qty
        remaining -= take_notional
        levels_used += 1
    complete = remaining <= 1e-9
    return {
        "complete": complete,
        "vwap": cost / qty if qty > 0.0 else None,
        "filled_notional_usd": cost,
        "unfilled_notional_usd": max(0.0, remaining),
        "levels_used": levels_used,
    }


def load_perp_marks(directory: Path, symbol: str, start_ms: int, end_ms: int) -> list[dict]:
    rows = []
    for path in hourly_files(directory, "binance_execution_stream", start_ms - 3_600_000, end_ms + 3_600_000):
        for row in iter_jsonl(path):
            if row.get("event") != "markPriceUpdate" or row.get("symbol") != symbol:
                continue
            data = row.get("data") or {}
            try:
                rows.append({
                    "recv_ms": int(row.get("recv_ms") or parse_ms(row.get("recv_utc"))),
                    "mark": float(data["p"]),
                    "rate": float(data.get("r") or 0.0),
                    "next_funding_ms": int(data.get("T") or 0),
                })
            except (KeyError, TypeError, ValueError):
                continue
    return dedupe_by_recv_ms([r for r in rows if start_ms - 10_000 <= r["recv_ms"] <= end_ms + 10_000])


def pair_after(spots: list[dict], perps: list[dict], target_ms: int, tolerance_ms: int = 2_000, timeout_ms: int = 600_000) -> dict | None:
    """First quote pair whose two receive times are at/after target and nearby."""
    spot_times = [x["recv_ms"] for x in spots]
    perp_times = [x["recv_ms"] for x in perps]
    si = bisect.bisect_left(spot_times, target_ms)
    pi0 = bisect.bisect_left(perp_times, target_ms)
    while si < len(spots) and spots[si]["recv_ms"] <= target_ms + timeout_ms:
        spot = spots[si]
        pi = bisect.bisect_left(perp_times, spot["recv_ms"], pi0)
        candidates = []
        for idx in (pi - 1, pi, pi + 1):
            if pi0 <= idx < len(perps):
                candidates.append(perps[idx])
        valid = [p for p in candidates if p["recv_ms"] >= target_ms and abs(p["recv_ms"] - spot["recv_ms"]) <= tolerance_ms]
        if valid:
            perp = min(valid, key=lambda p: abs(p["recv_ms"] - spot["recv_ms"]))
            return {
                "target_ms": target_ms,
                "execution_ms": max(spot["recv_ms"], perp["recv_ms"]),
                "spot": spot,
                "perp": perp,
                "sync_gap_ms": abs(spot["recv_ms"] - perp["recv_ms"]),
            }
        si += 1
    return None


def expected_funding_settlements(perp_marks: list[dict], entry_ms: int, exit_ms: int) -> list[int]:
    """Settlement timestamps explicitly targeted by observed mark rows.

    No backward projection is performed. Funding cadence can change around
    corporate-action or contract-rule transitions, and projecting the newest
    interval into earlier hours would invent payments that the tape never
    scheduled.
    """
    return sorted({
        int(row["next_funding_ms"])
        for row in perp_marks
        if int(row.get("next_funding_ms") or 0) > int(entry_ms)
        and int(row.get("next_funding_ms") or 0) <= int(exit_ms)
    })


def funding_cash(perp_marks: list[dict], qty_perp: float, entry_ms: int, exit_ms: int, tolerance_ms: int = 10_000) -> tuple[float, list[dict], bool]:
    """Exact positive-rate convention for a short perpetual: positive rate is received."""
    if not perp_marks:
        return 0.0, [{"missing": True, "reason": "no_mark_price_rows"}], False
    times = [x["recv_ms"] for x in perp_marks]
    settlement_times = expected_funding_settlements(perp_marks, entry_ms, exit_ms)
    total = 0.0
    rows = []
    complete = bool(times and times[0] <= int(entry_ms) + tolerance_ms)
    if not complete:
        rows.append({"missing": True, "reason": "mark_price_coverage_starts_after_entry"})
    for settlement in settlement_times:
        pos = bisect.bisect_left(times, settlement) - 1
        if pos < 0 or settlement - perp_marks[pos]["recv_ms"] > tolerance_ms or int(perp_marks[pos].get("next_funding_ms") or 0) != settlement:
            rows.append({"settlement_ms": settlement, "missing": True})
            complete = False
            continue
        mark = perp_marks[pos]
        cash = qty_perp * mark["mark"] * mark["rate"]
        total += cash
        rows.append({
            "settlement_ms": settlement,
            "rate": mark["rate"],
            "mark": mark["mark"],
            "cash_usd": cash,
            "quote_age_ms": settlement - mark["recv_ms"],
        })
    return total, rows, complete


def first_positive_amount_row(calendar_rows: list[dict], symbol: str, ex_date: str) -> dict | None:
    best = None
    best_ms = None
    for row in calendar_rows:
        if str(row.get("symbol") or "").upper() != symbol or str(row.get("ex_date")) != ex_date:
            continue
        try:
            rate = float(row.get("dividend_rate_usd"))
        except (TypeError, ValueError):
            continue
        if rate <= 0.0:
            continue
        ms = parse_ms(row.get("captured_utc"))
        if best is None or ms < best_ms:
            best = row
            best_ms = ms
    return best


def first_positive_amount_ms(calendar_rows: list[dict], symbol: str, ex_date: str) -> int | None:
    row = first_positive_amount_row(calendar_rows, symbol, ex_date)
    return None if row is None else parse_ms(row.get("captured_utc"))



def amount_source_rank(row: dict) -> int:
    source = str(row.get("source") or "")
    if source in {"proshares_official_distribution_api", "direxion_official_funds_api", "graniteshares_official_distribution_api", "tradr_official_capgains_pdf", "binance_square_distribution_notice", "binance_support_distribution_notice"}:
        return 2
    if source == "yahoo_public_chart_dividend_event":
        return 1
    return 1


def rounded_same_amount(left: object, right: object) -> bool:
    try:
        return abs(float(left) - float(right)) <= 0.0005
    except (TypeError, ValueError):
        return False


def latest_amount_row(calendar_rows: list[dict], symbol: str, ex_date: str, asof_ms: int | None = None) -> dict | None:
    """Latest explicit numeric amount knowable at asof, preferring exact issuer rows.

    Yahoo chart events are rounded secondary evidence. A newer Yahoo row that is
    merely the rounded form of an already captured issuer amount must not erase
    the issuer precision; a materially different newer row can still represent a
    revision and remains visible.
    """
    best = None
    best_ms = None
    candidates = []
    for row in calendar_rows:
        if str(row.get("symbol") or "").upper() != symbol or str(row.get("ex_date")) != ex_date:
            continue
        try:
            float(row.get("dividend_rate_usd"))
        except (TypeError, ValueError):
            continue
        ms = parse_ms(row.get("captured_utc"))
        if asof_ms is not None and ms > asof_ms:
            continue
        candidates.append((ms, row))
    for ms, row in sorted(candidates, key=lambda item: item[0]):
        replace = best is None
        if best is not None:
            rank = amount_source_rank(row)
            best_rank = amount_source_rank(best)
            if ms > best_ms:
                replace = not (
                    rank < best_rank
                    and rounded_same_amount(row.get("dividend_rate_usd"), best.get("dividend_rate_usd"))
                )
            elif ms == best_ms and rank >= best_rank:
                replace = True
        if replace:
            best = row
            best_ms = ms
    return best


def depth_vwap_units(levels: list[tuple[float, float]], target_units: float) -> dict:
    remaining = float(target_units)
    gross_notional = 0.0
    qty = 0.0
    levels_used = 0
    for price, level_qty in levels:
        if price <= 0.0 or level_qty <= 0.0 or remaining <= 0.0:
            continue
        take_qty = min(remaining, level_qty)
        gross_notional += take_qty * price
        qty += take_qty
        remaining -= take_qty
        levels_used += 1
    complete = remaining <= 1e-9
    return {
        "complete": complete,
        "vwap": gross_notional / qty if qty > 0.0 else None,
        "filled_units": qty,
        "unfilled_units": max(0.0, remaining),
        "gross_notional_usd": gross_notional,
        "levels_used": levels_used,
    }


def load_multiplier_series(path: Path | None, symbol: str, start_ms: int, end_ms: int) -> list[dict]:
    if path is None or not path.exists():
        return []
    rows = []
    for row in iter_jsonl(path):
        if row.get("event_type") != "bstock_multiplier_snapshot":
            continue
        item = (row.get("symbols") or {}).get(symbol)
        if not item:
            continue
        try:
            captured_ms = int(row.get("captured_ms") or parse_ms(row.get("captured_utc")))
            ui = float(item.get("ui_multiplier"))
        except (TypeError, ValueError):
            continue
        if start_ms - 3_600_000 <= captured_ms <= end_ms + 3_600_000:
            rows.append({
                "captured_ms": captured_ms,
                "ui_multiplier": ui,
                "pending_multiplier": item.get("pending_multiplier"),
                "pending_effective_at_unix": item.get("pending_effective_at_unix"),
                "pending_effective_at_utc": item.get("pending_effective_at_utc"),
            })
    return sorted(rows, key=lambda x: x["captured_ms"])


def load_exact_multiplier_events(path: Path | None, symbol: str, start_ms: int, end_ms: int) -> list[dict]:
    """Exact post-event block-log evidence keyed by effective timestamp."""
    if path is None or not path.exists():
        return []
    rows = []
    for row in iter_jsonl(path):
        if row.get("event_type") != "bstock_multiplier_exact_event" or str(row.get("symbol") or "").upper() != symbol:
            continue
        try:
            captured_ms = int(row["effective_at_unix"]) * 1000
            ui = float(row["new_multiplier"])
        except (KeyError, TypeError, ValueError):
            continue
        if start_ms - 3_600_000 <= captured_ms <= end_ms + 3_600_000:
            rows.append({
                "captured_ms": captured_ms,
                "ui_multiplier": ui,
                "pending_multiplier": None,
                "pending_effective_at_unix": None,
                "pending_effective_at_utc": None,
                "exact_event_transaction_hash": row.get("transaction_hash"),
                "exact_event_block_number": row.get("block_number"),
            })
    return rows


def merged_multiplier_series(state_rows: list[dict], exact_rows: list[dict]) -> list[dict]:
    return sorted(state_rows + exact_rows, key=lambda row: int(row["captured_ms"]))


def latest_multiplier_before(series: list[dict], target_ms: int) -> dict | None:
    before = [row for row in series if int(row["captured_ms"]) <= int(target_ms)]
    return before[-1] if before else None


def event_multiplier_evidence(series: list[dict], start_ms: int, window_ms: int = 72 * 3_600_000) -> dict:
    """First post-start multiplier increase, with scheduled fallback evidence.

    The ratio is relative to the latest multiplier before the start. In replay
    the start is the actual entry execution, not the venue snapshot, so entries
    after an adjustment cannot receive credit for exposure they never held.
    It is event evidence, not proof by itself that a particular increase came
    from the intended distribution; symbol/date matching is still required.
    """
    base = latest_multiplier_before(series, start_ms)
    if base is None:
        return {"status": "no_pre_start_multiplier"}
    base_value = float(base["ui_multiplier"])
    out = {
        "status": "missing_post_start_increase",
        "pre_start_multiplier": base_value,
        "pre_start_captured_utc": iso_ms(int(base["captured_ms"])),
    }
    scheduled = None
    for row in series:
        captured = int(row["captured_ms"])
        if captured < start_ms or captured > start_ms + window_ms:
            continue
        ui = float(row["ui_multiplier"])
        if ui > base_value * (1.0 + 1e-12):
            out.update({
                "status": "observed",
                "post_event_multiplier": ui,
                "multiplier_ratio": ui / base_value,
                "increase_captured_utc": iso_ms(captured),
            })
            return out
        try:
            pending = float(row.get("pending_multiplier"))
        except (TypeError, ValueError):
            pending = None
        if pending is not None and pending > base_value * (1.0 + 1e-12):
            pending_key = (pending, row.get("pending_effective_at_utc"))
            previous_key = None if scheduled is None else (float(scheduled["post_event_multiplier"]), scheduled.get("pending_effective_at_utc"))
            if pending_key != previous_key:
                scheduled = {
                    "status": "scheduled",
                    "post_event_multiplier": pending,
                    "multiplier_ratio": pending / base_value,
                    "pending_effective_at_utc": row.get("pending_effective_at_utc"),
                    "scheduled_first_seen_utc": iso_ms(captured),
                }
        else:
            scheduled = None
    if scheduled is not None:
        out.update(scheduled)
    return out


def decision_times(freeze: dict, calendar_rows: list[dict]) -> list[dict]:
    out = []
    effective_ms = parse_ms(freeze["effective_discovery_utc"])
    freeze_ms = parse_ms(freeze["freeze_utc"])
    reference_ms = parse_ms(freeze["reference_time_utc"])
    for delay in freeze.get("entry_delays_after_effective_discovery_secs") or []:
        out.append({"branch": "early_confirmation", "delay_secs": int(delay), "decision_ms": effective_ms + int(delay) * 1000})
    amount_row = first_positive_amount_row(calendar_rows, str(freeze["symbol"]).upper(), str(freeze["ex_date"]))
    latest_event_amount_row = latest_amount_row(calendar_rows, str(freeze["symbol"]).upper(), str(freeze["ex_date"]), reference_ms)
    amount_ms = None if amount_row is None else parse_ms(amount_row.get("captured_utc"))
    if amount_ms is not None:
        operational_amount_ms = max(amount_ms, freeze_ms)
        for delay in freeze.get("post_amount_entry_delays_secs") or []:
            out.append({
                "branch": "post_amount",
                "delay_secs": int(delay),
                "decision_ms": operational_amount_ms + int(delay) * 1000,
                "amount_captured_ms": amount_ms,
                "event_amount_row": amount_row,
                "event_amount_latest_row": latest_event_amount_row,
            })
    for hours in freeze.get("reference_entry_offsets_hours") or []:
        decision_ms = reference_ms + int(float(hours) * 3_600_000)
        if decision_ms >= freeze_ms:
            out.append({"branch": "reference_offset", "offset_hours": float(hours), "decision_ms": decision_ms})
    if amount_row is not None:
        for decision in out:
            decision.setdefault("event_amount_row", amount_row)
    if latest_event_amount_row is not None:
        for decision in out:
            decision["event_amount_latest_row"] = latest_event_amount_row
    return out


def first_quote_at_or_after(rows: list[dict], target_ms: int) -> dict | None:
    for row in rows:
        if int(row["recv_ms"]) >= int(target_ms):
            return row
    return None


def multiplier_effective_ms(evidence: dict) -> int | None:
    for key in ("increase_captured_utc", "pending_effective_at_utc"):
        value = evidence.get(key)
        if value:
            try:
                return parse_ms(value)
            except Exception:
                continue
    return None


def multiplier_saleable_ms(evidence: dict) -> int | None:
    """Earliest time the adjustment was both effective and knowable from the tape."""
    if evidence.get("status") == "observed":
        return multiplier_effective_ms(evidence)
    effective = multiplier_effective_ms(evidence)
    first_seen = None
    if evidence.get("scheduled_first_seen_utc"):
        try:
            first_seen = parse_ms(evidence.get("scheduled_first_seen_utc"))
        except Exception:
            first_seen = None
    if effective is None:
        return first_seen
    if first_seen is None:
        return effective
    return max(effective, first_seen)


def frozen_amount_captured_ms(freeze: dict) -> int | None:
    latest = freeze.get("calendar_event_latest_at_freeze") or {}
    value = latest.get("dividend_amount_captured_utc")
    if value:
        try:
            return parse_ms(value)
        except Exception:
            pass
    try:
        float(freeze.get("dividend_rate_usd_at_freeze"))
    except (TypeError, ValueError):
        return None
    for key in ("captured_utc",):
        if latest.get(key):
            try:
                return parse_ms(latest.get(key))
            except Exception:
                pass
    try:
        return parse_ms(freeze.get("freeze_utc"))
    except Exception:
        return None



def exact_event_reference_ms(freeze: dict, calendar_rows: list[dict]) -> int:
    """Latest point-in-time venue snapshot correction for final evaluation.

    Freeze rows are immutable and may contain an approximate reference captured
    before Binance publishes the exact bStock snapshot notice.  Entry decision
    times must not move after the freeze, but eligibility and exits are venue
    accounting facts and therefore use the latest captured exact correction.
    """
    symbol = str(freeze.get("symbol") or "").upper()
    ex_date = str(freeze.get("ex_date") or "")
    candidates = []
    for row in calendar_rows:
        if str(row.get("symbol") or "").upper() != symbol or str(row.get("ex_date") or "") != ex_date:
            continue
        if not row.get("reference_time_utc"):
            continue
        try:
            captured = parse_ms(row.get("captured_utc")) if row.get("captured_utc") else 0
            reference = parse_ms(row.get("reference_time_utc"))
        except Exception:
            continue
        candidates.append((captured, reference))
    if not candidates:
        return parse_ms(freeze["reference_time_utc"])
    latest_capture = max(captured for captured, _reference in candidates)
    # If a notice is edited in place, all versions can share one capture time.
    # Eligibility must fail closed to the earliest plausible snapshot rather
    # than optimistically using the latest clock in an ambiguous correction.
    return min(reference for captured, reference in candidates if captured == latest_capture)

def evaluate_branch(
    freeze: dict,
    decision: dict,
    exit_hours: float,
    spots: list[dict],
    perps: list[dict],
    marks: list[dict],
    multiplier_series: list[dict] | None = None,
    spot_depths: list[dict] | None = None,
    evaluation_reference_ms: int | None = None,
) -> dict:
    reference_ms = int(evaluation_reference_ms) if evaluation_reference_ms is not None else parse_ms(freeze["reference_time_utc"])
    exit_target_ms = reference_ms + int(float(exit_hours) * 3_600_000)
    entry = pair_after(spots, perps, int(decision["decision_ms"]))
    base = {
        "event_key": freeze.get("event_key"), "symbol": freeze.get("symbol"), "ex_date": freeze.get("ex_date"),
        "branch": decision["branch"], "decision_target_utc": iso_ms(int(decision["decision_ms"])),
        "exit_hours": float(exit_hours), "exit_target_utc": iso_ms(exit_target_ms),
        "freeze_reference_time_utc": freeze.get("reference_time_utc"),
        "evaluation_reference_time_utc": iso_ms(reference_ms),
    }
    if entry is None:
        return {**base, "status": "missing_entry_quotes"}
    if entry["execution_ms"] >= reference_ms:
        return {**base, "status": "entry_after_snapshot", "entry_execution_utc": iso_ms(entry["execution_ms"])}
    if entry["execution_ms"] >= exit_target_ms:
        return {**base, "status": "entry_after_exit"}
    exit_pair = pair_after(spots, perps, exit_target_ms)
    if exit_pair is None:
        return {**base, "status": "missing_exit_quotes", "entry_execution_utc": iso_ms(entry["execution_ms"])}
    notional = float(freeze.get("notional_usd_per_leg") or 1000.0)
    spot_entry = entry["spot"]
    perp_entry = entry["perp"]
    spot_exit = exit_pair["spot"]
    perp_exit = exit_pair["perp"]
    entry_depth = nearest_depth(spot_depths or [], entry["execution_ms"])
    exit_depth = nearest_depth(spot_depths or [], exit_pair["execution_ms"])
    entry_depth_buy = depth_vwap((entry_depth or {}).get("asks") or [], notional)
    spot_entry_price = float(spot_entry["ask"])
    spot_entry_top_visible = spot_entry_price * float(spot_entry.get("ask_qty") or 0.0)
    if spot_entry_top_visible < notional and entry_depth_buy["complete"] and entry_depth_buy["vwap"] is not None:
        spot_entry_price = max(spot_entry_price, float(entry_depth_buy["vwap"]))
    spot_units = notional / spot_entry_price
    perp_units = notional / perp_entry["bid"]
    exit_depth_sell = depth_vwap_units((exit_depth or {}).get("bids") or [], spot_units)
    spot_exit_price = float(spot_exit["bid"])
    spot_exit_top_visible_units = float(spot_exit.get("bid_qty") or 0.0)
    if spot_exit_top_visible_units < spot_units and exit_depth_sell["complete"] and exit_depth_sell["vwap"] is not None:
        spot_exit_price = min(spot_exit_price, float(exit_depth_sell["vwap"]))
    spot_pnl = spot_units * (spot_exit_price - spot_entry_price)
    perp_pnl = perp_units * (perp_entry["bid"] - perp_exit["ask"])
    funding, funding_rows, funding_complete = funding_cash(marks, perp_units, entry["execution_ms"], exit_pair["execution_ms"])
    frozen_rate = freeze.get("dividend_rate_usd_at_freeze")
    try:
        frozen_rate = float(frozen_rate)
    except (TypeError, ValueError):
        frozen_rate = None
    amount_row = decision.get("event_amount_latest_row") or decision.get("event_amount_row") or {}
    calendar_rate = None
    try:
        calendar_rate = float(amount_row.get("dividend_rate_usd"))
    except (TypeError, ValueError):
        calendar_rate = None
    freeze_amount_ms = frozen_amount_captured_ms(freeze)
    calendar_amount_ms = None
    if amount_row:
        try:
            calendar_amount_ms = parse_ms(amount_row.get("captured_utc"))
        except Exception:
            calendar_amount_ms = None
    if calendar_rate is not None and (freeze_amount_ms is None or (calendar_amount_ms or 0) > freeze_amount_ms):
        rate = calendar_rate
        amount_source = "calendar_forward_capture"
    elif frozen_rate is not None:
        rate = frozen_rate
        amount_source = "freeze"
    elif calendar_rate is not None:
        rate = calendar_rate
        amount_source = "calendar_forward_capture"
    else:
        rate = None
        amount_source = "unavailable"
    credits = {"none": 0.0, "net70": None, "gross": None}
    if rate is not None:
        credits["net70"] = spot_units * rate * 0.7
        credits["gross"] = spot_units * rate
    multiplier_evidence = event_multiplier_evidence(multiplier_series or [], int(entry["execution_ms"])) if multiplier_series else {"status": "not_provided"}
    try:
        ratio = float(multiplier_evidence.get("multiplier_ratio"))
    except (TypeError, ValueError):
        ratio = None
    exact_extra_units = 0.0
    exact_rebalanced_credit = None
    exact_rebalance_time = None
    exact_credit_timing = "unavailable"
    exact_rebalance_status = "unavailable"
    if ratio is not None and ratio > 1.0:
        exact_extra_units = spot_units * (ratio - 1.0)
        saleable_ms = multiplier_saleable_ms(multiplier_evidence)
        if saleable_ms is not None:
            if int(entry["execution_ms"]) >= saleable_ms:
                exact_credit_timing = "credit_effective_before_entry"
                credits["exact_multiplier_mark"] = None
            else:
                exact_credit_timing = "credited_before_exit" if saleable_ms <= exit_pair["execution_ms"] else "credited_after_exit"
                # A fixed-horizon branch may consume only units that were effective
                # and knowable before its exit. Post-exit credits are diagnostics
                # for a longer horizon, not cash available to this branch.
                if exact_credit_timing == "credited_before_exit":
                    credits["exact_multiplier_mark"] = exact_extra_units * spot_exit["bid"]
                else:
                    credits["exact_multiplier_mark"] = None
            rebalance_quote = first_quote_at_or_after(spots, saleable_ms)
            if rebalance_quote is not None:
                exact_rebalance_time = int(rebalance_quote["recv_ms"])
                rebalance_price = float(rebalance_quote["bid"])
                visible_units = float(rebalance_quote.get("bid_qty") or 0.0)
                if visible_units >= exact_extra_units:
                    exact_rebalanced_credit = exact_extra_units * rebalance_price
                    exact_rebalance_status = "complete_visible_top_liquidity"
                else:
                    rebalance_depth = nearest_depth(spot_depths or [], int(rebalance_quote["recv_ms"]))
                    # Bids at or above the newer top bid cannot be counted again:
                    # if they still existed they would already be represented in
                    # the current quote's best bid/quantity. Only lower depth
                    # levels can conservatively fill the residual.
                    lower_depth = [
                        (float(price), float(quantity))
                        for price, quantity in ((rebalance_depth or {}).get("bids") or [])
                        if float(price) < rebalance_price * (1.0 - 1e-12)
                    ]
                    residual_units = max(0.0, exact_extra_units - max(0.0, visible_units))
                    depth_sale = depth_vwap_units(lower_depth, residual_units)
                    if depth_sale["complete"] and depth_sale["vwap"] is not None:
                        exact_rebalanced_credit = (
                            max(0.0, visible_units) * rebalance_price
                            + residual_units * float(depth_sale["vwap"])
                        )
                        exact_rebalance_status = "complete_depth_liquidity"
                    else:
                        exact_rebalance_status = "insufficient_visible_liquidity"
            else:
                exact_rebalance_status = "missing_rebalance_quote"
    else:
        credits["exact_multiplier_mark"] = None
    def total_bp(credit):
        if credit is None:
            return None
        return (spot_pnl + perp_pnl + funding + credit) / notional * 10_000.0
    # Binance's regular spot fee is 10bp per trade and regular TradFi-perp
    # taker fee is 4bp per trade. Entry legs are sized to the same initial
    # notional, but exit notionals move with prices; charge each actual trade
    # rather than a flat symmetric approximation. Perp-maker scenarios can
    # remove the perp component, but queue/adverse-selection evidence is not
    # yet strong enough to use that as the primary economics.
    spot_exit_notional = spot_units * spot_exit_price
    perp_exit_notional = perp_units * float(perp_exit["ask"])
    spot_fee_usd = 0.001 * (notional + spot_exit_notional)
    perp_taker_fee_usd = 0.0004 * (notional + perp_exit_notional)
    base_taker_fee_usd = spot_fee_usd + perp_taker_fee_usd
    perp_maker_spot_taker_fee_usd = spot_fee_usd
    base_taker_fee_bp = base_taker_fee_usd / notional * 10_000.0
    perp_maker_spot_taker_fee_bp = perp_maker_spot_taker_fee_usd / notional * 10_000.0
    spot_entry_visible = spot_entry["ask"] * spot_entry["ask_qty"]
    perp_entry_visible = perp_entry["bid"] * perp_entry["bid_qty"]
    spot_exit_visible = spot_exit["bid"] * spot_exit["bid_qty"]
    perp_exit_visible = perp_exit["ask"] * perp_exit["ask_qty"]
    spot_entry_liquidity_complete = bool(spot_entry_visible >= notional or entry_depth_buy["complete"])
    spot_exit_liquidity_complete = bool(float(spot_exit.get("bid_qty") or 0.0) >= spot_units or exit_depth_sell["complete"])
    spot_depth_complete = bool(entry_depth_buy["complete"] and exit_depth_sell["complete"])
    spot_liquidity_complete = bool(spot_entry_liquidity_complete and spot_exit_liquidity_complete)
    perp_entry_liquidity_complete = bool(float(perp_entry.get("bid_qty") or 0.0) >= perp_units)
    perp_exit_liquidity_complete = bool(float(perp_exit.get("ask_qty") or 0.0) >= perp_units)
    perp_liquidity_complete = bool(perp_entry_liquidity_complete and perp_exit_liquidity_complete)
    visible_liquidity_complete = bool(spot_liquidity_complete and perp_liquidity_complete)
    if not funding_complete:
        status = "incomplete_funding"
    elif not visible_liquidity_complete:
        status = "insufficient_visible_top_liquidity"
    else:
        status = "complete"
    return {
        **base,
        "status": status,
        "entry_execution_utc": iso_ms(entry["execution_ms"]),
        "exit_execution_utc": iso_ms(exit_pair["execution_ms"]),
        "entry_sync_gap_ms": entry["sync_gap_ms"],
        "exit_sync_gap_ms": exit_pair["sync_gap_ms"],
        "spot_entry_ask": spot_entry["ask"], "perp_entry_bid": perp_entry["bid"],
        "spot_exit_bid": spot_exit["bid"], "perp_exit_ask": perp_exit["ask"],
        "spot_entry_execution_price": spot_entry_price, "spot_exit_execution_price": spot_exit_price,
        "spot_depth_entry": entry_depth_buy, "spot_depth_exit": exit_depth_sell,
        "spot_depth_entry_offset_ms": None if entry_depth is None else int(entry_depth["recv_ms"]) - int(entry["execution_ms"]),
        "spot_depth_exit_offset_ms": None if exit_depth is None else int(exit_depth["recv_ms"]) - int(exit_pair["execution_ms"]),
        "spot_depth_complete": spot_depth_complete,
        "spot_entry_liquidity_complete": spot_entry_liquidity_complete,
        "spot_exit_liquidity_complete": spot_exit_liquidity_complete,
        "spot_liquidity_complete": spot_liquidity_complete,
        "perp_entry_liquidity_complete": perp_entry_liquidity_complete,
        "perp_exit_liquidity_complete": perp_exit_liquidity_complete,
        "perp_liquidity_complete": perp_liquidity_complete,
        "spot_entry_ask_qty": spot_entry["ask_qty"], "perp_entry_bid_qty": perp_entry["bid_qty"],
        "spot_exit_bid_qty": spot_exit["bid_qty"], "perp_exit_ask_qty": perp_exit["ask_qty"],
        "visible_notional_usd": {
            "spot_entry": spot_entry_visible, "perp_entry": perp_entry_visible,
            "spot_exit": spot_exit_visible, "perp_exit": perp_exit_visible,
        },
        "visible_liquidity_complete": visible_liquidity_complete,
        "entry_basis_bps": (perp_entry["bid"] / spot_entry["ask"] - 1.0) * 10_000.0,
        "spot_units": spot_units, "perp_units": perp_units,
        "spot_pnl_usd": spot_pnl, "perp_pnl_usd": perp_pnl,
        "funding_usd": funding, "funding_rows": funding_rows, "funding_complete": funding_complete,
        "price_funding_bp": (spot_pnl + perp_pnl + funding) / notional * 10_000.0,
        "dividend_rate_usd_at_freeze": frozen_rate,
        "dividend_rate_usd_used": rate,
        "dividend_rate_source": amount_source,
        "credit_usd_scenarios": credits,
        "multiplier_evidence": multiplier_evidence,
        "exact_multiplier_extra_units": exact_extra_units,
        "exact_multiplier_credit_timing": exact_credit_timing,
        "exact_multiplier_rebalance_execution_utc": None if exact_rebalance_time is None else iso_ms(int(exact_rebalance_time)),
        "exact_multiplier_rebalanced_usd": exact_rebalanced_credit,
        "exact_multiplier_rebalance_status": exact_rebalance_status,
        "exact_multiplier_rebalance_note": "post-processing diagnostic horizon; intentionally excluded from total_bp_scenarios so short exits never use post-exit prices in branch returns",
        "total_bp_scenarios": {key: total_bp(value) for key, value in credits.items()},
        "spot_exit_notional_usd": spot_exit_notional,
        "perp_exit_notional_usd": perp_exit_notional,
        "spot_fee_usd": spot_fee_usd,
        "perp_taker_fee_usd": perp_taker_fee_usd,
        "base_taker_fee_usd": base_taker_fee_usd,
        "base_taker_fee_bp": base_taker_fee_bp,
        "perp_maker_spot_taker_fee_bp": perp_maker_spot_taker_fee_bp,
        "total_bp_after_base_taker_fee_scenarios": {
            key: None if total_bp(value) is None else total_bp(value) - base_taker_fee_bp
            for key, value in credits.items()
        },
        "total_bp_after_perp_maker_spot_taker_fee_scenarios": {
            key: None if total_bp(value) is None else total_bp(value) - perp_maker_spot_taker_fee_bp
            for key, value in credits.items()
        },
        "accounting_caveat": "cash-equivalent dividend scenarios do not yet model exact multiplier reinvestment price, settlement timing, extra-unit hedge drift, financing, taxes beyond net70, or queue/adverse-selection execution; base fee scenarios use regular Binance spot plus TradFi-perp rates without VIP/BNB discounts",
    }


def replay_freeze(freeze: dict, calendar_rows: list[dict], futures_dir: Path, spot_dir: Path, multiplier_path: Path | None = None, exact_event_path: Path | None = None) -> list[dict]:
    reference_ms = exact_event_reference_ms(freeze, calendar_rows)
    exit_values = [float(x) for x in freeze.get("exit_hours_relative_to_reference") or [24.0]]
    if int(time.time() * 1000) < reference_ms + int(min(exit_values) * 3_600_000):
        return []
    earliest = min(x["decision_ms"] for x in decision_times(freeze, calendar_rows)) if decision_times(freeze, calendar_rows) else reference_ms - 2 * 3_600_000
    latest = reference_ms + int(max(freeze.get("exit_hours_relative_to_reference") or [24.0]) * 3_600_000) + 600_000
    symbol = str(freeze["symbol"]).upper()
    spots = load_spot_quotes(spot_dir, symbol, earliest, latest)
    perps = load_perp_quotes(futures_dir, str(freeze.get("perp_symbol") or f"{symbol}USDT"), earliest, latest)
    marks = load_perp_marks(futures_dir, str(freeze.get("perp_symbol") or f"{symbol}USDT"), earliest, latest)
    multipliers = merged_multiplier_series(
        load_multiplier_series(multiplier_path, symbol, earliest, latest),
        load_exact_multiplier_events(exact_event_path, symbol, earliest, latest),
    )
    depths = load_spot_depths(spot_dir, symbol, earliest, latest)
    out = []
    for decision in decision_times(freeze, calendar_rows):
        for exit_hours in freeze.get("exit_hours_relative_to_reference") or []:
            out.append(evaluate_branch(freeze, decision, float(exit_hours), spots, perps, marks, multipliers, depths, reference_ms))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-path", type=Path, required=True)
    parser.add_argument("--calendar-paths", nargs="+", required=True)
    parser.add_argument("--futures-dir", type=Path, default=Path("artifacts/binance_execution_stream"))
    parser.add_argument("--spot-dir", type=Path, default=Path("artifacts/binance_spot_execution_stream"))
    parser.add_argument("--multiplier-path", type=Path, default=None)
    parser.add_argument("--exact-event-path", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    calendar_rows = []
    for path in args.calendar_paths:
        raw_rows = read_jsonl(Path(path))
        calendar_rows.extend(raw_rows)
        calendar_rows.extend(binance_distribution_calendar_rows(raw_rows))
    rows = []
    for freeze in read_jsonl(args.freeze_path):
        rows.extend(replay_freeze(freeze, calendar_rows, args.futures_dir, args.spot_dir, args.multiplier_path, args.exact_event_path))
    input_paths = {args.freeze_path.resolve(), *(Path(path).resolve() for path in args.calendar_paths)}
    if args.multiplier_path is not None:
        input_paths.add(args.multiplier_path.resolve())
    if args.exact_event_path is not None:
        input_paths.add(args.exact_event_path.resolve())
    out_path = args.out.resolve()
    if out_path in input_paths:
        raise ValueError("--out must not overwrite immutable freeze, calendar, or multiplier inputs")
    for directory in (args.futures_dir.resolve(), args.spot_dir.resolve()):
        try:
            out_path.relative_to(directory)
        except ValueError:
            continue
        raise ValueError("--out must not be written inside immutable quote-capture directories")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tmp.replace(args.out)
    print(json.dumps({"rows": len(rows), "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
