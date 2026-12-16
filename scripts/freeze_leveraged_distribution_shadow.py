"""Freeze research-only announcement-reaction shadows for leveraged-ETF distributions."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from scripts.freeze_dividend_event_shadow import reference_time_for_event

# Broad candidate list of leveraged/inverse or derivative-reset ETF-like tickers
# in the tokenized-stock research universe. Inclusion is a measurement rule, not
# a claim that every product has identical issuer mechanics.
LEVERAGED_DISTRIBUTION_CANDIDATES = frozenset({
    "INTW", "KORU", "MUU", "MVLL", "SKDD", "SKUU", "SNXX",
    "SOXL", "SOXS", "SQQQ", "TMF", "TQQQ", "UVXY",
})
DISCOVERY_ENTRY_DELAYS_SECS = [300, 900, 1800, 3600]
EXIT_HOURS = [2.0, 6.0, 24.0, 48.0]


def parse_rate(row: dict) -> float | None:
    try:
        return float(row.get("dividend_rate_usd"))
    except (TypeError, ValueError):
        return None


def binance_distribution_calendar_rows(rows: list[dict]) -> list[dict]:
    """Normalize captured Binance bStock support notices into calendar-like rows.

    Binance notices usually confirm support and the exact snapshot time but omit
    the issuer cash amount. Amounts are therefore left null; missing size must
    never be treated as zero in evaluation.
    """
    import re
    out = []
    pattern = re.compile(
        r"Users with\s+(.+?)\s+holdings(?:\s+in their Binance accounts at the snapshot|"
        r"\s+on the record date snapshot)\s+at\s+"
        r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s*\(UTC\)",
        re.IGNORECASE,
    )
    adjustment_pattern = re.compile(
        r"multiplier adjustment at\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s*\(UTC\)",
        re.IGNORECASE,
    )
    for row in rows:
        text = str(row.get("text") or "")
        published = row.get("published_at") or row.get("observed_ts")
        if not text or not published:
            continue
        adjustment_match = adjustment_pattern.search(text)
        adjustment_time = None
        if adjustment_match:
            adjustment_time = pd.Timestamp(adjustment_match.group(1), tz="UTC").isoformat()
        for match in pattern.finditer(text):
            tokens = re.findall(r"\b([A-Z0-9]{2,15}B)\b", match.group(1).upper())
            if not tokens:
                continue
            snapshot = pd.Timestamp(match.group(2), tz="UTC")
            for token in sorted(set(tokens)):
                symbol = token[:-1]
                out.append({
                    "symbol": symbol,
                    "ex_date": snapshot.date().isoformat(),
                    "dividend_rate_usd": None,
                    "captured_utc": published,
                    "reference_time_utc": snapshot.isoformat(),
                    "multiplier_adjustment_time_utc": adjustment_time,
                    "company_name": row.get("title"),
                    "source": "binance_bstock_support_notice",
                    "source_announcement_id": row.get("id") or row.get("code"),
                })
    return out


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def event_key(row: dict) -> str:
    return f"{str(row.get('symbol', '')).upper()}|{row.get('ex_date')}"


def first_rate_captures(rows: list[dict], candidates: set[str]) -> dict[str, dict]:
    """Earliest point-in-time capture with a positive or unknown rate."""
    first = {}
    for row in rows:
        symbol = str(row.get("symbol") or "").upper()
        if symbol not in candidates or not row.get("ex_date"):
            continue
        rate = parse_rate(row)
        if rate is not None and rate <= 0.0:
            continue
        key = event_key(row)
        if key not in first or str(row.get("captured_utc", "")) < str(first[key].get("captured_utc", "")):
            first[key] = row
    return first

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


def latest_event_rows(rows: list[dict], candidates: set[str]) -> dict[str, dict]:
    """Latest capture per event, merged with the latest explicit amount revision.

    The latest row is the timing/metadata base because Binance notices can carry
    corrected venue snapshot times. Independently, the latest explicit numeric
    amount (including a zero revision) controls whether the event has a payout.
    Null amounts in support notices never erase that numeric state; when copied,
    amount provenance remains explicit instead of being attributed to the notice.
    """
    latest = {}
    numeric = {}
    def captured_sort_key(row: dict) -> int:
        try:
            return int(pd.Timestamp(row.get("captured_utc")).value)
        except Exception:
            return 0
    ordered_rows = sorted(rows, key=captured_sort_key)
    for row in ordered_rows:
        symbol = str(row.get("symbol") or "").upper()
        if symbol not in candidates or not row.get("ex_date"):
            continue
        key = event_key(row)
        captured = str(row.get("captured_utc", ""))
        priority = 1 if row.get("reference_time_utc") else 0
        if key not in latest:
            latest[key] = dict(row)
        else:
            existing_priority = 1 if latest[key].get("reference_time_utc") else 0
            if (priority, captured) >= (existing_priority, str(latest[key].get("captured_utc", ""))):
                latest[key] = dict(row)
        rate = parse_rate(row)
        if rate is not None:
            existing = numeric.get(key)
            replace = existing is None
            if existing is not None:
                existing_captured = str(existing.get("captured_utc", ""))
                rank = amount_source_rank(row)
                existing_rank = amount_source_rank(existing)
                if captured > existing_captured:
                    replace = not (rank < existing_rank and rounded_same_amount(rate, parse_rate(existing)))
                elif captured == existing_captured and rank >= existing_rank:
                    replace = True
            if replace:
                numeric[key] = dict(row)

    out = {}
    for key, base in latest.items():
        merged = dict(base)
        amount_row = numeric.get(key)
        if amount_row is not None:
            merged["dividend_rate_usd"] = amount_row.get("dividend_rate_usd")
            merged["dividend_amount_captured_utc"] = amount_row.get("captured_utc")
            merged["dividend_amount_source"] = amount_row.get("source") or "nasdaq_calendar"
            merged["dividend_amount_source_announcement_id"] = amount_row.get("source_announcement_id")
        out[key] = merged
    return out

def build_freeze_rows(
    first_events: dict[str, dict],
    latest_events: dict[str, dict],
    frozen_keys: set[str],
    freeze_utc: str,
) -> list[dict]:
    rows = []
    freeze_ts = pd.Timestamp(freeze_utc)
    for key in sorted(first_events):
        if key in frozen_keys or key not in latest_events:
            continue
        first = first_events[key]
        latest = latest_events[key]
        symbol = str(first["symbol"]).upper()
        rate = parse_rate(latest)
        if rate is not None and rate <= 0.0:
            continue
        reference = str(latest.get("reference_time_utc") or first.get("reference_time_utc") or reference_time_for_event(str(first["ex_date"])))
        reference_ts = pd.Timestamp(reference)
        discovery_ts = pd.Timestamp(str(first.get("captured_utc")))
        if discovery_ts.tzinfo is None:
            discovery_ts = discovery_ts.tz_localize("UTC")
        discovery_ts = discovery_ts.tz_convert("UTC")
        # The immutable freeze itself is operational evidence. If the daemon was
        # down when the calendar row first appeared, entries before this freeze
        # were not actually available to the experiment even though the public
        # information timestamp is earlier.
        effective_discovery_ts = max(discovery_ts, freeze_ts)
        # Late discoveries remain useful as controls, but they must be labelled
        # rather than silently interpreted as pre-event trading evidence.
        late = bool(effective_discovery_ts >= reference_ts)
        # Positions opened after the snapshot are ineligible for the dividend,
        # so a genuinely late operational freeze is not a usable control.
        if effective_discovery_ts >= reference_ts:
            continue
        rows.append({
            "research_only": True,
            "live_trading_authorized": False,
            "freeze_type": "leveraged_distribution_announcement_reaction_shadow",
            "freeze_utc": freeze_utc,
            "event_key": key,
            "symbol": symbol,
            "spot_symbol": f"{symbol}BUSDT",
            "perp_symbol": f"{symbol}USDT",
            "ex_date": first["ex_date"],
            "reference_time_utc": reference,
            "reference_time_note": "Binance US-equity snapshot/special-processing clock approximated as 20:00 ET on ex-date minus one; exact issuer/Binance notices control final evaluation",
            "discovery_captured_utc": discovery_ts.isoformat(),
            "effective_discovery_utc": effective_discovery_ts.isoformat(),
            "freeze_lag_after_calendar_capture_hours": (freeze_ts - discovery_ts).total_seconds() / 3600.0,
            "late_discovery": late,
            "discovery_lag_to_reference_hours": (reference_ts - effective_discovery_ts).total_seconds() / 3600.0,
            "dividend_rate_usd_at_freeze": rate,
            "first_captured_dividend_rate_usd": parse_rate(first),
            "position": "long_bstock_short_binance_perp",
            "entry_rule": "use the first synchronized spot/perp quote at or after each delay following effective_discovery_utc; never backfill an entry before either information capture or the immutable freeze",
            "entry_delays_after_effective_discovery_secs": list(DISCOVERY_ENTRY_DELAYS_SECS),
            "post_amount_entry_rule": "primary experiment: use the first synchronized spot/perp quote at or after each delay following the first point-in-time calendar capture with positive dividend_rate_usd for this event; if no positive amount is captured before reference_time_utc, the post-amount branch is ineligible rather than silently using later information",
            "post_amount_entry_delays_secs": list(DISCOVERY_ENTRY_DELAYS_SECS),
            "reference_entry_offsets_hours": [-2.0, -1.0],
            "reference_entry_rule": "secondary control: use synchronized spot/perp quotes at exactly reference_time_utc plus each negative offset, using only rows whose opening time is strictly before that decision instant",
            "exit_hours_relative_to_reference": list(EXIT_HOURS),
            "notional_usd_per_leg": 1000.0,
            "dividend_capture_scenarios": {"none": 0.0, "net_70pct": 0.7, "gross": 1.0},
            "hypothesis": "because Binance excludes leveraged ETFs from special dividend funding while bStock holders receive net distributions, post-announcement basis/funding may incompletely compensate the dividend atom",
            "null_hypothesis": "post-discovery executable entries earn zero or negative total return after basis movement, funding, visible execution, financing, reinvestment timing, and hedge-drift costs",
            "calendar_event_first_capture": first,
            "calendar_event_latest_at_freeze": latest,
        })
    return rows


def issuer_schedule_rows(now_utc: str) -> list[dict]:
    """Public issuer distribution schedules that select ETFs may pay on.

    These rows deliberately leave the amount null: the issuer says not every ETF
    pays on every scheduled date. They create forward controls and ensure the
    immutable tape is running before the later amount announcement rather than
    depending on incomplete third-party dividend calendars.
    """
    schedules = {
        "proshares_quarterly_2026q4": ({"SQQQ", "TQQQ", "UVXY"}, "2026-12-23"),
        "direxion_income_2026q4": ({"KORU", "MUU", "SOXL", "SOXS", "TMF"}, "2026-12-29"),
        "graniteshares_monthly_2026m12": ({"INTW", "MVLL", "SKDD", "SKUU"}, "2026-12-29"),
        "tradr_capgains_2026": ({"SNXX"}, "2026-12-28"),
    }
    rows = []
    for source, (symbols, ex_date) in schedules.items():
        for symbol in sorted(symbols):
            rows.append({
                "symbol": symbol,
                "ex_date": ex_date,
                "dividend_rate_usd": None,
                "captured_utc": now_utc,
                "company_name": f"issuer-scheduled potential distribution for {symbol}",
                "source": source,
                "source_announcement_id": source,
                "amount_status": "unknown_until_issuer_amount_notice",
            })
    return rows


def freeze_once(calendar_paths: list[Path], state_path: Path, symbols: set[str]) -> dict:
    existing = read_jsonl(state_path)
    frozen_keys = {str(row.get("event_key")) for row in existing if row.get("event_key")}
    calendar_rows = []
    freeze_utc = datetime.now(timezone.utc).isoformat()
    calendar_rows.extend(issuer_schedule_rows(freeze_utc))
    for path in calendar_paths:
        raw_rows = read_jsonl(path)
        calendar_rows.extend(raw_rows)
        calendar_rows.extend(binance_distribution_calendar_rows(raw_rows))
    rows = build_freeze_rows(
        first_rate_captures(calendar_rows, symbols),
        latest_event_rows(calendar_rows, symbols),
        frozen_keys,
        freeze_utc,
    )
    if rows:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        with state_path.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    return {"frozen_new_events": len(rows), "symbols": [row["symbol"] for row in rows], "already_frozen": len(frozen_keys)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calendar-paths", nargs="+", required=True)
    parser.add_argument("--state-out", type=Path, required=True)
    parser.add_argument("--symbols", default=",".join(sorted(LEVERAGED_DISTRIBUTION_CANDIDATES)))
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--interval-secs", type=float, default=900.0)
    args = parser.parse_args()
    symbols = {x.strip().upper() for x in args.symbols.split(",") if x.strip()}
    paths = [Path(x) for x in args.calendar_paths]
    while True:
        result = freeze_once(paths, args.state_out, symbols)
        print(json.dumps(result), flush=True)
        if not args.loop:
            return 0
        time.sleep(float(args.interval_secs))


if __name__ == "__main__":
    sys.exit(main())
