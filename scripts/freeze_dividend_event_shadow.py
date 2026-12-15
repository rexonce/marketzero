"""Freeze ex-ante dividend-event paper-trading measurements without editing past rows."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.hyperliquid_xyz_metrics_recorder import collect_xyz_contexts

DEFAULT_ENTRIES = "-72,-48,-24,-12,-6,-2"
DEFAULT_EXITS = "2,6,24,48"
US_MARKET_OPEN_UTC_HOUR = 14
US_MARKET_OPEN_UTC_MINUTE = 30


def read_jsonl(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def event_key(row: dict) -> str:
    return f"{str(row.get('symbol', '')).upper()}|{row.get('ex_date')}"


def latest_calendar_events(rows: list[dict]) -> dict[str, dict]:
    """Use the latest captured calendar version available at freeze time."""
    events = {}
    for row in rows:
        if not row.get("symbol") or not row.get("ex_date") or row.get("dividend_rate_usd") in (None, ""):
            continue
        key = event_key(row)
        if key not in events or str(row.get("captured_utc", "")) >= str(events[key].get("captured_utc", "")):
            events[key] = row
    return events


def reference_time_for_event(ex_date: str) -> str:
    """Causal operational reference for ordinary US equities.

    US ex-dividend price adjustment is anchored to the regular-market open.
    During winter this is 14:30 UTC. ETF/capital-gains events can instead be
    processed at venue-specific times, so those require explicit overrides and
    must not reuse this default silently.
    """
    day = pd.Timestamp(ex_date).date()
    return pd.Timestamp(f"{day} {US_MARKET_OPEN_UTC_HOUR:02d}:{US_MARKET_OPEN_UTC_MINUTE:02d}:00", tz="UTC").isoformat()


def build_freeze_rows(
    events: dict[str, dict],
    symbols: set[str],
    reference_prices: dict[str, float],
    frozen_keys: set[str],
    min_dividend_yield_bps: float,
    entries_hours: list[float],
    exits_hours: list[float],
    notional_usd: float,
    freeze_utc: str,
) -> list[dict]:
    out = []
    for key in sorted(events):
        row = events[key]
        symbol = str(row["symbol"]).upper()
        if key in frozen_keys or (symbols and symbol not in symbols):
            continue
        price = reference_prices.get(symbol)
        dividend = float(row["dividend_rate_usd"])
        if price is None or price <= 0.0:
            continue
        yield_bps = dividend / price * 10_000.0
        if yield_bps < float(min_dividend_yield_bps):
            continue
        out.append({
            "research_only": True,
            "live_trading_authorized": False,
            "freeze_type": "dividend_event_shadow",
            "freeze_utc": freeze_utc,
            "event_key": key,
            "symbol": symbol,
            "hl_coin": f"xyz:{symbol}",
            "spot_symbol": f"{symbol}BUSDT",
            "ex_date": row["ex_date"],
            "reference_time_utc": reference_time_for_event(row["ex_date"]),
            "reference_time_note": "ordinary US equity market-open anchor; ETF/capital-gains venue processing may differ",
            "dividend_rate_usd": dividend,
            "reference_hl_mid": float(price),
            "dividend_yield_bps": yield_bps,
            "primary_test": {"entry_hours": -24.0, "exit_hours": 24.0, "position": "long_bstock_short_hyperliquid"},
            "entry_hours": entries_hours,
            "exit_hours": exits_hours,
            "notional_usd_per_leg": float(notional_usd),
            "dividend_capture_scenarios": {"none": 0.0, "net_70pct": 0.7, "gross": 1.0},
            "hypothesis": "the pre-ex Hyperliquid discount/funding path may incompletely compensate the missing dividend atom after visible execution costs",
            "null_hypothesis": "the dividend-adjusted hedge residual is zero or negative after conservative visible execution, tax/reinvestment, and margin costs",
            "calendar_event": row,
        })
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calendar-paths", nargs="+", required=True)
    parser.add_argument("--state-out", required=True)
    parser.add_argument("--symbols", default="", help="comma-separated allowlist of validated bStock/xyz overlap symbols")
    parser.add_argument("--min-dividend-yield-bps", type=float, default=5.0)
    parser.add_argument("--entries-hours", default=DEFAULT_ENTRIES)
    parser.add_argument("--exits-hours", default=DEFAULT_EXITS)
    parser.add_argument("--notional-usd", type=float, default=1000.0)
    args = parser.parse_args()
    state_path = Path(args.state_out)
    existing = read_jsonl([state_path])
    frozen_keys = {str(row.get("event_key")) for row in existing if row.get("event_key")}
    events = latest_calendar_events(read_jsonl([Path(x) for x in args.calendar_paths]))
    contexts = collect_xyz_contexts()
    reference_prices = {
        str(asset.get("coin", ""))[4:].upper(): float(asset["mid_price"])
        for asset in contexts.get("assets", [])
        if str(asset.get("coin", "")).startswith("xyz:") and asset.get("mid_price") not in (None, 0.0)
    }
    freeze_utc = datetime.now(timezone.utc).isoformat()
    rows = build_freeze_rows(
        events,
        {x.strip().upper() for x in args.symbols.split(",") if x.strip()},
        reference_prices,
        frozen_keys,
        args.min_dividend_yield_bps,
        [float(x) for x in args.entries_hours.split(",") if x],
        [float(x) for x in args.exits_hours.split(",") if x],
        args.notional_usd,
        freeze_utc,
    )
    if rows:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        with state_path.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    print(json.dumps({"frozen_new_events": len(rows), "symbols": [row["symbol"] for row in rows], "already_frozen": len(frozen_keys)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
