"""Parse Binance TradFi special-dividend funding notices into causal event rows."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

AMOUNT_RE = re.compile(r"\b([A-Z0-9]+)USDT\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)")
PROCESS_RE = re.compile(r"(20\d\d-\d\d-\d\d)\s+20:00\s+Special Dividend Funding")


def parse_special_dividend_notices(rows: list[dict]) -> list[dict]:
    """Extract estimated special-dividend funding events from public notices.

    Binance first publishes the schedule and estimated amounts, then may publish
    an updated amount-only notice shortly before execution. Later amount updates
    amend the active event for the same contract set instead of creating a new
    economic event.
    """
    events: dict[tuple[frozenset[str], str], dict] = {}
    schedules: dict[frozenset[str], tuple[str, pd.Timestamp]] = {}
    ordered = sorted(rows, key=lambda row: int(row.get("publish_ts", 0)))
    for row in ordered:
        text = str(row.get("text", ""))
        if "Total Estimated Dividend Amount" not in text and "Special Dividend Funding Amount" not in str(row.get("title", "")):
            continue
        amounts = {}
        for match in AMOUNT_RE.finditer(text):
            symbol, capital_gains, dividend, total = match.groups()
            amounts[symbol] = {
                "capital_gains_estimate_usd": float(capital_gains),
                "dividend_estimate_usd": float(dividend),
                "cash_amount_usd": float(total),
            }
        if not amounts:
            continue
        keys = frozenset(amounts)
        process_match = PROCESS_RE.search(text)
        if process_match:
            et_date = process_match.group(1)
            process_et = pd.Timestamp(f"{et_date} 20:00:00", tz=ZoneInfo("America/New_York"))
            process_utc = process_et.tz_convert("UTC").tz_localize(None)
            ex_date = (process_et + pd.Timedelta(days=1)).date().isoformat()
            schedules[keys] = (ex_date, process_utc)
        elif keys in schedules:
            ex_date, process_utc = schedules[keys]
        else:
            continue
        event_key = (keys, ex_date)
        base = {
            "event_type": "binance_special_dividend_funding",
            "ex_date": ex_date,
            "process_time_utc": process_utc.isoformat(sep=" "),
            "source": "Binance public TradFi special-dividend funding notice; estimate not redistributed to final issuer amount",
            "source_announcement_id": row.get("id"),
            "source_published_at": row.get("published_at"),
        }
        for symbol, amount in amounts.items():
            existing = events.get(event_key, {}).get(symbol, base.copy())
            existing.update(amount)
            existing.update({
                "symbol": symbol,
                "source_announcement_id": row.get("id"),
                "source_published_at": row.get("published_at"),
            })
            events.setdefault(event_key, {})[symbol] = existing
    out = []
    for (_symbols, _ex_date), by_symbol in sorted(events.items(), key=lambda item: (item[0][1], sorted(item[0][0]))):
        out.extend(by_symbol[symbol] for symbol in sorted(by_symbol))
    return sorted(out, key=lambda row: (row["process_time_utc"], row["symbol"]))


def load_announcements(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--announcements", default="artifacts/binance_corporate_actions_forward.jsonl")
    ap.add_argument("--out", default="artifacts/binance_special_dividend_events.jsonl")
    args = ap.parse_args()
    rows = parse_special_dividend_notices(load_announcements(Path(args.announcements)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(json.dumps({"rows": len(rows), "symbols": sorted({row["symbol"] for row in rows})}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
