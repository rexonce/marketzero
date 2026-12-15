"""Download point-in-time public Nasdaq dividend-calendar rows for forward event research."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

NASDAQ_CALENDAR = "https://api.nasdaq.com/api/calendar/dividends"
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}


def parse_us_date(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return pd.Timestamp(value).date().isoformat()
    except (ValueError, TypeError):
        return None


def fetch_dividend_calendar(date: dt.date, timeout: float = 15.0) -> list[dict]:
    response = requests.get(
        NASDAQ_CALENDAR,
        params={"date": date.isoformat()},
        headers=HEADERS,
        timeout=timeout,
    )
    response.raise_for_status()
    rows = ((response.json().get("data") or {}).get("calendar") or {}).get("rows") or []
    out = []
    for row in rows:
        symbol = str(row.get("symbol") or "").upper().strip()
        if not symbol:
            continue
        out.append({
            "symbol": symbol,
            "company_name": row.get("companyName"),
            "ex_date": parse_us_date(row.get("dividend_Ex_Date")) or date.isoformat(),
            "payment_date": parse_us_date(row.get("payment_Date")),
            "record_date": parse_us_date(row.get("record_Date")),
            "announcement_date": parse_us_date(row.get("announcement_Date")),
            "dividend_rate_usd": row.get("dividend_Rate"),
            "indicated_annual_dividend_usd": row.get("indicated_Annual_Dividend"),
        })
    return out


def download_range(start: dt.date, end: dt.date, timeout: float = 8.0, pause_secs: float = 0.25, workers: int = 4) -> tuple[list[dict], dict]:
    rows = []
    errors = {}
    dates = []
    current = start
    while current <= end:
        dates.append(current)
        current += dt.timedelta(days=1)
    def load(day):
        if pause_secs > 0:
            time.sleep(float(pause_secs))
        return day, fetch_dividend_calendar(day, timeout=timeout)
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        futures = {executor.submit(load, day): day for day in dates}
        for future in as_completed(futures):
            day = futures[future]
            try:
                _, day_rows = future.result()
                rows.extend(day_rows)
            except Exception as exc:  # noqa: BLE001 - one unavailable day must not erase the panel
                errors[day.isoformat()] = str(exc)[:200]
    return rows, errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--symbols", default="", help="optional comma-separated filter")
    parser.add_argument("--out", default="artifacts/nasdaq_dividend_calendar_forward.jsonl")
    parser.add_argument("--pause-secs", type=float, default=0.25)
    parser.add_argument("--timeout-secs", type=float, default=8.0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)
    wanted = {x.strip().upper() for x in args.symbols.split(",") if x.strip()}
    rows, errors = download_range(start, end, timeout=args.timeout_secs, pause_secs=args.pause_secs, workers=args.workers)
    if wanted:
        rows = [row for row in rows if row["symbol"] in wanted]
    captured = dt.datetime.now(dt.timezone.utc).isoformat()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps({
                **row,
                "captured_utc": captured,
                "source": "Nasdaq public dividend calendar; point-in-time capture, not a final tax or venue adjustment record",
            }) + "\n")
    print(json.dumps({"rows": len(rows), "symbols": sorted({row["symbol"] for row in rows}), "errors": errors}, indent=2))
    return 0 if rows or not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
