"""Download public Yahoo Finance cash-dividend events for the equity-carry universe."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd
import requests

SYMBOLS = [
    "AMD", "CRCL", "GOOGL", "INTC", "LITE", "MRVL", "MSTR", "MU",
    "NVDA", "SKHY", "SNDK", "SOXL", "SOXS", "SPCX", "TSLA", "QQQ",
]


def fetch_dividends(symbol: str, start: dt.date, end: dt.date, timeout: float = 15.0) -> list[dict]:
    p1 = int(dt.datetime.combine(start, dt.time(), tzinfo=dt.timezone.utc).timestamp())
    p2 = int(dt.datetime.combine(end + dt.timedelta(days=1), dt.time(), tzinfo=dt.timezone.utc).timestamp())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol.upper()}"
        f"?period1={p1}&period2={p2}&interval=1d&events=div%7Csplit"
    )
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
    response.raise_for_status()
    payload = response.json()["chart"]["result"][0]
    dividends = payload.get("events", {}).get("dividends", {})
    rows = []
    for event in dividends.values():
        ts = pd.Timestamp(event["date"], unit="s", tz="UTC")
        rows.append({
            "symbol": symbol.upper(),
            "ex_date": ts.date().isoformat(),
            "cash_amount_usd": float(event["amount"]),
            "yahoo_event_ts": int(event["date"]),
            "source": "Yahoo Finance chart dividend event; public delayed research data",
        })
    return sorted(rows, key=lambda x: x["ex_date"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", default="artifacts/binance_equity_dividend_events.jsonl")
    args = ap.parse_args()
    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    rows = []
    errors = {}
    for symbol in symbols:
        try:
            rows.extend(fetch_dividends(symbol, start, end))
        except Exception as exc:  # noqa: BLE001 - unavailable/foreign tickers must not erase the batch
            errors[symbol] = str(exc)[:200]
    if symbols and len(errors) == len(symbols):
        print(json.dumps({"rows": len(rows), "symbols": [], "errors": errors, "fatal": "all dividend downloads failed"}, indent=2))
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(json.dumps({"rows": len(rows), "symbols": sorted(set(x["symbol"] for x in rows)), "errors": errors}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
