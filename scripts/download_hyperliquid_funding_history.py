"""Download public Hyperliquid xyz funding-history rows with pagination."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import requests

HL_INFO = "https://api.hyperliquid.xyz/info"


def fetch_funding_history(coin: str, start_ms: int, end_ms: int, timeout: float = 15.0, max_rows: int = 500) -> list[dict]:
    rows = []
    cursor = int(start_ms)
    while cursor < int(end_ms):
        response = requests.post(
            HL_INFO,
            json={"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": int(end_ms)},
            timeout=timeout,
        )
        response.raise_for_status()
        batch = response.json()
        if not batch:
            break
        new_rows = []
        last_time = cursor
        for row in batch:
            try:
                ts = int(row["time"])
            except (KeyError, TypeError, ValueError):
                continue
            if ts < cursor or ts > int(end_ms):
                continue
            last_time = max(last_time, ts)
            new_rows.append({
                "coin": coin,
                "time_ms": ts,
                "time_utc": str(pd.to_datetime(ts, unit="ms", utc=True)),
                "funding_rate": float(row["fundingRate"]),
                "premium": None if row.get("premium") in (None, "") else float(row["premium"]),
            })
        rows.extend(new_rows)
        if last_time <= cursor or len(batch) < max_rows:
            break
        cursor = last_time + 1
    dedup = {}
    for row in rows:
        dedup[int(row["time_ms"])] = row
    return [dedup[key] for key in sorted(dedup)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coins", required=True)
    parser.add_argument("--start-ms", type=int, required=True)
    parser.add_argument("--end-ms", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = []
    errors = {}
    for coin in [x.strip() for x in args.coins.split(",") if x.strip()]:
        try:
            rows.extend(fetch_funding_history(coin, args.start_ms, args.end_ms))
        except Exception as exc:  # noqa: BLE001 - one venue symbol must not erase the batch
            errors[coin] = str(exc)[:200]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps({"rows": len(rows), "coins": sorted({row["coin"] for row in rows}), "errors": errors}, indent=2))
    return 0 if rows or not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
