"""Freeze causal pre-announcement leveraged-ETF distribution amount forecasts."""
from __future__ import annotations

import argparse
import bisect
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--freeze-path", type=Path, required=True)
    parser.add_argument("--asof", default=None)
    parser.add_argument("--lookback-start", type=int, default=1_700_000_000)
    return parser.parse_args()


def utc_ms(ts) -> int:
    if isinstance(ts, (int, float)):
        return int(ts)
    text = str(ts)
    if text.endswith("+00:00"):
        text = text[:-6] + "Z"
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def weighted_median(values: list[float], weights: list[float]) -> float:
    pairs = sorted((float(v), max(float(w), 0.0)) for v, w in zip(values, weights))
    total = sum(w for _v, w in pairs)
    if not pairs or total <= 0.0:
        return math.nan
    acc = 0.0
    for value, weight in pairs:
        acc += weight
        if acc >= total / 2.0:
            return value
    return pairs[-1][0]


def weighted_quantile(values: list[float], weights: list[float], q: float) -> float:
    pairs = sorted((float(v), max(float(w), 0.0)) for v, w in zip(values, weights))
    total = sum(w for _v, w in pairs)
    if not pairs or total <= 0.0:
        return math.nan
    acc = 0.0
    target = min(max(float(q), 0.0), 1.0) * total
    for value, weight in pairs:
        acc += weight
        if acc >= target:
            return value
    return pairs[-1][0]


def fetch_chart(symbol: str, period1: int, period2: int) -> dict:
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?period1={int(period1)}&period2={int(period2)}&interval=1d&events=dividends,splits"
    )
    response = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    payload = response.json()["chart"]["result"][0]
    payload["source_url"] = url
    return payload


def scheduled_distribution_rows(chart: dict, cutoff_unix: int, target_month: int) -> list[dict]:
    timestamps = [int(x) for x in chart.get("timestamp") or []]
    closes = [x for x in ((chart.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []]
    dividends = (chart.get("events") or {}).get("dividends") or {}
    rows = []
    for row in sorted(dividends.values(), key=lambda x: int(x.get("date") or 0)):
        ex_unix = int(row.get("date") or 0)
        amount = float(row.get("amount") or 0.0)
        if ex_unix >= int(cutoff_unix) or amount <= 0.0:
            continue
        dt = datetime.fromtimestamp(ex_unix, tz=timezone.utc)
        if dt.month not in {3, 6, 9, 12} or dt.day < 20:
            continue
        idx = bisect.bisect_left(timestamps, ex_unix) - 1
        if idx < 0 or idx >= len(closes) or not closes[idx]:
            continue
        price = float(closes[idx])
        if price <= 0.0:
            continue
        age_days = max((int(cutoff_unix) - ex_unix) / 86_400.0, 0.0)
        recency_weight = 0.5 ** (age_days / 180.0)
        seasonal_weight = 2.0 if dt.month == int(target_month) else 1.0
        rows.append({
            "ex_date": dt.date().isoformat(),
            "amount_usd": amount,
            "reference_close_usd": price,
            "yield_bp": amount / price * 10_000.0,
            "age_days": age_days,
            "weight": recency_weight * seasonal_weight,
            "same_calendar_month_as_target": dt.month == int(target_month),
        })
    return rows


def forecast_symbol(chart: dict, symbol: str, ex_date: str, asof_unix: int) -> dict:
    target_dt = datetime.fromisoformat(ex_date).replace(tzinfo=timezone.utc)
    training_cutoff = min(int(asof_unix), int(target_dt.timestamp()))
    rows = scheduled_distribution_rows(chart, training_cutoff, target_dt.month)
    if rows:
        vals = [row["yield_bp"] for row in rows]
        weights = [row["weight"] for row in rows]
        point = weighted_median(vals, weights)
        q25 = weighted_quantile(vals, weights, 0.25)
        q75 = weighted_quantile(vals, weights, 0.75)
    else:
        point = q25 = q75 = 0.0
    observation_count = len(rows)
    if observation_count >= 4:
        confidence = "low"
    elif observation_count >= 2:
        confidence = "very_low"
    else:
        confidence = "no_evidence"
    return {
        "symbol": symbol,
        "forecast_distribution_yield_bp": point,
        "forecast_distribution_yield_q25_bp": q25,
        "forecast_distribution_yield_q75_bp": q75,
        "net_70pct_forecast_yield_bp": point * 0.70,
        "scheduled_distribution_observation_count": observation_count,
        "confidence": confidence,
        "trailing_observations": rows,
    }


def load_freeze_events(path: Path) -> list[dict]:
    events = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row.get("freeze_type") == "leveraged_distribution_announcement_reaction_shadow":
                    events.append(row)
    return events


def main() -> None:
    args = parse_args()
    asof_ms = utc_ms(args.asof) if args.asof else int(time.time() * 1000)
    asof_unix = asof_ms // 1000
    events = load_freeze_events(args.freeze_path)
    rows = []
    for event in events:
        if utc_ms(event.get("freeze_utc")) > asof_ms:
            continue
        symbol = str(event["symbol"])
        chart = fetch_chart(symbol, int(args.lookback_start), asof_unix + 1)
        forecast = forecast_symbol(chart, symbol, str(event["ex_date"]), asof_unix)
        rows.append({
            "research_only": True,
            "live_trading_authorized": False,
            "freeze_type": "leveraged_distribution_amount_forecast",
            "freeze_utc": iso_ms(asof_ms),
            "event_key": event["event_key"],
            "symbol": symbol,
            "ex_date": event["ex_date"],
            "model": "scheduled_distribution_yield_weighted_median_v2",
            "model_notes": "uses only Yahoo chart dividends/prices strictly before asof, excludes early-month/non-quarterly special distributions; contemporaneous amount/price yield is split-invariant, weights by 180d recency half-life and same-calendar-month boost",
            "data_source": chart.get("source_url"),
            **forecast,
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"written": len(rows), "out": str(args.out), "symbols": [row["symbol"] for row in rows]}, sort_keys=True))


if __name__ == "__main__":
    main()
