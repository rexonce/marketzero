"""Measure historical leveraged-ETF distribution yields from issuer and market data.

Research-only descriptive evidence. Issuer amounts and split-adjusted closes are
converted into the same current-share units before computing yields.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

USER_AGENT = {"User-Agent": "Mozilla/5.0 (compatible; MarketZero research-only distribution history)"}
NASDAQ_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/",
}
PROSHARES_SYMBOLS = ("SQQQ", "TQQQ", "UVXY")
DIREXION_SYMBOLS = ("KORU", "MUU", "SOXL", "SOXS", "TMF")
DEFAULT_SYMBOLS = DIREXION_SYMBOLS + ("SQQQ", "TQQQ")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def numeric(value) -> float | None:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def proshares_events(symbol: str, year: int) -> list[dict]:
    url = f"https://www.proshares.com/api/distributionsummary/?fund={symbol}&year={year}"
    response = requests.get(url, timeout=20, headers=USER_AGENT)
    response.raise_for_status()
    rows = []
    for event in response.json():
        components = {
            "cash_dividend": numeric(event.get("CashDividendPerShare")),
            "long_term_capital_gain": numeric(event.get("LongTermCapGains")),
            "short_term_capital_gain": numeric(event.get("ShortTermCapGains")),
            "return_of_capital": numeric(event.get("ReturnOfCapital")),
            "special": numeric(event.get("SpecialPerShare")),
            "other": numeric(event.get("OtherPerShare")),
        }
        amount = sum(value or 0.0 for value in components.values())
        if amount <= 0:
            continue
        rows.append({
            "symbol": symbol,
            "ex_date": str(event.get("ExDate") or "")[:10],
            "record_date": str(event.get("RecordDate") or "")[:10] or None,
            "payment_date": str(event.get("PayableDate") or "")[:10] or None,
            "distribution_amount_usd": amount,
            "distribution_components_usd": components,
            "source": "proshares_official_distribution_api",
            "source_url": url,
        })
    return rows


def direxion_events(symbol: str) -> list[dict]:
    url = "https://www.direxion.com/api/funds"
    response = requests.get(url, timeout=30, headers=USER_AGENT)
    response.raise_for_status()
    fund = next((row for row in response.json().get("funds") or [] if row.get("Ticker") == symbol), None)
    rows = []
    for event in (fund or {}).get("Distributions") or []:
        try:
            ex_date = datetime.strptime(str(event.get("ExDate") or ""), "%m%d%Y").date().isoformat()
        except ValueError:
            continue
        components = {
            "cash_dividend": numeric(event.get("IncomeDividend")),
            "long_term_capital_gain": numeric(event.get("LongTermCapitalGain")),
            "short_term_capital_gain": numeric(event.get("ShortTermCapitalGain")),
            "return_of_capital": numeric(event.get("ReturnOfCapital")),
        }
        amount = sum(value or 0.0 for value in components.values())
        if amount <= 0:
            continue
        rows.append({
            "symbol": symbol,
            "ex_date": ex_date,
            "record_date": datetime.strptime(str(event.get("RecordDate") or ""), "%m%d%Y").date().isoformat(),
            "payment_date": datetime.strptime(str(event.get("PayDate") or ""), "%m%d%Y").date().isoformat(),
            "distribution_amount_usd": amount,
            "distribution_components_usd": components,
            "source": "direxion_official_funds_api",
            "source_url": url,
        })
    return rows


def nasdaq_closes(symbol: str, fromdate: str, todate: str) -> dict[str, float]:
    url = (
        f"https://api.nasdaq.com/api/quote/{symbol}/historical?assetclass=etf"
        f"&fromdate={fromdate}&todate={todate}&limit=9999"
    )
    response = requests.get(url, timeout=30, headers=NASDAQ_HEADERS)
    response.raise_for_status()
    rows = (((response.json().get("data") or {}).get("tradesTable") or {}).get("rows")) or []
    closes = {}
    for row in rows:
        try:
            day = datetime.strptime(row["date"], "%m/%d/%Y").date().isoformat()
            closes[day] = float(str(row["close"]).replace("$", "").replace(",", ""))
        except (KeyError, TypeError, ValueError):
            continue
    return closes


def prior_close(closes: dict[str, float], ex_date: str) -> tuple[str | None, float | None]:
    candidates = sorted(day for day in closes if day < ex_date)
    if not candidates:
        return None, None
    day = candidates[-1]
    return day, closes[day]


def yahoo_splits(symbol: str, min_date: str, max_date: str) -> list[dict]:
    start = int(datetime.fromisoformat(min_date).replace(tzinfo=timezone.utc).timestamp()) - 40 * 86400
    end = int(datetime.fromisoformat(max_date).replace(tzinfo=timezone.utc).timestamp()) + 86400
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={start}&period2={end}&interval=1d&events=split"
    response = requests.get(url, timeout=20, headers=USER_AGENT)
    if response.status_code == 400 and "Data doesn't exist" in response.text:
        return []
    response.raise_for_status()
    result = ((response.json().get("chart") or {}).get("result") or [{}])[0]
    splits = []
    for event in ((result.get("events") or {}).get("splits") or {}).values():
        try:
            numerator = float(event["numerator"])
            denominator = float(event["denominator"])
            if numerator <= 0 or denominator <= 0:
                continue
            splits.append({
                "ex_date": datetime.fromtimestamp(int(event["date"]), timezone.utc).date().isoformat(),
                "share_conversion_factor": numerator / denominator,
                "split_ratio": event.get("splitRatio"),
                "source": "yahoo_chart_split_events",
            })
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(splits, key=lambda row: row["ex_date"])


def post_event_share_conversion_factor(ex_date: str, splits: list[dict]) -> float:
    factor = 1.0
    for split in splits:
        if str(split.get("ex_date") or "") > ex_date:
            factor *= float(split["share_conversion_factor"])
    return factor


def attach_yields(events: list[dict], closes: dict[str, float], min_date: str, max_date: str, splits: list[dict] | None = None) -> list[dict]:
    rows = []
    splits = splits or []
    for event in events:
        ex_date = str(event.get("ex_date") or "")
        if not (min_date <= ex_date <= max_date):
            continue
        price_date, close = prior_close(closes, ex_date)
        if close is None or close <= 0:
            continue
        amount = float(event["distribution_amount_usd"])
        share_factor = post_event_share_conversion_factor(ex_date, splits)
        if share_factor <= 0:
            continue
        issuer_restated = str(event.get("source") or "").startswith("proshares_")
        split_adjusted_amount = amount if issuer_restated else amount / share_factor
        rows.append({
            **event,
            "price_date": price_date,
            "contemporaneous_prior_close_usd": close,
            "post_event_share_conversion_factor": share_factor,
            "issuer_amount_share_unit_basis": "issuer_split_adjusted" if issuer_restated else "as_paid_adjusted_in_this_script",
            "split_adjusted_distribution_amount_usd": split_adjusted_amount,
            "gross_distribution_yield_bp": split_adjusted_amount / close * 10_000.0,
            "net70_distribution_yield_bp": split_adjusted_amount * 0.7 / close * 10_000.0,
        })
    return rows


def summarize(symbol: str, rows: list[dict], captured_utc: str) -> dict:
    gross = [row["gross_distribution_yield_bp"] for row in rows]
    income_rows = [row for row in rows if (row.get("distribution_components_usd") or {}).get("cash_dividend")]
    capgain_rows = [row for row in rows if (row.get("distribution_components_usd") or {}).get("short_term_capital_gain") or (row.get("distribution_components_usd") or {}).get("long_term_capital_gain")]
    return {
        "event_type": "leveraged_distribution_history_summary",
        "research_only": True,
        "captured_utc": captured_utc,
        "symbol": symbol,
        "event_count": len(rows),
        "income_event_count": len(income_rows),
        "capital_gain_event_count": len(capgain_rows),
        "gross_yield_median_bp": statistics.median(gross) if gross else None,
        "gross_yield_mean_bp": statistics.mean(gross) if gross else None,
        "gross_yield_min_bp": min(gross) if gross else None,
        "gross_yield_max_bp": max(gross) if gross else None,
        "latest_gross_yield_bp": rows[-1]["gross_distribution_yield_bp"] if rows else None,
        "interpretation_caveat": "contemporaneous yields are descriptive, not a causal forecast; capital-gain-heavy funds are event-driven and unstable",
    }


def covered_years(min_date: str, max_date: str) -> list[int]:
    return list(range(int(min_date[:4]), int(max_date[:4]) + 1))


def price_history_start(min_date: str, lookback_days: int = 35) -> str:
    return (datetime.fromisoformat(min_date).date() - timedelta(days=lookback_days)).isoformat()


def analyze_symbols(symbols: list[str], min_date: str, max_date: str, captured_utc: str | None = None) -> list[dict]:
    captured = captured_utc or utc_now()
    out = []
    for symbol in symbols:
        if symbol in PROSHARES_SYMBOLS:
            events = []
            for year in covered_years(min_date, max_date):
                events.extend(proshares_events(symbol, year))
        elif symbol in DIREXION_SYMBOLS:
            events = direxion_events(symbol)
        else:
            continue
        events.sort(key=lambda row: row["ex_date"])
        closes = nasdaq_closes(symbol, price_history_start(min_date), max_date)
        splits = yahoo_splits(symbol, min_date, max_date)
        rows = attach_yields(events, closes, min_date, max_date, splits)
        for row in rows:
            out.append({"event_type": "leveraged_distribution_history_event", "research_only": True, "captured_utc": captured, **row})
        out.append(summarize(symbol, rows, captured))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--min-date", default="2025-01-01")
    parser.add_argument("--max-date", default="2026-12-31")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    rows = analyze_symbols(symbols, args.min_date, args.max_date)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"out": str(args.out), "written": len(rows)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
