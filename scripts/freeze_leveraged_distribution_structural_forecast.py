"""Freeze structural leveraged-ETF distribution forecasts from public N-PORT filings.

The central model intentionally uses collateral/direct-income terms only. Total-return
swap financing legs are recorded as diagnostics because their tax/accounting treatment
is fund-specific and they are not treated as reliable distributable ordinary income.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import time
import xml.etree.ElementTree as ET
from bisect import bisect_left
from datetime import datetime, timezone
from pathlib import Path

import requests

NS = {"n": "http://www.sec.gov/edgar/nport"}
USER_AGENT = {"User-Agent": "MarketZero research contact@example.com"}
CASHLIKE_CATS = {"STIV", "RA"}
DERIVATIVE_CATS = {"DE", "DO"}
CASH_TITLE_PARTS = ("money market", "cash mgmt", "cash management", "genius")
TREASURY_BILL_TITLE_PARTS = ("treasury bill", "treasury bills", "u.s. treasury bill", "united states treasury bill")

SERIES = {
    "TQQQ": {"cik": "1174610", "series_id": "S000024908", "proxy": "QQQ", "expense_pct": 0.78},
    "SQQQ": {"cik": "1174610", "series_id": "S000024909", "proxy": "QQQ", "expense_pct": 0.94},
    "SOXL": {"cik": "1424958", "series_id": "S000027920", "proxy": "SMH", "expense_pct": 0.75},
    "SOXS": {"cik": "1424958", "series_id": "S000027921", "proxy": "SMH", "expense_pct": 1.00},
    "TMF": {"cik": "1424958", "series_id": "S000025257", "proxy": "TLT", "expense_pct": 0.90},
    "KORU": {"cik": "1424958", "series_id": "S000029358", "proxy": "EWY", "expense_pct": 0.75},
    "MUU": {"cik": "1424958", "series_id": "S000088050", "proxy": "MU", "expense_pct": 0.75},
    "INTW": {"cik": "1689873", "series_id": "S000088287", "proxy": "INTC", "expense_pct": 1.55, "periods_per_year": 12},
    "MVLL": {"cik": "1689873", "series_id": "S000090913", "proxy": "MRVL", "expense_pct": 1.55, "periods_per_year": 12},
    "SKUU": {"cik": "1689873", "series_id": "S000105524", "proxy": "000660.KS", "expense_pct": 1.50, "periods_per_year": 12},
    "SKDD": {"cik": "1689873", "series_id": "S000105525", "proxy": "000660.KS", "expense_pct": 2.20, "periods_per_year": 12},
}


def utc_ms(value) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def iso_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def parse_date(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def parse_nport_xml(text: str) -> dict:
    start = text.find("<XML>") + 5
    end = text.find("</XML>")
    if start < 5 or end <= start:
        raise ValueError("missing N-PORT XML payload")
    root = ET.fromstring(text[start:end].strip())

    def first(tag: str):
        node = root.find(".//n:" + tag, NS)
        return node.text if node is not None else None

    net_assets = float(first("netAssets") or 0.0)
    cashlike_pct = equity_pct = derivative_pct = other_pct = 0.0
    repo_weighted_rate = repo_pct = 0.0
    financing_receive_notional = financing_receive_weighted_spread = 0.0
    financing_pay_notional = financing_pay_weighted_spread = 0.0
    gross_swap_notional = signed_swap_notional = 0.0
    cashlike_titles = []

    for inv in root.findall(".//n:invstOrSec", NS):
        def child(path: str):
            node = inv.find(path, NS)
            return node.text if node is not None else None

        pct = float(child("n:pctVal") or 0.0)
        cat = child("n:assetCat") or "NONE"
        title = child("n:title") or child("n:name") or ""
        title_lower = title.lower()
        title_is_cash = any(part in title_lower for part in CASH_TITLE_PARTS) or (
            cat == "DBT" and any(part in title_lower for part in TREASURY_BILL_TITLE_PARTS)
        )
        if cat in CASHLIKE_CATS or title_is_cash:
            cashlike_pct += pct
            if title_is_cash:
                cashlike_titles.append(title)
        elif cat == "EC":
            equity_pct += pct
        elif cat in DERIVATIVE_CATS:
            derivative_pct += pct
        else:
            other_pct += pct
        if cat == "RA":
            rate = child(".//n:repurchaseRt")
            if rate is not None:
                repo_weighted_rate += abs(pct) * float(rate)
                repo_pct += abs(pct)

        swap = inv.find(".//n:swapDeriv", NS)
        if swap is not None and net_assets > 0.0:
            notional = float(swap.findtext("n:notionalAmt", default="0", namespaces=NS))
            notional_pct = notional / net_assets * 100.0
            gross_swap_notional += abs(notional_pct)
            signed_swap_notional += notional_pct
            for leg_name, acc_notional, acc_spread in (
                ("n:floatingRecDesc", "receive", None),
                ("n:floatingPmntDesc", "pay", None),
            ):
                leg = swap.find(leg_name, NS)
                if leg is None:
                    continue
                index = str(leg.attrib.get("floatingRtIndex") or "").upper()
                if not any(marker in index for marker in ("FEDL", "SOFR", "OIS", "OBFR", "FED FUNDS")):
                    continue
                spread = float(leg.attrib.get("floatingRtSpread") or 0.0)
                if acc_notional == "receive":
                    financing_receive_notional += abs(notional_pct)
                    financing_receive_weighted_spread += abs(notional_pct) * spread
                else:
                    financing_pay_notional += abs(notional_pct)
                    financing_pay_weighted_spread += abs(notional_pct) * spread

    return {
        "series_name": first("seriesName"),
        "series_id": first("seriesId"),
        "report_period_end": first("repPdDate") or first("repPdEnd"),
        "fiscal_year_end": first("repPdEnd"),
        "net_assets_usd": net_assets,
        "cashlike_pct_nav": cashlike_pct,
        "equity_pct_nav": equity_pct,
        "derivative_pct_nav": derivative_pct,
        "other_pct_nav": other_pct,
        "repo_pct_nav": repo_pct,
        "repo_weighted_rate_pct": repo_weighted_rate / repo_pct if repo_pct else None,
        "signed_swap_notional_pct_nav": signed_swap_notional,
        "gross_swap_notional_pct_nav": gross_swap_notional,
        "financing_receive_notional_pct_nav": financing_receive_notional,
        "financing_receive_weighted_spread_pct": financing_receive_weighted_spread / financing_receive_notional if financing_receive_notional else None,
        "financing_pay_notional_pct_nav": financing_pay_notional,
        "financing_pay_weighted_spread_pct": financing_pay_weighted_spread / financing_pay_notional if financing_pay_notional else None,
        "cashlike_titles": sorted(set(cashlike_titles)),
    }


def edgar_search_series(cik: str, series_id: str, asof_ms: int) -> list[dict]:
    cutoff = datetime.fromtimestamp(asof_ms / 1000.0, tz=timezone.utc).date().isoformat()
    params = {
        "q": f'"{series_id}"',
        "forms": "NPORT-P",
        "dateRange": "custom",
        "startdt": "2023-01-01",
        "enddt": cutoff,
    }
    response = requests.get("https://efts.sec.gov/LATEST/search-index", params=params, headers=USER_AGENT, timeout=20)
    response.raise_for_status()
    rows = []
    for hit in response.json().get("hits", {}).get("hits", []):
        source = hit.get("_source") or {}
        if str(source.get("adsh") or "").startswith("0000000000"):
            continue
        rows.append({"accession": source.get("adsh"), "period": source.get("period_ending"), "filed": source.get("file_date")})
    return sorted((row for row in rows if row.get("accession") and row.get("filed")), key=lambda row: (row["filed"], row["period"]))


def latest_public_filing(rows: list[dict], asof_ms: int) -> dict | None:
    cutoff = datetime.fromtimestamp(asof_ms / 1000.0, tz=timezone.utc).date().isoformat()
    public = sorted((row for row in rows if str(row["filed"]) < cutoff), key=lambda row: (row["filed"], row["period"]))
    return public[-1] if public else None


def fetch_nport(cik: str, accession: str) -> tuple[str, str]:
    path = accession.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{path}/{accession}.txt"
    response = requests.get(url, headers=USER_AGENT, timeout=30)
    response.raise_for_status()
    return url, response.text


def latest_treasury_rate(asof_ms: int) -> dict:
    asof = datetime.fromtimestamp(asof_ms / 1000.0, tz=timezone.utc)
    url = (
        f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
        f"daily-treasury-rates.csv/{asof.year}/all?type=daily_treasury_yield_curve"
        f"&field_tdr_date_value={asof.year}&page&_format=csv"
    )
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    response.raise_for_status()
    rows = list(csv.DictReader(io.StringIO(response.text)))
    cutoff = asof.date().isoformat()
    usable = []
    for row in rows:
        dt = datetime.strptime(row["Date"], "%m/%d/%Y").date().isoformat()
        if dt < cutoff and row.get("3 Mo"):
            usable.append((dt, float(row["3 Mo"])))
    if not usable:
        raise ValueError("no causally public Treasury 3-month yield")
    dt, rate = sorted(usable)[-1]
    return {"rate_pct": rate, "date": dt, "source_url": url}


def fetch_chart(symbol: str, period1: int, period2: int) -> dict:
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?period1={int(period1)}&period2={int(period2)}&interval=1d&events=dividends"
    )
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    response.raise_for_status()
    payload = response.json()["chart"]["result"][0]
    payload["source_url"] = url
    return payload


def trailing_distribution_yield_pct(chart: dict, asof_unix: int, lookback_days: int = 365) -> float:
    timestamps = [int(x) for x in chart.get("timestamp") or []]
    closes = ((chart.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
    dividends = (chart.get("events") or {}).get("dividends") or {}
    total = 0.0
    start = int(asof_unix) - lookback_days * 86_400
    for row in dividends.values():
        ex_unix = int(row.get("date") or 0)
        amount = float(row.get("amount") or 0.0)
        if ex_unix >= int(asof_unix) or ex_unix < start or amount <= 0.0:
            continue
        idx = bisect_left(timestamps, ex_unix) - 1
        if idx < 0 or idx >= len(closes) or not closes[idx]:
            continue
        total += amount / float(closes[idx]) * 100.0
    return total


def structural_forecast(
    nport: dict,
    short_rate_pct: float,
    proxy_yield_pct: float,
    expense_pct: float,
    periods_per_year: float = 4.0,
) -> dict:
    cash_gross_pct = nport["cashlike_pct_nav"] * short_rate_pct / 100.0 / periods_per_year
    equity_income_pct = nport["equity_pct_nav"] * proxy_yield_pct / 100.0 / periods_per_year
    expense_pct_period = expense_pct / periods_per_year
    central_pct = cash_gross_pct + equity_income_pct - expense_pct_period
    receive_rate = receive_spread = None
    if nport.get("financing_receive_notional_pct_nav"):
        receive_spread = nport.get("financing_receive_weighted_spread_pct") or 0.0
        receive_rate = nport["financing_receive_notional_pct_nav"] * (short_rate_pct + receive_spread) / 100.0 / periods_per_year
    pay_rate = pay_spread = None
    if nport.get("financing_pay_notional_pct_nav"):
        pay_spread = nport.get("financing_pay_weighted_spread_pct") or 0.0
        pay_rate = nport["financing_pay_notional_pct_nav"] * (short_rate_pct + pay_spread) / 100.0 / periods_per_year
    return {
        "cash_collateral_gross_qtr_pct_nav": cash_gross_pct,
        "direct_equity_income_qtr_pct_nav": equity_income_pct,
        "expense_qtr_pct_nav": expense_pct_period,
        "cash_collateral_gross_period_pct_nav": cash_gross_pct,
        "direct_equity_income_period_pct_nav": equity_income_pct,
        "expense_period_pct_nav": expense_pct_period,
        "structural_distribution_yield_bp": max(central_pct, 0.0) * 100.0,
        "structural_distribution_yield_pct_nav": max(central_pct, 0.0),
        "diagnostic_swap_financing_receive_qtr_pct_nav": receive_rate,
        "diagnostic_swap_financing_pay_qtr_pct_nav": pay_rate,
        "diagnostic_swap_financing_receive_period_pct_nav": receive_rate,
        "diagnostic_swap_financing_pay_period_pct_nav": pay_rate,
        "distribution_periods_per_year": periods_per_year,
    }


def load_freeze_symbols(path: Path, asof_ms: int) -> list[dict]:
    events = {}
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("freeze_type") == "leveraged_distribution_announcement_reaction_shadow" and utc_ms(row.get("freeze_utc")) <= asof_ms:
                events[str(row["symbol"])] = row
    return [events[key] for key in sorted(events)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--asof", default=None)
    parser.add_argument("--lookback-start", type=int, default=1_700_000_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    asof_ms = utc_ms(args.asof) if args.asof else int(time.time() * 1000)
    asof_unix = asof_ms // 1000
    treasury = latest_treasury_rate(asof_ms)
    rows = []
    errors = []
    for event in load_freeze_symbols(args.freeze_path, asof_ms):
        symbol = event["symbol"]
        meta = SERIES.get(symbol)
        if meta is None:
            errors.append({"symbol": symbol, "error": "missing_series_mapping"})
            continue
        try:
            filings = edgar_search_series(meta["cik"], meta["series_id"], asof_ms)
            filing = latest_public_filing(filings, asof_ms)
            if filing is None:
                raise ValueError("no public N-PORT before asof")
            url, text = fetch_nport(meta["cik"], filing["accession"])
            nport = parse_nport_xml(text)
            proxy_chart = fetch_chart(meta["proxy"], int(args.lookback_start), asof_unix + 1)
            proxy_yield = trailing_distribution_yield_pct(proxy_chart, asof_unix)
            forecast = structural_forecast(
                nport,
                treasury["rate_pct"],
                proxy_yield,
                meta["expense_pct"],
                periods_per_year=float(meta.get("periods_per_year", 4)),
            )
            rows.append({
                "research_only": True,
                "live_trading_authorized": False,
                "freeze_type": "leveraged_distribution_structural_forecast",
                "freeze_utc": iso_ms(asof_ms),
                "model": "nport_collateral_income_v1",
                "symbol": symbol,
                "ex_date": event["ex_date"],
                "event_key": event["event_key"],
                "nport_accession": filing["accession"],
                "nport_period_end": filing["period"],
                "nport_filed_date": filing["filed"],
                "nport_url": url,
                "treasury_3mo_rate_pct": treasury["rate_pct"],
                "treasury_3mo_rate_date": treasury["date"],
                "underlying_proxy_symbol": meta["proxy"],
                "underlying_trailing_distribution_yield_pct": proxy_yield,
                "assumed_net_expense_ratio_pct": meta["expense_pct"],
                "central_model_excludes_swap_financing": True,
                "swap_financing_exclusion_reason": "total-return swap financing cashflows are diagnostics because distributable-income tax treatment is fund-specific; central estimate uses collateral and direct holdings income minus expenses",
                **nport,
                **forecast,
            })
        except Exception as exc:  # endpoint isolation: one fund must not erase the rest
            errors.append({"symbol": symbol, "error": str(exc)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"written": len(rows), "errors": errors, "out": str(args.out)}, sort_keys=True))


if __name__ == "__main__":
    main()
