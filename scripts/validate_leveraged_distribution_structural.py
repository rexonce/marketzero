"""Walk-forward validation of structural leveraged-ETF distribution forecasts."""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import statistics
import time
from bisect import bisect_left
from datetime import datetime, timezone
from pathlib import Path

import requests

from scripts.freeze_leveraged_distribution_amount_forecast import forecast_symbol
from scripts.freeze_leveraged_distribution_structural_forecast import (
    SERIES,
    USER_AGENT,
    edgar_search_series,
    fetch_chart,
    latest_public_filing,
    parse_nport_xml,
    structural_forecast,
    trailing_distribution_yield_pct,
    utc_ms,
)

CACHE = Path("/tmp/marketzero_nport_cache")
TREASURY_CACHE: dict[int, dict[str, float]] = {}


def treasury_rates(year: int) -> dict[str, float]:
    if year in TREASURY_CACHE:
        return TREASURY_CACHE[year]
    url = (
        f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
        f"daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
        f"&field_tdr_date_value={year}&page&_format=csv"
    )
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    response.raise_for_status()
    out = {}
    for row in csv.DictReader(io.StringIO(response.text)):
        if row.get("3 Mo"):
            dt = datetime.strptime(row["Date"], "%m/%d/%Y").date().isoformat()
            out[dt] = float(row["3 Mo"])
    TREASURY_CACHE[year] = out
    return out


def causal_treasury_rate(asof_unix: int) -> tuple[str, float]:
    asof = datetime.fromtimestamp(asof_unix, tz=timezone.utc).date()
    rows = treasury_rates(asof.year)
    usable = sorted((dt, rate) for dt, rate in rows.items() if dt < asof.isoformat())
    if not usable and asof.month == 1:
        rows = treasury_rates(asof.year - 1)
        usable = sorted((dt, rate) for dt, rate in rows.items() if dt < asof.isoformat())
    if not usable:
        raise ValueError("no prior treasury rate")
    return usable[-1]


def cached_nport(cik: str, accession: str) -> str:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{accession}.txt.gz"
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    clean = accession.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{clean}/{accession}.txt"
    response = requests.get(url, headers=USER_AGENT, timeout=60)
    response.raise_for_status()
    text = response.text
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)
    time.sleep(0.12)
    return text


def scheduled_distribution_events(chart: dict, cutoff_unix: int) -> list[dict]:
    timestamps = [int(x) for x in chart.get("timestamp") or []]
    closes = ((chart.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
    events = []
    for row in sorted(((chart.get("events") or {}).get("dividends") or {}).values(), key=lambda x: int(x.get("date") or 0)):
        ex_unix = int(row.get("date") or 0)
        amount = float(row.get("amount") or 0.0)
        if ex_unix >= cutoff_unix or amount <= 0:
            continue
        dt = datetime.fromtimestamp(ex_unix, tz=timezone.utc)
        if dt.month not in {3, 6, 9, 12} or dt.day < 20:
            continue
        idx = bisect_left(timestamps, ex_unix) - 1
        if idx < 0 or idx >= len(closes) or not closes[idx]:
            continue
        price = float(closes[idx])
        events.append({"ex_unix": ex_unix, "ex_date": dt.date().isoformat(), "amount": amount, "price": price, "actual_yield_bp": amount / price * 10_000})
    return events


def regression_metrics(rows: list[dict], pred_key: str) -> dict:
    pairs = [(r[pred_key], r["actual_yield_bp"]) for r in rows if r.get(pred_key) is not None and math.isfinite(r[pred_key])]
    if len(pairs) < 2:
        return {"n": len(pairs)}
    preds = [x[0] for x in pairs]
    acts = [x[1] for x in pairs]
    mae = statistics.mean(abs(p - a) for p, a in pairs)
    bias = statistics.mean(p - a for p, a in pairs)
    mp = statistics.mean(preds)
    ma = statistics.mean(acts)
    cov = statistics.mean((p - mp) * (a - ma) for p, a in pairs)
    vp = statistics.mean((p - mp) ** 2 for p in preds)
    va = statistics.mean((a - ma) ** 2 for a in acts)
    pearson = cov / math.sqrt(vp * va) if vp > 0 and va > 0 else math.nan
    return {"n": len(pairs), "mae_bp": mae, "bias_bp": bias, "pearson": pearson, "pred_mean_bp": mp, "actual_mean_bp": ma}


def spearman(rows: list[dict], pred_key: str) -> float:
    pairs = [(r[pred_key], r["actual_yield_bp"]) for r in rows if r.get(pred_key) is not None and math.isfinite(r[pred_key])]
    if len(pairs) < 3:
        return math.nan
    def ranks(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        out = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            rank = (i + j) / 2.0
            for k in range(i, j + 1):
                out[order[k]] = rank
            i = j + 1
        return out
    rp = ranks([p for p, _a in pairs]); ra = ranks([a for _p, a in pairs])
    mp = statistics.mean(rp); ma = statistics.mean(ra)
    cov = sum((x-mp)*(y-ma) for x,y in zip(rp,ra))
    vp = sum((x-mp)**2 for x in rp); va=sum((y-ma)**2 for y in ra)
    return cov/math.sqrt(vp*va) if vp and va else math.nan


def mean_cross_sectional_spearman(rows: list[dict], pred_key: str, min_names: int = 4) -> dict:
    by_date = {}
    for row in rows:
        by_date.setdefault(row["ex_date"], []).append(row)
    values = []
    for subset in by_date.values():
        if len(subset) >= int(min_names):
            value = spearman(subset, pred_key)
            if math.isfinite(value):
                values.append(value)
    return {"mean_spearman": statistics.mean(values) if values else math.nan, "dates": len(values)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--asof", required=True)
    parser.add_argument("--start-unix", type=int, default=1_650_000_000)
    args = parser.parse_args()
    asof_ms = utc_ms(args.asof)
    asof_unix = asof_ms // 1000
    rows = []
    errors = []
    charts = {}
    proxy_charts = {}
    filings_cache = {}
    parsed_cache = {}
    for symbol, meta in SERIES.items():
        try:
            chart = fetch_chart(symbol, 1_600_000_000, asof_unix + 1)
            charts[symbol] = chart
            proxy_charts[symbol] = fetch_chart(meta["proxy"], 1_600_000_000, asof_unix + 1)
            filings = edgar_search_series(meta["cik"], meta["series_id"], asof_ms)
            filings_cache[symbol] = filings
            for event in scheduled_distribution_events(chart, asof_unix):
                if event["ex_unix"] < args.start_unix:
                    continue
                decision_unix = event["ex_unix"] - 8 * 86_400
                try:
                    filing = latest_public_filing(filings_cache[symbol], decision_unix * 1000)
                    if filing is None:
                        raise ValueError("no public filing")
                    key = (symbol, filing["accession"])
                    if key not in parsed_cache:
                        parsed_cache[key] = parse_nport_xml(cached_nport(meta["cik"], filing["accession"]))
                    rate_date, rate = causal_treasury_rate(decision_unix)
                    proxy_yield = trailing_distribution_yield_pct(proxy_charts[symbol], decision_unix)
                    fc = structural_forecast(parsed_cache[key], rate, proxy_yield, meta["expense_pct"])
                    trailing = forecast_symbol(chart, symbol, event["ex_date"], decision_unix)
                    rows.append({
                        "symbol": symbol,
                        "ex_date": event["ex_date"],
                        "decision_date": datetime.fromtimestamp(decision_unix, tz=timezone.utc).date().isoformat(),
                        "actual_yield_bp": event["actual_yield_bp"],
                        "structural_pred_bp": fc["structural_distribution_yield_bp"],
                        "trailing_pred_bp": trailing["forecast_distribution_yield_bp"],
                        "ensemble_pred_bp": 0.5 * fc["structural_distribution_yield_bp"] + 0.5 * trailing["forecast_distribution_yield_bp"],
                        "cash_collateral_component_bp": fc["cash_collateral_gross_qtr_pct_nav"] * 100,
                        "direct_income_component_bp": fc["direct_equity_income_qtr_pct_nav"] * 100,
                        "expense_component_bp": fc["expense_qtr_pct_nav"] * 100,
                        "cashlike_pct_nav": parsed_cache[key]["cashlike_pct_nav"],
                        "nport_period_end": filing["period"],
                        "nport_filed_date": filing["filed"],
                        "treasury_rate_pct": rate,
                        "treasury_rate_date": rate_date,
                        "proxy_yield_pct": proxy_yield,
                    })
                except Exception as exc:
                    errors.append({"symbol": symbol, "ex_date": event["ex_date"], "error": str(exc)})
        except Exception as exc:
            errors.append({"symbol": symbol, "error": str(exc)})
    summary = {
        "structural": regression_metrics(rows, "structural_pred_bp"),
        "trailing": regression_metrics(rows, "trailing_pred_bp"),
        "structural_spearman": spearman(rows, "structural_pred_bp"),
        "ensemble": regression_metrics(rows, "ensemble_pred_bp"),
        "trailing_spearman": spearman(rows, "trailing_pred_bp"),
        "ensemble_spearman": spearman(rows, "ensemble_pred_bp"),
        "structural_cross_sectional": mean_cross_sectional_spearman(rows, "structural_pred_bp"),
        "trailing_cross_sectional": mean_cross_sectional_spearman(rows, "trailing_pred_bp"),
        "ensemble_cross_sectional": mean_cross_sectional_spearman(rows, "ensemble_pred_bp"),
    }
    by_symbol = {}
    for symbol in sorted({row["symbol"] for row in rows}):
        subset = [row for row in rows if row["symbol"] == symbol]
        by_symbol[symbol] = {
            "structural": regression_metrics(subset, "structural_pred_bp"),
            "trailing": regression_metrics(subset, "trailing_pred_bp"),
        }
    payload = {"asof": args.asof, "summary": summary, "by_symbol": by_symbol, "errors": errors, "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "errors": len(errors), "summary": summary, "out": str(args.out)}, sort_keys=True))


if __name__ == "__main__":
    main()
