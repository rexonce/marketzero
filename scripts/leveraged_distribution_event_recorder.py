"""Point-in-time issuer/public distribution amount recorder for leveraged ETFs."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

PROSHARES_SYMBOLS = ("SQQQ", "TQQQ", "UVXY")
DIREXION_SYMBOLS = ("KORU", "MUU", "SOXL", "SOXS", "TMF")
GRANITESHARES_PRODUCT_IDS = {"INTW": 1122, "MVLL": 1126, "SKUU": 1195, "SKDD": 1196}
TRADR_SYMBOLS = ("SNXX",)
TRADR_DISTRIBUTIONS_URL = "https://www.tradretfs.com/hubfs/ALL%20TRADR%20ETFS%20SHARED%20FILES/Tradr%20ETFs%20-%20Estimated%20Distributions.pdf?hsLang=en"
DEFAULT_SYMBOLS = ("INTW", "KORU", "MUU", "MVLL", "SKDD", "SKUU", "SNXX", "SOXL", "SOXS", "SQQQ", "TMF", "TQQQ", "UVXY")
USER_AGENT = {"User-Agent": "Mozilla/5.0 (compatible; MarketZero research-only distribution capture)"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def numeric(value) -> float | None:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def proshares_rows(symbol: str, year: int, captured_utc: str, ex_dates: set[str]) -> list[dict]:
    url = f"https://www.proshares.com/api/distributionsummary/?fund={symbol}&year={year}"
    response = requests.get(url, timeout=20, headers=USER_AGENT)
    response.raise_for_status()
    payload = response.json()
    received_utc = utc_now()
    rows = []
    for event in payload:
        ex_date = str(event.get("ExDate") or "")[:10]
        if ex_date not in ex_dates:
            continue
        components = {
            "cash_dividend": numeric(event.get("CashDividendPerShare")),
            "long_term_capital_gain": numeric(event.get("LongTermCapGains")),
            "short_term_capital_gain": numeric(event.get("ShortTermCapGains")),
            "return_of_capital": numeric(event.get("ReturnOfCapital")),
            "special": numeric(event.get("SpecialPerShare")),
            "other": numeric(event.get("OtherPerShare")),
        }
        total = sum(value for value in components.values() if value is not None)
        rows.append({
            "symbol": symbol,
            "ex_date": ex_date,
            "dividend_rate_usd": total,
            "distribution_components_usd": components,
            "record_date": str(event.get("RecordDate") or "")[:10] or None,
            "payment_date": str(event.get("PayableDate") or "")[:10] or None,
            "captured_utc": received_utc,
            "source": "proshares_official_distribution_api",
            "source_url": url,
            "raw_event": event,
        })
    return rows


def direxion_rows(symbol: str, captured_utc: str, ex_dates: set[str]) -> list[dict]:
    url = "https://www.direxion.com/api/funds"
    response = requests.get(url, timeout=30, headers=USER_AGENT)
    response.raise_for_status()
    payload = response.json()
    received_utc = utc_now()
    fund = next((row for row in payload.get("funds") or [] if str(row.get("Ticker") or "").upper() == symbol), None)
    if fund is None:
        return []
    rows = []
    for event in fund.get("Distributions") or []:
        try:
            ex_date = datetime.strptime(str(event.get("ExDate") or ""), "%m%d%Y").date().isoformat()
        except ValueError:
            continue
        if ex_date not in ex_dates:
            continue
        components = {
            "cash_dividend": numeric(event.get("IncomeDividend")),
            "long_term_capital_gain": numeric(event.get("LongTermCapitalGain")),
            "short_term_capital_gain": numeric(event.get("ShortTermCapitalGain")),
            "return_of_capital": numeric(event.get("ReturnOfCapital")),
        }
        total = sum(value for value in components.values() if value is not None)
        def parse_api_date(value):
            try:
                return datetime.strptime(str(value or ""), "%m%d%Y").date().isoformat()
            except ValueError:
                return None
        rows.append({
            "symbol": symbol,
            "ex_date": ex_date,
            "dividend_rate_usd": total,
            "distribution_components_usd": components,
            "record_date": parse_api_date(event.get("RecordDate")),
            "payment_date": parse_api_date(event.get("PayDate")),
            "captured_utc": received_utc,
            "source": "direxion_official_funds_api",
            "source_url": url,
            "raw_event": event,
        })
    return rows


def graniteshares_rows(symbol: str, captured_utc: str, ex_dates: set[str]) -> list[dict]:
    product_id = GRANITESHARES_PRODUCT_IDS[symbol]
    url = (
        "https://knockoutv2.azurewebsites.net/api/ProductDistribution/triggers/"
        "When_a_HTTP_request_is_received/invoke/"
        f"{product_id}?api-version=2022-05-01&sp=%2Ftriggers%2FWhen_a_HTTP_request_is_received%2Frun"
        "&sv=1.0&sig=4ceS-QWicTOGl-cIb8IBf-T_V8n_hQf_SVDydfaKZsU"
    )
    response = requests.get(url, timeout=20, headers=USER_AGENT)
    response.raise_for_status()
    payload = response.json()
    received_utc = utc_now()
    rows = []
    for event in payload:
        ex_date = str(event.get("ExDate") or "")[:10]
        if ex_date not in ex_dates:
            continue
        components = {
            "cash_dividend": numeric(event.get("Income")),
            "long_term_capital_gain": numeric(event.get("LongGain")),
            "short_term_capital_gain": numeric(event.get("ShortGain")),
            "return_of_capital": numeric(event.get("Return")),
        }
        if all(value is None for value in components.values()):
            continue
        total = sum(value or 0.0 for value in components.values())
        rows.append({
            "symbol": symbol,
            "ex_date": ex_date,
            "dividend_rate_usd": total,
            "distribution_components_usd": components,
            "record_date": str(event.get("RecordDate") or "")[:10] or None,
            "payment_date": str(event.get("PayDate") or "")[:10] or None,
            "captured_utc": received_utc,
            "source": "graniteshares_official_distribution_api",
            "source_url": url,
            "raw_event": event,
        })
    return rows


def tradr_pdf_text(content: bytes) -> str:
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(content)).pages)


def money_value(value: str) -> float | None:
    value = str(value or "").strip()
    if not value.startswith("$"):
        return None
    return numeric(value.removeprefix("$"))


def tradr_rows(symbol: str, captured_utc: str, ex_dates: set[str]) -> list[dict]:
    response = requests.get(TRADR_DISTRIBUTIONS_URL, timeout=30, headers=USER_AGENT)
    response.raise_for_status()
    received_utc = utc_now()
    text = tradr_pdf_text(response.content)
    pattern = re.compile(
        rf"^{re.escape(symbol)}\s+.+?\s+"
        r"(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}/\d{1,2}/\d{4})\s+"
        r"(\$[\d.]+|TBD)\s+(\$[\d.]+|TBD)\s+(\$[\d.]+|TBD)\s+(Estimated|Final)\s*$",
        re.MULTILINE,
    )
    match = pattern.search(text)
    if match is None:
        return []
    asof_match = re.search(r"As of\s+(\d{1,2}/\d{1,2}/\d{4})", text)
    notice_asof = datetime.strptime(asof_match.group(1), "%m/%d/%Y").date().isoformat() if asof_match else None
    record_raw, ex_raw, pay_raw, income_raw, short_raw, long_raw, estimate_status = match.groups()
    def parse_us_date(value: str) -> str:
        return datetime.strptime(value, "%m/%d/%Y").date().isoformat()
    ex_date = parse_us_date(ex_raw)
    if ex_date not in ex_dates:
        return []
    components = {
        "cash_dividend": money_value(income_raw),
        "short_term_capital_gain": money_value(short_raw),
        "long_term_capital_gain": money_value(long_raw),
        "return_of_capital": None,
    }
    amount_known = not all(value is None for value in components.values())
    total = sum(value or 0.0 for value in components.values()) if amount_known else None
    line = match.group(0)
    return [{
        "symbol": symbol,
        "ex_date": ex_date,
        "dividend_rate_usd": total,
        "distribution_components_usd": components,
        "record_date": parse_us_date(record_raw),
        "payment_date": parse_us_date(pay_raw),
        "amount_status": estimate_status.lower(),
        "notice_asof_date": notice_asof,
        "captured_utc": received_utc,
        "source": "tradr_official_capgains_pdf",
        "source_url": TRADR_DISTRIBUTIONS_URL,
        "raw_pdf_sha256": hashlib.sha256(response.content).hexdigest(),
        "raw_event": line,
    }]


def yahoo_rows(symbol: str, captured_utc: str, ex_dates: set[str]) -> list[dict]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=2y&interval=1d&events=dividends"
    response = requests.get(url, timeout=20, headers=USER_AGENT)
    response.raise_for_status()
    payload = response.json()
    received_utc = utc_now()
    result = (payload.get("chart", {}).get("result") or [{}])[0]
    events = ((result.get("events") or {}).get("dividends") or {}).values()
    rows = []
    for event in events:
        try:
            ex_dt = datetime.fromtimestamp(int(event["date"]), tz=timezone.utc)
            amount = float(event["amount"])
        except (KeyError, TypeError, ValueError):
            continue
        ex_date = ex_dt.date().isoformat()
        if ex_date not in ex_dates:
            continue
        rows.append({
            "symbol": symbol,
            "ex_date": ex_date,
            "dividend_rate_usd": amount,
            "captured_utc": received_utc,
            "source": "yahoo_public_chart_dividend_event",
            "source_url": url,
            "amount_precision_note": "Yahoo chart events are rounded and secondary to issuer/Binance evidence",
            "raw_event": dict(event),
        })
    return rows


def collect_rows(symbols: list[str], ex_dates: set[str], year: int) -> list[dict]:
    captured = utc_now()
    rows = []
    errors = []
    endpoint_results = []
    tasks = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for symbol in symbols:
            if symbol in PROSHARES_SYMBOLS:
                tasks.append((pool.submit(proshares_rows, symbol, year, captured, ex_dates), symbol, "proshares"))
            if symbol in DIREXION_SYMBOLS:
                tasks.append((pool.submit(direxion_rows, symbol, captured, ex_dates), symbol, "direxion"))
            if symbol in GRANITESHARES_PRODUCT_IDS:
                tasks.append((pool.submit(graniteshares_rows, symbol, captured, ex_dates), symbol, "graniteshares"))
            if symbol in TRADR_SYMBOLS:
                tasks.append((pool.submit(tradr_rows, symbol, captured, ex_dates), symbol, "tradr"))
            tasks.append((pool.submit(yahoo_rows, symbol, captured, ex_dates), symbol, "yahoo"))
        for future, symbol, source in tasks:
            try:
                result = future.result()
                rows.extend(result)
                endpoint_results.append({"symbol": symbol, "source": source, "status": "ok", "row_count": len(result)})
            except Exception as exc:  # noqa: BLE001 - one source must not erase the panel
                error = str(exc)[:300]
                errors.append({"symbol": symbol, "source": source, "error": error})
                endpoint_results.append({"symbol": symbol, "source": source, "status": "error", "error": error})
    if errors:
        rows.append({"event_type": "distribution_recorder_errors", "captured_utc": captured, "errors": errors})
    # Always leave positive evidence that each source was queried successfully.
    # Otherwise a scan that finds one Tradr row but no ProShares/Direxion amount is
    # indistinguishable from a scan where those issuer endpoints silently failed.
    rows.append({
        "event_type": "distribution_recorder_scan_status",
        "captured_utc": captured,
        "symbols": list(symbols),
        "ex_dates": sorted(ex_dates),
        "endpoint_results": endpoint_results,
        "amount_rows": sum(1 for row in rows if row.get("symbol")),
        "error_count": len(errors),
    })
    if not any(row.get("symbol") for row in rows):
        rows.append({
            "event_type": "distribution_recorder_heartbeat",
            "captured_utc": captured,
            "symbols": list(symbols),
            "ex_dates": sorted(ex_dates),
            "amount_status": "no_target_distribution_amount_visible",
        })
    return rows


def append_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--ex-dates", default="2026-12-23,2026-12-28,2026-12-29")
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval-secs", type=float, default=300.0)
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args()
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    ex_dates = {x.strip() for x in args.ex_dates.split(",") if x.strip()}
    while True:
        rows = collect_rows(symbols, ex_dates, int(args.year))
        append_rows(args.out, rows)
        print(json.dumps({"captured_rows": len(rows), "out": str(args.out)}))
        if not args.loop:
            return 0
        time.sleep(max(1.0, float(args.interval_secs)))


if __name__ == "__main__":
    sys.exit(main())
