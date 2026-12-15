"""Capture official iShares distribution tables with income/capital-gain decomposition."""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import requests

PRODUCTS_URL = "https://www.ishares.com/us/products/etf-investments?switchLocale=y&siteEntryPassthrough=true"
BASE_URL = "https://www.ishares.com"
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "text/html,application/xhtml+xml"}
FIELDS = {
    "record_date": "recordDate",
    "ex_date": "exDate",
    "payable_date": "payableDate",
    "total_distribution_usd": "totalDistribution",
    "income_usd": "incomeAmount",
    "short_term_capital_gains_usd": "shortTermCapitalGain",
    "long_term_capital_gains_usd": "longTermCapitalGain",
}


def fetch_text(url: str, timeout: float = 30.0) -> str:
    response = requests.get(url, headers=HEADERS, timeout=timeout)
    response.raise_for_status()
    return response.text


def parse_product_links(page: str) -> dict[str, str]:
    links = {}
    for match in re.finditer(r'href="(?P<path>/us/products/\d+/[^"]+)">(?P<ticker>[A-Z][A-Z0-9.-]{0,15})</a>', page):
        links[str(match.group("ticker")).upper()] = str(match.group("path"))
    return links


def extract_formatted_values(page: str, key: str) -> list[str]:
    text = html.unescape(page)
    pattern = r'"' + re.escape(key) + r'"\s*:\s*\{[^{}]*?"formattedValue"\s*:\s*\[(?P<values>.*?)\]'
    match = re.search(pattern, text, flags=re.DOTALL)
    if not match:
        return []
    values = []
    for item in re.finditer(r'"((?:\\.|[^"\\])*)"', match.group("values")):
        values.append(bytes(item.group(1), "utf-8").decode("unicode_escape"))
    return values


def parse_iso_date(value: str) -> str | None:
    try:
        return pd.Timestamp(str(value)).date().isoformat()
    except (TypeError, ValueError):
        return None


def parse_float(value: str) -> float | None:
    try:
        return float(str(value).replace("$", "").replace(",", ""))
    except (TypeError, ValueError):
        return None


def extract_distributions(symbol: str, product_path: str, page: str) -> list[dict]:
    columns = {name: extract_formatted_values(page, key) for name, key in FIELDS.items()}
    count = max((len(values) for values in columns.values()), default=0)
    rows = []
    for index in range(count):
        row = {"symbol": symbol.upper(), "product_url": BASE_URL + product_path}
        valid = False
        for name, values in columns.items():
            raw = values[index] if index < len(values) else None
            if raw is None:
                row[name] = None
                continue
            if name.endswith("_date"):
                row[name] = parse_iso_date(raw)
                valid = valid or row[name] is not None
            else:
                row[name] = parse_float(raw)
                valid = valid or row[name] is not None
        if valid:
            rows.append(row)
    return rows


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("symbols", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout-secs", type=float, default=30.0)
    args = parser.parse_args()
    if args.timeout_secs <= 0:
        parser.error("--timeout-secs must be positive")
    product_page = fetch_text(PRODUCTS_URL, timeout=args.timeout_secs)
    links = parse_product_links(product_page)
    captured = datetime.now(timezone.utc).isoformat()
    errors = {}
    rows_written = 0
    for raw_symbol in args.symbols:
        symbol = raw_symbol.upper()
        path = links.get(symbol)
        if path is None:
            errors[symbol] = "not an iShares product-link ticker"
            continue
        try:
            rows = extract_distributions(symbol, path, fetch_text(BASE_URL + path, timeout=args.timeout_secs))
            for row in rows:
                row["captured_utc"] = captured
                row["source"] = "official iShares product distribution table; point-in-time capture"
            append_jsonl(args.out, rows)
            rows_written += len(rows)
        except Exception as exc:  # noqa: BLE001 - one missing product must not erase other captures
            errors[symbol] = str(exc)[:200]
    print(json.dumps({"rows": rows_written, "errors": errors}, indent=2))
    return 0 if rows_written or not errors else 1


if __name__ == "__main__":
    sys.exit(main())
