"""Capture official ADGM weekly bStock outstanding-certificate disclosures."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

from scripts.capture_adgm_bstock_disclosures import disclosure_index, pdf_text, read_jsonl, utc_now


def numeric_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value.replace(",", ""))
    except ValueError:
        return None


def parse_outstanding_pdf(content: bytes, index_row: dict, captured_utc: str, target_tickers: set[str] | None = None) -> list[dict]:
    text = pdf_text(content)
    norm = " ".join(text.split())
    sha = hashlib.sha256(content).hexdigest()
    asof = None
    match = re.search(r"as of (\d{1,2} \w+ \d{4} \d{2}:\d{2}:\d{2} UTC)", norm)
    if match:
        asof = match.group(1)
    rows = []
    # The normalized table rows are uniform for ordinary one-line tickers:
    # TICKER ISIN total_outstanding trading_within_RIE maximum_offered percent%.
    pattern = re.compile(r"([A-Z0-9]{2,12}B)\s+(AE000[A-Z0-9]+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)%")
    for match in pattern.finditer(norm):
        ticker, isin, total, within_rie, maximum, pct = match.groups()
        base = ticker.removesuffix("B").upper()
        if target_tickers and ticker.upper() not in target_tickers and base not in target_tickers:
            continue
        rows.append({
            "event_type": "adgm_bstock_outstanding_certificates",
            "research_only": True,
            "captured_utc": captured_utc,
            **index_row,
            "document_sha256": sha,
            "asof_raw": asof,
            "certificate_ticker": ticker.upper(),
            "underlying_symbol": base,
            "isin": isin,
            "total_certificates_outstanding": numeric_int(total),
            "trading_within_rie_certificates": numeric_int(within_rie),
            "maximum_certificates_under_prospectus": numeric_int(maximum),
            "percent_maximum_offered": float(pct),
            "parse_notes": [
                "Official ADGM outstanding certificates include certificates trading within the RIE and can exceed the public on-chain ERC-8056 totalSupply.",
                "Do not use public on-chain totalSupply alone as total bStock issuance/capacity evidence.",
            ],
        })
    return rows


def append_new_rows(path: Path, rows: list[dict]) -> int:
    existing = read_jsonl(path)
    seen = {
        (row.get("document_sha256"), row.get("certificate_ticker"))
        for row in existing
        if row.get("document_sha256") and row.get("certificate_ticker")
    }
    new_rows = [
        row for row in rows
        if (row.get("document_sha256"), row.get("certificate_ticker")) not in seen
    ]
    if not new_rows:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in new_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return len(new_rows)


def collect_rows(target_tickers: set[str] | None = None) -> list[dict]:
    captured = utc_now()
    rows = []
    for index_row in disclosure_index():
        if "outstanding certificates" not in str(index_row.get("title") or "").lower():
            continue
        response = requests.get(index_row["pdf_url"], timeout=30)
        response.raise_for_status()
        rows.extend(parse_outstanding_pdf(response.content, index_row, captured, target_tickers))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tickers", default="")
    parser.add_argument("--interval-secs", type=float, default=3600.0)
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args()
    targets = {x.strip().upper() for x in args.tickers.split(",") if x.strip()} or None
    while True:
        try:
            rows = collect_rows(targets)
            new_rows = append_new_rows(args.out, rows)
            print(json.dumps({"rows": len(rows), "new_rows": new_rows, "out": str(args.out)}), flush=True)
        except Exception as exc:  # noqa: BLE001 - persistent public-source recorder
            print(json.dumps({"error": str(exc)[:500]}), flush=True)
        if not args.loop:
            return 0
        time.sleep(max(1.0, float(args.interval_secs)))


if __name__ == "__main__":
    raise SystemExit(main())
