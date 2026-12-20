"""Capture official ADGM bStock corporate-action disclosures."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

DISCLOSURES_PAGE = "https://www.adgm.com/financial-services-regulatory-authority/listing-authority/public-disclosures"
DISCLOSURES_AJAX = "https://www.adgm.com/ADGMFSRADisclosureRegister/GetPublicDisclosuresAjax"
USER_AGENT = {"User-Agent": "Mozilla/5.0 MarketZeroResearch/1.0"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def disclosure_index(items_per_page: int = 100) -> list[dict]:
    payload = {
        "itemsperpage": int(items_per_page),
        "sortby": "date#desc",
        "Table": {},
        "noRecordsViewModel": {},
        "currentpage": 1,
        "query": "",
        "reportingentity": "",
        "securitydescription": "",
        "todate": "",
        "fromdate": "",
    }
    response = requests.post(
        DISCLOSURES_AJAX,
        json=payload,
        timeout=30,
        headers={**USER_AGENT, "Referer": DISCLOSURES_PAGE},
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    rows = []
    for row in soup.find_all("adgm-table-row"):
        cells = [cell.get_text(" ", strip=True) for cell in row.find_all("adgm-table-cell")]
        link = row.find("adgm-link-button", href=True) or row.find("a", href=True)
        if len(cells) < 5 or link is None:
            continue
        rows.append({
            "reporting_entity": cells[0],
            "title": cells[1],
            "security_description": cells[2],
            "certificate_ticker": cells[3],
            "published_at_raw": cells[4],
            "pdf_url": link["href"],
        })
    return rows


def pdf_text(content: bytes) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(content)).pages)


def normalized_text(text: str) -> str:
    return " ".join(text.split())


def first_match(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text)
    return match.group(1).strip() if match else None


def numeric(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value.replace(",", ""))
    except ValueError:
        return None


def parse_adjustment_time(raw: str | None) -> str | None:
    """Parse the disclosed GST timestamp as UTC+4, keeping the raw string too."""
    if raw is None:
        return None
    match = re.match(r"(\d{1,2} \w+ \d{4}),\s*(\d{1,2}:\d{2})\s*GST", raw)
    if match is None:
        return None
    try:
        local = datetime.strptime(f"{match.group(1)} {match.group(2)}", "%d %b %Y %H:%M")
    except ValueError:
        return None
    return (local.replace(tzinfo=timezone.utc) - timedelta(hours=4)).isoformat()


def parse_corporate_action_pdf(content: bytes, index_row: dict, captured_utc: str) -> dict:
    text = pdf_text(content)
    norm = normalized_text(text)
    sha = hashlib.sha256(content).hexdigest()
    adjustment_raw = first_match(r"Adjustment Date & Time\s*(\d{1,2} \w+ \d{4},\s*\d{1,2}:\d{2}\s*GST)", norm)
    affected = first_match(r"Affected Certificate \(Ticker\)\s*(.*?)\s*ISIN", norm)
    underlying_symbol = None
    if affected is not None:
        match = re.search(r"\(([A-Z0-9]+)B\)", affected)
        if match:
            underlying_symbol = match.group(1)
    row = {
        "event_type": "adgm_bstock_corporate_action",
        "research_only": True,
        "captured_utc": captured_utc,
        **index_row,
        "document_sha256": sha,
        "affected_certificate_text": affected,
        "underlying_symbol": underlying_symbol,
        "isin": first_match(r"ISIN\s*([A-Z0-9]+)", norm),
        "ex_dividend_date_raw": first_match(r"Ex-Dividend Date \(Underlying (?:ETF|Shares)\)\s*(\d{1,2} \w+ \d{4})", norm),
        "split_effective_date_raw": first_match(r"Split Effective Date / Ex-Date\s*(\d{1,2} \w+ \d{4})", norm),
        "dividend_per_underlying_usd_disclosed": numeric(first_match(r"Dividend per Underlying (?:ETF|Share)\s*US\$([\d.]+)", norm)),
        "split_ratio_text": first_match(r"Split Ratio\s*(.*?)\s*Multiplier \(Pre-Adjustment\)", norm),
        "multiplier_pre_adjustment": numeric(first_match(r"Multiplier \(Pre-Adjustment\)\s*([\d.]+)", norm)),
        "multiplier_post_adjustment": numeric(first_match(r"Multiplier \(Post-Adjustment\)\s*([\d.]+)", norm)),
        "certificates_outstanding_pre_adjustment": numeric(first_match(r"Certificates Outstanding \(Pre-Adjustment\)\s*([\d.]+)", norm)),
        "certificates_outstanding_post_adjustment": numeric(first_match(r"Certificates Outstanding \(Post-Adjustment\)\s*([\d.]+)", norm)),
        "adjustment_time_raw": adjustment_raw,
        "adjustment_time_utc_assuming_gst_plus4": parse_adjustment_time(adjustment_raw),
        "parse_notes": [
            "ADGM dividend amounts are rounded in the PDF; issuer APIs remain the precise amount source.",
            "Certificates Outstanding appears to be UI-adjusted quantity rather than immutable raw ERC-8056 units.",
        ],
    }
    if row["dividend_per_underlying_usd_disclosed"] is not None:
        row["corporate_action_type"] = "cash_distribution_reinvestment"
    elif row["split_ratio_text"] is not None:
        row["corporate_action_type"] = "stock_split_multiplier_adjustment"
    else:
        row["corporate_action_type"] = "unparsed_corporate_action"
    return row


def append_new_rows(path: Path, rows: list[dict]) -> int:
    existing = read_jsonl(path)
    seen = {row.get("document_sha256") for row in existing if row.get("document_sha256")}
    new_rows = [row for row in rows if row.get("document_sha256") not in seen]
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
        if "corporate action" not in str(index_row.get("title") or "").lower():
            continue
        ticker = str(index_row.get("certificate_ticker") or "").upper()
        if target_tickers and ticker not in target_tickers and ticker.removesuffix("B") not in target_tickers:
            continue
        response = requests.get(index_row["pdf_url"], timeout=30, headers=USER_AGENT)
        response.raise_for_status()
        rows.append(parse_corporate_action_pdf(response.content, index_row, captured))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tickers", default="")
    parser.add_argument("--interval-secs", type=float, default=300.0)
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
