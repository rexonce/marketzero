"""Archive point-in-time Tradr capital-gain distribution notice snapshots."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

from scripts.leveraged_distribution_event_recorder import TRADR_DISTRIBUTIONS_URL, USER_AGENT, money_value, tradr_pdf_text, utc_now

ROW_PATTERN = re.compile(
    r"^([A-Z0-9]{2,6})\s+(.+?)\s+"
    r"(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}/\d{1,2}/\d{4})\s+"
    r"(\$[\d.]+|TBD)\s+(\$[\d.]+|TBD)\s+(\$[\d.]+|TBD)\s+(Estimated|Final)\s*$",
    re.MULTILINE,
)


def parse_us_date(value: str) -> str:
    return datetime.strptime(value, "%m/%d/%Y").date().isoformat()


def parse_notice_rows(text: str) -> list[dict]:
    rows = []
    for match in ROW_PATTERN.finditer(text):
        symbol, fund, record_raw, ex_raw, pay_raw, income_raw, short_raw, long_raw, status = match.groups()
        rows.append({
            "symbol": symbol,
            "fund_name": fund,
            "record_date": parse_us_date(record_raw),
            "ex_date": parse_us_date(ex_raw),
            "payment_date": parse_us_date(pay_raw),
            "cash_dividend": money_value(income_raw),
            "short_term_capital_gain": money_value(short_raw),
            "long_term_capital_gain": money_value(long_raw),
            "amount_status": status.lower(),
            "raw_event": match.group(0),
        })
    return rows


def snapshot() -> dict:
    response = requests.get(TRADR_DISTRIBUTIONS_URL, timeout=30, headers=USER_AGENT)
    response.raise_for_status()
    text = tradr_pdf_text(response.content)
    asof_match = re.search(r"As of\s+(\d{1,2}/\d{1,2}/\d{4})", text)
    return {
        "event_type": "tradr_distribution_notice_snapshot",
        "research_only": True,
        "captured_utc": utc_now(),
        "notice_asof_date": parse_us_date(asof_match.group(1)) if asof_match else None,
        "source_url": TRADR_DISTRIBUTIONS_URL,
        "raw_pdf_sha256": hashlib.sha256(response.content).hexdigest(),
        "rows": parse_notice_rows(text),
    }


def append_if_changed(out: Path, row: dict, last_hash: str | None) -> str:
    if row["raw_pdf_sha256"] == last_hash:
        return last_hash
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
    return row["raw_pdf_sha256"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval-secs", type=float, default=300.0)
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args()
    last_hash = None
    while True:
        row = snapshot()
        prior_hash = last_hash
        last_hash = append_if_changed(args.out, row, last_hash)
        print(json.dumps({"rows": len(row["rows"]), "hash": row["raw_pdf_sha256"][:12], "changed": row["raw_pdf_sha256"] != prior_hash}))
        if not args.loop:
            return 0
        time.sleep(max(1.0, float(args.interval_secs)))


if __name__ == "__main__":
    sys.exit(main())
