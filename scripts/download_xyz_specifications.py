"""Download the official trade[XYZ] specification table as a timestamped JSON snapshot."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import sys
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import requests

SPEC_URL = "https://docs.trade.xyz/perpetuals/specifications-and-schedules/specification-index/"


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.current_row = None
        self.current_cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.current_row = []
        elif tag in {"td", "th"} and self.current_row is not None:
            self.current_cell = []

    def handle_data(self, data):
        if self.current_cell is not None:
            self.current_cell.append(data)

    def handle_endtag(self, tag):
        if tag in {"br", "p", "div"} and self.current_cell is not None:
            self.current_cell.append(" ")
        if tag in {"td", "th"} and self.current_cell is not None:
            text = html.unescape("".join(self.current_cell))
            self.current_row.append(" ".join(text.split()))
            self.current_cell = None
        elif tag == "tr" and self.current_row is not None:
            if self.current_row:
                self.rows.append(self.current_row)
            self.current_row = None


def parse_specification_table(page: str) -> list[dict]:
    parser = TableParser()
    parser.feed(page)
    if not parser.rows:
        raise ValueError("no table rows found")
    header = parser.rows[0]
    expected = [
        "#", "Instrument", "Description", "Underlying", "Max Leverage", "Discovery Bound",
        "Discovery Bound Resets", "Margin Mode", "External Session Hours", "Internal Session Hours",
        "Funding Rate Multiplier", "Mark Clamp",
    ]
    if header[: len(expected)] != expected:
        raise ValueError(f"unexpected specification table header: {header}")
    rows = []
    for values in parser.rows[1:]:
        if len(values) < len(expected):
            continue
        item = dict(zip(expected, values[: len(expected)]))
        rows.append({
            "instrument": item["Instrument"],
            "description": item["Description"],
            "underlying": item["Underlying"],
            "max_leverage": item["Max Leverage"],
            "discovery_bound": item["Discovery Bound"].replace("Â±", "±"),
            "discovery_bound_resets": item["Discovery Bound Resets"],
            "margin_mode": item["Margin Mode"],
            "external_session_hours": item["External Session Hours"],
            "internal_session_hours": item["Internal Session Hours"],
            "funding_rate_multiplier": item["Funding Rate Multiplier"],
            "mark_clamp": item["Mark Clamp"],
        })
    if not rows:
        raise ValueError("specification table contained no instruments")
    return rows


def download_specifications(timeout_secs: float = 20.0, url: str = SPEC_URL) -> dict:
    response = requests.get(url, timeout=timeout_secs)
    response.raise_for_status()
    page = response.content.decode("utf-8")
    rows = parse_specification_table(page)
    return {
        "source_url": url,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": hashlib.sha256(page.encode()).hexdigest(),
        "instrument_count": len(rows),
        "instruments": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout-secs", type=float, default=20.0)
    args = parser.parse_args()
    payload = download_specifications(args.timeout_secs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({"instruments": payload["instrument_count"], "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
